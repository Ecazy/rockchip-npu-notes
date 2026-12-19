/* D1 timed read-only snapshot of a live vendor proxy process via ptrace.
 * Usage: ptrace_snapshot <pid> <outdir> <tag> <bar0_base> <bar2_base> <bar4_base> <config_path>
 * Stops every thread of the target briefly, reads the proxy's own mappings:
 *   bar0+0x58000/0x59000/0x5a000 (4KiB each), bar2+0x40000 len 0x18000,
 *   bar4+0x2000 (4KiB), and sysfs PCI config (4096B).
 * Writes raw files and meta_<tag>.json into outdir (no device ioctls are issued).
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct { char name[64]; uint64_t va; size_t size; } Seg;

static int write_file(const char *path, const unsigned char *buf, size_t n) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, buf + off, n - off);
        if (w <= 0) { close(fd); return -1; }
        off += (size_t)w;
    }
    fsync(fd);
    close(fd);
    return 0;
}

static ssize_t read_remote(int pid, uint64_t va, unsigned char *out, size_t n) {
    struct iovec local = { .iov_base = out, .iov_len = n };
    struct iovec remote = { .iov_base = (void *)(uintptr_t)va, .iov_len = n };
    ssize_t r = process_vm_readv(pid, &local, 1, &remote, 1, 0);
    if (r == (ssize_t)n) return r;
    /* fallback to ptrace PEEKDATA word reads (also bypasses PROT_NONE vectors) */
    size_t off = 0;
    while (off < n) {
        uint64_t addr = va + off;
        uint64_t base = addr & ~7ULL;
        size_t skip = (size_t)(addr - base);
        errno = 0;
        long w = ptrace(PTRACE_PEEKDATA, pid, (void *)(uintptr_t)base, NULL);
        if (w == -1 && errno != 0) return -1;
        unsigned char tmp[8];
        memcpy(tmp, &w, 8);
        size_t take = 8 - skip;
        if (take > n - off) take = n - off;
        memcpy(out + off, tmp + skip, take);
        off += take;
    }
    return (ssize_t)n;
}

int main(int argc, char **argv) {
    if (argc != 8) {
        fprintf(stderr, "usage: %s pid outdir tag bar0 bar2 bar4 config_path\n", argv[0]);
        return 64;
    }
    int pid = atoi(argv[1]);
    const char *outdir = argv[2], *tag = argv[3];
    uint64_t bar0 = strtoull(argv[4], NULL, 0);
    uint64_t bar2 = strtoull(argv[5], NULL, 0);
    uint64_t bar4 = strtoull(argv[6], NULL, 0);
    const char *cfgpath = argv[7];
    mkdir(outdir, 0755);
    uint64_t t0 = now_ns();

    int tids[512]; int ntids = 0;
    char taskdir[128];
    snprintf(taskdir, sizeof(taskdir), "/proc/%d/task", pid);
    DIR *d = opendir(taskdir);
    if (!d) { fprintf(stderr, "opendir %s: %s\n", taskdir, strerror(errno)); return 11; }
    struct dirent *de;
    while ((de = readdir(d)) != NULL && ntids < 512) {
        if (de->d_name[0] < '0' || de->d_name[0] > '9') continue;
        tids[ntids++] = atoi(de->d_name);
    }
    closedir(d);
    if (ntids == 0) { fprintf(stderr, "no threads found\n"); return 12; }

    int attached[512]; int nattached = 0; int err = 0;
    for (int i = 0; i < ntids; i++) {
        if (ptrace(PTRACE_ATTACH, tids[i], NULL, NULL) == 0) {
            attached[nattached++] = tids[i];
            int st;
            if (waitpid(tids[i], &st, __WALL) < 0) { err = errno; }
        } else if (errno != ESRCH) {
            err = errno;
        }
    }
    uint64_t t_stopped = now_ns();
    if (nattached == 0) {
        fprintf(stderr, "ptrace attach failed: %s\n", strerror(err ? err : errno));
        return 13;
    }
    /* read from the original pid (main thread) */
    Seg segs[5] = {
        {"bar0_0x58000", bar0 + 0x58000, 4096},
        {"bar0_0x59000", bar0 + 0x59000, 4096},
        {"bar0_0x5a000", bar0 + 0x5a000, 4096},
        {"bar2_0x40000_0x58000", bar2 + 0x40000, 0x18000},
        {"bar4_0x2000", bar4 + 0x2000, 4096},
    };
    unsigned char *bufs[5] = {0};
    for (int i = 0; i < 5; i++) {
        bufs[i] = malloc(segs[i].size);
        if (!bufs[i]) { err = ENOMEM; break; }
        if (read_remote(pid, segs[i].va, bufs[i], segs[i].size) < 0) {
            fprintf(stderr, "read_remote %s va=%llx: %s\n", segs[i].name,
                    (unsigned long long)segs[i].va, strerror(errno));
            err = errno ? errno : EIO;
            break;
        }
    }
    unsigned char cfg[4096];
    memset(cfg, 0, sizeof(cfg));
    int cfglen = 0;
    int cfd = open(cfgpath, O_RDONLY);
    if (cfd >= 0) {
        ssize_t r = read(cfd, cfg, sizeof(cfg));
        if (r > 0) cfglen = (int)r;
        close(cfd);
    }
    uint64_t t_read = now_ns();
    if (!err) {
        char path[1024];
        for (int i = 0; i < 5; i++) {
            snprintf(path, sizeof(path), "%s/snap_%s_%s.bin", outdir, tag, segs[i].name);
            if (write_file(path, bufs[i], segs[i].size) != 0) {
                fprintf(stderr, "write %s: %s\n", path, strerror(errno)); err = errno; break;
            }
        }
        snprintf(path, sizeof(path), "%s/snap_%s_config.bin", outdir, tag);
        if (!err && write_file(path, cfg, sizeof(cfg)) != 0) {
            fprintf(stderr, "write %s: %s\n", path, strerror(errno)); err = errno;
        }
    }
    uint64_t t_files = now_ns();
    /* detach all threads: continue them (no signal) */
    for (int i = 0; i < nattached; i++) {
        ptrace(PTRACE_DETACH, attached[i], NULL, NULL);
    }
    uint64_t t_detached = now_ns();
    char metapath[1024];
    snprintf(metapath, sizeof(metapath), "%s/meta_%s.json", outdir, tag);
    FILE *mf = fopen(metapath, "w");
    if (mf) {
        fprintf(mf, "{\n");
        fprintf(mf, " \"tool\": \"ptrace_snapshot.c\",\n");
        fprintf(mf, " \"pid\": %d, \"tag\": \"%s\",\n", pid, tag);
        fprintf(mf, " \"t_attach_start_ns\": %llu, \"t_stopped_ns\": %llu,\n",
                (unsigned long long)t0, (unsigned long long)t_stopped);
        fprintf(mf, " \"t_read_end_ns\": %llu, \"t_files_end_ns\": %llu, \"t_detached_ns\": %llu,\n",
                (unsigned long long)t_read, (unsigned long long)t_files,
                (unsigned long long)t_detached);
        fprintf(mf, " \"threads_attached\": %d, \"config_bytes\": %d,\n", nattached, cfglen);
        fprintf(mf, " \"segment_files\": {\n");
        for (int i = 0; i < 5; i++) {
            fprintf(mf, "  \"%s\": \"snap_%s_%s.bin\"%s\n", segs[i].name, tag, segs[i].name,
                    i == 4 ? "" : ",");
        }
        fprintf(mf, " }\n}\n");
        fclose(mf);
    }
    for (int i = 0; i < 5; i++) free(bufs[i]);
    if (err) { fprintf(stderr, "ptrace_snapshot error %d\n", err); return 20; }
    return 0;
}
