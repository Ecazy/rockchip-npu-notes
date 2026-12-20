#!/usr/bin/env python3
"""Device microbenchmark of 32-byte descriptor telemetry I/O primitives."""
from __future__ import annotations
import argparse, json, struct, sys, time, traceback
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0,str(HERE))
import rk1828_moe_completion as MC
import rk1828_moe_expert as ME
import rk1828_moe_full as MF
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG

DEVICE="/dev/pcie-rkep-0000:02:00.0"
ORACLE=RVG.EXPECTED_MOBILENET_FNV1A64

def _health(out,stage):
    t0=time.monotonic(); rep=dict(RVG.run_mobilenet_coexistence_oracle(dev_path=DEVICE,live=True)); rep['wall_monotonic_ms']=round((time.monotonic()-t0)*1000,3)
    (out/f'health_{stage}.json').write_text(json.dumps(rep,indent=2)+'\n'); return rep

def _stat(vals_us):
    a=np.asarray(vals_us,dtype=np.float64)
    return {'n':int(a.size),'min':float(a.min()),'p50':float(np.percentile(a,50)),'p95':float(np.percentile(a,95)),'max':float(a.max()),'mean':float(a.mean())}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out-dir',type=Path,required=True); ap.add_argument('--iters',type=int,default=2000); ap.add_argument('--purpose',required=True)
    a=ap.parse_args(); out=a.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    res={'schema':'rk1828-completion-microbench-v1','iters':a.iters,'ok':False,'primitives':{}}
    raw=None
    try:
        hb=_health(out,'before'); res['health_before']=hb
        if not hb.get('exact_match') or hb.get('fnv1a64_hex')!=ORACLE: res['failure_class']='health_before'; return 4
        base={'x_row':0x100000,'xnative':0x110000,'S':0x120000,'Z':0x130000,'F':0x140000,'Wg':0x200000,'Wu':0x400000,'Wd':0x600000}
        events,_=ME.plan_buffers_and_events('full',base,M=8); img=ME.compile_plan(events); meta=MC.descriptor_meta_from_image(img)
        raw=RD.RawNpuDevice(dev_path=DEVICE,diagnostic_dir=out,phase_prefix='completion_micro'); raw.open(); res['ping']=raw.ping()
        buf=raw.alloc_dram(((len(img)+255)//256)*256,bank_id=0,align=256,zero=True,track=False)
        raw.dma_write(buf.ep_paddr,img); raw.backend.dcache_maint(buf.ep_paddr,len(img),2)
        fresh=MC.fresh_telemetry_bytes(meta)
        def bench(name,fn,n=None):
            n=int(n or a.iters)
            ts=[]
            for i in range(n):
                t0=time.perf_counter_ns(); fn(i); t1=time.perf_counter_ns(); ts.append((t1-t0)/1000.0)
            res['primitives'][name]=_stat(ts)
            print(name,res['primitives'][name],file=sys.stderr,flush=True)
        ep=buf.ep_paddr
        bench('dma_write_32B',lambda i: raw.dma_write(ep+0x40,fresh))
        bench('dcache_maint_64B',lambda i: raw.backend.dcache_maint(ep+0x40,64,2))
        bench('dma_read_32B',lambda i: raw.dma_read(ep+0x40,32))
        bench('dma_read_96B',lambda i: raw.dma_read(ep,0x60))
        bench('inline_read_96B',lambda i: raw.inline_read(ep,0x60))
        bench('inline_write_32B',lambda i: raw.inline_write(ep+0x40,fresh))
        def old_reset(i):
            raw.dma_write(ep,fresh,offset=0x40); raw.backend.dcache_maint(ep+0x40,64,2); pre,_=MC.read_descriptor_header(raw,buf)
        def fast_reset_pre(i):
            raw.dma_write(ep,fresh,offset=0x40); raw.backend.dcache_maint(ep+0x40,64,2); pre,_=MC.read_descriptor_header_dma(raw,buf)
        def fast_reset_nopre(i):
            raw.dma_write(ep,fresh,offset=0x40); raw.backend.dcache_maint(ep+0x40,64,2)
        def fast_reset_nomaint(i):
            raw.dma_write(ep,fresh,offset=0x40)
        bench('old_reset_write_maint_inline_pre',old_reset,n=min(a.iters,1000))
        bench('fast_reset_write_maint_dma_pre',fast_reset_pre,n=min(a.iters,1000))
        bench('fast_reset_write_maint_no_pre',fast_reset_nopre,n=min(a.iters,1000))
        bench('fast_reset_write_only',fast_reset_nomaint,n=min(a.iters,1000))
        big=raw.alloc_dram(8*1024*1024,bank_id=0,align=256,zero=True,track=False)
        for sz in (64,4096,262144,1048576,4194304):
            def fn(i,sz=sz): raw.backend.dcache_maint(big.ep_paddr,sz,2)
            bench(f'dcache_maint_{sz}B',fn,n=min(a.iters,300))
        # Minimal 512-byte L1DS descriptor visibility tests for reset-without-dcache_maint.
        mini_img=RD.compile_events_to_l1([], prepend_init_prefix=False, append_final_poll=False)
        mini=raw.alloc_dram(1024,bank_id=0,align=256,zero=True,track=False)
        raw.dma_write(mini.ep_paddr,mini_img); raw.backend.dcache_maint(mini.ep_paddr,len(mini_img),2)
        mini_meta=MC.descriptor_meta_from_image(mini_img)
        def submit_mini():
            jr_s=raw.raw_submit_descriptors_multi([(0,mini)], sync=False, timeout_ms=2000)
            RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
            jr_d=raw.wait_job(jr_s.job_id, timeout_ms=2000)
            RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
            hdr,_=MC.read_descriptor_header_dma(raw,mini)
            return {'job_id':jr_s.job_id,'card_us':float(jr_d.card_elapsed_us),'header':hdr}
        vis={}
        raw.dma_write(mini.ep_paddr,fresh,offset=0x40); raw.backend.dcache_maint(mini.ep_paddr+0x40,64,2)
        vis['valid_reset_with_maint']=submit_mini()
        bad=bytearray(fresh); struct.pack_into('<I',bad,0,0)
        raw.dma_write(mini.ep_paddr,bytes(bad),offset=0x40)
        vis['corrupt_magic_without_maint']=submit_mini()
        raw.dma_write(mini.ep_paddr,fresh,offset=0x40); raw.backend.dcache_maint(mini.ep_paddr+0x40,64,2)
        vis['restore_with_maint']=submit_mini()
        raw.dma_write(mini.ep_paddr,bytes(bad),offset=0x40); raw.backend.dcache_maint(mini.ep_paddr+0x40,64,2)
        vis['corrupt_magic_with_maint']=submit_mini()
        raw.dma_write(mini.ep_paddr,fresh,offset=0x40); raw.backend.dcache_maint(mini.ep_paddr+0x40,64,2)
        # run 50 reset-without-maint submissions, verify each reaches status=4
        loop_ok=0; loop_bad=[]
        for i in range(50):
            tok=25_000_000+i
            h=bytearray(fresh); struct.pack_into('<I',h,20,tok)
            raw.dma_write(mini.ep_paddr,bytes(h),offset=0x40)
            r=submit_mini()
            if r['header']['status']==4 and r['header']['completed_ops']==0 and r['header']['poll_limit']==tok:
                loop_ok+=1
            else:
                loop_bad.append({'i':i,**r})
        vis['reset_without_maint_loop']={'ok':loop_ok,'bad':loop_bad[:3],'n':50}
        res['visibility']=vis
        # Direct core read of telemetry poll_limit field into DRAM to test host-write visibility.
        rbuf=raw.alloc_dram(256,bank_id=0,align=256,zero=True,track=False)
        post_asm=f"    li t1, {int(rbuf.local_addr)}\n    lw t0, 84(a0)\n    sw t0, 0(t1)"
        vis_img=RD.compile_events_to_l1([], prepend_init_prefix=False, append_final_poll=False, post_asm=post_asm)
        vb=raw.alloc_dram(1024,bank_id=0,align=256,zero=True,track=False)
        raw.dma_write(vb.ep_paddr,vis_img); raw.backend.dcache_maint(vb.ep_paddr,len(vis_img),2)
        vmeta=MC.descriptor_meta_from_image(vis_img)
        def run_vis(token, use_maint):
            h=bytearray(MC.fresh_telemetry_bytes(vmeta)); struct.pack_into('<I',h,20,token)
            raw.dma_write(vb.ep_paddr,bytes(h),offset=0x40)
            if use_maint: raw.backend.dcache_maint(vb.ep_paddr+0x40,64,2)
            jr_s=raw.raw_submit_descriptors_multi([(0,vb)], sync=False, timeout_ms=2000)
            RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
            jr_d=raw.wait_job(jr_s.job_id, timeout_ms=2000)
            RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
            got=struct.unpack('<I',raw.dma_read(rbuf.ep_paddr,4))[0]
            hdr,_=MC.read_descriptor_header_dma(raw,vb)
            return {'token':int(token),'use_maint':bool(use_maint),'core_saw_token':int(got),
                    'match':int(got)==int(token),'header_poll_limit':int(hdr['poll_limit']),
                    'header_status':int(hdr['status'])}
        cv={'with_maint':run_vis(11111111,True),'without_maint_first':run_vis(22222222,False),
            'without_maint_second':run_vis(33333333,False),
            'without_maint_repeat':[]}
        for i in range(20):
            cv['without_maint_repeat'].append(run_vis(40000000+i,False)['match'])
        res['cache_visibility']=cv
        raw.free(vb.ep_paddr); raw.free(rbuf.ep_paddr)
        raw.free(mini.ep_paddr); raw.free(big.ep_paddr)
        res['meta']=meta; res['ok']=True
        raw.free(buf.ep_paddr)
        res['err_event_hex_after']=raw.read_err_event().hex()
    except BaseException as exc:
        res['exception']={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}; res['ok']=False
    finally:
        if raw is not None:
            try: raw.close()
            except Exception as exc: res['close_exception']=str(exc)
        try:
            ha=_health(out,'after'); res['health_after']=ha
            if not ha.get('exact_match') or ha.get('fnv1a64_hex')!=ORACLE: res['ok']=False
        except BaseException as exc:
            res['health_after_error']=str(exc); res['ok']=False
        if 'health_before' in res and 'health_after' in res:
            pre=res['health_before'].get('wall_monotonic_ms') or 0; post=res['health_after'].get('wall_monotonic_ms') or 0
            res['health_timing']={'pre_ms':pre,'post_ms':post,'ratio_post_over_pre':post/pre if pre else None}
            if pre and post>=2*pre: res['ok']=False
    (out/'result.json').write_text(json.dumps(res,indent=2,ensure_ascii=False,sort_keys=True)+'\n')
    print(json.dumps({'ok':res['ok'],'primitives':res['primitives'],'health_timing':res.get('health_timing')},indent=2)); return 0 if res['ok'] else 2
if __name__=='__main__': raise SystemExit(main())
