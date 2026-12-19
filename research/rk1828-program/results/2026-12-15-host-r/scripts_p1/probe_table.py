import ctypes,fcntl,mmap,os,struct
DEV='/dev/pcie-rkep-0000:02:00.0'
def ioc(d,t,n,s): return (d<<30)|(s<<16)|(ord(t)<<8)|n
SETRES=ioc(1,'P',0x06,4)
fd=os.open(DEV,os.O_RDWR)
try:
    ri=ctypes.create_string_buffer(struct.pack('<i',1),4)
    fcntl.ioctl(fd,SETRES,ri,True)
    bar=mmap.mmap(fd,0x400000,mmap.MAP_SHARED,mmap.PROT_READ|mmap.PROT_WRITE)
    def u32(o): return struct.unpack_from('<I',bar,o)[0]
    def u8(o): return bar[o]
    print('header 5a000..5a028:',bar[0x5a000:0x5a028].hex())
    print('send0 fields hostva=%#x local=%#x len30=%d len48=%d seq50=%d flag58=%d hdr04=%d' % (struct.unpack_from('<Q',bar,0x5a020)[0],struct.unpack_from('<Q',bar,0x5a028)[0],u32(0x5a030),u32(0x5a048),u32(0x5a050),u8(0x5a058),u8(0x5a004)))
    for i in range(7):
        b=0x5a1e0+i*0x40
        print('recv%d host=%#x local=%#x usedlen=%d flag=%d' % (i,struct.unpack_from('<Q',bar,b)[0],struct.unpack_from('<Q',bar,b+8)[0],u32(b+0x10),u8(b+0x38)))
    bar.close()
finally:
    os.close(fd)
