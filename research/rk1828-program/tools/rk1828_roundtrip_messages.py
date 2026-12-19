import hashlib,struct
import numpy as np
TYPES=[0x3c113c22,0x3c333c44,0x3c553c66,0x3c773c88,0x3c993caa,0x3cbb3ccc]


def messages(job):
 digest=hashlib.sha256(('rk1828-roundtrip-v1:'+job).encode()).digest()
 half=[0x3c00|(int.from_bytes(digest[2*i:2*i+2],'little')&0x3ff) for i in range(12)]
 nonce=[half[2*i]|(half[2*i+1]<<16) for i in range(6)]
 result=[struct.pack('<8I',kind,0x3c013c02,*nonce) for kind in TYPES]
 for data in result:
  values=np.frombuffer(data,dtype='<f2');assert np.isfinite(values).all() and (abs(values)>=np.finfo(np.float16).tiny).all()
 return result


def input_bytes(logical,job,flag=0,final_flag=0,bad_ready=False,bad_ack=False):
 assert len(logical)==8960 and flag in (0,1) and final_flag in (0,1)
 packets=messages(job)
 if bad_ready:packets[0]=messages('stale-ready-'+job)[0]
 if bad_ack:packets[2]=messages('stale-ack-'+job)[2]
 raw=bytearray(logical+bytes(256));raw[8960:9088]=b''.join(packets[:4]);raw[9120:9184]=b''.join(packets[4:])
 struct.pack_into('<III',raw,9088,flag,0,final_flag)
 return bytes(raw)
