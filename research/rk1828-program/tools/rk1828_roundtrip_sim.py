from pathlib import Path
import json,struct,sys,tempfile
import numpy as np
from rk1828_roundtrip import CODE,SCRATCH,C,TAG,p,READY_OFFSET,ACK_OFFSET,FINAL_OFFSET,LOGICAL,CAPACITY,DIAGNOSTIC
from rk1828_roundtrip_messages import input_bytes,messages


class Actor(p.SequentialEmu):
 def __init__(self,world,role,command,info,x):
  self.world=world;self.role=role;self.info=info;self.round=0;self.pending=None;self.mmio={};self.done=False;self.finished_jobs=[]
  self.conv_ranges=[(job['stage'],info['symbols'][job['name']],info['symbols'][job['name']+'_end']) for job in info['jobs'] if job.get('kind')=='conv'];self.current_conv=None;self.conv_trace_start=None;self.conv_checked=[]
  program=command[CODE-16:CODE-16+info['symbols']['payload']-CODE]
  with tempfile.TemporaryDirectory() as directory:dis=p.scan.disassemble_llvm(program,CODE,directory)
  decoded={i['pc']:i for i in p.scan.parse_llvm(dis)[0]}
  super().__init__(b'\0'*16+command,CODE,2000000,decoded)
  self.xram=bytearray(x);self.yram=bytearray(b'\x00\x7e'*(CAPACITY[role]//2));self.iram=bytearray(46592)
  self.mem_segments=[(0x02220000,self.xram),(0x03330000,self.yram),(0x04440000,self.iram)]
  self.dev.update({4:0x30067,0x70:0x45584d44,0x74:role,0x78:0x41110000,0xc0:3,0xf8:0x42220000,0x100:0x43330000,
   0x80:0x04440000,0x84:4,0x88:0x44440000,0x8c:4,0x2c:1})
 def load(self,addr,size=4,signed=False):
  if addr==0:
   self.trace.append(dict(kind='r',addr=0));r=self.round
   if self.role==0:return sum(1<<(core+3) for core in self.world.arrivals.get(r,set()))
   if r in self.world.releases:self.round+=1;return 0
   return 1<<(self.role+3)
  return super().load(addr,size,signed)
 def store(self,addr,value,size=4,taint=None):
  addr &= 0xffffffff
  if 0x1000<=addr<0xfff00000:
   assert (SCRATCH+256<=addr and addr+size<=SCRATCH+372 or 0x04440000+37376<=addr and addr+size<=0x04440000+46336 or 0x03330000+LOGICAL[self.role]<=addr and addr+size<=0x03330000+LOGICAL[self.role]+DIAGNOSTIC),('CPU write outside context/diagnostic',self.role,hex(addr),self.pc)
  super().store(addr,value,size,taint)
  if 0xfff00000<=addr<0xfff20000:
   self.mmio[addr]=value&0xffffffff
   if addr==0xfff00808 and self.current_conv is None:
    assert value==24 and self.pending is None
    assert self.mmio[0xfff05038]&0xffff==7
    width=(self.mmio[0xfff05030]&0xffff)+1;height=(self.mmio[0xfff05030]>>16)+1
    assert self.mmio[0xfff04020]==self.mmio[0xfff05030]
    flag=self.mmio[0xfff02408];source=self.role
    if flag==0x1000:
     assert self.mmio[0xfff02404]==0x2aba4
     source=(self.mmio[0xfff02444]-0x04000000)>>22;assert source in (0,1) and source!=self.role
    else:assert flag==0 and self.mmio[0xfff02404]==0x2aaa4
    self.pending=dict(source_core=source,src=self.mmio[0xfff05054],dst=self.mmio[0xfff04030],width=width,height=height,
     src_stride=(width+self.mmio[0xfff0503c])*32,dst_stride=(width+self.mmio[0xfff04034])*32,busy=False)
  if addr==0 and value in (3,4):
   assert value==self.role+3 and self.mmio[0xfff02404]==0x3baa4 and self.mmio[0xfff02408]==0x40040000 and self.mmio[0xfff024a0]==0x0c002300
   self.world.arrivals.setdefault(self.round,set()).add(self.role)
  elif addr==0 and value==32:
   assert self.role==0 and self.world.arrivals.get(self.round)=={0,1}
   self.world.releases.add(self.round);self.round+=1
 def step(self):
  for stage,start,end in self.conv_ranges:
   if self.pc==start:self.conv_trace_start=len(self.trace);self.current_conv=stage
   if self.pc==end and stage not in self.conv_checked:
    self.check_conv(stage);self.conv_checked.append(stage);self.current_conv=None
  if self.pc==self.info['tail_pc']:self.done=True;return True
  d=self.dec.get(self.pc)
  if d and d['mnemonic']=='csrr':
   args=[a.strip() for a in d['ops'].split(',')];assert int(args[1],0)==0x7d0
   value=0
   if self.pending:
    if not self.pending['busy']:self.pending['busy']=True;value=0x80000000
    else:
     job=self.pending
     for row in range(job['height']):
      data=self.world.read(job['source_core'],job['src']+row*job['src_stride'],job['width']*32)
      self.world.write(self.role,job['dst']+row*job['dst_stride'],data)
     self.finished_jobs.append(job);self.pending=None;value=0x80000100
   self.steps+=1;self.polls+=1;self.trace.append(dict(kind='poll',addr=2000,value=value));self.setreg(args[0],value);self.pc+=4;self.last_transfer=None;return True
  before=len(self.trace);ok=super().step()
  for event in self.trace[before:]:
   if event['kind']=='v':
    for i,value in enumerate(event['words']):self.mmio[event['addr']+4*i]=value
  return ok


 def check_conv(self,stage):
  def flatten(events):
   out=[]
   for e in events:
    if e['kind']=='v':out.extend((e['addr']+4*i,v&0xffffffff) for i,v in enumerate(e['words']))
    if e['kind']=='w' and (e['addr']<0x1000 or e['addr']>=0xfff00000):out.append((e['addr'],e['value']&0xffffffff))
   return out
  import copy
  expected=copy.deepcopy(self.world.conv_trace)
  slots=dict(io_addr0=0x04440000+37376 if stage else 0x02220000,io_addr1=0x03330000+(8960 if stage==2 else 0),const_addr=0x01110000+10240*stage,internal_addr=0x04440000)
  for event in expected:
   if event.get('src'):event['value']=slots[event['src']['slot']]+event['src']['addend']
  actual=flatten(self.trace[self.conv_trace_start:]);want=flatten(expected)
  assert actual==want,('conv MMIO stream mismatch',self.role,[(i,a,b) for i,(a,b) in enumerate(zip(actual,want)) if a!=b][:5],len(actual),len(want))
  if stage:
   assert self.iram[37376:46336]==self.world.packed[stage-1], ('conv does not consume transferred predecessor',stage)
  offset=8960 if stage==2 else 0
  self.yram[offset:offset+8960]=self.world.references[stage].astype('<f2').tobytes()



class Pair:
 def __init__(self,directory,inputs,references,conv_trace):
  directory=Path(directory);self.conv_trace=conv_trace;self.references=references;self.packed=[]
  for ref in references[:2]:
   packed=np.zeros((20,14,16),dtype='<f2');packed[:,:,:8]=ref[:,:8][0].transpose(1,2,0);self.packed.append(packed.tobytes())
  self.arrivals={};self.releases=set();build=json.loads((directory/'build.json').read_text());self.actors=[]
  for role in [0,1]:self.actors.append(Actor(self,role,(directory/f'role{role}-command.bin').read_bytes(),build['programs'][str(role)],inputs[role]))
 def segment(self,core,addr,n):
  for base,buf in self.actors[core].mem_segments:
   if base<=addr and addr+n<=base+len(buf):return buf,addr-base
  raise AssertionError(('unmapped NPU data access',core,hex(addr),n))
 def read(self,core,addr,n):buf,off=self.segment(core,addr,n);return bytes(buf[off:off+n])
 def write(self,core,addr,data):buf,off=self.segment(core,addr,len(data));buf[off:off+len(data)]=data
 def run(self,speeds=(1,1)):
  for _ in range(1000000):
   if all(a.done for a in self.actors):break
   for actor,count in zip(self.actors,speeds):
    for _ in range(count):
     if actor.done:break
     assert actor.steps<actor.budget and actor.step(),(actor.role,actor.status,hex(actor.pc))
  assert all(a.done and a.status=='ok' and a.pending is None for a in self.actors)
  assert self.releases=={0,1,2,3}


def validate(pair,inputs,job,flags=(0,0),final_flag=0,bad_ready=False,bad_ack=False):
 contexts=[list(struct.unpack_from('<48I',actor.yram,LOGICAL[actor.role])) for actor in pair.actors]
 root,peer=contexts;z=not flags[0];y=z and not flags[1] and not bad_ready;final=y and not final_flag and not bad_ack
 for role,(actor,ctx) in enumerate(zip(pair.actors,contexts)):
  assert ctx[:2]==[TAG,role] and ctx[2]==(4 if final else 2) and ctx[3]==int(z if role==0 else y)
  ready=(1 if z else 2) if role==0 else (3 if bad_ready else 1 if z else 2)
  ack=(3 if bad_ack and y else 1 if y else 2) if role==0 else (1 if y else 2)
  jobs=(7 if final else 5 if z else 3) if role==0 else (6 if y else 3)
  assert ctx[4:10]==[ready,ack,jobs,4,role,3],(job,role,ctx[:10])
  assert ctx[26]==1 and ctx[29]==LOGICAL[role] and ctx[31]==2
  assert ctx[30]==(7 if (role==0 and bad_ack and y or role==1 and bad_ready) else 0)
  assert ctx[32:34]==[int(final) if role==0 else 0,1 if final else 2]
  assert ctx[35]==(5 if final else 1 if z else 0) if role==0 else ctx[35]==(2 if y else 0)
  assert ctx[44]==(2 if final else 1 if z else 0) if role==0 else ctx[44]==int(y)
  assert actor.yram[LOGICAL[role]+DIAGNOSTIC:]==b'\x00\x7e'*((CAPACITY[role]-LOGICAL[role]-DIAGNOSTIC)//2)
  assert bytes(actor.xram)==inputs[role]
  for offset,stage,valid in ([(0,0,z),(8960,2,final)] if role==0 else [(0,1,y)]):
   assert actor.yram[offset:offset+8960]==(pair.references[stage].astype('<f2').tobytes() if valid else b'\x00\x7e'*4480)
 packets=messages(job)
 expected_ack=(messages('stale-ack-'+job)[2] if bad_ack and y else packets[2] if y else packets[3])
 assert struct.pack('<8I',*root[18:26])==expected_ack
 assert struct.pack('<8I',*peer[18:26])==inputs[0][8992:9024] if flags[0] else struct.pack('<8I',*peer[18:26])==inputs[0][8960:8992]
 expected_final=packets[4 if final else 5]
 assert all(struct.pack('<8I',*ctx[36:44])==expected_final for ctx in contexts)
 assert pair.actors[0].conv_checked==([0,2] if final else [0] if z else []) and pair.actors[1].conv_checked==([1] if y else [])
 return contexts
