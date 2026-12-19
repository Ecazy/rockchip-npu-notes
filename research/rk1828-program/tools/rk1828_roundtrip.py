"""Offline fixed-E43 Root -> Peer -> Root RV32 pipeline builder.

Two statically prelaunched runtime actors; local and remote NPU copies, current
nonce messages, four barrier rounds and explicit application completion state.
Not a dynamic firmware Task API. Source trace is explicitly supplied and pinned.
"""
from pathlib import Path
import argparse,json,struct,subprocess,sys,tempfile
import rk1828_pipeline as p
from rk1828_copy_plan import CopyRect,local_plan
from rk1828_peer_copy_plan import peer_read_plan
from rk1828_barrier import barrier_lines

CODE=0x1502c;SCRATCH=0x1802c
C=dict(IN=256,OUT=260,SELF=264,ROOT=268,PEER=272,LOCAL=276,MASK=280,STATUS=284,DATA=288,READY=292,ACK=296,
 JOBS=300,ROUNDS=304,ACKPUB=308,ERROR=312,CSR=316,SAMPLES=320,B0=324,B1=328,B2=332,LASTSRC=336,LASTDST=340,ABI=344,WEIGHT=348,B3=352,FINALDATA=356,FINALCLASS=360,DONE=364,COUNT=368)
TAG=0x52545031
READY_OFFSET=46336;ACK_OFFSET=46368;FINAL_OFFSET=46400
LOGICAL=(17920,8960);CAPACITY=(18432,9216);DIAGNOSTIC=192


def assemble(asm):
 with tempfile.TemporaryDirectory() as directory:
  directory=Path(directory);source=directory/'p.s';obj=directory/'p.o';binary=directory/'p.bin';source.write_text(asm)
  subprocess.run(['llvm-mc-16','-triple=riscv32','-mattr=+m,+a,+f,+v','-filetype=obj',str(source),'-o',str(obj)],check=True)
  nm=subprocess.run(['llvm-nm-16','--defined-only',str(obj)],check=True,capture_output=True,text=True).stdout
  symbols={fields[2]:int(fields[0],16) for line in nm.splitlines() if len(fields:=line.split())==3}
  subprocess.run(['llvm-objcopy-16','-O','binary','--only-section=.text',str(obj),str(binary)],check=True,capture_output=True)
  data=binary.read_bytes();assert not any(data[:CODE]);return data[CODE:],symbols


class Program:
 def __init__(self,role,prefix,trace):
  self.trace=trace
  self.role=role;self.lines=[];self.anchors=[];self.jobs=[];self.barriers=[];self.tables={};self.targets={}
  template=p.emitter.build(dict(header=dict(sub_base=0,exec_params_sub=0x70),trace=[]),CODE,gate=False,vector=False,scratch_sub=SCRATCH)[0]
  head=template.split('    # ---- block bases ----')[0]
  head=head.replace('    and   a5, a5, a6','    and   a5, a5, a6\n    mv t6, a0')
  self.lines=head.splitlines()
  for reg,key in [('a3','IN'),('a4','OUT'),('a5','SELF')]:self.add(f'    sw {reg}, {C[key]}(a0)')
  for offset,key in [(4,'LOCAL'),(80,'MASK')]:self.add(f'    lw t0, {offset}(t6)',f'    sw t0, {C[key]}(a0)')
  for offset,key in [(16,'ROOT'),(24,'PEER')]:self.add(f'    lw t0, {offset}(t6)','    and t0, t0, a6',f'    sw t0, {C[key]}(a0)')
  for key in list(C)[7:]:self.add(f'    sw zero, {C[key]}(a0)')
  self.add(f'    lw t0, {C["LOCAL"]}(a0)',f'    li t1, {role}','    bne t0, t1, bad_abi',
   f'    lw t0, {C["MASK"]}(a0)','    li t1, 3','    bne t0, t1, bad_abi')
  for key in ['ROOT','PEER']:self.add(f'    lw t0, {C[key]}(a0)','    beqz t0, bad_abi')
  self.add(f'    lw t0, {C["SELF"]}(a0)',f'    lw t1, {C["ROOT" if role==0 else "PEER"]}(a0)','    bne t0, t1, bad_abi')
  self.add(f'    sw a2, {C["WEIGHT"]}(a0)');self.set('ABI',1);self.bases();self.add(*p.emitter.emit_body(dict(trace=prefix),vector=True,runtime_branch=True)[0])

 def add(self,*lines):self.lines.extend(lines)
 def set(self,key,value):self.add(f'    li t0, {value}',f'    sw t0, {C[key]}(a0)')
 def bind(self,reg,key,offset=0):
  self.add(f'    lw {reg}, {C[key]}(a0)')
  if offset:self.add(f'    li t0, {offset}',f'    add {reg}, {reg}, t0')
 def bases(self):
  self.add('    li t3, 0xfff00000','    li t4, 0xfff01000','    li a1, 0xfff03000','    li t5, 0xfff04000','    li t6, 0xfff05000')
 def injection(self,reg='t0',offset=9088):
  self.bind('t1','IN',offset);self.add(f'    lw {reg}, 0(t1)')
 def copy(self,name,rect,source_domain=None):
  self.add(name+':',f'    sw a3, {C["LASTSRC"]}(a0)',f'    sw a4, {C["LASTDST"]}(a0)')
  anchor=name+'_table';self.anchors.append(anchor);self.targets[anchor]='payload'
  self.add(anchor+':','    auipc a7, 0','    lui t2, 0','    addi t2, t2, 0','    add a7, a7, t2');self.bases()
  events=local_plan(rect) if source_domain is None else peer_read_plan(rect,source_domain,self.role)
  body,_,payload=p.emitter.emit_body(dict(trace=events),vector=True,runtime_branch=True)
  assert payload==local_payload()
  instrumented=[]
  for line in body:
   instrumented.append(line)
   if line.strip().startswith('1:  csrr'):
    instrumented += [f'    sw t1, {C["CSR"]}(a0)',f'    lw t0, {C["SAMPLES"]}(a0)','    addi t0, t0, 1',f'    sw t0, {C["SAMPLES"]}(a0)']
  self.add(*instrumented,f'    lw t0, {C["JOBS"]}(a0)','    addi t0, t0, 1',f'    sw t0, {C["JOBS"]}(a0)',name+'_end:')
  self.jobs.append(dict(name=name,rect=vars(rect),source_domain=self.role if source_domain is None else source_domain))
 def barrier(self,index):
  label=f'barrier{index}';lines=barrier_lines(label,self.role);instrumented=[]
  for line in lines:
   instrumented.append(line)
   if line.strip()=='lw a1, 0(zero)':
    instrumented += [f'    lw t2, {C["B"+str(index)]}(a0)','    addi t2, t2, 1',f'    sw t2, {C["B"+str(index)]}(a0)']
  self.add(*instrumented,f'    lw t0, {C["ROUNDS"]}(a0)','    addi t0, t0, 1',f'    sw t0, {C["ROUNDS"]}(a0)')
  self.barriers.append(label)
 def compare(self,received_offset,expected_offset,fail):
  self.bind('t5','SELF',received_offset);self.bind('t6','IN',expected_offset)
  for i in range(8):self.add(f'    lw t1, {4*i}(t5)',f'    lw t2, {4*i}(t6)',f'    bne t1, t2, {fail}')
 def footer(self):
  self.add('    j finish','bad_abi:');self.set('STATUS',9);self.set('ERROR',9)
  self.add('finish:','mailbox_anchor:','    auipc a6, 0','    lui t0, 0','    addi t0, t0, 0','    add a6, a6, t0',
   '    li t3, 0xfff00000',f'    lw t0, {C["OUT"]}(a0)',f'    li t1, {LOGICAL[self.role]}','    add t0, t0, t1')
  for offset,value in [(0,TAG),(4,self.role),(116,LOGICAL[self.role]),(124,2),(188,0)]:self.add(f'    li t1, {value}',f'    sw t1, {offset}(t0)')
  for offset,key in [(8,'STATUS'),(12,'DATA'),(16,'READY'),(20,'ACK'),(24,'JOBS'),(28,'ROUNDS'),(32,'LOCAL'),(36,'MASK'),(40,'IN'),(44,'OUT'),(48,'SELF'),(52,'ROOT'),(56,'PEER'),(60,'B0'),(64,'B1'),(68,'B2'),(104,'ABI'),(120,'ERROR'),(128,'FINALDATA'),(132,'FINALCLASS'),(136,'B3'),(140,'DONE'),(176,'COUNT'),(180,'LASTSRC'),(184,'LASTDST')]:
   self.add(f'    lw t1, {C[key]}(a0)',f'    sw t1, {offset}(t0)')
  for internal_offset,diagnostic_offset in [(ACK_OFFSET if self.role==0 else READY_OFFSET,72),(FINAL_OFFSET,144)]:
   self.add(f'    lw t5, {C["SELF"]}(a0)',f'    li t2, {internal_offset}','    add t5, t5, t2')
   for i in range(8):self.add(f'    lw t1, {4*i}(t5)',f'    sw t1, {diagnostic_offset+4*i}(t0)')
  self.add('    li t1, 0','    sw t1, 12(a6)','    li t1, 0xcaffe000','    sw t1, 16(a6)',
   '    lw t1, 28(a6)','    sw t1, 108(t0)','    sw a6, 112(t0)','    fence rw, rw','    li t1, 1','    sw t1, 96(t3)','halt: j halt',
   '    .balign 8','payload:')
  for i in range(0,64,8):self.add('    .word '+', '.join(hex(w) for w in local_payload()[i:i+8]))
 def conv(self,name,stage):
  assert (self.role,stage) in [(0,0),(1,1),(0,2)]
  self.add(name+':');self.bind('a2','WEIGHT',10240*stage)
  self.bind('a3','SELF',37376) if stage else self.bind('a3','IN')
  self.bind('a4','OUT',8960 if stage==2 else 0);self.bind('a5','SELF');self.bases()
  anchor=name+'_table';self.anchors.append(anchor);self.targets[anchor]='conv_payload'
  self.add(anchor+':','    auipc a7, 0','    lui t2, 0','    addi t2, t2, 0','    add a7, a7, t2')
  body,_,payload=p.emitter.emit_body(dict(trace=self.trace),vector=True,runtime_branch=True)
  self.tables['conv_payload']=payload;self.add(*body)
  for key,increment in [('JOBS',1),('COUNT',1)]:self.add(f'    lw t0, {C[key]}(a0)',f'    addi t0, t0, {increment}',f'    sw t0, {C[key]}(a0)')
  self.add(f'    lw t0, {C["DONE"]}(a0)',f'    ori t0, t0, {1<<stage}',f'    sw t0, {C["DONE"]}(a0)',name+'_end:')
  self.jobs.append(dict(name=name,kind='conv',stage=stage,weight=stage,output_offset=8960 if stage==2 else 0))
 def pack(self,label):
  self.add(label+'_start:','    mv t6, a0');self.bind('a3','OUT');self.bind('a5','SELF')
  self.add(*[line.replace('pipeline_pack',label+'_loop') for line in p.repack_lines()],'    mv a0, t6',label+'_end:','    fence rw, rw')
 def build(self):
  for name,words in self.tables.items():
   self.add('    .balign 8',name+':')
   for i in range(0,len(words),8):self.add('    .word '+', '.join(hex(w) for w in words[i:i+8]))
  expanded=[]
  inverses={'beq':'bne','bne':'beq','beqz':'bnez','bnez':'beqz','blt':'bge','bge':'blt','bltu':'bgeu','bgeu':'bltu'}
  for i,line in enumerate(self.lines):
   text=line.strip();op=text.split()[0] if text else ''
   target=text.split(',')[-1].strip()
   if op in inverses and target and not target[0].isdigit():
    expanded.extend(['    '+inverses[op]+text[len(op):text.rfind(',')]+f', branch_skip_{i}',f'    j {target}',f'branch_skip_{i}:'])
   else:expanded.append(line)
  asm='\n'.join(expanded)+'\n'
  for _ in range(4):
   program,symbols=assemble(asm);lines=asm.splitlines()
   scratch_pc=p.emitter.find_pcrel_anchor(program,CODE,symbols['payload'],'t0');assert scratch_pc
   lines=p._anchor(lines,'    auipc t0, 0','t0','t2',SCRATCH,scratch_pc)
   for label,reg,temp,target in [(a,'a7','t2',symbols[self.targets[a]]) for a in self.anchors]+[('mailbox_anchor','a6','t0',0x10)]:
    index=lines.index(label+':')+1;delta=(target-symbols[label])&0xffffffff;hi=((delta+0x800)>>12)&0xfffff;lo=((delta&0xfff)^0x800)-0x800
    lines[index:index+4]=[f'    auipc {reg}, 0',f'    lui {temp}, {hi}',f'    addi {temp}, {temp}, {lo}',f'    add {reg}, {reg}, {temp}']
   nextasm='\n'.join(lines)+'\n';newprog,newsyms=assemble(nextasm)
   asm=nextasm
   if all(newsyms[k]==symbols[k] for k in self.anchors+['mailbox_anchor','payload','halt']):program,symbols=newprog,newsyms;break
  else:raise AssertionError('anchors')
  assert CODE+len(program)<SCRATCH
  return program,asm,dict(role=self.role,symbols=symbols,jobs=self.jobs,code_sub=CODE,payload_sub=symbols['payload'],tail_pc=symbols['halt'])


def local_payload():
 from rk1828_copy_plan import DPU,RDMA
 return DPU+RDMA


def generate(role,prefix,trace):
 program=Program(role,prefix,trace);full=CopyRect();pixel=CopyRect(src_h=1,src_w=1,dst_h=1,dst_w=1,height=1,width=1)
 if role==0:
  program.injection();program.add('    bnez t0, root_no_data')
  program.conv('root_conv',0);program.pack('root_pack');program.bind('a3','SELF',37376);program.bind('a4','ROOT');program.copy('publish_data',full);program.set('DATA',1)
  program.set('READY',1);program.bind('a3','IN',8960);program.add('    j root_ready_bound','root_no_data:')
  program.set('READY',2);program.bind('a3','IN',8992);program.add('root_ready_bound:')
  program.bind('a4','ROOT',READY_OFFSET);program.copy('publish_ready',pixel);program.barrier(0);program.barrier(1)
  program.bind('a3','PEER',ACK_OFFSET);program.bind('a4','SELF',ACK_OFFSET);program.copy('read_peer_ack',pixel,source_domain=1)
  program.compare(ACK_OFFSET,9024,'root_check_failed_ack');program.set('ACK',1);program.add('    j root_ack_classified','root_check_failed_ack:')
  program.compare(ACK_OFFSET,9056,'root_bad_ack');program.set('ACK',2);program.add('    j root_ack_classified','root_bad_ack:');program.set('ACK',3);program.set('ERROR',7)
  program.add('root_ack_classified:',f'    lw t0, {C["DATA"]}(a0)','    beqz t0, root_global_failure',f'    lw t0, {C["ACK"]}(a0)','    li t1, 1','    bne t0, t1, root_global_failure')
  program.injection(offset=9096);program.add('    bnez t0, root_global_failure')
  program.bind('a3','PEER');program.bind('a4','SELF',37376);program.copy('read_peer_result',full,source_domain=1);program.conv('root_final_conv',2);program.set('FINALDATA',1)
  program.set('STATUS',4);program.set('FINALCLASS',1);program.bind('a3','IN',9120);program.add('    j root_final_bound','root_global_failure:')
  program.set('STATUS',2);program.set('FINALCLASS',2);program.bind('a3','IN',9152);program.add('root_final_bound:')
  program.bind('a4','SELF',FINAL_OFFSET);program.copy('publish_final',pixel);program.barrier(2);program.barrier(3)
 else:
  program.barrier(0)
  program.bind('a3','ROOT',READY_OFFSET);program.bind('a4','SELF',READY_OFFSET);program.copy('read_root_ready',pixel,source_domain=0)
  program.compare(READY_OFFSET,8960,'peer_check_failed_ready');program.set('READY',1)
  program.injection();program.add('    bnez t0, peer_no_data')
  program.bind('a3','ROOT');program.bind('a4','SELF',37376);program.copy('read_root_data',full,source_domain=0);program.conv('peer_conv',1)
  program.pack('peer_pack');program.bind('a3','SELF',37376);program.bind('a4','SELF');program.copy('publish_result',full);program.set('DATA',1)
  program.add('    j peer_ack_select','peer_check_failed_ready:')
  program.compare(READY_OFFSET,8992,'peer_bad_ready');program.set('READY',2);program.add('    j peer_no_data','peer_bad_ready:');program.set('READY',3);program.set('ERROR',7)
  program.add('peer_no_data:','peer_ack_select:',f'    lw t0, {C["DATA"]}(a0)','    beqz t0, peer_ack_fail')
  program.set('ACK',1);program.bind('a3','IN',9024);program.add('    j peer_ack_bound','peer_ack_fail:');program.set('ACK',2);program.bind('a3','IN',9056);program.add('peer_ack_bound:')
  program.bind('a4','SELF',ACK_OFFSET);program.copy('publish_ack',pixel);program.set('ACKPUB',1);program.barrier(1);program.barrier(2)
  program.bind('a3','ROOT',FINAL_OFFSET);program.bind('a4','SELF',FINAL_OFFSET);program.copy('read_root_final',pixel,source_domain=0)
  program.compare(FINAL_OFFSET,9120,'peer_check_failed_final');program.set('FINALCLASS',1);program.set('STATUS',4);program.add('    j peer_final_classified','peer_check_failed_final:')
  program.compare(FINAL_OFFSET,9152,'peer_bad_final');program.set('FINALCLASS',2);program.set('STATUS',2);program.add('    j peer_final_classified','peer_bad_final:');program.set('FINALCLASS',3);program.set('STATUS',2);program.set('ERROR',8)
  program.add('peer_final_classified:');program.barrier(3)
 program.footer();return program.build()


def build(template,trace_path,prefix_plan,weight,out_dir):
 out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
 source_trace=json.loads(Path(trace_path).read_text());trace=source_trace['trace'][:-3]
 assert source_trace['trace'][-3:]==[dict(kind='w',addr=28,value=0),dict(kind='w',addr=32,value=0xcaffe000),dict(kind='r',addr=44)]
 full=json.loads(Path(prefix_plan).read_text());prefix=full['trace'][:next(i for i,e in enumerate(full['trace']) if e['kind']=='v')]
 raw,layout,h,s=p.carrier.load(template);size=127488
 graph=s['compute_graphs'][0]
 assert h['hardware']['npu']==2 and len(graph['tasks'])==2
 assert len(Path(weight).read_bytes())==61440
 for core in [0,1]:
  assert h['io_configs'][0]['inputs'][core]['shape']==[1,1,20,14,16]
  assert graph['tasks'][core]['plan_core']==core and graph['tasks'][core]['memory_info']['internal']==46592
  assert graph['allocs'][core]['cmd']==size and graph['allocs'][core]['weight']==30720
  for tensor in [h['io_configs'][0]['outputs'][core],graph['tensors'][1+3*core]]:
   tensor.update(type=10,layout=2,shape=[1,32 if core==0 else 16,20,14],orig=[1,32 if core==0 else 16,20,14],stride=[8960 if core==0 else 4480,280,14,1],plan_size=CAPACITY[core],surf_align=1,stride_align=1)
  graph['tasks'][core]['memory_info']['outputs']=[CAPACITY[core]]
 commands=[];reports={}
 for role in [0,1]:
  program,asm,info=generate(role,prefix,trace);command=bytearray(raw[layout['network_offset']+role*size:layout['network_offset']+(role+1)*size])
  assert len(command)==size
  entry=CODE-16;command[entry:entry+len(program)]=program;commands.append(bytes(command));reports[str(role)]=info
  (out_dir/f'role{role}.S').write_text(asm);(out_dir/f'role{role}-command.bin').write_bytes(command)
  with tempfile.TemporaryDirectory() as directory:dis=p.scan.disassemble_llvm(program,CODE,directory)
  (out_dir/f'role{role}.dis.txt').write_text(dis)
 model,_=p.container.make_container(p.shell.build_header(h),p.shell.build_submodel(s),b''.join(commands),header_fbs_size=2048,sub_fbs_size=4096)
 (out_dir/'model.rknn').write_bytes(model);loaded=p.carrier.load(out_dir/'model.rknn');assert loaded[2:]==(h,s)
 report=dict(programs=reports,model=p.pin(out_dir/'model.rknn'),source=p.pin(template),source_trace=p.pin(trace_path),source_prefix=p.pin(prefix_plan),weight=p.pin(weight),own_controller=p.pin(__file__),device_calls=0,
  scope='fixed E43 three Conv stages, two runtime-prelaunched actors, device current-nonce ACK and final status; no dynamic firmware Task ABI')
 (out_dir/'build.json').write_text(json.dumps(report,indent=2)+'\n');return report


def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for name in ['template','trace','prefix-plan','weight','out-dir']:ap.add_argument('--'+name,type=Path,required=True)
 a=ap.parse_args();build(a.template,a.trace,a.prefix_plan,a.weight,a.out_dir);print('PASS: roundtrip program/model built; offline only')


if __name__=='__main__':main()
