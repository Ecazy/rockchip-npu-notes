#!/usr/bin/env python3
"""Batch 3 layout/transfer/compute isolation experiments:
- per-expert independent 6MiB blocks vs per-core contiguous 384MiB block+offset
- fixed repeated weight vs rotating resident weights (same core/M/task count/input/sync)
- pre-resident input/output vs input upload vs upload+D2H readback
- same physical M=8 with valid rows 1/2/4/8
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys, time, traceback
from collections import OrderedDict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0,str(HERE))
import rk1828_moe_baseline as MB
import rk1828_moe_completion as MC
import rk1828_moe_dispatch as MD
import rk1828_moe_expert as ME
import rk1828_moe_full as MF
import rk1828_moe_reference as MR
import rk1828_moe_sublayer as SL
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG
DEVICE="/dev/pcie-rkep-0000:02:00.0"
ORACLE=RVG.EXPECTED_MOBILENET_FNV1A64
OPT_ROOT=HERE.parent/"results/2026-12-20-moe-opt"
B2_ROOT=HERE.parent/"results/2026-12-19-moe-baseline2"
E_ROOT=HERE.parent/"results/2026-12-19-moe-stage-e"
H=2048; M=8

def _sha(b): return hashlib.sha256(b).hexdigest()
def _sha_file(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(1<<20),b''): h.update(c)
 return h.hexdigest()
def _wj(p,o):
 p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+'.tmp'); t.write_text(json.dumps(o,indent=2,ensure_ascii=False,sort_keys=True)+'\n'); t.replace(p)
def _stats(v):
 a=np.asarray(v,dtype=float)
 if a.size==0: return {'n':0}
 return {'n':int(a.size),'min':float(a.min()),'p50':float(np.percentile(a,50)),'p95':float(np.percentile(a,95)),'max':float(a.max()),'mean':float(a.mean())}
def _health(out,stage):
 t0=time.monotonic(); rep=dict(RVG.run_mobilenet_coexistence_oracle(dev_path=DEVICE,live=True)); rep['wall_monotonic_ms']=round((time.monotonic()-t0)*1000,3)
 _wj(out/f'health_{stage}.json',rep); return rep

def _branch_audit(img,base_local:int):
 code_len=struct.unpack_from('<4I',img,0x60)[1]; controls=0; bad=[]
 for off in range(0x100,0x100+code_len,4):
  wd=struct.unpack_from('<I',img,off)[0]
  if (wd&0x7f) in (0x63,0x67,0x6f):
   controls+=1
   if off%512 in (0xfc,0x1fc): bad.append(hex(off))
   if (int(base_local)+off)%512 in (0xfc,0x1fc): bad.append('abs:'+hex(int(base_local)+off))
 return {'control_count':controls,'bad':bad,'ok':not bad,'code_len':code_len}

def prepare(root:Path):
 prep=json.loads((B2_ROOT/'prepare_manifest.json').read_text()); stage=json.loads((B2_ROOT/'stage_e_prepare_manifest.json').read_text())
 budget=json.loads((B2_ROOT/'budget/frozen_budget.json').read_text())
 rdir=B2_ROOT/'routes/R_T32_calibration'
 X=np.load(rdir/'X.npy')[:8].copy()
 root=root.resolve(); (root/'layout_refs').mkdir(parents=True,exist_ok=True)
 lk=root/'experts'
 if not lk.exists(): lk.symlink_to(Path('../2026-12-19-moe-stage-e/experts'),target_is_directory=True)
 np.save(root/'layout_refs/block_input_T8.npy',X)
 # references for experts 0..31 using converted FP16 weights and sequential FP32 reference
 refs={}
 x32=X.astype(np.float32)
 for e in range(32):
  wg,wu,wd=MF._load_expert_weight_fp16(E_ROOT,e)
  F=MR.routed_expert_forward(x32,wg.astype(np.float32),wu.astype(np.float32),wd.astype(np.float32))['F'].astype(np.float32)
  p=root/'layout_refs'/f'expert{e}_F_T8.npy'; np.save(p,F)
  refs[e]={'path':str(p.relative_to(root)),'sha256':_sha_file(p)}
 meta={'schema':'rk1828-layout-prepare-v1','block_input_sha256':_sha_file(root/'layout_refs/block_input_T8.npy'),
  'experts':refs,'expert_F_budget':budget['expert_F'],'source_route':'R_T32_calibration rows0-7',
  'reference':'converted-FP16 expert weights promoted FP32, independent sequential FP32 reference'}
 _wj(root/'layout_prepare.json',meta); return meta

def _alloc(raw,core,name,size,allocs,intervals,zero=True):
 b=raw.alloc_dram(size,bank_id=core,align=256,zero=zero,track=False)
 if b.bank_id!=core: raise RuntimeError('bank mismatch')
 allocs.setdefault(core,[]).append(b)
 intervals.setdefault(core,[]).append({'name':name,'local':int(b.local_addr),'end':int(b.local_addr)+int(b.size),'size':int(b.size),'ep':hex(int(b.ep_paddr))})
 return b

def setup_layout(raw,root,layout_mode,prep_manifest,allocs,intervals):
 t0=time.monotonic(); ping0=raw.ping(); used0={c:int(ping0['dram_banks'][c]['used_bytes']) for c in range(4)}
 core_items={}
 sizes=[('x_row',32768,True),('xnative',32768,False),('S',8192,True),('Z',8192,True),('F',32768,True)]
 for core in range(4):
  scratch={}; bufs=OrderedDict()
  for nm,sz,z in sizes:
   b=_alloc(raw,core,f'scratch_{nm}',sz,allocs,intervals,zero=z); bufs[nm]=b; scratch[nm]=int(b.local_addr)
  weights={}
  if layout_mode=='independent':
   for e in range(64*core,64*(core+1)):
    blk=_alloc(raw,core,f'w_e{e}',6*1024*1024,allocs,intervals,zero=False)
    weights[e]={'block':blk,'base':int(blk.local_addr),'ep_block':int(blk.ep_paddr),
                'addrs':{wn:int(blk.local_addr)+i*2097152 for i,wn in enumerate(('Wg','Wu','Wd'))}}
  elif layout_mode=='contiguous':
   # 64-expert (384MiB) and 32-expert (192MiB) chunks fail when allocating all
   # banks in probe_chunks; feasible max chunk on all banks is 16 experts (96MiB).
   chunk_experts=16
   for ci in range(0,64,chunk_experts):
    big=_alloc(raw,core,f'w_contig_{ci}_{chunk_experts}x6M',chunk_experts*6*1024*1024,allocs,intervals,zero=False)
    for j in range(chunk_experts):
     i=ci+j; e=64*core+i
     base=int(big.local_addr)+j*6*1024*1024; ep=int(big.ep_paddr)+j*6*1024*1024
     weights[e]={'block':big,'base':base,'ep_block':ep,
                 'addrs':{wn:base+k*2097152 for k,wn in enumerate(('Wg','Wu','Wd'))}}
  else: raise ValueError(layout_mode)
  core_items[core]={'scratch':scratch,'bufs':bufs,'weights':weights}
 alloc_ms=(time.monotonic()-t0)*1000.0
 # upload all 256 experts x 3 packed matrices with same 2MiB transaction granularity
 t_u0=time.monotonic(); upload_bytes=0; upload_tx=0
 for core in range(4):
  for e in range(64*core,64*(core+1)):
   w=core_items[core]['weights'][e]; wdir=root/'experts'/f'expert{e}/weights/packed'
   for j,wn in enumerate(('Wg','Wu','Wd')):
    data=(wdir/f'{wn}.packed.bin').read_bytes()
    if len(data)!=2097152: raise RuntimeError(f'bad size e{e} {wn}')
    if _sha(data)!=prep_manifest['experts'][str(e)]['weights'][wn]['sha256']: raise RuntimeError(f'hash mismatch e{e} {wn}')
    raw.dma_write(w['ep_block'],data,offset=j*2097152); upload_bytes+=len(data); upload_tx+=1
 upload_ms=(time.monotonic()-t_u0)*1000.0
 # compile 256 descriptors; audit control-transfer alignment against actual descriptor base
 t_c0=time.monotonic(); desc_local={}; branch_audits={}; code_lens=set(); op_counts=set(); control_counts=set()
 for core in range(4):
  desc={}; metas={}; shas={}; audits={}
  for e in range(64*core,64*(core+1)):
   img=MF._compile_one_descriptor(core_items[core]['scratch'],core_items[core]['weights'][e]['addrs'])
   meta=MC.descriptor_meta_from_image(img)
   dsize=((len(img)+255)//256)*256
   db=_alloc(raw,core,f'desc_e{e}',dsize,allocs,intervals,zero=True)
   aud=_branch_audit(img,int(db.local_addr))
   if not aud['ok']: raise RuntimeError(f'vulnerable branch layout={layout_mode} core={core} e={e}: {aud}')
   audits[e]=aud; code_lens.add(aud['code_len']); op_counts.add(meta['op_count']); control_counts.add(aud['control_count'])
   raw.dma_write(db.ep_paddr,img); raw.backend.dcache_maint(db.ep_paddr,len(img),2)
   desc[e]=db; metas[e]=meta; shas[e]=_sha(img)
  core_items[core]['desc_bufs']=desc; core_items[core]['descriptor_meta']=metas; core_items[core]['descriptors']=shas
  core_items[core]['branch_audit']=audits
  core_items[core]['upload_sig']=None; core_items[core]['tainted_rows']=0
 compile_ms=(time.monotonic()-t_c0)*1000.0
 # interval integrity
 interval_rep={}
 for core in range(4):
  ivs=sorted(intervals[core],key=lambda x:x['local']); prev=-1; prevn=None; overlap=[]; mingap=None
  for iv in ivs:
   if prev>iv['local']: overlap.append([prevn,iv['name']])
   if prevn is not None: g=iv['local']-prev; mingap=g if mingap is None else min(mingap,g)
   prev=iv['end']; prevn=iv['name']
  maxend=max((x['end'] for x in ivs),default=0)
  interval_rep[str(core)]={'buffers':len(ivs),'overlap':overlap[:4],'ok':not overlap,
    'min_gap':mingap,'max_end':hex(maxend),'headroom_to_1G':0x40000000-maxend,
    'allocated_bytes':sum(x['size'] for x in ivs),
    'weight_alloc_count':4 if layout_mode=='contiguous' else 64,'contiguous_chunk_experts':16 if layout_mode=='contiguous' else None}
  if overlap: raise RuntimeError(f'interval overlap core{core}: {overlap[:2]}')
 ping1=raw.ping(); used1={c:int(ping1['dram_banks'][c]['used_bytes']) for c in range(4)}
 return core_items,allocs,{'layout':layout_mode,'setup_ms':round((time.monotonic()-t0)*1000,3),
   'alloc_ms':round(alloc_ms,3),'upload_ms':round(upload_ms,3),'upload_bytes':upload_bytes,'upload_transactions':upload_tx,
   'compile_ms':round(compile_ms,3),
   'descriptor_branch_512_ok':True,'descriptor_branch_audit':{
     'descriptors_audited':256,'all_ok':True,
     'code_len_values':sorted(code_lens),'op_count_values':sorted(op_counts),
     'control_count_values':sorted(control_counts),
     'method':'all BRANCH/JALR/JAL image offsets and actual descriptor absolute base checked against mod512 residues {0xfc,0x1fc}'},
   'intervals':interval_rep,
   'used0':used0,'used_after_alloc_upload':used1}

def free_session(raw,allocs,used0):
 for c in range(4):
  for b in reversed(allocs.get(c,[])): raw.free(b.ep_paddr)
  allocs[c]=[]
 p=raw.ping(); ua={c:int(p['dram_banks'][c]['used_bytes']) for c in range(4)}
 leak={str(c):ua[c]-used0[c] for c in range(4)}
 return {'leak_bytes_banks':leak,'leak_ok':all(v==0 for v in leak.values()),'err_event_hex_after':raw.read_err_event().hex()}

def run_steady(raw,core_items,route_dir,out,token_source,nsamples=20,warmup=3):
 X=np.load(route_dir/'X.npy'); ids=np.load(route_dir/'ids.npy'); alpha=np.load(route_dir/'alpha.npy')
 ref_slot=np.load(route_dir/'reference/slot_F.npy'); ref_fused=np.load(route_dir/'reference/fused_fp32.npy')
 plan=MD.dispatch_plan(X,ids,alpha,resident_by_core=MB.FULL_RESIDENT_BY_CORE)
 ctx={'session_id':'layout','route':route_dir.name,'variant':'layout','request_id':'layout_steady'}
 recs=[]; hashes=set()
 for i in range(warmup+nsamples):
  ctx_i=dict(ctx); ctx_i['request_id']=f'layout_{route_dir.name}_{i}'
  r=SL.run_routed_device_fast(raw,core_items,plan,X,alpha,ctx_i,out,timeout_ms=4000,
     completion_mode='token',token_source=token_source,m4_bucket=False)
  u=MD.verify_unfused_outputs(r['slot_F'],ref_slot,atol=0.01,rtol=0.002)
  f=MD.verify_fusion_with_ref_slots(r['Y_routed'],r['slot_F'],alpha,ref_fused,ref_slot,
     fp32_vs_fp64_atol=1e-5,fp32_vs_fp64_rtol=1e-5,expert_F_atol=0.01,expert_F_rtol=0.002)
  if not u['ok'] or not f['ok']: raise RuntimeError(f'steady numerical fail {route_dir.name} sample {i}: {u["errors"][:1]} {f}')
  Y=r['Y_routed']; h=_sha(np.ascontiguousarray(Y,dtype='<f4').tobytes()); hashes.add(h)
  if i>=warmup:
   recs.append({k:r[k] for k in ['duration_ms','h2d_ms','h2d_bytes','compute_wall_ms','compute_card_us_sum','d2h_ms','d2h_bytes','reorder_ms','combine_ms','round_count','task_submission_count']})
   recs[-1]['Y_sha256']=h; recs[-1]['verification_ok']=True
 return {'route':route_dir.name,'n':nsamples,'warmup':warmup,
   'duration_ms':_stats([x['duration_ms'] for x in recs]),
   'compute_wall_ms':_stats([x['compute_wall_ms'] for x in recs]),
   'compute_card_us_sum':_stats([x['compute_card_us_sum'] for x in recs]),
   'd2h_ms':_stats([x['d2h_ms'] for x in recs]),'h2d_bytes':sorted({x['h2d_bytes'] for x in recs}),
   'd2h_bytes':sorted({x['d2h_bytes'] for x in recs}),'unique_Y_hashes':sorted(hashes),
   'hash_consistent':len(hashes)==1,'samples':recs}

def access_experiment(raw,core_items,root,out,token_source,n=32):
 X=np.load(root/'layout_refs/block_input_T8.npy'); xpad=np.ascontiguousarray(X.astype('<f2'))
 st=core_items[0]; C=0
 raw.dma_write(st['bufs']['x_row'].ep_paddr, xpad.tobytes()); st['tainted_rows']=8
 # pre-check refs
 refs=[np.load(root/f'layout_refs/expert{e}_F_T8.npy').astype(np.float32) for e in range(32)]
 def run_arm(fixed):
  rows=[]; ok=True; max_abs=0.0
  for i in range(n):
   e=0 if fixed else i
   tok=token_source.next()
   db=st['desc_bufs'][e]; meta=st['descriptor_meta'][e]
   t0=time.monotonic(); MC.reset_descriptor_telemetry_fast(raw,db,meta,verify=False,token=tok,dcache_maint=False); trst=time.monotonic()
   jr_s=raw.raw_submit_descriptors_multi([(0,db)],sync=False,timeout_ms=4000); RD.validate_job_result(jr_s,expected_cores=[0],allow_running=True)
   jr_d=raw.wait_job(jr_s.job_id,timeout_ms=4000); RD.validate_job_result(jr_d,expected_cores=[0],expected_status=0)
   hdr,_=MC.read_descriptor_header_dma(raw,db); v=MC.validate_completion_header(hdr,expected_core=0,meta=meta,expected_token=tok)
   if not v['ok']: raise RuntimeError(f'access completion fail {fixed} {i} {v}')
   t_job=time.monotonic()
   raw_bytes=raw.dma_read(st['bufs']['F'].ep_paddr,M*H*2); arr=ME.unpack_compact16(raw_bytes,M,H)
   rep=MR.compare_tensors(arr.astype(np.float32),refs[e],atol=0.01,rtol=0.002)
   if not rep['ok']: ok=False; raise RuntimeError(f'access numerical fail fixed={fixed} i={i} e={e} {rep.get("max_abs_error")}')
   max_abs=max(max_abs,float(rep['max_abs_error']))
   t_end=time.monotonic()
   rows.append({'i':i,'expert':e,'reset_ms':round((trst-t0)*1000,4),'submit_wait_ms':round((t_job-trst)*1000,4),
                'd2h_ms':round((t_end-t_job)*1000,4),'card_us':float(jr_d.card_elapsed_us)})
  return {'fixed':fixed,'n':n,'working_set_mib':6.0 if fixed else 192.0,'ok':ok,'max_abs_error':max_abs,
          'card_us':_stats([x['card_us'] for x in rows]),'submit_wait_ms':_stats([x['submit_wait_ms'] for x in rows]),
          'total_loop_ms':round(sum(x['submit_wait_ms']+x['reset_ms']+x['d2h_ms'] for x in rows),4),'rows':rows}
 return {'fixed_weight_repeated':run_arm(True),'rotating_resident_32':run_arm(False),
         'note':'same core0, M=8, 32 tasks, same pre-resident 8-row input, same submit/wait sync, each output independently checked against sequential FP32 reference; only locality diagnostic'}

def io_experiment(raw,core_items,root,out,token_source,n=20):
 X=np.load(root/'layout_refs/block_input_T8.npy'); buf=X.astype('<f2').tobytes(); st=core_items[0]
 ref=np.load(root/'layout_refs/expert0_F_T8.npy').astype(np.float32); db=st['desc_bufs'][0]; meta=st['descriptor_meta'][0]
 # ensure input present for pre-resident arm
 raw.dma_write(st['bufs']['x_row'].ep_paddr,buf); st['tainted_rows']=8
 def one_task(do_upload,do_d2h):
  t0=time.monotonic(); h2d_ms=0.0
  if do_upload:
   th=time.monotonic(); raw.dma_write(st['bufs']['x_row'].ep_paddr,buf); h2d_ms=(time.monotonic()-th)*1000.0
  tok=token_source.next()
  t_r0=time.monotonic(); MC.reset_descriptor_telemetry_fast(raw,db,meta,verify=False,token=tok,dcache_maint=False); t_r1=time.monotonic()
  jr_s=raw.raw_submit_descriptors_multi([(0,db)],sync=False,timeout_ms=4000); RD.validate_job_result(jr_s,expected_cores=[0],allow_running=True)
  jr_d=raw.wait_job(jr_s.job_id,timeout_ms=4000); RD.validate_job_result(jr_d,expected_cores=[0],expected_status=0); t_c1=time.monotonic()
  hdr,_=MC.read_descriptor_header_dma(raw,db); v=MC.validate_completion_header(hdr,expected_core=0,meta=meta,expected_token=tok)
  if not v['ok']: raise RuntimeError(f'io completion fail {v}')
  d2h_ms=0.0; unpack_ms=0.0; chk=0.0
  if do_d2h:
   td=time.monotonic(); rb=raw.dma_read(st['bufs']['F'].ep_paddr,M*H*2); t_d1=time.monotonic()
   arr=ME.unpack_compact16(rb,M,H); t_p1=time.monotonic()
   rep=MR.compare_tensors(arr.astype(np.float32),ref,atol=0.01,rtol=0.002)
   if not rep['ok']: raise RuntimeError(f'io numerical fail {rep.get("max_abs_error")}')
   chk=float(rep['max_abs_error']); d2h_ms=(t_d1-td)*1000.0; unpack_ms=(t_p1-t_d1)*1000.0
  return {'h2d_ms':h2d_ms,'reset_ms':(t_r1-t_r0)*1000.0,'submit_wait_ms':(t_c1-t_r1)*1000.0,
          'd2h_ms':d2h_ms,'unpack_ms':unpack_ms,'card_us':float(jr_d.card_elapsed_us),'max_abs_error':chk}
 arms={}
 for name,up,rd_ in [('pre_resident_input_output',False,False),('add_input_upload',True,False),('add_input_upload_and_d2h',True,True)]:
  rows=[one_task(up,rd_) for _ in range(n)]
  arms[name]={'n':n,'upload_bytes_per_task':32768 if up else 0,'d2h_bytes_per_task':32768 if rd_ else 0,
    'h2d_ms':_stats([x['h2d_ms'] for x in rows]),'reset_ms':_stats([x['reset_ms'] for x in rows]),
    'submit_wait_ms':_stats([x['submit_wait_ms'] for x in rows]),'d2h_ms':_stats([x['d2h_ms'] for x in rows]),
    'unpack_ms':_stats([x['unpack_ms'] for x in rows]),'card_us':_stats([x['card_us'] for x in rows]),
    'max_abs_error':max(x['max_abs_error'] for x in rows)}
 return arms

def valid_rows_experiment(raw,core_items,root,out,token_source,n=20):
 X=np.load(root/'layout_refs/block_input_T8.npy').astype('<f2'); st=core_items[0]
 refs={k:np.load(root/'layout_refs/expert0_F_T8.npy').astype(np.float32)[:k] for k in (1,2,4,8)}
 db=st['desc_bufs'][0]; meta=st['descriptor_meta'][0]
 arms={}
 for k in (1,2,4,8):
  buf=np.ascontiguousarray(X[:k]).tobytes()
  rows=[]
  for i in range(n):
   raw.dma_write(st['bufs']['x_row'].ep_paddr,buf)
   tok=token_source.next(); MC.reset_descriptor_telemetry_fast(raw,db,meta,verify=False,token=tok,dcache_maint=False)
   jr_s=raw.raw_submit_descriptors_multi([(0,db)],sync=False,timeout_ms=4000); RD.validate_job_result(jr_s,expected_cores=[0],allow_running=True)
   jr_d=raw.wait_job(jr_s.job_id,timeout_ms=4000); RD.validate_job_result(jr_d,expected_cores=[0],expected_status=0)
   hdr,_=MC.read_descriptor_header_dma(raw,db); v=MC.validate_completion_header(hdr,expected_core=0,meta=meta,expected_token=tok)
   if not v['ok']: raise RuntimeError(f'valid_rows completion fail k={k} {v}')
   rb=raw.dma_read(st['bufs']['F'].ep_paddr,M*H*2); arr=ME.unpack_compact16(rb,M,H)
   rep=MR.compare_tensors(arr[:k].astype(np.float32),refs[k],atol=0.01,rtol=0.002)
   if not rep['ok']: raise RuntimeError(f'valid_rows numerical fail k={k} {rep.get("max_abs_error")}')
   rows.append({'card_us':float(jr_d.card_elapsed_us),'max_abs':float(rep['max_abs_error'])})
  card=_stats([x['card_us'] for x in rows])['p50']
  arms[str(k)]={'valid_rows':k,'physical_M':M,'padding_rows':M-k,'padding_ratio':round((M-k)/M,4),
    'h2d_valid_bytes':k*H*2,'d2h_read_bytes':M*H*2,'card_us':_stats([x['card_us'] for x in rows]),
    'per_valid_token_card_us':card/k,'logical_weight_bytes':6*1024*1024,
    'max_abs_error':max(x['max_abs'] for x in rows)}
 return arms

def run(args):
 root=Path(args.root).resolve(); out=Path(args.out_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
 b2=Path(args.b2_root).resolve()
 prep=json.loads((b2/'prepare_manifest.json').read_text()); stage=json.loads((b2/'stage_e_prepare_manifest.json').read_text())
 layout_prep=json.loads((root/'layout_prepare.json').read_text())
 result={'schema':'rk1828-moe-layout-run-v1','out_dir':str(out),'started_at':time.strftime('%Y-%m-%dT%H:%M:%S'),'ok':False}
 raw=None; allocs={}; safe={'safe_to_free':True}; hb=ha=None; used0=None; token_source=MC.SubmissionTokenSource()
 try:
  hb=_health(out,'before'); result['health_before']=hb
  if not hb.get('exact_match') or hb.get('fnv1a64_hex')!=ORACLE: result['failure_class']='health_before'; return 4
  raw=RD.RawNpuDevice(dev_path=DEVICE,diagnostic_dir=out,phase_prefix='moe_layout'); raw.open(); ping0=raw.ping(); result['ping']=ping0
  if ping0.get('service_magic_hex')!='0x52415732': raise RuntimeError('bad RAW magic')
  if raw.read_err_event()!=b'\x00'*32: raise RuntimeError('nonzero err_event')
  sessions={}
  for layout in ('independent','contiguous'):
   allocs={c:[] for c in range(4)}; intervals={c:[] for c in range(4)}
   t0=time.monotonic(); core_items,allocs,setup=setup_layout(raw,root,layout,stage,allocs,intervals); used0=setup['used0']
   steady32=run_steady(raw,core_items,b2/'routes/R_T32_calibration',out,token_source,nsamples=args.samples,warmup=args.warmup)
   steady128=run_steady(raw,core_items,b2/'routes/R_T128_seed2026121910',out,token_source,nsamples=max(3,args.samples//3),warmup=1)
   extra={}
   if layout=='contiguous':
    extra['access_locality']=access_experiment(raw,core_items,root,out,token_source,n=32)
    extra['io_stages']=io_experiment(raw,core_items,root,out,token_source,n=20)
    extra['valid_rows']=valid_rows_experiment(raw,core_items,root,out,token_source,n=20)
   free=free_session(raw,allocs,used0); allocs={}
   if not free['leak_ok'] or free['err_event_hex_after']!='00'*32: raise RuntimeError(f'leak/err {layout} {free}')
   sessions[layout]={'setup':setup,'steady_T32':steady32,'steady_T128':steady128,**extra,'free':free,'wall_ms':round((time.monotonic()-t0)*1000,3)}
  result['sessions']=sessions
  # layout comparison summary
  a=sessions['independent']; b=sessions['contiguous']
  result['layout_comparison']={
   'alloc_upload_compile_ms':{'independent':{k:a['setup'][k] for k in ['alloc_ms','upload_ms','compile_ms','setup_ms']},
                              'contiguous':{k:b['setup'][k] for k in ['alloc_ms','upload_ms','compile_ms','setup_ms']}},
   'upload_transactions':{'independent':a['setup']['upload_transactions'],'contiguous':b['setup']['upload_transactions']},
   'upload_bytes':{'independent':a['setup']['upload_bytes'],'contiguous':b['setup']['upload_bytes']},
   'T32_duration_p50_ms':{'independent':a['steady_T32']['duration_ms']['p50'],'contiguous':b['steady_T32']['duration_ms']['p50']},
   'T128_duration_p50_ms':{'independent':a['steady_T128']['duration_ms']['p50'],'contiguous':b['steady_T128']['duration_ms']['p50']},
   'T32_output_hash_identical':a['steady_T32']['unique_Y_hashes']==b['steady_T32']['unique_Y_hashes'],
   'T128_output_hash_identical':a['steady_T128']['unique_Y_hashes']==b['steady_T128']['unique_Y_hashes'],
  }
  result['ok']=True
 except BaseException as exc:
  result['exception']={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}; result['failure_class']=result.get('failure_class') or 'exception'; result['ok']=False
  if raw is not None and safe.get('safe_to_free',True) and used0 is not None:
   try: result.update(free_session(raw,allocs,used0))
   except Exception as e: result['cleanup_exception']=str(e)
 finally:
  if raw is not None:
   try: raw.close()
   except BaseException as e: result['close_exception']=str(e)
  try:
   ha=_health(out,'after'); result['health_after']=ha
   if not ha.get('exact_match') or ha.get('fnv1a64_hex')!=ORACLE: result['ok']=False; result['failure_class']=result.get('failure_class') or 'health_after'
  except BaseException as e: result['health_after_error']=str(e); result['ok']=False
  if isinstance(result.get('health_before'),dict) and isinstance(result.get('health_after'),dict):
   pre=result['health_before'].get('wall_monotonic_ms') or 0; post=result['health_after'].get('wall_monotonic_ms') or 0
   result['health_timing']={'pre_ms':pre,'post_ms':post,'ratio_post_over_pre':post/pre if pre else None,'health_degradation': bool(pre and post>=2*pre)}
   if pre and post>=2*pre: result['ok']=False; result['failure_class']=result.get('failure_class') or 'health_degradation'
 result['finished_at']=time.strftime('%Y-%m-%dT%H:%M:%S'); _wj(out/'result.json',result)
 print(json.dumps({'schema':result['schema'],'ok':result.get('ok'),'failure_class':result.get('failure_class'),
  'layout_comparison':result.get('layout_comparison'),'health_timing':result.get('health_timing')},indent=2,ensure_ascii=False))
 return 0 if result.get('ok') else 2

def main(argv=None):
 ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='cmd',required=True)
 pp=sub.add_parser('prepare'); pp.add_argument('--root',type=Path,default=OPT_ROOT)
 rp=sub.add_parser('run'); rp.add_argument('--root',type=Path,default=OPT_ROOT); rp.add_argument('--out-dir',type=Path,required=True)
 rp.add_argument('--b2-root',type=Path,default=B2_ROOT); rp.add_argument('--warmup',type=int,default=3); rp.add_argument('--samples',type=int,default=20)
 rp.add_argument('--purpose',required=True)
 a=ap.parse_args(argv)
 if a.cmd=='prepare':
  m=prepare(a.root); print(json.dumps({'ok':True,'experts':len(m['experts'])},indent=2)); return 0
 lock=Path('/tmp/rk1828-device.lock').read_text(errors='replace') if Path('/tmp/rk1828-device.lock').exists() else ''
 if f'purpose={a.purpose}' not in lock: print(json.dumps({'ok':False,'failure':'device_lock'})); return 75
 return run(a)
if __name__=='__main__': raise SystemExit(main())
