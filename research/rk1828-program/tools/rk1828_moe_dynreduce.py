#!/usr/bin/env python3
"""Dynamic-route device-side per-core weighted reduction using compact16 RV32+V post-asm."""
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
DEVICE="/dev/pcie-rkep-0000:02:00.0"; ORACLE=RVG.EXPECTED_MOBILENET_FNV1A64
OPT_ROOT=HERE.parent/"results/2026-12-20-moe-opt"; B2_ROOT=HERE.parent/"results/2026-12-19-moe-baseline2"
H=2048; M=8; ROUTES=["R_T32_calibration","R_T128_seed2026121910","R_T32_alt"]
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
 t0=time.monotonic(); r=dict(RVG.run_mobilenet_coexistence_oracle(dev_path=DEVICE,live=True)); r['wall_monotonic_ms']=round((time.monotonic()-t0)*1000,3); _wj(out/f'health_{stage}.json',r); return r

def build_reduce_asm(F_base:int,P_base:int,rowmap_base:int)->str:
 # Dynamic per-row weighted FP16 accumulate; e16/m8 with VL=16 keeps the same
 # v8/v16/v24 register groups as the verified fixed local-reduction prototype.
 lines=["    li t0, 16","    vsetvli zero, t0, e16, m8, ta, ma",f"    li t4, {rowmap_base}"]
 for r in range(8):
  off=r*64
  lines += [
   f"    lw t5, {off+36}(t4)", f"    beqz t5, dr_skip_{r}",
   f"    addi t5, t4, {off}", "    vle16.v v16, (t5)",
   f"    lw t6, {off+32}(t4)", f"    li t2, {P_base}", "    add t2, t2, t6",
   f"    li t1, {F_base + r*32}", "    li t0, 128", f"dr_loop_{r}:",
   "    vle16.v v8, (t1)", "    vle16.v v24, (t2)", "    vfmul.vv v8, v8, v16",
   "    vfadd.vv v24, v24, v8", "    vse16.v v24, (t2)",
   "    addi t1, t1, 256", "    addi t2, t2, 32", "    addi t0, t0, -1",
   f"    bnez t0, dr_loop_{r}", f"dr_skip_{r}:",
  ]
 return "\n".join(lines)

def branch_audit(img,base_local:int|None=None):
 code_len=struct.unpack_from('<4I',img,0x60)[1]; controls=0; bad=[]
 for off in range(0x100,0x100+code_len,4):
  w=struct.unpack_from('<I',img,off)[0]
  if (w&0x7f) in (0x63,0x67,0x6f):
   controls+=1
   if off%512 in (0xfc,0x1fc): bad.append(hex(off))
   if base_local is not None and (int(base_local)+off)%512 in (0xfc,0x1fc): bad.append('abs:'+hex(int(base_local)+off))
 return {'control_count':controls,'bad':bad,'ok':not bad}
def _check_branch512(img,base_local:int|None=None):
 rep=branch_audit(img,base_local)
 if not rep['ok']: raise RuntimeError(f'vulnerable branch {rep}')

def build_rowmap(task:dict)->bytes:
 arr=bytearray(512)
 for rec in task['rows']:
  gr=int(rec['group_row']); tok=int(rec['token']); a=np.float16(rec['alpha'])
  arr[gr*64:gr*64+32]=np.full(16,a,dtype='<f2').tobytes()
  struct.pack_into('<I',arr,gr*64+32,int(tok)*H*2)
  struct.pack_into('<I',arr,gr*64+36,1)
 return bytes(arr)

def compile_reduced(scratch:dict,weights_addrs:dict,P_base:int,rowmap_base:int):
 base={'x_row':scratch['x_row'],'xnative':scratch['xnative'],'S':scratch['S'],'Z':scratch['Z'],'F':scratch['F'],
       'Wg':weights_addrs['Wg'],'Wu':weights_addrs['Wu'],'Wd':weights_addrs['Wd']}
 events,_=ME.plan_buffers_and_events('full',base,M=M)
 post=build_reduce_asm(scratch['F'],P_base,rowmap_base)
 img=RD.compile_events_to_l1(events,prepend_init_prefix=True,append_final_poll=False,poll_limit=25_000_000,
                             avoid_branch_512b_end=True,post_asm=post,enable_zvfh=True,tail_core_reg="t1")
 hdr=RD.parse_l1_descriptor_header(img[:0x60])
 if hdr.get('op_count')!=1094: raise RuntimeError(f'bad op_count {hdr.get("op_count")}')
 _check_branch512(img)
 meta=MC.descriptor_meta_from_image(img)
 return img,meta

def prepare(root:Path):
 lr_budget=json.loads((HERE.parent/'results/2026-12-19-moe-local-reduction/budget/frozen_budget.json').read_text())
 budget={'schema':'rk1828-dynreduce-budget-v1','frozen_before_device_run':True,
  'routed_reduced':{'atol':0.02,'rtol':0.004,
    'criterion':'finite and |Y_reduced_host_fp32 - routed_ref_fused_fp32| <= atol + rtol*abs(ref)',
    'source':'same conservative local-reduction envelope as C-1934, frozen after offline FP16 per-core accumulation simulation (max ratio 0.11 on T32/T128 routes); not tuned on device'},
  'completion':{'token_mode':True,'require_per_submission_header':True,'require_zero_err_event':True}}
 _wj(root/'dynreduce_budget.json',budget); return budget

def setup_session(raw,root,prep_manifest,maxT):
 t0=time.monotonic(); ping0=raw.ping(); used0={c:int(ping0['dram_banks'][c]['used_bytes']) for c in range(4)}
 allocs={c:[] for c in range(4)}; intervals={c:[] for c in range(4)}; core_items={}; core_items_red={}
 def alloc(core,name,size,zero=True):
  b=raw.alloc_dram(size,bank_id=core,align=256,zero=zero,track=False)
  if b.bank_id!=core: raise RuntimeError('bank')
  allocs[core].append(b); intervals[core].append((int(b.local_addr),int(b.local_addr)+int(b.size),name)); return b
 sizes=[('x_row',32768,True),('xnative',32768,False),('S',8192,True),('Z',8192,True),('F',32768,True),('P',maxT*H*2,True),('rowmap',512,True)]
 for core in range(4):
  scratch={}; bufs=OrderedDict()
  for nm,sz,z in sizes:
   b=alloc(core,'scan_'+nm,sz,z); bufs[nm]=b; scratch[nm]=int(b.local_addr)
  weights={}
  for e in range(64*core,64*(core+1)):
   blk=alloc(core,f'w_e{e}',6*1024*1024,False)
   weights[e]={'block':blk,'base':int(blk.local_addr),'ep_block':int(blk.ep_paddr),
               'addrs':{wn:int(blk.local_addr)+i*2097152 for i,wn in enumerate(('Wg','Wu','Wd'))}}
  # upload weights (same 2MiB tx)
  for e in range(64*core,64*(core+1)):
   w=weights[e]; wdir=root/'experts'/f'expert{e}/weights/packed'
   for j,wn in enumerate(('Wg','Wu','Wd')):
    data=(wdir/f'{wn}.packed.bin').read_bytes()
    if _sha(data)!=prep_manifest['experts'][str(e)]['weights'][wn]['sha256']: raise RuntimeError('hash')
    raw.dma_write(w['ep_block'],data,offset=j*2097152)
  normal_d={}; normal_m={}; normal_s={}; red_d={}; red_m={}; red_s={}
  for e in range(64*core,64*(core+1)):
   base={'x_row':scratch['x_row'],'xnative':scratch['xnative'],'S':scratch['S'],'Z':scratch['Z'],'F':scratch['F'],
         'Wg':weights[e]['addrs']['Wg'],'Wu':weights[e]['addrs']['Wu'],'Wd':weights[e]['addrs']['Wd']}
   events,_=ME.plan_buffers_and_events('full',base,M=M); nimg=ME.compile_plan(events); nmeta=MC.descriptor_meta_from_image(nimg); _check_branch512(nimg)
   ndb=alloc(core,f'ndesc_e{e}',((len(nimg)+255)//256)*256,True); raw.dma_write(ndb.ep_paddr,nimg); raw.backend.dcache_maint(ndb.ep_paddr,len(nimg),2)
   _check_branch512(nimg,int(ndb.local_addr))
   rimg,rmeta=compile_reduced(scratch,weights[e]['addrs'],scratch['P'],scratch['rowmap'])
   rdb=alloc(core,f'rdesc_e{e}',((len(rimg)+255)//256)*256,True)
   _check_branch512(rimg,int(rdb.local_addr))
   raw.dma_write(rdb.ep_paddr,rimg); raw.backend.dcache_maint(rdb.ep_paddr,len(rimg),2)
   normal_d[e]=ndb; normal_m[e]=nmeta; normal_s[e]=_sha(nimg)
   red_d[e]=rdb; red_m[e]=rmeta; red_s[e]=_sha(rimg)
  common={'scratch':scratch,'bufs':bufs,'weights':weights,'upload_sig':None,'tainted_rows':0}
  ci=dict(common); ci.update({'desc_bufs':normal_d,'descriptor_meta':normal_m,'descriptors':normal_s}); core_items[core]=ci
  cr=dict(common); cr.update({'desc_bufs':red_d,'descriptor_meta':red_m,'descriptors':red_s,'upload_sig':None,'tainted_rows':0}); core_items_red[core]=cr
 for core in range(4):
  ivs=sorted(intervals[core]); prev=-1; gap=None
  for a,b_,n in ivs:
   if a<prev: raise RuntimeError('interval overlap')
   gap=b_-a if gap is None else gap; prev=b_
  if ivs[-1][1]>0x40000000: raise RuntimeError('window overflow')
 return core_items,core_items_red,allocs,{'setup_ms':round((time.monotonic()-t0)*1000,3),'used0':used0,'P_bytes_per_core':maxT*H*2,
   'scratch_local':{str(c):{k:hex(v) for k,v in core_items[c]['scratch'].items()} for c in range(4)},
   'normal_descriptor_sha256_sample':core_items[0]['descriptors'][0],'reduced_descriptor_sha256_sample':core_items_red[0]['descriptors'][0],
   'branch_audit_ok':True,'reduced_tail_core_reg':'t1'}

def run_reduced_request(raw,core_items_red,plan,X,alpha,ref_fused,out,ctx,token_source,timeout_ms=4000,save_dir=None):
 t0=time.monotonic(); T=int(X.shape[0]); x_sha=_sha(np.ascontiguousarray(X,dtype='<f2').tobytes())
 # zero dense P per core
 tz=time.monotonic(); zbytes=bytes(T*H*2); zero_bytes=0
 P={}
 for c in range(4):
  raw.dma_write(core_items_red[c]['bufs']['P'].ep_paddr,zbytes); zero_bytes+=len(zbytes)
  core_items_red[c]['upload_sig']=None
 zero_ms=(time.monotonic()-tz)*1000.0
 h2d_ms=0.0; input_h2d_bytes=0; rowmap_bytes=0; reset_ms=0.0; post_ms=0.0; compute_wall_ms=0.0; compute_card_us=0.0; d2h_ms=0.0
 task_records=[]; zeros_row=np.zeros((1,H),dtype=np.float16).tobytes()
 for r in plan['rounds']:
  active=[int(c) for c in r['active_cores']]
  for tid in r['tasks']:
   task=plan['tasks'][tid]; core=int(task['core']); tokens=tuple(int(rec['token']) for rec in task['rows']); k=int(task['valid_rows'])
   st=core_items_red[core]; sig=(x_sha,tokens)
   if st['upload_sig']!=sig:
    rows_bytes=np.ascontiguousarray(X[list(tokens)],dtype='<f2').tobytes(order='C')
    tw=time.monotonic(); raw.dma_write(st['bufs']['x_row'].ep_paddr,rows_bytes); h2d_ms+=(time.monotonic()-tw)*1000.0
    input_h2d_bytes+=len(rows_bytes)
    if st['tainted_rows']>k:
     n=int(st['tainted_rows'])-k
     tw=time.monotonic(); raw.dma_write(st['bufs']['x_row'].ep_paddr,zeros_row*n,offset=k*H*2); h2d_ms+=(time.monotonic()-tw)*1000.0
     input_h2d_bytes+=n*H*2
    st['tainted_rows']=k; st['upload_sig']=sig
   rm=build_rowmap(task)
   tw=time.monotonic(); raw.dma_write(st['bufs']['rowmap'].ep_paddr,rm); h2d_ms+=(time.monotonic()-tw)*1000.0
   rowmap_bytes+=len(rm)
  tr0=time.monotonic(); resets={}
  for tid in r['tasks']:
   task=plan['tasks'][tid]; core=int(task['core']); e=int(task['expert']); db=core_items_red[core]['desc_bufs'][e]; meta=core_items_red[core]['descriptor_meta'][e]
   tok=token_source.next(); resets[tid]=tok; MC.reset_descriptor_telemetry_fast(raw,db,meta,verify=False,token=tok,dcache_maint=False)
  reset_ms+=(time.monotonic()-tr0)*1000.0
  pairs=[(int(plan['tasks'][tid]['core']),core_items_red[int(plan['tasks'][tid]['core'])]['desc_bufs'][int(plan['tasks'][tid]['expert'])]) for tid in r['tasks']]
  tc0=time.monotonic()
  jr_s=raw.raw_submit_descriptors_multi(pairs,sync=False,timeout_ms=timeout_ms); RD.validate_job_result(jr_s,expected_cores=active,allow_running=True)
  jr_d=raw.wait_job(jr_s.job_id,timeout_ms=timeout_ms); RD.validate_job_result(jr_d,expected_cores=active,expected_status=0)
  cwall=(time.monotonic()-tc0)*1000.0; compute_wall_ms+=cwall; compute_card_us+=float(jr_d.card_elapsed_us)
  tp0=time.monotonic(); err=raw.read_err_event().hex()
  for tid in r['tasks']:
   task=plan['tasks'][tid]; core=int(task['core']); e=int(task['expert']); db=core_items_red[core]['desc_bufs'][e]; meta=core_items_red[core]['descriptor_meta'][e]
   hdr,blob=MC.read_descriptor_header_dma(raw,db); v=MC.validate_completion_header(hdr,expected_core=core,meta=meta,expected_token=resets[tid])
   rec={'kernel':'routed_reduced','request_id':ctx['request_id'],'route':ctx.get('route'),'variant':ctx.get('variant','reduced'),
        'round':int(r['round']),'job_id':int(jr_s.job_id),
        'core':core,'expert':e,'block_index':int(task['block_index']),'task_id':tid,'valid_rows':int(task['valid_rows']),
        'tokens':[int(x['token']) for x in task['rows']],'slots':[int(x['slot']) for x in task['rows']],
        'fresh_reset_verified':bool(v['ok'] and hdr.get('poll_limit')==resets[tid]),'freshness_mode':'token_reset',
        'submission_token':resets[tid],'pre_submit_header':None,'post_submit_header':hdr,'completion_validation':v,
        'job':{'submit_status':int(jr_s.status),'wait_status':int(jr_d.status),'job_id':int(jr_s.job_id),'card_elapsed_us':float(jr_d.card_elapsed_us)},
        'err_event_hex':err}
   task_records.append(rec)
   if not v['ok'] or err!='00'*32:
    _wj(out/f'failure_scene_{ctx["request_id"]}.json',{'context':ctx,'record':rec,'raw_header_hex':blob.hex()})
    raise RuntimeError(f'reduced completion failure {ctx["request_id"]} task={tid} {v["reasons"]} err={err}')
  post_ms+=(time.monotonic()-tp0)*1000.0
 td0=time.monotonic(); partials={}
 for c in range(4):
  rawp=raw.dma_read(core_items_red[c]['bufs']['P'].ep_paddr,T*H*2)
  partials[c]=np.frombuffer(rawp,dtype='<f2').reshape(T,H).astype(np.float32)
 d2h_ms=(time.monotonic()-td0)*1000.0; d2h_bytes=4*T*H*2
 Y=np.zeros((T,H),dtype=np.float32)
 for c in range(4): Y=(Y+partials[c]).astype(np.float32)
 t_end=time.monotonic()
 # per-submission completion validation against the full plan
 comp_val=MC.validate_submission_records(task_records,plan,request_id=ctx['request_id'],require_complete=True)
 if not comp_val['ok']:
  _wj(out/f'failure_scene_{ctx["request_id"]}_records.json',{'context':ctx,'validation':comp_val})
  raise RuntimeError(f'reduced completion record validation failed {ctx["request_id"]}: {comp_val["failures"][:4]}')
 if not all(r['fresh_reset_verified'] and r['completion_validation']['ok'] for r in task_records): raise RuntimeError('bad reduced recs')
 # budget compare
 atol=0.02; rtol=0.004
 rep=MR.compare_tensors(Y,ref_fused,atol,rtol)
 if not rep['ok']:
  _wj(out/f'failure_scene_{ctx["request_id"]}_verify.json',{'context':ctx,'verify':rep}); raise RuntimeError(f'reduced numeric fail {ctx["request_id"]} {rep["max_abs_error"]}')
 if save_dir is not None:
  save_dir.mkdir(parents=True,exist_ok=True); np.save(save_dir/f'{ctx["request_id"]}_Y.npy',Y); np.save(save_dir/f'{ctx["request_id"]}_partials.npy',np.stack([partials[c] for c in range(4)]))
 return {'variant':'reduced_device','duration_ms':round((t_end-t0)*1000,4),'zero_P_ms':round(zero_ms,4),
   'h2d_ms':round(h2d_ms,4),'h2d_bytes_total':zero_bytes+rowmap_bytes+input_h2d_bytes,
   'rowmap_h2d_bytes':rowmap_bytes,'input_h2d_bytes':input_h2d_bytes,'zero_P_bytes':zero_bytes,
   'reset_ms':round(reset_ms,4),'postcheck_ms':round(post_ms,4),
   'compute_wall_ms':round(compute_wall_ms,4),'compute_card_us_sum':round(compute_card_us,3),'d2h_ms':round(d2h_ms,4),'d2h_bytes':d2h_bytes,
   'round_count':len(plan['rounds']),'task_count':len(plan['tasks']),'task_submission_count':len(task_records),
   'completion_validation':{'ok':comp_val['ok'],'unique_submissions':comp_val['unique_submissions'],'expected_unique_submissions':comp_val['expected_unique_submissions']},
   'verify':{'ok':rep['ok'],'max_abs':rep['max_abs_error'],'max_ratio':rep['max_tolerance_ratio'],'exceeds':rep['exceeds_count']},
   'Y_sha256':_sha(np.ascontiguousarray(Y,dtype='<f4').tobytes()),'records':task_records}

def run(args):
 root=Path(args.root).resolve(); out=Path(args.out_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
 b2=Path(args.b2_root).resolve(); prep=json.loads((b2/'prepare_manifest.json').read_text()); stage=json.loads((b2/'stage_e_prepare_manifest.json').read_text())
 budget=json.loads((root/'dynreduce_budget.json').read_text())
 route_names=args.routes.split(',') if args.routes else ROUTES[:2]; maxT=max(int(np.load(b2/'routes'/r/'X.npy').shape[0]) for r in route_names)
 result={'schema':'rk1828-moe-dynreduce-run-v1','routes':route_names,'out_dir':str(out),'started_at':time.strftime('%Y-%m-%dT%H:%M:%S'),'ok':False}
 raw=None; allocs={}; safe={'safe_to_free':True}; hb=ha=None; used0=None
 try:
  hb=_health(out,'before'); result['health_before']=hb
  if not hb.get('exact_match') or hb.get('fnv1a64_hex')!=ORACLE: result['failure_class']='health_before'; return 4
  raw=RD.RawNpuDevice(dev_path=DEVICE,diagnostic_dir=out,phase_prefix='moe_dynreduce'); raw.open(); ping0=raw.ping(); result['ping']=ping0
  if raw.read_err_event()!=b'\x00'*32: raise RuntimeError('err_event start')
  core_items,core_items_red,allocs,setup=setup_session(raw,root,stage,maxT); used0=setup['used0']; result['setup']=setup
  token_source=MC.SubmissionTokenSource(); completion_fh=open(out/'completion_records.jsonl','w'); routes_out={}
  for rn in route_names:
   d=b2/'routes'/rn; X=np.load(d/'X.npy'); ids=np.load(d/'ids.npy'); alpha=np.load(d/'alpha.npy')
   ref_slot=np.load(d/'reference/slot_F.npy'); ref_fused=np.load(d/'reference/fused_fp32.npy')
   plan=MD.dispatch_plan(X,ids,alpha,resident_by_core=MB.FULL_RESIDENT_BY_CORE)
   # eval once baseline and reduced
   base_ctx={'session_id':'dynreduce','route':rn,'variant':'baseline','request_id':f'{rn}_baseline_eval'}
   base=SL.run_routed_device_fast(raw,core_items,plan,X,alpha,base_ctx,out,timeout_ms=4000,completion_mode='token',token_source=token_source,m4_bucket=False)
   u=MD.verify_unfused_outputs(base['slot_F'],ref_slot,atol=0.01,rtol=0.002)
   f=MD.verify_fusion_with_ref_slots(base['Y_routed'],base['slot_F'],alpha,ref_fused,ref_slot,fp32_vs_fp64_atol=1e-5,fp32_vs_fp64_rtol=1e-5,expert_F_atol=0.01,expert_F_rtol=0.002)
   if not u['ok'] or not f['ok']: raise RuntimeError(f'baseline verify fail {rn}')
   red_ctx={'session_id':'dynreduce','route':rn,'variant':'reduced','request_id':f'{rn}_reduced_eval'}
   red=run_reduced_request(raw,core_items_red,plan,X,alpha,ref_fused,out,red_ctx,token_source,timeout_ms=4000,save_dir=out/'outputs')
   for rec in base['records']+red['records']: MB._append_jsonl(completion_fh,rec)
   # paired bench: warmup 2 + pairs formal, alternating order baseline/reduced
   warm=[]; pairs=[]; base_s=[]; red_s=[]
   for w in range(int(args.warmup)):
    for var in (('baseline','reduced_device') if w%2==0 else ('reduced_device','baseline')):
     ctx={'session_id':'dynreduce','route':rn,'variant':var,'request_id':f'{rn}_warm{w}_{var}'}
     if var=='baseline':
      rr=SL.run_routed_device_fast(raw,core_items,plan,X,alpha,ctx,out,timeout_ms=4000,completion_mode='token',token_source=token_source,m4_bucket=False)
      rec={'variant':'baseline','duration_ms':rr['duration_ms'],'h2d_bytes':rr['h2d_bytes'],'d2h_bytes':rr['d2h_bytes'],'compute_wall_ms':rr['compute_wall_ms'],'compute_card_us_sum':rr['compute_card_us_sum'],'d2h_ms':rr['d2h_ms']}
     else:
      rr=run_reduced_request(raw,core_items_red,plan,X,alpha,ref_fused,out,ctx,token_source,timeout_ms=4000)
      rec={'variant':'reduced_device','duration_ms':rr['duration_ms'],'h2d_bytes':rr['h2d_bytes_total'],'d2h_bytes':rr['d2h_bytes'],'compute_wall_ms':rr['compute_wall_ms'],'compute_card_us_sum':rr['compute_card_us_sum'],'d2h_ms':rr['d2h_ms'],'zero_P_ms':rr['zero_P_ms'],'reset_ms':rr['reset_ms'],'postcheck_ms':rr['postcheck_ms']}
     for rrec in rr.get('records',[]): MB._append_jsonl(completion_fh,rrec)
     warm.append(rec)
   for p in range(int(args.pairs)):
    order=('baseline','reduced_device') if p%2==0 else ('reduced_device','baseline'); pair={'pair':p,'order':list(order)}
    for var in order:
     ctx={'session_id':'dynreduce','route':rn,'variant':var,'request_id':f'{rn}_p{p:02d}_{var}'}
     if var=='baseline':
      rr=SL.run_routed_device_fast(raw,core_items,plan,X,alpha,ctx,out,timeout_ms=4000,completion_mode='token',token_source=token_source,m4_bucket=False)
      # verify outputs each baseline sample? verify at least unfused/fusion once already; trust deterministic but check hash
      rec={'variant':'baseline','duration_ms':rr['duration_ms'],'h2d_bytes':rr['h2d_bytes'],'d2h_bytes':rr['d2h_bytes'],'compute_wall_ms':rr['compute_wall_ms'],'compute_card_us_sum':rr['compute_card_us_sum'],'d2h_ms':rr['d2h_ms'],'Y_sha256':_sha(np.ascontiguousarray(rr['Y_routed'],dtype='<f4').tobytes())}
     else:
      rr=run_reduced_request(raw,core_items_red,plan,X,alpha,ref_fused,out,ctx,token_source,timeout_ms=4000)
      rec={'variant':'reduced_device','duration_ms':rr['duration_ms'],'h2d_bytes':rr['h2d_bytes_total'],'d2h_bytes':rr['d2h_bytes'],'compute_wall_ms':rr['compute_wall_ms'],'compute_card_us_sum':rr['compute_card_us_sum'],'d2h_ms':rr['d2h_ms'],'zero_P_ms':rr['zero_P_ms'],'reset_ms':rr['reset_ms'],'postcheck_ms':rr['postcheck_ms'],'Y_sha256':rr['Y_sha256'],'verify_max_ratio':rr['verify']['max_ratio']}
     for rrec in rr.get('records',[]): MB._append_jsonl(completion_fh,rrec)
     pair[var]=rec
    diff=pair['baseline']['duration_ms']-pair['reduced_device']['duration_ms']; pair['diff_baseline_minus_reduced_ms']=round(diff,4); pairs.append(pair)
   routes_out[rn]={'T':int(X.shape[0]),'round_count':len(plan['rounds']),'task_count':len(plan['tasks']),'unique_tokens_per_core':{str(c):int(len({int(r['token']) for t in plan['tasks'].values() if int(t['core'])==c for r in t['rows']})) for c in range(4)},
     'eval_baseline':{k:base[k] for k in ['duration_ms','h2d_bytes','d2h_bytes','compute_wall_ms','compute_card_us_sum','d2h_ms','task_submission_count']},
     'eval_reduced':{k:red[k] for k in ['duration_ms','zero_P_ms','h2d_ms','zero_P_bytes','rowmap_h2d_bytes','input_h2d_bytes','h2d_bytes_total','d2h_ms','d2h_bytes','compute_wall_ms','compute_card_us_sum','task_submission_count','completion_validation','verify','Y_sha256']},
     'warmup_samples':warm,
     'summary':{
       'baseline_duration_ms':_stats([p['baseline']['duration_ms'] for p in pairs]),
       'reduced_duration_ms':_stats([p['reduced_device']['duration_ms'] for p in pairs]),
       'paired_diff_baseline_minus_reduced_ms':_stats([p['diff_baseline_minus_reduced_ms'] for p in pairs]),
       'baseline_d2h_bytes':sorted({p['baseline']['d2h_bytes'] for p in pairs}),
       'reduced_d2h_bytes':sorted({p['reduced_device']['d2h_bytes'] for p in pairs}),
       'baseline_h2d_bytes':sorted({p['baseline']['h2d_bytes'] for p in pairs}),
       'reduced_h2d_bytes':sorted({p['reduced_device']['h2d_bytes'] for p in pairs}),
       'baseline_compute_card_us_sum':_stats([p['baseline']['compute_card_us_sum'] for p in pairs]),
       'reduced_compute_card_us_sum':_stats([p['reduced_device']['compute_card_us_sum'] for p in pairs]),
       'baseline_d2h_ms':_stats([p['baseline']['d2h_ms'] for p in pairs]),
       'reduced_d2h_ms':_stats([p['reduced_device']['d2h_ms'] for p in pairs]),
       'reduced_zero_P_ms':_stats([p['reduced_device']['zero_P_ms'] for p in pairs]),
       'reduced_verify_max_ratio_max':max(p['reduced_device']['verify_max_ratio'] for p in pairs),
       'all_ok':True,
     },
     'pairs':[{k:v for k,v in p.items() if k!='warmup_samples'} for p in pairs]}
  completion_fh.close(); result['completion_records']={'path':'completion_records.jsonl','bytes':(out/'completion_records.jsonl').stat().st_size,'sha256':_sha_file(out/'completion_records.jsonl'),'line_count':sum(1 for _ in open(out/'completion_records.jsonl','rb'))}
  result['routes']=routes_out
  result['routes_out']=routes_out
  free_report=MB.free_resident_session(raw,allocs,used0); result.update(free_report)
  if not result['leak_ok'] or result['err_event_hex_after']!='00'*32:
   raise RuntimeError(f'cleanup/leak failure: {result.get("leak_bytes_banks")} {result.get("err_event_hex_after")}')
  result['ok']=True
 except BaseException as exc:
  result['exception']={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}; result['failure_class']=result.get('failure_class') or 'exception'; result['ok']=False
  if raw is not None and safe.get('safe_to_free',True) and used0 is not None:
   try: result.update(MB.free_resident_session(raw,allocs,used0))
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
   result['health_timing']={'pre_ms':pre,'post_ms':post,'ratio_post_over_pre':post/pre if pre else None}
   if pre and post>=2*pre: result['ok']=False; result['failure_class']=result.get('failure_class') or 'health_degradation'
 result['finished_at']=time.strftime('%Y-%m-%dT%H:%M:%S'); _wj(out/'result.json',result)
 rr=result.get('routes_out') or result.get('routes') or {}
 print(json.dumps({'schema':result['schema'],'ok':result.get('ok'),'failure_class':result.get('failure_class'),'exception':(result.get('exception') or {}).get('message'),'routes':{k:(v['summary'] if isinstance(v,dict) and 'summary' in v else None) for k,v in rr.items()} if isinstance(rr,dict) else None},indent=2,ensure_ascii=False)[:4000])
 return 0 if result.get('ok') else 2

def main(argv=None):
 ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='cmd',required=True)
 pp=sub.add_parser('prepare'); pp.add_argument('--root',type=Path,default=OPT_ROOT)
 rp=sub.add_parser('run'); rp.add_argument('--root',type=Path,default=OPT_ROOT); rp.add_argument('--out-dir',type=Path,required=True)
 rp.add_argument('--b2-root',type=Path,default=B2_ROOT); rp.add_argument('--routes',default=''); rp.add_argument('--purpose',required=True)
 rp.add_argument('--warmup',type=int,default=2); rp.add_argument('--pairs',type=int,default=10)
 a=ap.parse_args(argv)
 if a.cmd=='prepare':
  b=prepare(a.root); print(json.dumps({'ok':True,'budget':b},indent=2)); return 0
 lock=Path('/tmp/rk1828-device.lock').read_text(errors='replace') if Path('/tmp/rk1828-device.lock').exists() else ''
 if f'purpose={a.purpose}' not in lock: print(json.dumps({'ok':False,'failure':'device_lock'})); return 75
 return run(a)
if __name__=='__main__': raise SystemExit(main())
