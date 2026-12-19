#!/usr/bin/env python3
"""Build a structural two-Task container proposal from two self-built single-Task models.

This is NOT executable and does not copy vendor commands.  It concatenates the two
self-built command images, constructs a two-task Header/SubModel via the existing FBS
serializer, and marks the missing per-task boot/DDMA/barrier/completion pieces.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, struct, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import rk1828_min_container as mc
import rk1828_build_multicore_shell as sh
from rk1828_multicore_layout import normalize_bytes
from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel
import rk1828_two_task_proposal as tp

def hh(b): return hashlib.sha256(b).hexdigest()

def one(model,weight,name):
    x=tp.one(model,weight,name,0)
    return x

def merge(a,b):
    ha=copy.deepcopy(a['header']); hb=copy.deepcopy(b['header'])
    sa=copy.deepcopy(a['submodel']); sb=copy.deepcopy(b['submodel'])
    # unique names for tensor/IO records
    for p,x in [('task0_',ha),('task1_',hb)]:
        for io in x['io_configs']:
            for t in io['inputs']+io['outputs']:
                t['name']=p+t['name']; t['connect']=t['name']
    # One shared I/O pair (vendor two-task core2-3op uses one input/output schema).
    io={'shape_id':0,'inputs':ha['io_configs'][0]['inputs'],
        'outputs':ha['io_configs'][0]['outputs']}
    hdr={'version':ha['version'],'submodel_number':1,'default_shape_id':0,'framework_layout':0,
         'inference_mode':0,'description':'self-built two-task structural proposal',
         'hardware':{'target':'p1','vrv':1,'npu':2},'io_configs':[io]}
    ta=copy.deepcopy(sa['compute_graphs'][0]['tensors']); tb=copy.deepcopy(sb['compute_graphs'][0]['tensors'])
    for p,x in [('task0_',ta),('task1_',tb)]:
        for t in x:
            if not t['name'].startswith(p): t['name']=p+t['name']
            if t['category'] in (1,3,2): t['connect']=t['name']
    tensors=ta+tb
    nA=len(ta); nB=len(tb)
    ca=copy.deepcopy(sa['compute_graphs'][0]['tasks'][0]); cb=copy.deepcopy(sb['compute_graphs'][0]['tasks'][0])
    # remap source tensor indices to merged list; source task indices refer to ta/tb
    def remap(t,base):
        t['inputs']=[base+i for i in t['inputs']]; t['outputs']=[base+i for i in t['outputs']]; t['internals']=[base+i for i in t['internals']]
    ca=copy.deepcopy(ca); cb=copy.deepcopy(cb)
    # Remap A normally; B uses the shared graph input/output tensors 0/1,
    # while its internal tensor keeps its merged index.
    ca['inputs']=[0]; ca['outputs']=[1]; ca['internals']=[i for i in ca['internals']]
    cb['inputs']=[0]; cb['outputs']=[1]; cb['internals']=[nA+i for i in cb['internals']]
    ca.update({'id':0,'plan_core':0,'name':'task0','commands':[[0,a['command_bytes']]]})
    cb.update({'id':1,'plan_core':1,'name':'task1','commands':[[0,b['command_bytes']]]})
    # Preserve the source local weight regions, e.g. [512, payload_size].
    ca['weights']=copy.deepcopy(a['task']['weights']); cb['weights']=copy.deepcopy(b['task']['weights'])
    allocs=[{'cmd':a['command_bytes'],'internal':ca['memory_info']['internal'],'weight':a['task']['memory_info']['weight'],'kv':0,
             'total':a['command_bytes']+ca['memory_info']['internal']+a['task']['memory_info']['weight'],'core':0},
            {'cmd':b['command_bytes'],'internal':cb['memory_info']['internal'],'weight':b['task']['memory_info']['weight'],'kv':0,
             'total':b['command_bytes']+cb['memory_info']['internal']+b['task']['memory_info']['weight'],'core':1}]
    sm={'vrv_id':0,'npu_per_vrv':2,'inference_mode':0,
        'command_size':a['command_bytes']+b['command_bytes'],
        'internal_size':ca['memory_info']['internal']+cb['memory_info']['internal'],
        'weight_size':a['task']['memory_info']['weight']+b['task']['memory_info']['weight'],'kvcache_size':0,
        'compute_graphs':[{'mode':0,'inputs':[0],'outputs':[1],'tensors':tensors,
                           'tasks':[ca,cb],'allocs':allocs}],
        'input_shape_infos':[sa['input_shape_infos'][0]]}
    # Normalize task memory cmd sizes/offsets for the structural proposal.
    ca['memory_info']['cmd_ofs']=0; ca['memory_info']['cmd_size']=a['command_bytes']
    cb['memory_info']['cmd_ofs']=0; cb['memory_info']['cmd_size']=b['command_bytes']
    return hdr,sm

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model-a',required=True); ap.add_argument('--weight-a',required=True)
    ap.add_argument('--model-b',required=True); ap.add_argument('--weight-b',required=True)
    ap.add_argument('--out',required=True); ap.add_argument('--weight-out',required=True); ap.add_argument('--json',required=True)
    a=ap.parse_args(); A=one(a.model_a,a.weight_a,'task0'); B=one(a.model_b,a.weight_b,'task1')
    hdr,sm=merge(A,B)
    hf=sh.build_header(hdr); sf=sh.build_submodel(sm)
    cmd=A['command']+B['command']
    def au(x,a=0x100): return (x+a-1)//a*a
    hs=au(max(len(hf),0x320)); ss=au(max(len(sf),0x608))
    out,lay=mc.make_container(hf,sf,cmd,header_fbs_size=hs,sub_fbs_size=ss)
    Path(a.out).write_bytes(out)
    # structural weight stream: 512-byte header + two payloads (no executable claim)
    wa=Path(a.weight_a).read_bytes(); wb=Path(a.weight_b).read_bytes()
    # Two per-core 512-byte headers + payloads, matching source single-task weight files.
    w=bytearray(wa+wb)
    Path(a.weight_out).write_bytes(w)
    # reparse
    parsed=mc.top_layout_parse(out); h2=normalize_bytes(mc.dump_header(Header.GetRootAs(out,0x50)))
    s2=normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(out,parsed['sub_fbs_offset'])))
    rec={'out':str(Path(a.out).resolve()),'out_sha256':hh(out),'out_bytes':len(out),'weight_out':str(Path(a.weight_out).resolve()),
         'weight_sha256':hh(bytes(w)),'layout':parsed,'header_sha256':hh(hf),'submodel_sha256':hh(sf),
         'command_total_bytes':len(cmd),'weight_total_bytes':len(w),'task_cores':[s2['compute_graphs'][0]['tasks'][i]['plan_core'] for i in range(2)],
         'npu_per_vrv':s2['npu_per_vrv'],'task_count':len(s2['compute_graphs'][0]['tasks']),
         'task_command_offsets_local0':all(t['commands'][0][0]==0 for t in s2['compute_graphs'][0]['tasks']),
         'shared_io':True,'task_outputs_shared':True,'command_nnrv_offsets':[i for i in [0,A['command_bytes']] if cmd[i:i+4]==b'NNRV'],
         'executable':False,'vendor_command_copy':False,'header_submodel_synthesized':True,
         'per_task_boot_headers_generated':False,'ddma_barrier_generated':False,'completion_protocol_generated':False,
         'metadata_reparse':{'header':h2 is not None,'submodel':s2 is not None}}
    Path(a.json).write_text(json.dumps(rec,indent=1)+'\n'); print(json.dumps(rec,indent=1))
if __name__=='__main__': raise SystemExit(main())
