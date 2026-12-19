#!/usr/bin/env python3
"""Build a self-generated two-Task container with isolated outputs (structural smoke)."""
from __future__ import annotations
import argparse, copy, hashlib, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import rk1828_min_container as mc
import rk1828_build_multicore_shell as sh
from rk1828_multicore_layout import normalize_bytes
from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel
import rk1828_two_task_proposal as tp

def sha(b): return hashlib.sha256(b).hexdigest()
def au(x,a=0x100): return (x+a-1)//a*a

def merge(a,b):
    hb=copy.deepcopy(a['header']); hbb=copy.deepcopy(b['header'])
    # Unique I/O names; one shared input, two isolated outputs.
    ai=copy.deepcopy(hb['io_configs'][0]['inputs']); ao=copy.deepcopy(hb['io_configs'][0]['outputs']); bo=copy.deepcopy(hbb['io_configs'][0]['outputs'])
    ai[0]['name']='input'; ai[0]['connect']='input'
    ao[0]['name']='output0'; ao[0]['connect']='output0'; ao[0]['plan_core']=0
    bo[0]['name']='output1'; bo[0]['connect']='output1'; bo[0]['plan_core']=1
    hdr={'version':2,'submodel_number':1,'default_shape_id':0,'framework_layout':0,'inference_mode':0,
         'description':'self-built two-task isolated-output proposal','hardware':{'target':'p1','vrv':1,'npu':2},
         'io_configs':[{'shape_id':0,'inputs':ai,'outputs':[ao[0],bo[0]]}]}
    ta0=copy.deepcopy(a['submodel']['compute_graphs'][0]['tensors']); tb0=copy.deepcopy(b['submodel']['compute_graphs'][0]['tensors'])
    # Keep only the five tensors actually referenced: shared input, two outputs,
    # and one internal tensor per Task.  Remove duplicate/unused input tensors.
    ta=[copy.deepcopy(ta0[0]),copy.deepcopy(ta0[1]),copy.deepcopy(ta0[3])]
    tb=[copy.deepcopy(tb0[1]),copy.deepcopy(tb0[3])]
    ta[0]['name']='input'; ta[0]['connect']='input'; ta[0]['category']=1
    ta[1]['name']='output0'; ta[1]['connect']='output0'; ta[1]['category']=2; ta[1]['plan_core']=0
    tb[0]['name']='output1'; tb[0]['connect']='output1'; tb[0]['category']=2; tb[0]['plan_core']=1
    # The second Task must keep its own internal tensor.  A naive merge leaves the
    # lazy-loaded tb[1] as 'task_sub_0_internal' with plan_core=0, which makes the
    # FBS bind task1's internal region to core0 and duplicates a tensor name.
    tb[1]['name']='task_sub_1_internal'; tb[1]['connect']=''; tb[1]['category']=7; tb[1]['plan_core']=1
    tensors=ta+tb
    ca=copy.deepcopy(a['submodel']['compute_graphs'][0]['tasks'][0]); cb=copy.deepcopy(b['submodel']['compute_graphs'][0]['tasks'][0])
    # The completed vendor two-Task reference keeps both Task.id values equal to the
    # compute-graph id (0) and names each Task as task_sub_<core>_segment_0.  The
    # runtime assigns the mutable task_id at run time; the FBS id is not a per-core
    # sequence number.  Matching that layout avoids inventing a non-vendor contract.
    ca={'id':0,'type':0,'plan_core':0,'name':'task_sub_0_segment_0','inputs':[0],'outputs':[1],'internals':[2],
        'commands':[[0,a['command_bytes']]],'weights':copy.deepcopy(a['task']['weights']),
        'memory_info':copy.deepcopy(a['task']['memory_info'])}
    cb={'id':0,'type':0,'plan_core':1,'name':'task_sub_1_segment_0','inputs':[0],'outputs':[3],'internals':[4],
        'commands':[[0,b['command_bytes']]],'weights':copy.deepcopy(b['task']['weights']),
        'memory_info':copy.deepcopy(b['task']['memory_info'])}
    # local command memory info; weight regions stay source-local
    ca['memory_info']['cmd_ofs']=0; ca['memory_info']['cmd_size']=a['command_bytes']
    cb['memory_info']['cmd_ofs']=0; cb['memory_info']['cmd_size']=b['command_bytes']
    allocs=[{'cmd':a['command_bytes'],'internal':ca['memory_info']['internal'],'weight':ca['memory_info']['weight'],'kv':0,
             'total':a['command_bytes']+ca['memory_info']['internal']+ca['memory_info']['weight'],'core':0},
            {'cmd':b['command_bytes'],'internal':cb['memory_info']['internal'],'weight':cb['memory_info']['weight'],'kv':0,
             'total':b['command_bytes']+cb['memory_info']['internal']+cb['memory_info']['weight'],'core':1}]
    sm={'vrv_id':0,'npu_per_vrv':2,'inference_mode':0,'command_size':a['command_bytes']+b['command_bytes'],
        'internal_size':ca['memory_info']['internal']+cb['memory_info']['internal'],
        'weight_size':ca['memory_info']['weight']+cb['memory_info']['weight'],'kvcache_size':0,
        'compute_graphs':[{'mode':0,'inputs':[0],'outputs':[1,3],'tensors':tensors,'tasks':[ca,cb],'allocs':allocs}],
        'input_shape_infos':[a['submodel']['input_shape_infos'][0]]}
    _validate_two_task(sm)
    return hdr,sm


def _validate_two_task(sm):
    """Reject the exact FBS merge mistakes that made C-138 structurally invalid."""
    cg=sm['compute_graphs'][0]; tensors=cg['tensors']; tasks=cg['tasks']
    names=[t['name'] for t in tensors]
    assert len(names)==len(set(names)), 'duplicate tensor names: %r' % names
    assert len({t['name'] for t in tasks})==len(tasks), 'duplicate task names'
    assert all(int(t['id'])==0 for t in tasks), 'task id must match compute-graph id 0'
    for task in tasks:
        for idx in task['internals']:
            assert tensors[idx]['category']==7, 'internal tensor category'
            assert tensors[idx]['plan_core']==task['plan_core'], \
                'task%d internal plan_core %r != task core %r'%(task['id'],tensors[idx]['plan_core'],task['plan_core'])
        for idx in task['outputs']:
            assert tensors[idx]['category']==2, 'output tensor category'
            assert tensors[idx]['plan_core']==task['plan_core'], \
                'task%d output plan_core %r != task core %r'%(task['id'],tensors[idx]['plan_core'],task['plan_core'])
    assert len({i for t in tasks for i in t['outputs']})==sum(len(t['outputs']) for t in tasks), 'shared task outputs'
    assert sum(t['commands'][0][1] for t in tasks)==sm['command_size'], 'command size sum'
    assert sum(t['memory_info']['weight'] for t in tasks)==sm['weight_size'], 'weight size sum'
    assert sum(t['memory_info']['internal'] for t in tasks)==sm['internal_size'], 'internal size sum'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model-a',required=True); ap.add_argument('--weight-a',required=True)
    ap.add_argument('--model-b',required=True); ap.add_argument('--weight-b',required=True)
    ap.add_argument('--out',required=True); ap.add_argument('--weight-out',required=True); ap.add_argument('--json',required=True)
    z=ap.parse_args(); A=tp.one(z.model_a,z.weight_a,'a',0); B=tp.one(z.model_b,z.weight_b,'b',1)
    hdr,sm=merge(A,B); hf=sh.build_header(hdr); sf=sh.build_submodel(sm); cmd=A['command']+B['command']
    hs=au(max(len(hf),0x320)); ss=au(max(len(sf),0x608)); out,lay=mc.make_container(hf,sf,cmd,header_fbs_size=hs,sub_fbs_size=ss)
    Path(z.out).write_bytes(out); Path(z.weight_out).write_bytes(Path(z.weight_a).read_bytes()+Path(z.weight_b).read_bytes())
    parsed=mc.top_layout_parse(out); s2=normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(out,parsed['sub_fbs_offset'])))
    rec={'out':str(Path(z.out).resolve()),'out_sha256':sha(out),'weight_out':str(Path(z.weight_out).resolve()),
         'weight_sha256':sha(Path(z.weight_out).read_bytes()),'layout':parsed,
         'task_count':len(s2['compute_graphs'][0]['tasks']),'task_cores':[t['plan_core'] for t in s2['compute_graphs'][0]['tasks']],
         'npu_per_vrv':s2['npu_per_vrv'],'outputs_isolated':True,'shared_input':True,
         'task_command_offsets_local0':all(t['commands'][0][0]==0 for t in s2['compute_graphs'][0]['tasks']),
         'executable':False,'vendor_command_copy':False,'completion_protocol_generated':False,'connection_ok':( {t['name']:t['connect'] for t in s2['compute_graphs'][0]['tensors']}.get('output0')=='output0' and {t['name']:t['connect'] for t in s2['compute_graphs'][0]['tensors']}.get('output1')=='output1'),
         'output_tensor_count':len(hdr['io_configs'][0]['outputs'])}
    Path(z.json).write_text(json.dumps(rec,indent=1)+'\n'); print(json.dumps(rec,indent=1))
if __name__=='__main__': raise SystemExit(main())
