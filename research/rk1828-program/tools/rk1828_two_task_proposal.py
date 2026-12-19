#!/usr/bin/env python3
"""Offline proposal for a self-generated two-Task container.

Extracts two single-Task command images/weights and proposes a merged command/weight layout
with two plan cores.  This is a planning artifact only: it does NOT synthesize Header/SubModel
FlatBuffers, NNRV boot headers, task completion, DDMA or barrier code.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import rk1828_min_container as mc
from rk1828_multicore_layout import normalize_bytes
from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel

def sha(b): return hashlib.sha256(b).hexdigest()
def align(x,a): return (x+a-1)//a*a
def one(model,weight,name,core):
    m=Path(model).read_bytes(); lay=mc.top_layout_parse(m)
    h=normalize_bytes(mc.dump_header(Header.GetRootAs(m,0x50)))
    sm=normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(m,lay['sub_fbs_offset'])))
    cmd=m[lay['network_offset']:lay['network_offset']+lay['command_size']]
    w=Path(weight).read_bytes()
    if not cmd or not w: raise SystemExit('empty command/weight for '+name)
    t=sm['compute_graphs'][0]['tasks'][0]
    return {'name':name,'core':core,'model':str(Path(model).resolve()),'weight':str(Path(weight).resolve()),
            'model_sha256':sha(m),'weight_sha256':sha(w),'command_sha256':sha(cmd),'command_bytes':len(cmd),
            'weight_bytes':len(w),'weight_payload_bytes':len(w),'header':h,'submodel':sm,'task':t,'command':cmd}

def proposal(a,b):
    ca=len(a['command']); cb=len(b['command'])
    cmd0_off=0; cmd1_off=align(ca,0x1000)
    w0_off=align(cmd1_off+cb,0x1000); w1_off=align(w0_off+a['weight_bytes'],0x1000)
    def semantic(x):
        h=x['header']; sm=x['submodel']; return {'header_io_configs':h['io_configs'],
            'vrv_id':sm['vrv_id'],'npu_per_vrv':sm['npu_per_vrv'],'command_size':sm['command_size'],
            'weight_size':sm['weight_size'],'internal_size':sm['internal_size'],
            'task':x['task'],'input_shapes':sm['input_shape_infos']}
    return {'schema':'rk1828-two-task-proposal-v1','executable':False,'vendor_command_copy':False,
            'source_commands_are_self_built_single_task':True,
            'tasks':[{'name':a['name'],'plan_core':0,'command_proposed_offset':cmd0_off,
                      'command_bytes':ca,'command_sha256':a['command_sha256'],'weight_proposed_offset':w0_off,
                      'weight_bytes':a['weight_bytes'],'weight_sha256':a['weight_sha256'],'semantic':semantic(a)},
                     {'name':b['name'],'plan_core':1,'command_proposed_offset':cmd1_off,
                      'command_bytes':cb,'command_sha256':b['command_sha256'],'weight_proposed_offset':w1_off,
                      'weight_bytes':b['weight_bytes'],'weight_sha256':b['weight_sha256'],'semantic':semantic(b)}],
            'proposed':{'npu_per_vrv':2,'command_total_bytes':cmd1_off+cb,'weight_total_bytes':w1_off+b['weight_bytes'],
                        'plan_cores':[0,1],'header_submodel_generated':False,'nnrv_boot_headers_generated':False,
                        'ddma_barrier_generated':False,'completion_protocol_generated':False},
            'blockers':['Header/SubModel FBS not synthesized for two Tasks',
                        'per-task NNRV boot header/exec_params not generated',
                        'DDMA/barrier writer and completion protocol unresolved',
                        'independent/dependent task status API not implemented']}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model-a',required=True); ap.add_argument('--weight-a',required=True)
    ap.add_argument('--model-b',required=True); ap.add_argument('--weight-b',required=True)
    ap.add_argument('--json',required=True); a=ap.parse_args()
    A=one(a.model_a,a.weight_a,'task0',0); B=one(a.model_b,a.weight_b,'task1',1)
    p=proposal(A,B); Path(a.json).write_text(json.dumps(p,indent=1)+'\n'); print(json.dumps(p,indent=1))
if __name__=='__main__': raise SystemExit(main())
