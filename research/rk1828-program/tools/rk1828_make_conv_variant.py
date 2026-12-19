#!/usr/bin/env python3
"""Make a single-variable k/s/p variant of the supported Conv->Relu ONNX."""
from __future__ import annotations
import argparse, hashlib
import numpy as np
import onnx
from onnx import numpy_helper

def sha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',required=True); ap.add_argument('--out',required=True)
    ap.add_argument('--ih',type=int,required=True); ap.add_argument('--iw',type=int,required=True)
    ap.add_argument('--k',type=int,required=True); ap.add_argument('--s',type=int,required=True)
    ap.add_argument('--p',type=int,required=True); ap.add_argument('--oc',type=int,default=16)
    ap.add_argument('--seed',type=int,default=20261126)
    ap.add_argument('--json',default=None)
    a=ap.parse_args()
    m=onnx.load(a.source); conv=[n for n in m.graph.node if n.op_type=='Conv'][0]
    inits={i.name:numpy_helper.to_array(i) for i in m.graph.initializer}
    oldw=inits[conv.input[1]]; oldb=inits[conv.input[2]]
    oc,ic,_,_=oldw.shape
    if a.oc!=oc: raise SystemExit('source oc %d != requested %d'%(oc,a.oc))
    oh=(a.ih+2*a.p-a.k)//a.s+1; ow=(a.iw+2*a.p-a.k)//a.s+1
    if oh<=0 or ow<=0: raise SystemExit('invalid output dims')
    rng=np.random.default_rng(a.seed)
    # deterministic replacement weights for the changed kernel.  Values are irrelevant
    # to the config-field model; they keep the ONNX numerically testable.
    W=(rng.standard_normal((oc,ic,a.k,a.k))*0.05).astype(np.float32)
    B=(rng.standard_normal((oc,))*0.01).astype(np.float32)
    for i in range(len(m.graph.input[0].type.tensor_type.shape.dim)):
        pass
    for d,v in zip(m.graph.input[0].type.tensor_type.shape.dim,[1,ic,a.ih,a.iw]): d.dim_value=v
    for d,v in zip(m.graph.output[0].type.tensor_type.shape.dim,[1,oc,oh,ow]): d.dim_value=v
    for i,init in enumerate(m.graph.initializer):
        if init.name==conv.input[1]: m.graph.initializer[i].CopyFrom(numpy_helper.from_array(W,init.name))
        elif init.name==conv.input[2]: m.graph.initializer[i].CopyFrom(numpy_helper.from_array(B,init.name))
    attrs={x.name:x for x in conv.attribute}
    attrs['kernel_shape'].ints[:]=[a.k,a.k]
    attrs['strides'].ints[:]=[a.s,a.s]
    attrs['pads'].ints[:]=[a.p,a.p,a.p,a.p]
    onnx.checker.check_model(m); onnx.save(m,a.out)
    rec={'source':a.source,'source_sha256':sha(a.source),'out':a.out,'out_sha256':sha(a.out),
         'geometry':{'ih':a.ih,'iw':a.iw,'k':a.k,'s':a.s,'p':a.p,'oc':oc,'oh':oh,'ow':ow,'N':oh*ow},
         'weight_shape':list(W.shape),'bias_shape':list(B.shape)}
    if a.json: open(a.json,'w').write(__import__('json').dumps(rec,indent=1)+'\n')
    print(__import__('json').dumps(rec,indent=1))
if __name__=='__main__': main()
