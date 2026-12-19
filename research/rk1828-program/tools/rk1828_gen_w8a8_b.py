#!/usr/bin/env python3
"""Generate the restricted w8a8 B-layout command plan (same source-weight family).

Scope: ic=8, oc=16, k=3, s=1, p=1, input=output, N%32 != 0 (B layout), and the
same source Conv weight/bias fingerprint as the frozen 18x10 B template.  The target
model hash must be whitelisted.  This is not a general arbitrary-weight quantizer.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_cfg_retarget as cr

DEFAULT_TEMPLATE = "results/2026-11-25-w8a8-fit/fit-18x10-w8a8-b/vendor-trace.json"
WEIGHT_FP = "9a99f30bc3b6de85157920cb60c4a91de70d03552f5d26ea88989eb58f6fa57c"
ALLOWED_TARGET_MODELS = {
 "e5bbd212d32db7d655b1eb573c3cd02893b19b69996c450d5a4739f17b8431a4": WEIGHT_FP,
 "71192e75e523b95528b12aa4730c7ad5ac2a91134f4cd9523e1500e8a9f39d30": WEIGHT_FP,
 "b1805178df3e2027c49eb76556f3034198e3a19fadf7e54ceb91fb2bd6915509": WEIGHT_FP,
 "5cc589cc4504f33557f9de5b9b0a9231bc8dbc330bb1c8b05ef83cf4e61d89a8": WEIGHT_FP,
 "4445f6e0188f12564733d8d344792e5322974f73cbb9ecb6a75f5147ef939a1c": WEIGHT_FP,
 "ee99f9a8e01cd05c1bdc7c9f960a59b198cfa51749d4ef034b884aa40478fb3f": WEIGHT_FP,
 "e727ce48e698eee94ea052448b6431684b818cb3caa38a8633c2cd71feab690b": WEIGHT_FP,
}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weight_fingerprint(source_onnx):
 import onnx, numpy as np
 from onnx import numpy_helper
 m=onnx.load(source_onnx); conv=[n for n in m.graph.node if n.op_type=="Conv"][0]
 inits={i.name:numpy_helper.to_array(i) for i in m.graph.initializer}; h=hashlib.sha256()
 for name in (conv.input[1],conv.input[2]):
  a=np.ascontiguousarray(inits[name]); h.update(name.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
 return h.hexdigest()
def scales(model):
 import rknn.fbs.Header as H
 d=Path(model).read_bytes(); hs=struct.unpack_from("<Q",d,0x38)[0]; desc=0x50+hs+struct.unpack_from("<Q",d,0x48)[0]; h=H.Header.GetRootAs(d,0x50); io=h.IoConfigs(0)
 return float(io.Inputs(0).ScaleAsNumpy()[0]), float(io.Outputs(0).ScaleAsNumpy()[0]), io.Inputs(0).ShapeAsNumpy().tolist(), io.Outputs(0).ShapeAsNumpy().tolist()
def build_spec(g, template, template_scales):
 N="(oh * ow)"; TIN="((ih * iw + 15) // 16)"; TOUT="((oh * ow + 15) // 16)"; N32="((oh * ow + 31) // 32)"; P32="(((32 - ("+N+" % 32)) % 32))"; P4="(((4 - ("+N+" % 4)) % 4))"
 fw=[]
 def add(word,expr,occ):
  nm="w8b_"+word.replace("+","_").replace("0x","").lower()+"_"+str(occ[0])
  fw.append({"word":word,"name":nm,"expr":expr,"occ":occ})
 add("CNA+0x030","(iw - 1) << 16 | (ih - 1)",[0]); add("CNA+0x034","(ow - 1) << 16 | (ic - 1)",[0])
 add("CNA+0x038",N+" - 1",[0]); add("CNA+0x05c","16 * iw",[0])
 add("CNA+0x060","4 * (((ih * iw + 3) // 4) * 4)",[0]); add("CNA+0x090","(iw + 1) // 2",[0]); add("CNA+0x094","(iw + 1) // 2",[0]); add("CNA+0x098","(ih - 2) // 4",[0]); add("CNA+0x09c","4 * iw - 5",[0])
 add("CORE+0x024","(oh - 1) << 16 | (ow - 1)",[0])
 add("DPU+0x020","(oh - 1) << 16 | (ow - 1)",[0]); add("DPU+0x020",N+" - 1",[1]); add("DPU+0x020","(("+N32+" - 1) << 16) | 31",[2]); add("DPU+0x020","(fac_a("+N+" // 32 + 1) - 1) << 16 | (fac_b("+N+" // 32 + 1) - 1)",[3])
 add("DPU+0x024","("+N+" * 16 - 1) * 0x10001",[4])
 add("DPU+0x028","(oh - 1) << 16 | (ow - 1)",[0]); add("DPU+0x028",N+" - 1",[1]); add("DPU+0x028","(fac_a("+N+" // 32 + 1) - 1) << 16 | (fac_b("+N+" // 32 + 1) - 1)",[2]); add("DPU+0x028",N+" // 2 - 1",[3])
 add("DPU+0x02c","32 * "+N32,[2])
 add("DPU+0x030","0x04440000 + 512 * "+TIN,[1]); add("DPU+0x030","0x04440000 + 512 * ((5 * "+TOUT+" + 1) // 2)",[3]); add("DPU+0x030","0x04440000 + 512 * (("+TOUT+" + 1) // 2)",[5]); add("DPU+0x030","0x04440000 + 512 * (2 * "+TOUT+")",[7])
 add("DPU+0x038",N+" + "+P4,[0]); add("DPU+0x038","32 * "+N32,[1]); add("DPU+0x038",N32,[2]); add("DPU+0x03c",P32,[1]); add("DPU+0x03c","31 * "+N32,[2])
 add("DPU+0x040","(20818 * in_q32 + (614 * out_q32) // 1000) // out_q32",[0]); add("DPU+0x058","0x900 + ("+N+" % 32)",[3])
 add("DPU_RDMA+0x030","(oh - 1) << 16 | (ow - 1)",[0]); add("DPU_RDMA+0x030",N+" - 1",[1]); add("DPU_RDMA+0x030","(("+N32+" - 1) << 16) | 31",[2]); add("DPU_RDMA+0x030","(fac_a("+N+" // 32 + 1) - 1) << 16 | (fac_b("+N+" // 32 + 1) - 1)",[3]); add("DPU_RDMA+0x038",N+" * 16 - 1",[4])
 add("DPU_RDMA+0x054","0x04440000 + 512 * "+TIN,[2]); add("DPU_RDMA+0x054","0x04440000 + 512 * ((5 * "+TOUT+" + 1) // 2)",[4]); add("DPU_RDMA+0x054","0x04440000 + 512 * (("+TOUT+" + 1) // 2)",[6]); add("DPU_RDMA+0x054","0x04440000 + 512 * (2 * "+TOUT+")",[8])
 ti,to,_,_=template_scales
 return {"template_trace":str(Path(cr.resolve_path(template)).resolve()),"template_geometry":{**g,"ih":18,"iw":10,"in_q32":round(ti*2**32),"out_q32":round(to*2**32)},"target_geometry":{**g,"in_q32":round(g["in_scale"]*2**32),"out_q32":round(g["out_scale"]*2**32)},"formula_words":fw}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--target-model",required=True); ap.add_argument("--source-onnx",required=True); ap.add_argument("--out-trace",required=True); ap.add_argument("--template",default=DEFAULT_TEMPLATE); ap.add_argument("--ih",type=int,required=True); ap.add_argument("--iw",type=int,required=True); ap.add_argument("--json",default=None); a=ap.parse_args()
 ih,iw=a.ih,a.iw; N=ih*iw
 if N%32==0: raise SystemExit("w8a8 B generator requires N%32!=0; got %d" % N)
 wf=weight_fingerprint(a.source_onnx); th=sha(a.target_model)
 if th not in ALLOWED_TARGET_MODELS or ALLOWED_TARGET_MODELS[th]!=wf or wf!=WEIGHT_FP: raise SystemExit("target model/source weight family is not whitelisted")
 iss,oss,ishape,oshape=scales(a.target_model)
 if ishape != [1,1,ih,iw,32] or oshape != [1,16,ih,iw]: raise SystemExit("target shape mismatch: %s/%s"%(ishape,oshape))
 g={"ih":ih,"iw":iw,"ic":8,"oc":16,"k":3,"s":1,"p":1,"in_scale":iss,"out_scale":oss}
 template_model=str(Path(cr.resolve_path(a.template)).parent/"target"/"model.rknn"); tsc=scales(template_model)
 spec=build_spec(g,a.template,tsc); gen,rec=cr.retarget(json.load(open(cr.resolve_path(spec["template_trace"]))),spec); Path(a.out_trace).write_text(json.dumps(gen,indent=1)+"\n")
 out={"target_model":str(Path(a.target_model).resolve()),"target_model_sha256":th,"source_onnx":str(Path(a.source_onnx).resolve()),"weight_fingerprint":wf,"target_model_whitelisted":True,"template":spec["template_trace"],"template_sha256":sha(spec["template_trace"]),"geometry":g,"in_scale":iss,"out_scale":oss,"in_q32":round(iss*2**32),"out_q32":round(oss*2**32),"out_trace":str(Path(a.out_trace).resolve()),"out_trace_sha256":sha(a.out_trace),"writes":len(cr.flatten(gen)),"formula_words":spec["formula_words"],"spec_sha256":hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()}
 if a.json: Path(a.json).write_text(json.dumps(out,indent=1)+"\n")
 print(json.dumps(out,indent=1)[:4000]); return 0
if __name__=="__main__": raise SystemExit(main())
