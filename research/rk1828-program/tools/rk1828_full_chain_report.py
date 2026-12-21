#!/usr/bin/env python3
"""Verify and compare A/B/C/D continuous 3-layer full-chain paths."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[_k]="1"
HERE=Path(__file__).resolve().parent; WORKSPACE=HERE.parent
if str(HERE) not in sys.path: sys.path.insert(0,str(HERE))
import rk1828_moe_dispatch as MD
import rk1828_moe_reference as MR
import rk1828_moe_router as RT
import rk1828_moe_sublayer as SL
import rk1828_w4a16 as W4
import rk1828_w4a16_sublayer_core as SC
import rk1828_w4a16_sublayer_refs as REF
import rk1828_independent_fp16_model as B
import rk1828_layer1_prepare as L1

ARCH = WORKSPACE / "results/2026-12-21-moe-nonquant-full-chain"
RUNS = ARCH / "runs"
PATHS = {"A": "official_A_bf16", "B": "independent_B_fp16",
         "C": "device_C_fp16", "D": "device_D_w4a16_g32"}

def _sha(b): return hashlib.sha256(b).hexdigest()
def _write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,sort_keys=True)+"\n",encoding="utf-8")
    tmp.replace(path)
def stats(a,b):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64); d=a-b
    nb=np.linalg.norm(b.ravel()); na=np.linalg.norm(a.ravel())
    return {"max_abs":float(np.max(np.abs(d))),"mean_abs":float(np.mean(np.abs(d))),
            "rmse":float(np.sqrt(np.mean(d*d))),"rel_l2":float(np.linalg.norm(d.ravel())/nb) if nb>0 else None,
            "cosine":float(np.sum(a*b)/(na*nb)) if na*nb>0 else None,
            "exact_equal":bool(np.array_equal(a,b)),
            "changed_elements":int(np.count_nonzero(a!=b))}

def route_diff(a,b):
    ia,ib=a["ids"],b["ids"]; aa,ab=a["alpha"],b["alpha"]
    T=int(ia.shape[0]); same=int(np.count_nonzero(ia==ib))
    set_eq=0; ordered=0; top1=0; jac=[]; changed=[]
    for t in range(T):
        sa=set(int(x) for x in ia[t]); sb=set(int(x) for x in ib[t])
        if sa==sb: set_eq+=1
        else: changed.append(t)
        if np.array_equal(ia[t],ib[t]): ordered+=1
        if int(ia[t,0])==int(ib[t,0]): top1+=1
        jac.append(len(sa&sb)/len(sa|sb))
    return {"same_slot_count":same,"slots":int(ia.size),"tokens_ordered":ordered,
            "tokens_same_set":set_eq,"tokens_changed_set":T-set_eq,"changed_token_indices":changed,
            "top1_identical_tokens":top1,"set_jaccard_mean":float(np.mean(jac)),
            "alpha_max_abs":float(np.max(np.abs(aa.astype(np.float64)-ab.astype(np.float64)))),
            "alpha_rel_l2":float(np.linalg.norm((aa-ab).astype(np.float64))/max(1e-30,np.linalg.norm(ab.astype(np.float64)))),
            "logits_max_abs":float(np.max(np.abs(a["logits"].astype(np.float64)-b["logits"].astype(np.float64)))),
            "logits_rel_l2":float(np.linalg.norm((a["logits"]-b["logits"]).astype(np.float64))/max(1e-30,np.linalg.norm(b["logits"].astype(np.float64)))),
            "probs_max_abs":float(np.max(np.abs(a["probs"].astype(np.float64)-b["probs"].astype(np.float64))))}

def load_path(d, is_dev):
    data={}
    for l in range(3):
        st=RUNS/d/"stages"
        for k in ("hidden_in","hidden_out","moe_in","moe_out"):
            data[(k,l)]=np.load(st/f"{k}_L{l}.npy")
        if is_dev:
            z=np.load(st/f"router_L{l}.npz")
            data[("router_ids",l)]=z["ids"].astype(np.int32); data[("router_alpha",l)]=z["alpha"].astype(np.float32)
            data[("router_logits",l)]=z["logits"].astype(np.float32); data[("router_probs",l)]=z["probs"].astype(np.float32)
            data[("routedY",l)]=np.load(st/f"routedY_L{l}.npy")
            data[("sharedF",l)]=np.load(st/f"sharedF_L{l}.npy")
        else:
            for k in ("router_logits","router_ids","router_alpha","router_probs"):
                data[(k,l)]=np.load(st/f"{k}_L{l}.npy")
            data[("router_ids",l)]=data[("router_ids",l)].astype(np.int32)
            data[("router_alpha",l)]=data[("router_alpha",l)].astype(np.float32)
    return data

def cpu_w4_slots(layer, X_fp16, ids, cache_state, ecache):
    man, by_key, weights_path = cache_state
    x32=np.asarray(X_fp16,dtype=np.float32); T=int(x32.shape[0])
    slot=np.zeros((T,8,2048),dtype=np.float32)
    by_e={}
    for t in range(T):
        for s in range(8): by_e.setdefault(int(ids[t,s]),[]).append((t,s))
    for e,occ in sorted(by_e.items()):
        if e not in ecache:
            ent=by_key[(layer,e)]
            with weights_path.open("rb") as fh:
                fh.seek(int(ent["block_offset"])); blob=fh.read(int(ent["block_bytes"]))
            if _sha(blob)!=ent["block_sha256"]: raise RuntimeError("w4 cache sha mismatch")
            w={}
            shapes={"Wg":(2048,512),"Wu":(2048,512),"Wd":(512,2048)}
            for name in ("Wg","Wu","Wd"):
                off=int(ent["matrix_offsets"][name]); n=int(ent["matrices"][name]["bytes"])
                dec=W4.unpack_w4a16(blob[off:off+n],shapes[name][0],shapes[name][1],32)
                w[name]=np.ascontiguousarray(dec["W"],dtype=np.float32)
            ecache[e]=w
        w=ecache[e]; toks=[t for t,_s in occ]; x=x32[toks]
        g=x@w["Wg"]; u=x@w["Wu"]; z=(B.RP_silu(g)*u).astype(np.float32); f=(z@w["Wd"]).astype(np.float32)
        for i,(t,s) in enumerate(occ): slot[t,s]=f[i]
    return slot

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",type=Path,default=ARCH/"analysis/full_chain_summary.json"); args=ap.parse_args()
    summary={"schema":"rk1828-full-chain-four-path-summary-v1","created_at":time.strftime("%Y-%m-%dT%H:%M:%S"),
             "paths":{p:{"run":PATHS[p]} for p in ("A","B","C","D")},
             "path_definitions":{
               "A":"official pinned Qwen4MoeTextDecoderLayer BF16 (archived pinned modeling + transformers 5.27.1 runtime); layers 0-2 from token IDs",
               "B":"independent CPU FP16 implementation (FP16 tensors/weights; routed experts FP32 accumulation from exact FP16 values)",
               "C":"RK1828 FP16 path: independent FP16 CPU non-MoE glue + CPU router/shared/gate; routed experts on RK1828 FP16; continuous hidden propagation",
               "D":"RK1828 W4A16 G32 path: same C glue/router/gate; routed experts W4A16 G32 on RK1828; shared expert dequantized W4 G32 on CPU"},
             "stage_data":{}, "device_verification":{}, "pairwise":{}, "final_layer2_summary":{}}
    # run metadata and token check
    for p in ("A","B","C","D"):
        rp=RUNS/PATHS[p]/"result.json"
        r=json.loads(rp.read_text()) if rp.exists() else {}
        summary["stage_data"][p]={"run_ok":r.get("ok"),"failure_class":r.get("failure_class"),
            "wall_ms":r.get("wall_ms"),"layer_ms":r.get("layer_ms"),
            "official_layer_ms":r.get("official_layer_ms"),
            "health_ratio":(r.get("health_timing") or {}).get("ratio_post_over_pre"),
            "leak_ok":r.get("leak_ok"),"err_event_zero":r.get("err_event_zero"),
            "token_ids_sha256":r.get("token_ids_sha256"),
            "stages":[{"layer":st.get("layer"),"timing_ms":st.get("timing_ms"),
                       "task_count":st.get("task_count"),"ok":st.get("ok"),
                       "completion_record_count":st.get("completion_record_count")}
                      for st in (r.get("stages") or [])]}
    token_ids=L1._doc_token_ids(B.ROOT1,"encyclopedia_dev")[:64]
    summary["initial_tokens"]={"count":len(token_ids),"sha256":_sha(np.asarray(token_ids,dtype="<i4").tobytes())}
    data={p:load_path(PATHS[p],p in ("C","D")) for p in ("A","B","C","D")}
    # Compare A official layer0 against archived pinned independent BF16 streams/moe inputs.
    meta=json.loads((B.ROOT1/"source/hidden/encyclopedia_dev/meta.json").read_text())
    arch_checks={}
    for name,key in (("moe_in","layer0_moe_input"),("hidden_out","layer0_output_streams")):
        info=meta["intermediates"][key]
        raw=np.frombuffer((B.ROOT1/info["path"]).read_bytes(),dtype="<u2").reshape(info["shape"])[0,:64].copy()
        import torch
        ref=torch.from_numpy(raw).view(torch.bfloat16).float().numpy()
        getkey=("moe_in",0) if name=="moe_in" else ("hidden_out",0)
        d=np.abs(data["A"][getkey].astype(np.float64)-ref.astype(np.float64))
        arch_checks[name]={"max_abs":float(d.max()),"exact_equal":bool(d.max()==0.0)}
    summary["official_A_vs_archived_bf16_prefix"]=arch_checks
    # Device C/D verification vs exact CPU references on saved moe_in + used routes.
    w4_cache=REF._open_cache("w4a16_g32")
    lw_cache={l:B.load_layer_weights_fp16(l) for l in (0,1,2)}
    for p in ("C","D"):
        summary["device_verification"][p]={}
        for l in range(3):
            d=data[p]; X=np.ascontiguousarray(d[("moe_in",l)].astype(np.float16),dtype=np.float16)
            ids=d[("router_ids",l)]; alpha=d[("router_alpha",l)]
            if p=="C":
                ec={}; slot=B.cpu_routed_slots_fp16(l, X, ids, ec)
                sw=SC.load_shared_weights_layer(l); _b,_o,deq=SC.shared_payloads_for_variant(sw,"fp16")
                sw_eff={"wg_fp32":deq["wg_fp32"],"wu_fp32":deq["wu_fp32"],"wd_fp32":deq["wd_fp32"]}
            else:
                ec={}; slot=cpu_w4_slots(l,X,ids,w4_cache,ec)
                sw=SC.load_shared_weights_layer(l); _b,_o,deq=SC.shared_payloads_for_variant(sw,"w4a16_g32")
                sw_eff={"wg_fp32":deq["wg_fp32"],"wu_fp32":deq["wu_fp32"],"wd_fp32":deq["wd_fp32"]}
            ref_routed=MD.combine_fp32(slot,alpha)
            x32=X.astype(np.float32)
            g=x32@np.asarray(sw_eff["wg_fp32"],dtype=np.float32); u=x32@np.asarray(sw_eff["wu_fp32"],dtype=np.float32)
            z=(B.RP_silu(g)*u).astype(np.float32); ref_shared=(z@np.asarray(sw_eff["wd_fp32"],dtype=np.float32)).astype(np.float32)
            gem=MR.compare_tensors(d[("routedY",l)],ref_routed,0.01,0.002)
            gsh=MR.compare_tensors(d[("sharedF",l)],ref_shared,0.01,0.002)
            # Match B helper gate baseline: use exact FP16-converted gate weight in FP32.
            gate_w=np.ascontiguousarray(lw_cache[l]["mlp"]["shared_expert_gate.weight"].float().numpy(),dtype=np.float32)
            gate_logit=(x32@gate_w.T).astype(np.float32)
            gate_sig=(1.0/(1.0+np.exp(-np.clip(gate_logit,-80,80)))).astype(np.float32)
            ref_moe=(ref_routed+gate_sig*ref_shared).astype(np.float32).astype(np.float16).astype(np.float32)
            gmo=MR.compare_tensors(d[("moe_out",l)],ref_moe,0.01,0.002)
            summary["device_verification"][p][f"L{l}"]={
                "routedY_vs_cpu_ref":{k:gem.get(k) for k in ("ok","max_abs_error","max_tolerance_ratio","exceeds_count")},
                "sharedF_vs_cpu_ref":{k:gsh.get(k) for k in ("ok","max_abs_error","max_tolerance_ratio","exceeds_count")},
                "moe_out_vs_cpu_ref":{k:gmo.get(k) for k in ("ok","max_abs_error","max_tolerance_ratio","exceeds_count")},
            }
            print(f"[verify] {p} L{l}: routedY ok={gem['ok']} ratio={gem.get('max_tolerance_ratio'):.4g}; "
                  f"shared ok={gsh['ok']} ratio={gsh.get('max_tolerance_ratio'):.4g}; moe_out ok={gmo['ok']} ratio={gmo.get('max_tolerance_ratio'):.4g}", flush=True)
    # Pairwise comparisons.
    pairs=(("A","B"),("B","C"),("C","D"),("A","C"),("A","D"),("B","D"))
    for pa,pb in pairs:
        key=f"{pb}_vs_{pa}"; summary["pairwise"][key]={}
        for l in range(3):
            d={"labels":f"{pb} relative to {pa}","layer":l,
               "hidden_out":stats(data[pb][("hidden_out",l)],data[pa][("hidden_out",l)]),
               "moe_in":stats(data[pb][("moe_in",l)],data[pa][("moe_in",l)]),
               "moe_out":stats(data[pb][("moe_out",l)],data[pa][("moe_out",l)]),
               "route":route_diff({"ids":data[pb][("router_ids",l)],"alpha":data[pb][("router_alpha",l)],
                                   "logits":data[pb][("router_logits",l)],"probs":data[pb][("router_probs",l)]},
                                  {"ids":data[pa][("router_ids",l)],"alpha":data[pa][("router_alpha",l)],
                                   "logits":data[pa][("router_logits",l)],"probs":data[pa][("router_probs",l)]})}
            summary["pairwise"][key][f"L{l}"]=d
            print(f"[pair] {key} L{l} hidden={d['hidden_out']['rel_l2']:.5f} moe_out={d['moe_out']['rel_l2']:.5f} "
                  f"route_changed_tokens={d['route']['tokens_changed_set']}", flush=True)
    # Final layer 2 summary table rows.
    for label,pa,pb in (("A_vs_B","A","B"),("A_vs_C","A","C"),("A_vs_D","A","D"),
                        ("B_vs_C","B","C"),("C_vs_D","C","D"),("B_vs_D","B","D")):
        # convention: first path vs second? keep explicit labels in key: pa relative pb
        d=data[pa]; r=data[pb]
        entry=analysis=summary["pairwise"][f"{pa}_vs_{pb}" if f"{pa}_vs_{pb}" in summary["pairwise"] else f"{pb}_vs_{pa}"]["L2"]
        summary["final_layer2_summary"][label]={
            "hidden_out":entry["hidden_out"],"moe_in":entry["moe_in"],"moe_out":entry["moe_out"],"route":entry["route"]}
    # Also explicit path-vs-A final metrics.
    summary["final_layer2_vs_A"]={}
    for p in ("B","C","D"):
        e=summary["pairwise"][f"{p}_vs_A"]["L2"]
        summary["final_layer2_vs_A"][p]={"hidden_out":e["hidden_out"],"moe_in":e["moe_in"],
                                         "moe_out":e["moe_out"],"route":e["route"]}
    summary["ok"]=bool(
        summary["stage_data"]["A"]["run_ok"] and summary["stage_data"]["B"]["run_ok"]
        and summary["stage_data"]["C"]["run_ok"] and summary["stage_data"]["D"]["run_ok"]
        and summary["stage_data"]["C"]["leak_ok"] and summary["stage_data"]["D"]["leak_ok"]
        and summary["stage_data"]["C"]["err_event_zero"] and summary["stage_data"]["D"]["err_event_zero"]
        and all(all(x["routedY_vs_cpu_ref"]["ok"] and x["sharedF_vs_cpu_ref"]["ok"] and x["moe_out_vs_cpu_ref"]["ok"]
                    for x in summary["device_verification"][p].values()) for p in ("C","D"))
        and all(summary["official_A_vs_archived_bf16_prefix"][k]["exact_equal"] for k in ("moe_in","hidden_out")))
    _write(args.out, summary)
    print(json.dumps({"out":str(args.out),"ok":summary["ok"],
        "final_vs_A":{p:summary["final_layer2_vs_A"][p]["hidden_out"]["rel_l2"] for p in ("B","C","D")},
        "final_B_vs_C":summary["pairwise"]["C_vs_B"]["L2"]["hidden_out"]["rel_l2"],
        "final_C_vs_D":summary["pairwise"]["D_vs_C"]["L2"]["hidden_out"]["rel_l2"]}, indent=2))
if __name__=="__main__": main()
