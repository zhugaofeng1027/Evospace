#!/usr/bin/env python3
"""S1 scope-spectrum evaluation using frozen SG-R1 memories (no extraction)."""
from __future__ import annotations

import argparse, copy, hashlib, json, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import run_frozen_memory_mechanism_ablation as ml
from evolvemem.benchmarks import LoCoMoAdapter
from run_benchmark import _merge_samples_for_evolution

SEED = 20260903
SRC = ROOT / "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed/seed_20260903/memory_evolution"
EV = SRC / "EvolveMem2"
OUT = ROOT / "experiments/scope_spectrum_20260913"

def load(p): return json.loads(Path(p).read_text())
def rows(p): return [json.loads(x) for x in Path(p).open() if x.strip()]
def save(p, x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp"); t.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+"\n"); t.replace(p)
def write_rows(p, xs):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp"); t.write_text("".join(json.dumps(x,ensure_ascii=False,default=str)+"\n" for x in xs)); t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def qid(q): return ml.qid_of(q)
def evidence(q): return set(map(str,(((q.get("meta") or {}).get("extras") or {}).get("evidence") or [])))
def conv_of_qid(x): return str(x).rsplit("-",1)[0]
def mem_conv(m): return str(m.get("session_id") or "").split("::",1)[0]

def inputs():
    _,qa=_merge_samples_for_evolution(LoCoMoAdapter().load(str(ml.DATA)))
    base=load(ml.MEMORIES); additions=load(EV/"round_1_sg_scoped/new_memories.json")
    targets={str(x["qid"]) for x in rows(EV/"round_1_sg_scoped/targets.jsonl")}
    baseline=rows(EV/"round_1_candidate/query_results.jsonl")
    shadow=rows(EV/"round_1_no_change_shadow/query_results.jsonl")
    config=load(SRC/"manifest.json")["frozen_config"]
    return qa,base,additions,targets,baseline,shadow,config

def evidence_scope(qa, additions, targets):
    by={qid(q):q for q in qa}; expanded=copy.deepcopy(additions); newly=set(); newly_all=set()
    for m in expanded:
        ds=set(map(str,m.get("dia_ids") or [])); conv=mem_conv(m); visible=set(map(str,m.get("target_qids") or []))
        for x,q in by.items():
            if x in targets or conv_of_qid(x)!=conv or not (ds & evidence(q)): continue
            newly_all.add(x)
            if int(q.get("category",0)) != 5: visible.add(x); newly.add(x)
        m["target_qids"]=sorted(visible)
    return expanded,newly,newly_all

def prepare():
    qa,base,adds,targets,baseline,shadow,config=inputs()
    expanded,newly,newly_all=evidence_scope(qa,adds,targets)
    by={qid(q):q for q in qa}; cat5={x for x in newly_all if int(by[x].get("category",0))==5}
    freeze={"version":"scope-spectrum-s1-v1","frozen_before_answer_evaluation":True,"seed":SEED,
      "counts":{"qa":len(qa),"base_memories":len(base),"additions":len(adds),"r1_targets":len(targets),
                "evidence_non_targets_before_cat5_exclusion":len(newly_all),"excluded_cat5":len(cat5),
                "evidence_non_targets_fresh":len(newly)},
      "sha256":{"base_memories":sha(ml.MEMORIES),"additions":sha(EV/"round_1_sg_scoped/new_memories.json"),
                "targets":sha(EV/"round_1_sg_scoped/targets.jsonl"),"baseline_r1":sha(EV/"round_1_candidate/query_results.jsonl"),
                "shadow_r1":sha(EV/"round_1_no_change_shadow/query_results.jsonl"),"manifest":sha(SRC/"manifest.json")},
      "scopes":{"question":{"fresh_qids":[]},"evidence":{"fresh_qids":sorted(newly),"excluded_cat5_qids":sorted(cat5)},
                "global":{"fresh_qids":sorted(by)}}}
    save(OUT/"freeze_manifest.json",freeze); save(OUT/"scope2_expanded_memories.json",expanded)
    write_rows(OUT/"scope1_question/eval.jsonl",baseline)
    analyze("question",baseline,baseline,shadow,targets,set(),qa)
    print(json.dumps(freeze["counts"],ensure_ascii=False),flush=True)

def analyze(name, merged, baseline, shadow, targets, fresh, qa):
    b={str(x["qid"]):x for x in baseline}; c={str(x["qid"]):x for x in merged}; allq=set(b); non_targets=allq-targets
    affected=fresh & non_targets
    pair=(ml.paired_summary(baseline,merged,qids=affected,bootstrap_seed=SEED+{"question":1,"evidence":2,"global":5}[name])
          if affected else {"n":0,"previous_mean_f1":0.0,"current_mean_f1":0.0,"mean_delta_f1":0.0,
                            "conversation_blocks":0,"conversation_block_bootstrap_95_ci":[0.0,0.0],
                            "positive":0,"negative":0,"zero":0})
    nt=ml.paired_summary(baseline,merged,qids=non_targets,bootstrap_seed=SEED+100+{"question":1,"evidence":2,"global":5}[name])
    net=ml.paired_summary(shadow,merged,bootstrap_seed=SEED+200+{"question":1,"evidence":2,"global":5}[name])
    target_vs_question=ml.paired_summary(baseline,merged,qids=targets,bootstrap_seed=SEED+300+{"question":1,"evidence":2,"global":5}[name])
    target_vs_shadow=ml.paired_summary(shadow,merged,qids=targets,bootstrap_seed=SEED+400+{"question":1,"evidence":2,"global":5}[name])
    low={x for x in affected if float(b[x]["f1"])<0.5}
    low_pair=(ml.paired_summary(baseline,merged,qids=low,bootstrap_seed=SEED+500+{"question":1,"evidence":2,"global":5}[name])
              if low else None)
    result={"scope":name,"qa":len(merged),"fresh":len(fresh),"inherited":len(merged)-len(fresh),
      "coverage_non_target":len(affected),"improved":pair["positive"],"harmed":pair["negative"],"unchanged":pair["zero"],
      "risk":pair["negative"]/len(affected) if affected else 0.0,"affected_pair":pair,"all_non_target_pair_vs_question_scope":nt,
      "affected_baseline_below_0_5":len(low),"low_baseline_affected_pair":low_pair,
      "target_pair_vs_question_scope":target_vs_question,"target_pair_vs_r1_no_change_shadow":target_vs_shadow,
      "net_vs_r1_no_change_shadow":net,"full_f1":statistics.fmean(float(x["f1"]) for x in merged)}
    save(OUT/("scope1_question" if name=="question" else "scope2_evidence" if name=="evidence" else "scope5_global")/"REPORT.json",result)
    return result

def run_scope(name, concurrency):
    qa,base,adds,targets,baseline,shadow,config=inputs(); byq={qid(q):q for q in qa}
    if not (OUT/"freeze_manifest.json").exists(): raise RuntimeError("run --prepare before answer evaluation")
    freeze=load(OUT/"freeze_manifest.json"); fresh=set(freeze["scopes"][name]["fresh_qids"])
    if name=="evidence": memories=base+load(OUT/"scope2_expanded_memories.json"); scoped=True; label="scope2_evidence"
    elif name=="global": memories=base+adds; scoped=False; label="scope5_global"
    else: raise ValueError(name)
    subset=[byq[x] for x in sorted(fresh)]; configs={x:config for x in fresh}
    ml.OUT=OUT; ml.SEED=SEED
    from sentence_transformers import SentenceTransformer
    embed=SentenceTransformer(str(ml.EMBED),device="cpu")
    fresh_rows=ml.evaluate(arm=label,round_id=1,label="fresh",memories=memories,qa_items=subset,configs=configs,embedder=embed,concurrency=concurrency,query_scoped=scoped)
    merged={str(x["qid"]):dict(x) for x in baseline}
    for x in merged.values(): x["scope_lineage"]="inherited_question_scope"
    for x in fresh_rows: merged[str(x["qid"])]=dict(x,scope_lineage="fresh")
    final=[merged[x] for x in sorted(merged)]; outdir=OUT/("scope2_evidence" if name=="evidence" else "scope5_global")
    write_rows(outdir/"eval.jsonl",final); write_rows(outdir/"fresh_qids.jsonl",[{"qid":x} for x in sorted(fresh)])
    report=analyze(name,final,baseline,shadow,targets,fresh,qa); print(json.dumps(report,ensure_ascii=False),flush=True)

def finalize():
    qa,base,adds,targets,baseline,shadow,config=inputs(); freeze=load(OUT/"freeze_manifest.json")
    specs=[("question",OUT/"scope1_question/eval.jsonl"),("evidence",OUT/"scope2_evidence/eval.jsonl"),("global",OUT/"scope5_global/eval.jsonl")]
    reports=[]
    for name,p in specs:
        merged=rows(p); fresh=set(freeze["scopes"][name]["fresh_qids"])
        reports.append(analyze(name,merged,baseline,shadow,targets,fresh,qa))
    # Usage is read only from evaluator summaries; no request or response text is copied here.
    for report in reports:
        folder={"question":"scope1_question","evidence":"scope2_evidence","global":"scope5_global"}[report["scope"]]
        up=OUT/folder/"round_1_fresh/api_cache_summary.json"
        report["api_usage"]=load(up) if up.exists() else {"logical_calls":0,"provider_attempts":0,"prompt_tokens":0,"cached_tokens":0}
    strict_monotonic=all(reports[i]["risk"]<=reports[i+1]["risk"] for i in range(len(reports)-1))
    scope1_net=reports[0]["net_vs_r1_no_change_shadow"]["mean_delta_f1"]
    global_net=reports[-1]["net_vs_r1_no_change_shadow"]["mean_delta_f1"]
    combined={"experiment":"S1 scope spectrum endpoints","status":"completed","scopes":reports,
      "preregistered_endpoint_checks":{"risk_monotonic_1_2_5":strict_monotonic,
        "global_net_below_question":global_net<scope1_net,"global_zero_harm":reports[-1]["harmed"]==0,
        "candidate1_endpoint_support":strict_monotonic and global_net<scope1_net},
      "interpretation_scope":"single-replicate mechanism/process check; not precise effect-size validation"}
    save(OUT/"REPORT.json",combined)
    lines=["# S1 Scope Spectrum — Endpoint Report","","Single-replicate mechanism/process check; not precise effect-size validation.","",
      "| Scope | Fresh | Coverage (non-target) | Improved | Harmed | Risk | Non-target Δ | Net vs R1 shadow | Full F1 |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in reports:
        lines.append("| {} | {} | {} | {} | {} | {:.2%} | {:+.3f}pp | {:+.3f}pp | {:.3f}% |".format(
          x["scope"],x["fresh"],x["coverage_non_target"],x["improved"],x["harmed"],x["risk"],
          100*x["all_non_target_pair_vs_question_scope"]["mean_delta_f1"],100*x["net_vs_r1_no_change_shadow"]["mean_delta_f1"],100*x["full_f1"]))
    lines += ["","## Preregistered endpoint checks","",
      "- Risk monotonic over 1/2/5: **{}**.".format("PASS" if strict_monotonic else "FAIL"),
      "- Global net below question scope: **{}**.".format("PASS" if global_net<scope1_net else "FAIL"),
      "- Endpoint evidence for Candidate 1: **{}**.".format("PASS" if combined["preregistered_endpoint_checks"]["candidate1_endpoint_support"] else "FAIL"),
      "","Intermediate scopes 3/3'/4 were not run in this endpoint screen."]
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(combined["preregistered_endpoint_checks"],ensure_ascii=False),flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--prepare",action="store_true"); p.add_argument("--scope",choices=["evidence","global"]); p.add_argument("--finalize",action="store_true"); p.add_argument("--concurrency",type=int,default=256); a=p.parse_args()
    if a.prepare: prepare()
    if a.scope: run_scope(a.scope,a.concurrency)
    if a.finalize: finalize()
    if not a.prepare and not a.scope and not a.finalize: p.error("choose --prepare, --scope, and/or --finalize")
if __name__=="__main__": main()
