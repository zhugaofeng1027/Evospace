#!/usr/bin/env python3
"""Seven-round QA300 process screen with adaptive staged switching."""
from __future__ import annotations
import argparse, copy, json, os, random, statistics, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/coevo_qa300")]
import run_quick_a1_a3 as q
import run_staged_a1r2_m as mstep

OUT = ROOT / "experiments/coevo_qa300/qa300_seven_round_20260912"
SUBSET = ROOT / "refine-logs/subset_ablation_20260910_v3"
M0_PATH = ROOT / "refine-logs/repair_strategy_step0_v2_20260907/inputs/M0.json"
SEEDS = (20260910, 20260911)
ROUNDS = 8

def load(p): return json.loads(Path(p).read_text())
def save(p, x): q.save(Path(p), x)

def r0(seed):
    # R0 is generated once per request-seed; existing 20260910 is reused.
    if seed == 20260910:
        return q.rows(ROOT / "experiments/coevo_qa300/quick_r0_minimal_20260912/rounds/r0/eval.jsonl")
    return q.rows(ROOT / f"experiments/coevo_qa300/quick_r0_minimal_20260912_seed_{seed}/rounds/r0/eval.jsonl")

def diagnose_next(ctx, rd, rows, memories, theta, qa, trajectory, attempt_history):
    from evolvemem.diagnosis import MemoryDiagnostics
    from evolvemem.meta_analysis import MetaEvolutionAnalyzer
    llm = ctx.api(rd / "diagnosis" / "requests", 10, 0.0)
    report = MemoryDiagnostics(llm).diagnose([q.qaresult(v) for v in rows], memories,
        benchmark_name="locomo", current_config=theta, attempt_history=attempt_history)
    save(rd / "diagnosis.json", q.asdict(report))
    proposal, delta = q.proposed_theta(MemoryDiagnostics, report, theta) if False else (None, None)
    # proposed_theta requires the live diagnostics object; call it directly.
    diagnostics = MemoryDiagnostics(ctx.api(rd / "diagnosis_proposal" / "requests", 10, 0.0))
    proposal = diagnostics.suggest_config_update(report, theta, benchmark="locomo", max_changes=2)
    delta = {k: [theta.get(k), v] for k, v in proposal.items() if theta.get(k) != v}
    save(rd / "delta_theta.json", {"delta": delta, "proposed_theta": proposal,
                                    "diagnosis_failure_categories": report.category_weaknesses})
    return proposal, delta

def run_arm(seed, arm, shared_rows, qa, sessions, m0, embed, root):
    from evolvemem.evolution import weak_initial_config
    arm_dir = root / f"seed_{seed}" / arm
    ctx = mstep.context(arm_dir, embed, qa, sessions, m0)
    ctx.seed = seed
    theta = q.asdict(weak_initial_config())
    memories = copy.deepcopy(m0)
    current = copy.deepcopy(shared_rows)
    incumbent_score = q.score(current)
    incumbent_theta = copy.deepcopy(theta)
    attempt_history, trajectory, switches = [], [], []
    for r in range(ROUNDS):
        rd = arm_dir / "rounds" / f"r{r}"; rd.mkdir(parents=True, exist_ok=True)
        candidate = current if r == 0 else q.eval_phase(ctx, f"rounds/r{r}/candidate_eval", memories, qa, theta, None)
        cand_score = q.score(candidate)
        committed_theta, guard = q.guard(cand_score, incumbent_score, theta, incumbent_theta)
        save(rd / "guard.json", {**guard, "candidate_theta": theta, "committed_theta": committed_theta})
        committed = candidate if guard["decision"] != "revert" else q.eval_phase(ctx, f"rounds/r{r}/revert_eval", memories, qa, committed_theta, current)
        write = q.write_rows; write(rd / "eval_candidate.jsonl", candidate)
        use_m = arm == "adaptive" and r < ROUNDS - 1 and (r > 0 and (guard["decision"] == "revert" or guard["delta"] < 0.01))
        repaired = None; post = committed
        if use_m:
            targets = q.eligible_targets(qa, committed); save(rd / "repair_targets.json", targets)
            mstep.OUT = rd; mstep.CAP = 150; mstep.SEED = seed
            rctx = mstep.context(arm_dir, embed, qa, sessions, memories)
            repaired = mstep.repair(rctx, targets, memories)
            memories += repaired["new"]
            # The post-M evaluation uses the committed theta and the pre-M
            # rows as the inheritance baseline.  Do not pass `committed` as
            # theta: it is a list of per-question rows, not a config dict.
            post = q.eval_phase(ctx, f"rounds/r{r}/eval_after_M", memories, qa, committed_theta, committed)
            write(rd / "eval_after_M.jsonl", post)
            improved = sum(float(a["f1"]) > float(b["f1"]) for a,b in zip(post, committed))
            switches.append({"round": r, "action": "M", "reason": guard["decision"] if guard["decision"] == "revert" else "theta_delta_below_1pp", "targets": len(targets), "improved": improved, "attempts": repaired["attempts"]})
        else:
            switches.append({"round": r, "action": "theta", "reason": "EvolveMem_native" if arm == "evolvemem" else ("final_theta_adaptation" if r == ROUNDS-1 else "theta_gain_above_1pp"), "targets": 0})
        write(rd / "eval.jsonl", post); save(rd / "theta.json", committed_theta); save(rd / "memory_snapshot.json", memories)
        (rd / "memory_snapshot_hash.txt").write_text(q.digest(memories) + "\n")
        summary = {"round": r, "f1": q.score(post), "candidate_f1": cand_score, "memory_count": len(memories), "guard": guard, "switch": switches[-1], "fresh": sum((x.get("table4_lineage") or {}).get("type") == "fresh" for x in post), "inherited": sum((x.get("table4_lineage") or {}).get("type") == "inherited" for x in post)}
        save(rd / "summary.json", summary); trajectory.append(summary)
        if r == ROUNDS-1: break
        # Diagnose after M for adaptive, after committed theta for EvolveMem.
        proposed, delta = diagnose_next(ctx, rd, post, memories, committed_theta, qa, trajectory, attempt_history)
        incumbent_score = q.score(post); incumbent_theta = copy.deepcopy(committed_theta); theta = proposed; current = post
        attempt_history.append({"round": r, "delta": delta, "f1": incumbent_score})
    save(arm_dir / "switch_log.json", switches); save(arm_dir / "completed.json", {"status":"completed", "trajectory":trajectory})

def resume_adaptive_r3(seed, qa, sessions, m0, embed, root):
    """Resume the interrupted adaptive arm after its completed R3 repair."""
    from evolvemem.evolution import weak_initial_config
    arm_dir = root / f"seed_{seed}" / "adaptive"
    ctx = mstep.context(arm_dir, embed, qa, sessions, m0); ctx.seed = seed
    r2 = arm_dir / "rounds/r2"; r3 = arm_dir / "rounds/r3"
    memories = load(r2 / "memory_snapshot.json")
    repair = load(r3 / "repair/completed.json")
    memories += repair.get("new", [])
    committed = q.rows(r2 / "eval.jsonl")
    guard = load(r3 / "guard.json"); committed_theta = guard["committed_theta"]
    # Finish the already-paid-for R3 post-M evaluation.
    post = q.eval_phase(ctx, "rounds/r3/eval_after_M", memories, qa, committed_theta, committed)
    q.write_rows(r3 / "eval_after_M.jsonl", post)
    q.write_rows(r3 / "eval.jsonl", post)
    improved = sum(float(a["f1"]) > float(b["f1"]) for a,b in zip(post, committed))
    switch = {"round":3,"action":"M","reason":"revert","targets":len(load(r3/"repair_targets.json")),"improved":improved,"attempts":repair.get("attempts",0)}
    q.save(r3 / "theta.json", committed_theta); q.save(r3 / "memory_snapshot.json", memories)
    (r3 / "memory_snapshot_hash.txt").write_text(q.digest(memories) + "\n")
    summary = {"round":3,"f1":q.score(post),"candidate_f1":guard["candidate_f1"],"memory_count":len(memories),"guard":guard,"switch":switch,
               "fresh":sum((x.get("table4_lineage") or {}).get("type")=="fresh" for x in post),
               "inherited":sum((x.get("table4_lineage") or {}).get("type")=="inherited" for x in post)}
    q.save(r3 / "summary.json", summary)
    trajectory=[load(arm_dir/f"rounds/r{i}/summary.json") for i in range(3)] + [summary]
    switches=load(arm_dir/"switch_log.json") if (arm_dir/"switch_log.json").exists() else []
    switches.append(switch)
    theta=committed_theta; current=post; incumbent_score=q.score(post); incumbent_theta=copy.deepcopy(committed_theta); attempt_history=[]
    # Continue the normal adaptive loop for R4-R7.
    for r in range(4, ROUNDS):
        rd=arm_dir/"rounds"/f"r{r}"; rd.mkdir(parents=True,exist_ok=True)
        candidate=q.eval_phase(ctx,f"rounds/r{r}/candidate_eval",memories,qa,theta,None)
        cand_score=q.score(candidate); committed_theta,guard=q.guard(cand_score,incumbent_score,theta,incumbent_theta)
        q.save(rd/"guard.json",{**guard,"candidate_theta":theta,"committed_theta":committed_theta})
        committed_rows=candidate if guard["decision"]!="revert" else q.eval_phase(ctx,f"rounds/r{r}/revert_eval",memories,qa,committed_theta,current)
        q.write_rows(rd/"eval_candidate.jsonl",candidate)
        use_m = r < ROUNDS-1 and (guard["decision"]=="revert" or guard["delta"]<0.01)
        post=committed_rows
        if use_m:
            targets=q.eligible_targets(qa,committed_rows); q.save(rd/"repair_targets.json",targets)
            mstep.OUT=rd; mstep.CAP=150; mstep.SEED=seed
            repaired=mstep.repair(mstep.context(arm_dir,embed,qa,sessions,memories),targets,memories); memories += repaired["new"]
            post=q.eval_phase(ctx,f"rounds/r{r}/eval_after_M",memories,qa,committed_theta,committed_rows); q.write_rows(rd/"eval_after_M.jsonl",post)
            switch={"round":r,"action":"M","reason":guard["decision"],"targets":len(targets),"improved":sum(float(a["f1"])>float(b["f1"]) for a,b in zip(post,committed_rows)),"attempts":repaired["attempts"]}
        else: switch={"round":r,"action":"theta","reason":"final_theta_adaptation" if r==ROUNDS-1 else "theta_gain_above_1pp","targets":0}
        q.write_rows(rd/"eval.jsonl",post); q.save(rd/"theta.json",committed_theta); q.save(rd/"memory_snapshot.json",memories); (rd/"memory_snapshot_hash.txt").write_text(q.digest(memories)+"\n")
        summary={"round":r,"f1":q.score(post),"candidate_f1":cand_score,"memory_count":len(memories),"guard":guard,"switch":switch,"fresh":sum((x.get("table4_lineage") or {}).get("type")=="fresh" for x in post),"inherited":sum((x.get("table4_lineage") or {}).get("type")=="inherited" for x in post)}
        q.save(rd/"summary.json",summary); trajectory.append(summary); switches.append(switch)
        if r==ROUNDS-1: break
        proposed,delta=diagnose_next(ctx,rd,post,memories,committed_theta,qa,trajectory,attempt_history)
        incumbent_score=q.score(post); incumbent_theta=copy.deepcopy(committed_theta); theta=proposed; current=post; attempt_history.append({"round":r,"delta":delta,"f1":incumbent_score})
    q.save(arm_dir/"switch_log.json",switches); q.save(arm_dir/"completed.json",{"status":"completed","trajectory":trajectory})

def run_alternating(seed, shared_rows, qa, sessions, m0, embed, root, replay=False):
    """Run a strict theta/M alternating arm: theta on odd rounds, M on even."""
    from evolvemem.evolution import weak_initial_config
    arm_dir = root / f"seed_{seed}" / ("alternating_replay" if replay else "alternating")
    ctx = mstep.context(arm_dir, embed, qa, sessions, m0); ctx.seed = seed
    theta = q.asdict(weak_initial_config()); incumbent_theta = copy.deepcopy(theta)
    memories = copy.deepcopy(m0); current = copy.deepcopy(shared_rows)
    incumbent_score = q.score(current); trajectory=[]; switches=[]; history=[]
    for r in range(ROUNDS):
        rd=arm_dir/"rounds"/f"r{r}"; rd.mkdir(parents=True,exist_ok=True)
        if r == 0:
            committed_rows=current; candidate_rows=current; cand_score=incumbent_score
            committed_theta=copy.deepcopy(theta); guard={"decision":"baseline","candidate_f1":cand_score,"incumbent_f1":None,"delta":0.0}
        elif r % 2 == 1:  # retrieval/theta evolution
            if replay:
                # Fair replay of EvolveMem's already accepted theta path.
                snaps=[]
                eroot=root / f"seed_{seed}" / "evolvemem" / "rounds"
                for rr in (1,3,5,7):
                    p=eroot/f"r{rr}/theta.json"
                    if p.exists(): snaps.append(load(p))
                if not snaps: raise RuntimeError("missing EvolveMem theta snapshots for replay")
                theta=copy.deepcopy(snaps[min((r-1)//2,len(snaps)-1)])
                candidate_rows=q.eval_phase(ctx,f"rounds/r{r}/candidate_eval",memories,qa,theta,None)
                cand_score=q.score(candidate_rows); committed_theta=copy.deepcopy(theta)
                guard={"decision":"replay_apply","candidate_f1":cand_score,"incumbent_f1":incumbent_score,"delta":cand_score-incumbent_score}
                committed_rows=candidate_rows
                q.save(rd/"replay_source.json",{"source_rounds":[1,3,5,7],"selected_index":min((r-1)//2,len(snaps)-1)})
                # Skip diagnosis: the theta trajectory is frozen by protocol.
                replay_theta=True
            else:
                replay_theta=False
                candidate_rows=q.eval_phase(ctx,f"rounds/r{r}/candidate_eval",memories,qa,theta,None)
                cand_score=q.score(candidate_rows)
                committed_theta,guard=q.guard(cand_score,incumbent_score,theta,incumbent_theta)
                committed_rows=(candidate_rows if guard["decision"]!="revert" else
                                q.eval_phase(ctx,f"rounds/r{r}/revert_eval",memories,qa,committed_theta,current))
        else:  # memory evolution, theta held fixed
            candidate_rows=q.eval_phase(ctx,f"rounds/r{r}/candidate_eval",memories,qa,committed_theta,current)
            cand_score=q.score(candidate_rows); committed_rows=candidate_rows
            guard={"decision":"hold_theta","candidate_f1":cand_score,"incumbent_f1":incumbent_score,
                   "delta":cand_score-incumbent_score,"theta_held":True}
        q.save(rd/"guard.json",{**guard,"candidate_theta":theta,"committed_theta":committed_theta})
        q.write_rows(rd/"eval_candidate.jsonl",candidate_rows)
        post=committed_rows
        if r > 0 and r % 2 == 0:
            targets=q.eligible_targets(qa,committed_rows); q.save(rd/"repair_targets.json",targets)
            mstep.OUT=rd; mstep.CAP=150; mstep.SEED=seed
            repaired=mstep.repair(mstep.context(arm_dir,embed,qa,sessions,memories),targets,memories)
            memories += repaired["new"]
            post=q.eval_phase(ctx,f"rounds/r{r}/eval_after_M",memories,qa,committed_theta,committed_rows)
            q.write_rows(rd/"eval_after_M.jsonl",post)
            switch={"round":r,"action":"M","reason":"strict_alternation","targets":len(targets),
                    "improved":sum(float(a["f1"])>float(b["f1"]) for a,b in zip(post,committed_rows)),"attempts":repaired["attempts"]}
        else:
            switch={"round":r,"action":"theta","reason":"strict_alternation" if r else "baseline","targets":0}
        q.write_rows(rd/"eval.jsonl",post); q.save(rd/"theta.json",committed_theta); q.save(rd/"memory_snapshot.json",memories)
        (rd/"memory_snapshot_hash.txt").write_text(q.digest(memories)+"\n")
        summary={"round":r,"f1":q.score(post),"candidate_f1":cand_score,"memory_count":len(memories),"guard":guard,"switch":switch,
                 "fresh":sum((x.get("table4_lineage") or {}).get("type")=="fresh" for x in post),
                 "inherited":sum((x.get("table4_lineage") or {}).get("type")=="inherited" for x in post)}
        q.save(rd/"summary.json",summary); trajectory.append(summary); switches.append(switch)
        if r == ROUNDS-1: break
        if replay and r % 2 == 1:
            proposed,delta=committed_theta,{}
        else:
            proposed,delta=diagnose_next(ctx,rd,post,memories,committed_theta,qa,trajectory,history)
        q.save(rd/"delta_theta.json",{"delta":delta,"proposed_theta":proposed,"mode":"theta" if r%2==1 else "memory_hold"})
        incumbent_score=q.score(post); incumbent_theta=copy.deepcopy(committed_theta); current=post
        # A diagnosis proposal is for the next round, regardless of which
        # operation just ran.  In particular, keep the R0 proposal for the
        # first retrieval step (R1), and use the post-M proposal for R3/R5/R7.
        theta = proposed
        history.append({"round":r,"delta":delta,"f1":incumbent_score})
    q.save(arm_dir/"switch_log.json",switches); q.save(arm_dir/"completed.json",{"status":"completed","trajectory":trajectory})

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--replicate", type=int, choices=[0,1], default=0); ap.add_argument("--resume-adaptive-r3", action="store_true"); ap.add_argument("--alternating", action="store_true"); ap.add_argument("--alternating-replay", action="store_true"); args = ap.parse_args()
    seed = SEEDS[args.replicate]
    qa = load(SUBSET / "locomo_qa.json"); sessions = load(SUBSET / "locomo_sessions.json"); m0 = load(M0_PATH)
    from sentence_transformers import SentenceTransformer
    import run_frozen_memory_mechanism_ablation as base
    embed = SentenceTransformer(str(base.EMBED), device="cpu")
    shared = r0(seed)
    if args.alternating or args.alternating_replay:
        run_alternating(seed, shared, qa, sessions, m0, embed, OUT, replay=args.alternating_replay)
    elif args.resume_adaptive_r3:
        resume_adaptive_r3(seed, qa, sessions, m0, embed, OUT)
    else:
        run_arm(seed, "evolvemem", shared, qa, sessions, m0, embed, OUT)
        run_arm(seed, "adaptive", shared, qa, sessions, m0, embed, OUT)
    save(OUT / f"seed_{seed}" / "completed.json", {"status":"completed", "seed":seed})

if __name__ == "__main__": main()
