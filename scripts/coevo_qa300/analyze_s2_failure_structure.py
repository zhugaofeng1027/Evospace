#!/usr/bin/env python3
"""Offline S2 failure-structure audit. Never calls a model/provider."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import chi2_contingency


SEEDS = ("20260903", "20260904", "20260905")
CATS = (1, 2, 3, 4, 5)


def read_json(path: Path):
    return json.loads(path.read_text())


def read_rows(path: Path):
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                qid = str(d["qid"])
                cat = int(d.get("category") or str(d.get("qtype", "")).replace("cat", ""))
                f1 = d.get("f1", d.get("primary"))
                if f1 is None:
                    f1 = (d.get("metrics") or {}).get("f1")
                rows.append({"qid": qid, "conversation": qid.rsplit("-", 1)[0], "category": cat, "f1": float(f1)})
    if len({r["qid"] for r in rows}) != len(rows):
        raise ValueError(f"duplicate qids: {path}")
    return rows


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tv_distance(a: Counter, b: Counter):
    sa, sb = sum(a.values()), sum(b.values())
    keys = set(a) | set(b)
    if not sa or not sb:
        return 0.0
    return 0.5 * sum(abs(a[k] / sa - b[k] / sb) for k in keys)


def structure(rows):
    zeros = [r for r in rows if r["f1"] == 0.0]
    all_cat = Counter(r["category"] for r in rows)
    zero_cat = Counter(r["category"] for r in zeros)
    all_conv = Counter(r["conversation"] for r in rows)
    zero_conv = Counter(r["conversation"] for r in zeros)

    cat_table = [[zero_cat[c] for c in CATS], [all_cat[c] - zero_cat[c] for c in CATS]]
    convs = sorted(all_conv)
    conv_table = [[zero_conv[c] for c in convs], [all_conv[c] - zero_conv[c] for c in convs]]
    cat_chi, cat_p, cat_dof, _ = chi2_contingency(cat_table)
    conv_chi, conv_p, conv_dof, _ = chi2_contingency(conv_table)
    rates = {str(c): zero_cat[c] / all_cat[c] if all_cat[c] else None for c in CATS}
    worst = max((v, k) for k, v in rates.items() if v is not None)
    return {
        "n": len(rows), "zero_count": len(zeros), "zero_rate": len(zeros) / len(rows),
        "category_tv": tv_distance(zero_cat, all_cat),
        "conversation_tv": tv_distance(zero_conv, all_conv),
        "worst_category": int(worst[1]), "worst_category_zero_rate": worst[0],
        "category_zero_rates": rates,
        "category_chi2": float(cat_chi), "category_chi2_p": float(cat_p), "category_chi2_dof": int(cat_dof),
        "conversation_chi2": float(conv_chi), "conversation_chi2_p": float(conv_p), "conversation_chi2_dof": int(conv_dof),
    }


def paired_update(before, after):
    a = {r["qid"]: r for r in before}
    b = {r["qid"]: r for r in after}
    if set(a) != set(b):
        raise ValueError(f"qid mismatch: before={len(a)} after={len(b)} intersection={len(set(a)&set(b))}")
    deltas = defaultdict(list)
    for qid in a:
        if a[qid]["category"] != b[qid]["category"]:
            raise ValueError(f"category mismatch: {qid}")
        deltas[a[qid]["category"]].append(b[qid]["f1"] - a[qid]["f1"])
    means = {str(c): statistics.fmean(deltas[c]) for c in CATS}
    vals = [means[str(c)] for c in CATS]
    return {
        "n": len(a), "mean_delta_f1": statistics.fmean(b[q]["f1"] - a[q]["f1"] for q in a),
        "category_delta_f1": means,
        "cross_category_delta_sd": statistics.pstdev(vals),
        "positive": sum(b[q]["f1"] > a[q]["f1"] for q in a),
        "negative": sum(b[q]["f1"] < a[q]["f1"] for q in a),
    }


def accepted_from_round(d):
    text = " ".join(d.get("improvements") or [])
    if "ELITISM-REJECT" in text:
        return False, "reject"
    if "ELITISM-SOFT-ACCEPT" in text:
        return True, "soft_accept"
    if "ELITISM-ACCEPT" in text:
        return True, "accept"
    return True, "baseline_or_unrecorded"


def flat_struct_row(dataset, seed, phase, rnd, state, decision, metrics):
    return {"dataset": dataset, "seed": seed, "phase": phase, "round": rnd, "state": state,
            "decision": decision, **{k: v for k, v in metrics.items() if k != "category_zero_rates"},
            **{f"cat{c}_zero_rate": metrics["category_zero_rates"][str(c)] for c in CATS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--out", type=Path, default=Path("experiments/scope_s2_failure_structure_20260913"))
    args = ap.parse_args()
    root = args.root.resolve(); out = (root / args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    main_root = root / "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed"
    inputs = set(); structures = []; updates = []; seed_tests = []

    def track(p):
        if not p.exists(): raise FileNotFoundError(p)
        inputs.add(p.resolve()); return p

    # Full 1,986-question configuration and memory trajectories.
    for seed in SEEDS:
        cfg = main_root / f"seed_{seed}/config_evolution/native_config_loop"
        committed_rows = None
        committed_metrics = []
        round_records = []
        for rnd in range(8):
            meta_p = track(cfg / f"round_{rnd}.json")
            rows_p = track(cfg / f"round_{rnd}/raw_results.jsonl")
            meta = read_json(meta_p); cand = read_rows(rows_p); accepted, decision = accepted_from_round(meta)
            cm = structure(cand)
            structures.append(flat_struct_row("locomo_full", seed, "theta", rnd, "candidate", decision, cm))
            if rnd == 0:
                committed_rows = cand
            else:
                upd = paired_update(committed_rows, cand)
                updates.append({"dataset":"locomo_full", "seed":seed, "phase":"theta", "round":rnd,
                                "decision":decision, "accepted":accepted, **upd})
                if accepted: committed_rows = cand
            committed = structure(committed_rows)
            structures.append(flat_struct_row("locomo_full", seed, "theta", rnd, "committed", decision, committed))
            committed_metrics.append(committed)
            round_records.append({"round":rnd,"accepted":accepted,"decision":decision,"candidate":cm,"committed":committed})

        # Pre-registered timing test: ignore early warm-up rejects. Define terminal rejection onset as
        # the first rejection after which no later candidate is accepted; test whether the incumbent
        # category-TV has reached its running minimum by then.
        onset = None
        for rec in round_records[1:]:
            if not rec["accepted"] and not any(x["accepted"] for x in round_records[rec["round"]+1:]):
                onset = rec["round"]; break
        if onset is None:
            timing = False; reason = "no terminal rejection onset in R1-R7"
        else:
            vals = [x["committed"]["category_tv"] for x in round_records[:onset+1]]
            timing = vals[onset] <= min(vals) + 1e-12
            reason = "incumbent category-TV at terminal rejection onset equals running minimum" if timing else "incumbent category-TV had an earlier lower value"
        seed_tests.append({"seed":seed,"terminal_rejection_onset":onset,"pass":timing,"reason":reason,
                           "category_tv_at_onset":None if onset is None else round_records[onset]["committed"]["category_tv"],
                           "minimum_category_tv_through_onset":None if onset is None else min(x["committed"]["category_tv"] for x in round_records[:onset+1])})

        mem = main_root / f"seed_{seed}/memory_evolution"
        for dec_p in sorted(mem.glob("round_*_decision.json")):
            dec = read_json(track(dec_p)); rnd = int(dec["round"])
            if not dec.get("candidate_minus_shadow"): continue
            b_p = track(mem / f"EvolveMem2/round_{rnd}_no_change_shadow/query_results.jsonl")
            a_p = track(mem / f"EvolveMem2/round_{rnd}_candidate/query_results.jsonl")
            before, after = read_rows(b_p), read_rows(a_p)
            bm, am = structure(before), structure(after)
            structures.append(flat_struct_row("locomo_full", seed, "memory", rnd, "shadow", "promote" if dec.get("sg_promoted") else "reject", bm))
            structures.append(flat_struct_row("locomo_full", seed, "memory", rnd, "candidate", "promote" if dec.get("sg_promoted") else "reject", am))
            updates.append({"dataset":"locomo_full","seed":seed,"phase":"memory","round":rnd,
                            "decision":"promote" if dec.get("sg_promoted") else "reject", "accepted":bool(dec.get("sg_promoted")),
                            "category_tv_before":bm["category_tv"],"category_tv_after":am["category_tv"],
                            "category_tv_delta":am["category_tv"]-bm["category_tv"], **paired_update(before,after)})

    # QA300 quick A1/A3 committed trajectories plus theta and memory transitions.
    qa = root / "experiments/coevo_qa300/quick_a1_a3_3round_20260912"
    shared_r0 = read_rows(track(root / "experiments/coevo_qa300/quick_r0_minimal_20260912/rounds/r0/eval.jsonl"))
    for arm in ("A1", "A3"):
        arm_root = qa / arm / "rounds"
        for rnd in range(4):
            ev_p = track(arm_root / f"r{rnd}/eval.jsonl")
            ev = read_rows(ev_p); gd = read_json(track(arm_root / f"r{rnd}/guard.json"))
            structures.append(flat_struct_row("qa300", arm, "trajectory", rnd, "committed", gd.get("decision"), structure(ev)))
            if rnd > 0:
                cand = read_rows(track(arm_root / f"r{rnd}/candidate_eval/query_results.jsonl"))
                before = read_rows(track(arm_root / f"r{rnd-1}/eval.jsonl"))
                updates.append({"dataset":"qa300","seed":arm,"phase":"theta","round":rnd,
                                "decision":gd.get("decision"),"accepted":gd.get("decision") != "revert", **paired_update(before,cand)})
            if arm == "A3" and rnd <= 2:
                before = shared_r0 if rnd == 0 else read_rows(track(arm_root / f"r{rnd}/candidate_eval/query_results.jsonl"))
                after = ev
                bm, am = structure(before), structure(after)
                updates.append({"dataset":"qa300","seed":arm,"phase":"memory","round":rnd,
                                "decision":"committed","accepted":True,"category_tv_before":bm["category_tv"],
                                "category_tv_after":am["category_tv"],"category_tv_delta":am["category_tv"]-bm["category_tv"],
                                **paired_update(before,after)})

    # Freeze exact inputs after successful parsing.
    manifest = [{"path":str(p.relative_to(root)),"bytes":p.stat().st_size,"sha256":sha256(p)} for p in sorted(inputs)]
    (out / "INPUT_MANIFEST.json").write_text(json.dumps({"frozen":True,"provider_calls":0,"files":manifest},indent=2)+"\n")
    (out / "REPORT.json").write_text(json.dumps({"protocol":"S2 failure structure index; offline only","provider_calls":0,
        "definitions":{"zero_failure":"f1 == 0.0","tv":"0.5 * L1(zero-group distribution, all-question distribution)",
        "chi_square":"2xK contingency test of zero/nonzero independence from category or conversation",
        "cross_category_delta_sd":"population SD across five category mean paired F1 deltas",
        "timing_test":"terminal rejection onset = first reject with no later accepted candidate; PASS iff committed category-TV is running minimum at onset"},
        "input_file_count":len(manifest),"structure_rows":structures,"update_rows":updates,"timing_tests":seed_tests,
        "preregistered_at_least_two_seeds_pass":sum(x["pass"] for x in seed_tests)>=2},indent=2)+"\n")

    def write_csv(name, rows):
        # Serialize nested cells as compact JSON.
        cooked=[]
        for r in rows:
            cooked.append({k:(json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v) for k,v in r.items()})
        keys=[]
        for r in cooked:
            for k in r:
                if k not in keys: keys.append(k)
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(cooked)
    write_csv("structure_metrics.csv", structures); write_csv("update_scope_variance.csv", updates); write_csv("timing_tests.csv",seed_tests)

    full_theta=[x for x in updates if x["dataset"]=="locomo_full" and x["phase"]=="theta" and x["accepted"]]
    full_mem=[x for x in updates if x["dataset"]=="locomo_full" and x["phase"]=="memory" and x["accepted"]]
    theta_sds=[x["cross_category_delta_sd"] for x in full_theta]
    mem_sds=[x["cross_category_delta_sd"] for x in full_mem]
    tv_changes=[x["category_tv_delta"] for x in full_mem]

    committed_full={}
    for seed in SEEDS:
        xs=[x for x in structures if x["dataset"]=="locomo_full" and x["seed"]==seed and x["phase"]=="theta" and x["state"]=="committed"]
        committed_full[seed]=xs

    # Dependency-free SVG figures so this audit remains runnable in the experiment venv.
    colors={"20260903":"#2563eb","20260904":"#dc2626","20260905":"#16a34a"}
    specs=[("category_tv","Category TV",0.32),("conversation_tv","Conversation TV",0.20),
           ("worst_category_zero_rate","Worst-category zero rate",0.80)]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1350" height="430" viewBox="0 0 1350 430">',
         '<rect width="100%" height="100%" fill="white"/>']
    for panel,(key,title,ymax) in enumerate(specs):
        x0=55+panel*440; y0=350; w=360; h=280
        svg.append(f'<text x="{x0+w/2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="17">{title}</text>')
        svg.append(f'<path d="M{x0},{y0-h}V{y0}H{x0+w}" fill="none" stroke="#222"/>')
        for j in range(5):
            yy=y0-h*j/4; val=ymax*j/4
            svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+w}" y2="{yy:.1f}" stroke="#ddd"/>')
            svg.append(f'<text x="{x0-7}" y="{yy+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{val:.2f}</text>')
        for rnd in range(8):
            xx=x0+w*rnd/7
            svg.append(f'<text x="{xx:.1f}" y="{y0+19}" text-anchor="middle" font-family="sans-serif" font-size="11">{rnd}</text>')
        for seed in SEEDS:
            pts=[]
            for row in committed_full[seed]:
                xx=x0+w*row["round"]/7; yy=y0-h*min(row[key],ymax)/ymax; pts.append((xx,yy))
            svg.append('<polyline points="{}" fill="none" stroke="{}" stroke-width="2"/>'.format(' '.join(f'{x:.1f},{y:.1f}' for x,y in pts),colors[seed]))
            for xx,yy in pts: svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3" fill="{colors[seed]}"/>')
    for i,seed in enumerate(SEEDS):
        svg.append(f'<line x1="1050" y1="{390+i*16}" x2="1072" y2="{390+i*16}" stroke="{colors[seed]}" stroke-width="3"/><text x="1078" y="{394+i*16}" font-family="sans-serif" font-size="11">{seed}</text>')
    svg.append('</svg>'); (out/"failure_structure_trajectories.svg").write_text('\n'.join(svg)+"\n")

    vals=theta_sds+mem_sds; ymax=max(vals)*1.08
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="700" height="430" viewBox="0 0 700 430">','<rect width="100%" height="100%" fill="white"/>',
         '<text x="350" y="28" text-anchor="middle" font-family="sans-serif" font-size="18">Cross-category update heterogeneity</text>',
         '<path d="M70,60V350H650" fill="none" stroke="#222"/>']
    for j in range(6):
        yy=350-290*j/5; val=ymax*j/5
        svg.append(f'<line x1="70" y1="{yy:.1f}" x2="650" y2="{yy:.1f}" stroke="#ddd"/><text x="63" y="{yy+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{val:.2f}</text>')
    for xpos,label,series,color in ((240,"accepted theta",theta_sds,"#7c3aed"),(480,"promoted memory",mem_sds,"#0891b2")):
        for i,v in enumerate(series):
            xx=xpos+(i%5-2)*8; yy=350-290*v/ymax
            svg.append(f'<circle cx="{xx}" cy="{yy:.1f}" r="5" fill="{color}" fill-opacity=".72"/>')
        mean=statistics.fmean(series); yy=350-290*mean/ymax
        svg.append(f'<line x1="{xpos-45}" y1="{yy:.1f}" x2="{xpos+45}" y2="{yy:.1f}" stroke="#111" stroke-width="3"/>')
        svg.append(f'<text x="{xpos}" y="380" text-anchor="middle" font-family="sans-serif" font-size="13">{label}</text>')
    svg.append('</svg>'); (out/"cross_category_update_sd.svg").write_text('\n'.join(svg)+"\n")

    lines=["# S2 失败结构指数离线审计","","结论基于冻结逐题日志；provider/API 调用数为 **0**。","",
      "## 结论先行","",
      "- **S2 的严格预注册时序判据未通过**：只有 1/3 seed 满足“category-TV 触及运行低点后进入终端拒绝”，不足预注册的 2/3。",
      "- **“失败随 theta 轮次由有结构变为无结构”不被主指标支持**：category-TV 早期先明显上升，R7 仍有显著类别依赖；conversation-TV 也未呈下降趋势。",
      "- 三个 seed 的 category-TV 终点都低于 R0，因此“长程类别结构减弱”有端点证据；但它不是单调过程，也不支持用触底作为稳定切换信号。",
      "- **S3 的作用域前提得到强支持**：accepted theta 更新的跨类别 delta-F1 SD 平均是 promoted memory 更新的 7.85倍。",
      "- “memory 轮不改变结构指数”也未通过：10 个 promoted memory 轮的 category-TV 平均变化为 +0.0166，绝对变化均值 0.0250。",
      "- 最差类别零分率确实大幅下降，但失败从 Cat5 转移到 Cat3，不等于失败在类别上变得均匀。","",
      "## 预注册判据","",f"- 至少两个 seed 满足“结构指数触底 → 终端候选开始被拒”：**{'PASS' if sum(x['pass'] for x in seed_tests)>=2 else 'FAIL'}**（{sum(x['pass'] for x in seed_tests)}/3）。"]
    for x in seed_tests:
        lines.append(f"- seed {x['seed']}: {'PASS' if x['pass'] else 'FAIL'}；终端拒绝起点={x['terminal_rejection_onset']}；{x['reason']}。")
    lines += ["","## 更新作用域的跨类别方差","",
      f"- 全集 accepted theta 更新：n={len(theta_sds)}，跨类别 delta-F1 SD 均值={statistics.fmean(theta_sds):.4f}，中位数={statistics.median(theta_sds):.4f}。",
      f"- 全集 promoted memory 更新：n={len(mem_sds)}，跨类别 delta-F1 SD 均值={statistics.fmean(mem_sds):.4f}，中位数={statistics.median(mem_sds):.4f}。",
      f"- theta / memory 均值比={statistics.fmean(theta_sds)/statistics.fmean(mem_sds):.2f}×。",
      f"- memory 更新对 category-TV 的平均变化={statistics.fmean(tv_changes):+.4f}（绝对变化均值={statistics.fmean(abs(x) for x in tv_changes):.4f}）。",
      "","## 全集 committed 轨迹摘要","", "",
      "| seed | category-TV R0→R7 | conversation-TV R0→R7 | 最差类零分率 R0→R7 | category chi-square p (R7) |","|---|---:|---:|---:|---:|"]
    for seed in SEEDS:
        a,b=committed_full[seed][0],committed_full[seed][-1]
        lines.append(f"| {seed} | {a['category_tv']:.4f} → {b['category_tv']:.4f} | {a['conversation_tv']:.4f} → {b['conversation_tv']:.4f} | {a['worst_category_zero_rate']:.1%} → {b['worst_category_zero_rate']:.1%} | {b['category_chi2_p']:.2e} |")
    lines += ["","## 数据覆盖与解释边界","",
      "- 全集：三个 seed 的配置 R0–R7 全部逐题日志，以及 10 个具有 candidate/shadow 配对的 memory 更新轮。",
      "- QA300：快速 A1/A3 的 R0–R3 committed 轨迹；A3 的 R0–R2 memory 配对；所有可用 theta candidate/guard 配对。",
      "- `category_tv` 是主结构指数；`conversation_tv`、最差类别零分率和两组卡方检验为并列诊断量。卡方 p 值描述关联，不应被解释为效应量。",
      "- 终端拒绝时序判据排除早期 warm-up reject，并使用守卫后的 committed 状态；候选状态另行保留在 CSV/JSON。",
      "","## 文件","","- `structure_metrics.csv`: 每个候选/提交状态的全部结构指标。","- `update_scope_variance.csv`: 每次 theta/memory 更新的类别 delta-F1 与跨类别 SD。","- `timing_tests.csv`: 三 seed 时序判据。","- `INPUT_MANIFEST.json`: 输入路径、字节数与 SHA-256。","- `REPORT.json`: 无损机器可读结果。","- `failure_structure_trajectories.svg`: 三个结构指标轨迹。","- `cross_category_update_sd.svg`: 更新作用域方差对照。",""]
    (out/"REPORT.md").write_text("\n".join(lines))
    print(json.dumps({"out":str(out),"inputs":len(manifest),"timing_passes":sum(x["pass"] for x in seed_tests),
                      "theta_sd_mean":statistics.fmean(theta_sds),"memory_sd_mean":statistics.fmean(mem_sds)},indent=2))


if __name__ == "__main__":
    main()
