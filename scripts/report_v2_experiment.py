#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
from collections import Counter, defaultdict

def summarize(run: Path):
    out = {"run": str(run), "rounds": []}
    for p in sorted(run.glob("round_[0-9].json")):
        d=json.loads(p.read_text()); out["rounds"].append({"round":d.get("round"),"f1":d.get("f1"),"cat_f1":d.get("cat_f1"),"improvements":d.get("improvements",[])})
    trace=run/"cluster_decisions.jsonl"
    by_round=defaultdict(Counter); clusters=defaultdict(Counter)
    if trace.exists():
        for line in trace.read_text().splitlines():
            if not line.strip(): continue
            d=json.loads(line); r=d.get("round_id")
            if d.get("event")=="routing_selection":
                by_round[r][d.get("assignment_type","unknown")]+=1
                clusters[(r,d.get("cluster_id"))][d.get("selected_action_id","")]+=1
    out["routing_by_round"]={str(r):dict(c) for r,c in sorted(by_round.items())}
    out["cluster_actions_by_round"]={f"{r}:{c}":dict(v) for (r,c),v in sorted(clusters.items(), key=str)}
    for name in ("api_cache_summary.json","cluster_summary.json"):
        p=run/name
        if p.exists(): out[name]=json.loads(p.read_text())
    print(json.dumps(out,indent=2,ensure_ascii=False))
    (run/"experiment_report.json").write_text(json.dumps(out,indent=2,ensure_ascii=False))

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("run",type=Path); summarize(ap.parse_args().run)
