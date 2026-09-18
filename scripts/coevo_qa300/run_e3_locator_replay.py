#!/usr/bin/env python3
"""E3 transcript-level locator replay using only frozen E2 artifacts."""
from __future__ import annotations
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/coevo_qa300"))
import run_e2_offline_audit as e2

E2 = ROOT / "experiments/coevo_qa300/e2_offline_locator_extractor_20260912"
OUT = ROOT / "experiments/coevo_qa300/e3_locator_replay_20260912"

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

def candidates(row, qmap, turns):
    q = qmap[row["qid"]]["question"]
    sample = qmap[row["qid"]]["sample_id"]
    docs = [(sid, " ".join(texts)) for sid, texts in turns.items() if sid.startswith(sample + "::")]
    ranked = e2.bm25_rank(q, docs)
    selected = row["selected_sessions"][:2]
    unseen = [sid for sid in ranked if sid not in selected]
    return {
        "llm2": selected,
        "transcript2": ranked[:2],
        "transcript4": ranked[:4],
        "llm2_plus_transcript1": selected + unseen[:1],
        "llm2_plus_transcript2": selected + unseen[:2],
    }

def main():
    qmap, turns = e2.build_gold()
    historical = e2.rows(E2 / "historical_events.jsonl")
    staged = e2.rows(E2 / "staged_residual16_events.jsonl")
    all_rows = historical + staged
    summary = {}
    for name, rows in [("historical", historical), ("staged_residual16", staged)]:
        events = []
        for row in rows:
            gold = set(row["gold_sessions"])
            cs = candidates(row, qmap, turns)
            events.append({
                "seed": row["seed"], "round": row["round"], "qid": row["qid"],
                "gold_sessions": sorted(gold),
                **{f"{k}_hit": bool(set(v) & gold) for k, v in cs.items()},
                **{f"{k}_session_recall": len(set(v) & gold) / len(gold) for k, v in cs.items()},
            })
        keys = ["llm2", "transcript2", "transcript4", "llm2_plus_transcript1", "llm2_plus_transcript2"]
        rates = {f"{k}_hit": sum(x[f"{k}_hit"] for x in events) / len(events) for k in keys}
        recalls = {f"{k}_macro_session_recall": sum(x[f"{k}_session_recall"] for x in events) / len(events) for k in keys}
        summary[name] = {"n": len(events), "query_hit_rates": rates, "macro_session_recall": recalls}
        e2.write_rows(OUT / f"{name}_events.jsonl", events)
    hist = summary["historical"]["query_hit_rates"]
    staged_events = e2.rows(OUT / "staged_residual16_events.jsonl")
    # Re-read replay events for exact gate counts.
    replay_staged = e2.rows(OUT / "staged_residual16_events.jsonl")
    misses = [x for x in replay_staged if not x["llm2_hit"]]
    rec = sum(x["llm2_plus_transcript2_hit"] for x in misses)
    gain = hist["llm2_plus_transcript2_hit"] - hist["llm2_hit"]
    report = {
        "status": "exploratory_replay_completed", "provider_calls": 0, "answer_calls": 0,
        "historical": summary["historical"], "staged_residual16": summary["staged_residual16"],
        "gates": {
            "staged_misses_recovered_at_least_4_of_8": rec >= 4,
            "historical_query_hit_gain_at_least_5pp": gain >= .05,
        },
        "gate_values": {"staged_misses_recovered": rec, "historical_query_hit_gain": gain},
        "decision": "authorize_answer_evaluated_E3" if rec >= 4 and gain >= .05 else "do_not_advance",
        "interpretation": "Exploratory replay only; transcript candidate was observed in E2 before this preregistration.",
    }
    save(OUT / "REPORT.json", report)
    (OUT / "REPORT.md").write_text(
        "# E3 transcript-level locator replay\n\n"
        "Exploratory offline replay; zero provider/answer calls.\n\n"
        f"Historical query Hit gain (LLM2 → LLM2+transcript2): {gain*100:.2f}pp.\n\n"
        f"Staged locator misses recovered: {rec}/8.\n\n"
        f"Decision: **{report['decision']}**.\n\n"
        "This does not claim answer F1 or semantic extraction quality.\n"
    )
    save(OUT / "completed.json", {"status": report["status"], "provider_calls": 0, "answer_calls": 0})

if __name__ == "__main__":
    main()
