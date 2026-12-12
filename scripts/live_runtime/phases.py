"""Execute evaluation and scoped memory repair with the configured live runtime."""
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

OUT: Path  # Set by configure_runtime before building a context.
SEED = 20260910
MODEL = "qwen3.6-flash"

REPAIR_CAP = 150

def load(path: Path):
    return json.loads(path.read_text())

def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(tmp, path)

def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()

def qaresult(row: dict):
    from evolvemem.diagnosis import QAResult
    t = row.get("trajectory") or {}
    retrieved = ((t.get("retrieval") or {}).get("final_retrieved") or [])
    return QAResult(
        question=row["question"], prediction=row["prediction"],
        reference=row["reference"], f1=float(row["f1"]),
        category=int(row["category"]), qid=str(row["qid"]),
        qtype=str(row.get("qtype") or ""), metrics=dict(row.get("metrics") or {}),
        subcategory=tuple(row.get("subcategory") or ()),
        retrieved_count=len(retrieved),
        retrieved_sources=[str(x.get("source") or "") for x in retrieved],
        retrieved_memory_ids=[str(x.get("memory_id")) for x in retrieved],
        retrieved_ids_sha256=str(row.get("retrieved_ids_sha256") or ""),
        context_sha256=str(row.get("context_sha256") or ""), trajectory=t,
    )

def assign_memory_ids(memories: list[dict], prefix: str) -> list[dict]:
    result = []
    for i, memory in enumerate(memories):
        m = dict(memory)
        m.setdefault("memory_id", prefix + "-" + digest([m.get("session_id"), m.get("content"), i])[:20])
        result.append(m)
    return result

def eligible_targets(qa: list[dict], eval_rows: list[dict]) -> list[dict]:
    by_qid = {v["qid"]: float(v["f1"]) for v in eval_rows}
    return [
        {"qid": q["meta"]["qid"], "question": q["question"], "conversation_id": q["_sample_id"]}
        for q in qa if int(q.get("category", 0)) != 5 and by_qid[q["meta"]["qid"]] == 0.0
    ]


def scoped_repair(ctx, round_dir: Path, targets: list[dict], memories: list[dict]) -> dict:
    from evolvemem.extractor import ExtractionConfig, MemoryExtractor
    from evolvemem.self_guided_targeting import build_session_catalog, locate_sessions
    from .components import summarize_usage

    d = round_dir / "repair"
    done = d / "completed.json"
    if done.exists():
        return load(done)
    session_map = {s[0]: s for s in ctx.sessions}
    existing = {" ".join(str(m.get("content", "")).lower().split()) for m in memories}
    new, processed, task_count = [], [], 0
    random.Random(SEED + int(round_dir.name[1:])).shuffle(targets)

    def spent():
        return int(summarize_usage(d).get("attempts", 0))

    stopped = False
    for target in targets:
        if spent() >= REPAIR_CAP:
            stopped = True
            break
        tid = digest(target)
        loc_path = d / "locations" / (tid + ".json")
        if loc_path.exists():
            selected = load(loc_path)["selected_session_ids"]
        else:
            catalog = build_session_catalog(memories, target["conversation_id"])
            llm = ctx.api(d / "locator" / tid, min(3, REPAIR_CAP - spent()), 0.0)
            loc = locate_sessions(
                llm_call=llm, qid=target["qid"], question=target["question"],
                session_catalog=catalog, top_k=2,
            )
            if not loc.get("raw_response"):
                raise RuntimeError("unresolved localization")
            selected = loc["selected_session_ids"]
            if any(not sid.startswith(target["conversation_id"] + "::") for sid in selected):
                raise RuntimeError("foreign localization")
            save(loc_path, loc)
        for sid in selected:
            if spent() >= REPAIR_CAP:
                stopped = True
                break
            key = digest([tid, sid])
            record = d / "tasks" / (key + ".json")
            if record.exists():
                result = load(record)
            else:
                llm = ctx.api(d / "extraction" / key, min(3, REPAIR_CAP - spent()), 0.0)
                extractor = MemoryExtractor(llm, ExtractionConfig(
                    max_retries=3, llm_max_tokens=4096, llm_temperature=0.0,
                    min_restatement_words=3,
                ))
                _, date, turns = session_map[sid]
                value = extractor.extract_targeted_evidence(
                    turns, sid, date,
                    targets=[{"qid": target["qid"], "question": target["question"], "evidence_ids": []}],
                )
                result = {"task": {"target": target, "session_id": sid},
                          "success": value.success, "error": value.error, "memories": value.memories}
                save(record, result)
            task_count += 1
            for memory in result["memories"]:
                if memory.get("session_id") != sid:
                    raise RuntimeError("source session mismatch")
                content = " ".join(str(memory.get("content", "")).lower().split())
                if content and content not in existing:
                    existing.add(content)
                    m = dict(memory)
                    m["target_qids"] = [target["qid"]]
                    m["repair_origin_target_qids"] = [target["qid"]]
                    m["coevo_scope"] = "per_question"
                    new.append(m)
        processed.append(target["qid"])
        print(f"A3 {round_dir.name}: repair {len(processed)}/{len(targets)} targets, calls={spent()}/{REPAIR_CAP}", flush=True)
        if stopped:
            break
    new = assign_memory_ids(new, "a3-" + round_dir.name)
    result = {"new": new, "processed_targets": processed, "target_count": len(targets),
              "task_count": task_count, "attempts": spent(), "cap": REPAIR_CAP,
              "budget_exhausted": stopped, "scope": "per_question",
              "usage": summarize_usage(d)}
    if result["attempts"] > REPAIR_CAP:
        raise RuntimeError("repair cap exceeded")
    save(done, result)
    return result


def eval_phase(ctx, label: str, memories: list[dict], qa: list[dict], theta: dict, baseline: list[dict] | None) -> list[dict]:
    from .evaluate import evaluate
    from .intent import FrozenIntentEngine
    ctx.cfg = theta
    ctx.cfg_id = ctx.m.shared.config_key(theta)
    # One frozen intent plan per qid and theta. In particular, the post-M
    # evaluation must reuse the candidate evaluation's plans so memory is the
    # only changed input dimension.
    if theta.get("enable_intent_planning") and FrozenIntentEngine.plan_config != theta:
        ctx.plans(qa, label + "/intent_planning")
    return evaluate(ctx, label, memories, qa, baseline=baseline)


def context_with_runtime(out: Path, embed, qa: list[dict], sessions: list, memories: list[dict]):
    import run_frozen_memory_mechanism_ablation as m
    from .context import Context, jr, write_rows as table_write_rows
    ctx = Context()
    ctx.out = out
    ctx.out.mkdir(parents=True, exist_ok=True)
    ctx.root_out = OUT
    ctx.m = m
    ctx.seed = SEED
    ctx.m0 = memories
    ctx.sessions = sessions
    ctx.embed = embed
    ctx.qa = qa
    ctx.repair_cap = REPAIR_CAP
    ctx.serialize = m.shared.serialize_result
    ctx.jr = jr
    ctx.write_rows = table_write_rows
    m.SEED = SEED
    ctx.base_url = m.key_config("identity", temperature=0.0)["base_url"]
    ctx.qid_directory = {conv: sorted(q["meta"]["qid"] for q in qa if q["_sample_id"] == conv)
                         for conv in {q["_sample_id"] for q in qa}}
    return ctx
