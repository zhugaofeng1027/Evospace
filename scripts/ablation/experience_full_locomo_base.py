#!/usr/bin/env python3
"""Portable full-LoCoMo RawExp runner.

The first two states are written under ``shared`` so later NoExp/FullExp arms
can fork the exact R1 checkpoint.  From R2 onward this executable runs only
RawExp: the manager sees the ordered, unaggregated transition episodes and no
arm/treatment label, gain estimate, blacklist, zero-hit veto, or stopping rule.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SOURCE_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = SOURCE_ROOT.parent
SCRIPTS = SOURCE_ROOT / "scripts"
sys.path[:0] = [str(SOURCE_ROOT), str(SCRIPTS)]

reference = None
memory_runtime = None
quick = None
summarize_usage = None


ROUNDS = 8
SEED = 20260916
MODEL = "Qwen/Qwen3.5-35B-A3B"
TEMPERATURE = 0.0
CONCURRENCY = 16
REPAIR_CAP = 150
THETA_CATEGORY_FLOOR = -0.05
MANAGER_FORBIDDEN = {
    "arm", "rawexp", "noexp", "fullexp", "treatment", "experience_mode",
    "experience_episode_count", "failure_layer", "gold_evidence",
    "evidence_ids", "gold_answer", "reference_answer", "retrieval_gap",
    "extraction_gap", "answer_gap", "rules", "estimates", "blacklist",
}


def load_runtime_modules() -> None:
    """Delay ML-stack imports so zero-provider preflight stays lightweight."""
    global reference, memory_runtime, quick, summarize_usage
    if reference is not None:
        return
    from live_runtime import diagnostics as reference_module
    import run_frozen_memory_mechanism_ablation as memory_runtime_module
    from live_runtime import phases as quick_module
    from live_runtime.components import summarize_usage as summarize_usage_function
    reference = reference_module
    memory_runtime = memory_runtime_module
    quick = quick_module
    summarize_usage = summarize_usage_function


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(value, ensure_ascii=False, default=str) + "\n" for value in values),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score(values: list[dict[str, Any]]) -> float:
    return statistics.fmean(float(value.get("f1", 0.0)) for value in values) if values else 0.0


def round_dir(output: Path, round_no: int) -> Path:
    parent = "shared" if round_no <= 1 else "RawExp"
    return output / parent / "rounds" / f"r{round_no}"


def eval_label(round_no: int, suffix: str) -> str:
    parent = "shared" if round_no <= 1 else "RawExp"
    return f"{parent}/rounds/r{round_no}/{suffix}"


def normalized_auc(trajectory: list[dict[str, Any]]) -> float:
    values = [float(item["f1"]) for item in trajectory]
    if len(values) < 2:
        return values[0] if values else 0.0
    return sum((left + right) / 2.0 for left, right in zip(values, values[1:])) / (len(values) - 1)


def endpoint_metadata(base_url: str, api_key: str) -> dict[str, Any]:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/models",
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "OpenAI/Python 3.8.0",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return {
        "base_url": base_url,
        "models": [str(item.get("id")) for item in payload.get("data", [])],
        "response_sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
    }


def validate_inputs(qa: list[dict[str, Any]], sessions: list[Any], memories: list[dict[str, Any]], *, full: bool) -> None:
    qids = [str((item.get("meta") or {}).get("qid") or "") for item in qa]
    session_ids = [str(item[0]) for item in sessions]
    if not qids or any(not value for value in qids) or len(qids) != len(set(qids)):
        raise RuntimeError("canonical QA contains empty or duplicate qids")
    if len(session_ids) != len(set(session_ids)):
        raise RuntimeError("canonical sessions contain duplicate ids")
    if full and (len(qa), len(sessions), len(memories)) != (1986, 272, 5149):
        raise RuntimeError(
            f"unexpected frozen inputs qa={len(qa)} sessions={len(sessions)} memories={len(memories)}"
        )


def raw_experience_view(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    required = {
        "round", "action_class", "signature", "candidate_gain_pp",
        "committed_gain_pp", "guard_outcome", "hit_count", "cost",
    }
    result = copy.deepcopy(episodes)
    for episode in result:
        missing = required - set(episode)
        if missing:
            raise ValueError(f"raw episode missing fields: {sorted(missing)}")
    return result


def assert_manager_payload(payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, ensure_ascii=False).lower()
    for key in MANAGER_FORBIDDEN:
        if re.search(rf'"{re.escape(key.lower())}"\s*:', encoded):
            raise ValueError(f"forbidden manager payload key: {key}")


def parse_json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text.strip())
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("manager response is not a JSON object")
    return value


def manager_decision(
    ctx: Any,
    directory: Path,
    state: dict[str, Any],
    candidates: dict[str, dict[str, Any]],
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    saved = directory / "manager_decision.json"
    if saved.exists():
        return load(saved)["parsed"]
    candidate_view = [
        {
            "setting": action_class,
            "signature": candidate["signature"],
            "changed_keys": sorted(candidate.get("delta") or {}),
        }
        for action_class, candidate in candidates.items()
    ]
    payload = {
        "role": "scheduler for a self-evolving QA system",
        "task": (
            "Choose exactly one candidate. Never combine candidates. Use only the observable "
            "state, candidates, and chronological raw episodes. A stop recommendation is logged "
            "but will not stop this experiment."
        ),
        "state": state,
        "candidates": candidate_view,
        "experience": raw_experience_view(episodes),
        "output_schema": {
            "selected_setting": "theta_global|harness_category|memory_question",
            "expected_gain_pp": "number",
            "rationale": "string <= 80 words",
            "stop_recommended": "boolean",
        },
    }
    assert_manager_payload(payload)
    llm = ctx.api(directory / "manager" / "requests", 3, TEMPERATURE)
    raw = llm(
        [
            {"role": "system", "content": "Return exactly one valid JSON object. No markdown."},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        768,
        TEMPERATURE,
    )
    (directory / "manager_raw_response.txt").write_text(raw, encoding="utf-8")
    parsed = parse_json_object(raw)
    available = {item["setting"] for item in candidate_view}
    if parsed.get("selected_setting") not in available:
        raise ValueError(f"invalid manager selection: {parsed.get('selected_setting')!r}")
    if not isinstance(parsed.get("expected_gain_pp"), (int, float)):
        raise ValueError("manager expected_gain_pp must be numeric")
    if not isinstance(parsed.get("rationale"), str):
        raise ValueError("manager rationale must be a string")
    if not isinstance(parsed.get("stop_recommended"), bool):
        raise ValueError("manager stop_recommended must be boolean")
    save(saved, {"payload": payload, "parsed": parsed, "stop_field_executed": False})
    return parsed


def configure_runtime(args: argparse.Namespace, output: Path) -> None:
    global SEED, MODEL, CONCURRENCY, REPAIR_CAP, ROUNDS
    load_runtime_modules()
    SEED = int(args.seed)
    MODEL = str(args.model)
    CONCURRENCY = int(args.concurrency)
    REPAIR_CAP = int(args.repair_cap)
    ROUNDS = int(args.rounds)
    memory_runtime.KEY_FILE = Path(args.key_file)
    memory_runtime.MODEL = MODEL
    memory_runtime.SEED = SEED
    memory_runtime.OUT = output
    quick.OUT = output
    quick.SEED = SEED
    quick.MODEL = MODEL
    quick.REPAIR_CAP = REPAIR_CAP


def build_context(output: Path, embedder: Any, qa: list[dict[str, Any]], sessions: list[Any], memories: list[dict[str, Any]]) -> Any:
    ctx = quick.context_with_runtime(output, embedder, qa, sessions, memories)
    ctx.seed = SEED
    ctx.model = MODEL
    ctx.concurrency = CONCURRENCY
    return ctx


def diagnostic_proposal(
    ctx: Any,
    directory: Path,
    current: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    theta: dict[str, Any],
    structural_history: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    return reference.diagnostic_proposal(ctx, directory, current, memories, theta, structural_history)


def theta_candidate(
    ctx: Any,
    directory: Path,
    round_no: int,
    selected: str,
    candidate: dict[str, Any],
    memories: list[dict[str, Any]],
    qa: list[dict[str, Any]],
    before: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool, dict[str, Any]]:
    candidate_rows = quick.eval_phase(
        ctx,
        eval_label(round_no, f"{selected}/candidate_eval"),
        memories,
        qa,
        candidate["candidate_theta"],
        None,
    )
    gain_pp = 100.0 * (score(candidate_rows) - score(before))
    deltas = reference.category_delta(before, candidate_rows)
    targets = reference.target_categories(candidate["delta"])
    category_ok = min(deltas.values(), default=0.0) >= THETA_CATEGORY_FLOOR
    target_ok = all(deltas.get(category, 0.0) >= 0.0 for category in targets) if selected == "harness_category" else True
    accepted = gain_pp > 0.0 and category_ok
    guard = {
        "accepted": accepted,
        "candidate_gain_pp": gain_pp,
        "category_floor_pp": 100.0 * THETA_CATEGORY_FLOOR,
        "category_delta_pp": {key: 100.0 * value for key, value in deltas.items()},
        "category_guard_ok": category_ok,
        "target_category_guard_ok": target_ok,
        "target_category_guard_enforced": False,
    }
    return candidate_rows, accepted, guard


def memory_candidate(
    ctx: Any,
    directory: Path,
    round_no: int,
    memories: list[dict[str, Any]],
    qa: list[dict[str, Any]],
    before: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool, dict[str, Any]]:
    targets = quick.eligible_targets(qa, before)
    save(directory / "repair_targets.json", targets)
    repaired = quick.scoped_repair(ctx, directory, targets, memories)
    additions = repaired.get("new") or []
    candidate_memories = memories + additions
    candidate_rows = quick.eval_phase(
        ctx,
        eval_label(round_no, "memory_question/candidate_eval"),
        candidate_memories,
        qa,
        ctx.cfg,
        before,
    )
    old = {str(value["qid"]): value for value in before}
    improved = [
        str(value["qid"]) for value in candidate_rows
        if float(value.get("f1", 0.0)) > float(old[str(value["qid"])].get("f1", 0.0))
    ]
    harmed = [
        str(value["qid"]) for value in candidate_rows
        if float(value.get("f1", 0.0)) < float(old[str(value["qid"])].get("f1", 0.0))
    ]
    target_ids = {
        str(qid) for memory in additions for qid in (memory.get("target_qids") or [])
    }
    non_target_changes = []
    for value in candidate_rows:
        qid = str(value["qid"])
        if qid not in target_ids and (
            value.get("prediction") != old[qid].get("prediction")
            or float(value.get("f1", 0.0)) != float(old[qid].get("f1", 0.0))
        ):
            non_target_changes.append(qid)
    accepted = not harmed and not non_target_changes
    guard = {
        "accepted": accepted,
        "candidate_gain_pp": 100.0 * (score(candidate_rows) - score(before)),
        "target_count": len(targets),
        "processed_target_count": len(repaired.get("processed_targets") or []),
        "new_memory_count": len(additions),
        "improved_qids": improved,
        "harmed_qids": harmed,
        "non_target_changes": non_target_changes,
        "repair_attempts": int(repaired.get("attempts") or 0),
        "repair_cap": REPAIR_CAP,
    }
    return candidate_rows, candidate_memories, accepted, guard


def completed_round(output: Path, round_no: int) -> bool:
    directory = round_dir(output, round_no)
    return all((directory / name).exists() for name in (
        "eval.jsonl", "theta.json", "memory_snapshot.json", "summary.json", "episodes.json",
    ))


def load_checkpoint(output: Path, round_no: int) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    directory = round_dir(output, round_no)
    return (
        rows(directory / "eval.jsonl"),
        load(directory / "theta.json"),
        load(directory / "memory_snapshot.json"),
        load(directory / "episodes.json"),
    )


def write_checkpoint(
    output: Path,
    round_no: int,
    current: list[dict[str, Any]],
    theta: dict[str, Any],
    memories: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    directory = round_dir(output, round_no)
    write_rows(directory / "eval.jsonl", current)
    save(directory / "theta.json", theta)
    save(directory / "memory_snapshot.json", memories)
    save(directory / "episodes.json", episodes)
    save(directory / "summary.json", summary)
    save(directory / "completed.json", {"status": "completed", "round": round_no})


def run(args: argparse.Namespace) -> None:
    package = args.package_root.resolve()
    output = args.output.resolve()
    configure_runtime(args, output)
    qa_path = package / "inputs/locomo_qa.json"
    sessions_path = package / "inputs/locomo_sessions.json"
    memory_path = package / "memory/M0.json"
    data_path = package / "data/locomo10.json"
    qa_all = load(qa_path)
    sessions = load(sessions_path)
    memories_initial = load(memory_path)
    validate_inputs(qa_all, sessions, memories_initial, full=True)
    qa = qa_all[: args.max_qa] if args.max_qa else qa_all
    if args.max_qa and output.exists() and not args.resume:
        raise FileExistsError(f"smoke output already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / "run.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        api_key = os.environ.get("OPENAI_API_KEY", "")
        base_url = os.environ.get("OPENAI_API_BASE", "")
        if not api_key or not base_url:
            raise RuntimeError("OPENAI_API_KEY and OPENAI_API_BASE are required")
        endpoint = endpoint_metadata(base_url, api_key)
        if MODEL not in endpoint["models"]:
            raise RuntimeError(f"served model mismatch: requested={MODEL}, served={endpoint['models']}")
        from sentence_transformers import SentenceTransformer
        from evolvemem.evolution import weak_initial_config

        embed_path = Path(args.embed).resolve()
        embedder = SentenceTransformer(str(embed_path), device="cpu")
        witness = embedder.encode(["witness", "witness"], normalize_embeddings=True)
        cosine = float((witness[0] * witness[1]).sum())
        if abs(cosine - 1.0) > 1e-5:
            raise RuntimeError(f"embedding witness failed: cosine={cosine}")
        ctx = build_context(output, embedder, qa, sessions, memories_initial)
        manifest_path = output / "run_manifest.json"
        manifest = {
            "protocol": "full_locomo_raw_experience_v1",
            "seed": SEED,
            "temperature": TEMPERATURE,
            "model": MODEL,
            "api_concurrency": CONCURRENCY,
            "rounds": ROUNDS,
            "repair_cap": REPAIR_CAP,
            "qa_count": len(qa),
            "full_input_qa_count": len(qa_all),
            "smoke": bool(args.max_qa),
            "answer_context_token_cap": None,
            "embedding": {"path": str(embed_path), "device": "cpu", "witness_cosine": cosine},
            "endpoint": endpoint,
            "input_sha256": {
                "raw_dataset": sha256(data_path),
                "qa": sha256(qa_path),
                "sessions": sha256(sessions_path),
                "M0": sha256(memory_path),
            },
            "code_sha256": {
                "runner": sha256(Path(__file__).resolve()),
                "evaluation": sha256(SCRIPTS / "live_runtime/evaluate.py"),
                "evaluation_context": sha256(SCRIPTS / "live_runtime/context.py"),
                "memory_runtime": sha256(SCRIPTS / "run_frozen_memory_mechanism_ablation.py"),
                "api_transport": sha256(SOURCE_ROOT / "evolvemem/api_cache.py"),
            },
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": importlib.metadata.version("torch"),
                "transformers": importlib.metadata.version("transformers"),
                "sentence_transformers": importlib.metadata.version("sentence-transformers"),
                "openai": importlib.metadata.version("openai"),
            },
            "qwen_synthetic_cache_anchor": False,
            "vllm_native_prefix_cache": True,
            "claim_boundary": (
                "single RawExp trajectory; full-pool adaptation is transductive and does not by itself "
                "estimate a RawExp treatment effect or held-out generalization"
            ),
        }
        if manifest_path.exists():
            previous = load(manifest_path)
            stable_keys = ("protocol", "seed", "model", "api_concurrency", "rounds", "repair_cap", "qa_count", "input_sha256")
            if any(previous.get(key) != manifest.get(key) for key in stable_keys):
                raise RuntimeError("resume manifest mismatch")
        else:
            save(manifest_path, manifest)

        latest = -1
        for round_no in range(ROUNDS):
            if completed_round(output, round_no):
                latest = round_no
            else:
                break
        trajectory: list[dict[str, Any]] = []
        structural_history: list[dict[str, Any]] = []
        for round_no in range(latest + 1):
            summary = load(round_dir(output, round_no) / "summary.json")
            trajectory.append(summary)
            if round_no:
                structural_history.append({
                    "round": round_no,
                    "proposal_keys": summary.get("proposal_keys") or [],
                    "selected_setting": summary.get("action"),
                })
        if latest >= 0:
            current, theta, memories, episodes = load_checkpoint(output, latest)
        else:
            theta = quick.asdict(weak_initial_config())
            memories = copy.deepcopy(memories_initial)
            episodes = []
            save(output / "status.json", {"status": "running", "round": 0, "stage": "baseline"})
            current = quick.eval_phase(ctx, eval_label(0, "baseline_eval"), memories, qa, theta, None)
            summary = {
                "round": 0,
                "phase": "shared_warmup",
                "action": "baseline",
                "f1": score(current),
                "memory_count": len(memories),
                "categories": reference.category_scores(current),
            }
            write_checkpoint(output, 0, current, theta, memories, episodes, summary)
            trajectory.append(summary)
            latest = 0

        for round_no in range(latest + 1, ROUNDS):
            directory = round_dir(output, round_no)
            directory.mkdir(parents=True, exist_ok=True)
            save(output / "status.json", {"status": "running", "round": round_no, "stage": "diagnosis"})
            proposal, proposal_delta = diagnostic_proposal(
                ctx, directory, current, memories, theta, structural_history
            )
            candidates = reference.split_delta(theta, proposal)
            candidates["memory_question"] = {
                "delta": {},
                "signature": f"scoped_memory_repair_r{round_no}",
                "candidate_theta": copy.deepcopy(theta),
            }
            state = reference.observable_state(current, round_no)
            state["proposal_keys"] = sorted(proposal_delta)
            state["candidate_classes"] = sorted(candidates)
            decision = manager_decision(ctx, directory, state, candidates, episodes)
            selected = str(decision["selected_setting"])
            chosen = candidates[selected]
            before = copy.deepcopy(current)
            before_score = score(before)
            before_memories = copy.deepcopy(memories)
            before_theta = copy.deepcopy(theta)
            if selected in {"theta_global", "harness_category"}:
                candidate_rows, accepted, guard = theta_candidate(
                    ctx, directory, round_no, selected, chosen, memories, qa, before
                )
                candidate_memories = memories
                candidate_theta = chosen["candidate_theta"]
            else:
                ctx.cfg = theta
                candidate_rows, candidate_memories, accepted, guard = memory_candidate(
                    ctx, directory, round_no, memories, qa, before
                )
                candidate_theta = theta
            candidate_gain_pp = 100.0 * (score(candidate_rows) - before_score)
            if accepted:
                current = candidate_rows
                memories = candidate_memories
                theta = copy.deepcopy(candidate_theta)
            else:
                current = before
                memories = before_memories
                theta = before_theta
            committed_gain_pp = 100.0 * (score(current) - before_score)
            usage = summarize_usage(directory)
            episode = {
                "round": round_no,
                "action_class": selected,
                "signature": chosen["signature"],
                "candidate_gain_pp": candidate_gain_pp,
                "committed_gain_pp": committed_gain_pp,
                "guard_outcome": guard,
                "hit_count": len(guard.get("improved_qids") or []),
                "cost": {
                    "provider_attempts": int(usage.get("attempts") or 0),
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "total_tokens": int(usage.get("total_tokens") or 0),
                },
            }
            episodes = episodes + [episode]
            structural_history.append({
                "round": round_no,
                "proposal_keys": sorted(proposal_delta),
                "selected_setting": selected,
            })
            summary = {
                "round": round_no,
                "phase": "shared_warmup" if round_no == 1 else "raw_experience",
                "action": selected,
                "signature": chosen["signature"],
                "proposal_keys": sorted(proposal_delta),
                "candidate_gain_pp": candidate_gain_pp,
                "committed_gain_pp": committed_gain_pp,
                "accepted": accepted,
                "manager": decision,
                "stop_recommended_ignored": bool(decision["stop_recommended"]),
                "f1": score(current),
                "memory_count": len(memories),
                "categories": reference.category_scores(current),
                "guard": guard,
                "cost": episode["cost"],
            }
            write_checkpoint(output, round_no, current, theta, memories, episodes, summary)
            trajectory.append(summary)
            save(output / "status.json", {
                "status": "running",
                "round": round_no,
                "stage": "round_complete",
                "f1": score(current),
            })
            print(
                f"R{round_no} setting={selected} candidate={candidate_gain_pp:+.3f}pp "
                f"committed={committed_gain_pp:+.3f}pp F1={100*score(current):.3f}% accepted={accepted}",
                flush=True,
            )

        final_rows = quick.eval_phase(
            ctx,
            "RawExp/final_frozen",
            memories,
            qa,
            theta,
            current,
        )
        write_rows(output / "RawExp/final_frozen/query_results.jsonl", final_rows)
        report = {
            "status": "completed",
            "protocol": "full_locomo_raw_experience_v1",
            "seed": SEED,
            "model": MODEL,
            "qa_count": len(qa),
            "trajectory": trajectory,
            "normalized_r0_r7_auc": normalized_auc(trajectory),
            "r0_f1": trajectory[0]["f1"],
            "r7_f1": trajectory[-1]["f1"],
            "r0_r7_gain_pp": 100.0 * (trajectory[-1]["f1"] - trajectory[0]["f1"]),
            "final_frozen_f1": score(final_rows),
            "usage": summarize_usage(output),
            "claim_boundary": manifest["claim_boundary"],
        }
        save(output / "REPORT.json", report)
        save(output / "completed.json", {"status": "completed", "report_sha256": sha256(output / "REPORT.json")})
        save(output / "status.json", {"status": "completed", "round": ROUNDS - 1, "f1": score(final_rows)})


def preflight(args: argparse.Namespace) -> None:
    package = args.package_root.resolve()
    qa = load(package / "inputs/locomo_qa.json")
    sessions = load(package / "inputs/locomo_sessions.json")
    memories = load(package / "memory/M0.json")
    validate_inputs(qa, sessions, memories, full=True)
    sample_episode = {
        "round": 1,
        "action_class": "memory_question",
        "signature": "scoped_memory_repair_r1",
        "candidate_gain_pp": 1.0,
        "committed_gain_pp": 0.0,
        "guard_outcome": {"accepted": False},
        "hit_count": 1,
        "cost": {"provider_attempts": 3},
    }
    payload = {
        "state": {"round": 2},
        "candidates": [{"setting": "memory_question"}],
        "experience": raw_experience_view([sample_episode]),
    }
    assert_manager_payload(payload)
    print(json.dumps({
        "status": "PREFLIGHT_PASS",
        "qa": len(qa),
        "sessions": len(sessions),
        "memories": len(memories),
        "provider_calls": 0,
    }, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("command", choices=("preflight", "run"))
    result.add_argument("--package-root", type=Path, default=PACKAGE_ROOT)
    result.add_argument("--output", type=Path)
    result.add_argument("--embed", type=Path, default=Path(os.environ.get("EVOLVEMEM_EMBED", "model/embedding")))
    result.add_argument("--key-file", type=Path, default=Path("__env_only_key_file_does_not_exist__.yaml"))
    result.add_argument("--model", default=MODEL)
    result.add_argument("--seed", type=int, default=SEED)
    result.add_argument("--concurrency", type=int, default=CONCURRENCY)
    result.add_argument("--rounds", type=int, default=ROUNDS)
    result.add_argument("--repair-cap", type=int, default=REPAIR_CAP)
    result.add_argument("--max-qa", type=int)
    result.add_argument("--resume", action="store_true")
    return result


def main() -> None:
    # vLLM already performs native prefix caching.  The upstream Qwen helper's
    # synthetic cache anchor creates a second system message, which Qwen3.5's chat
    # template rejects.  Keep native prefix caching but do not inject that anchor.
    os.environ.setdefault("QWEN_EXPLICIT_CACHE_PAD", "0")
    args = parser().parse_args()
    if args.command == "preflight":
        preflight(args)
        return
    if args.output is None:
        raise ValueError("--output is required for run")
    if not 1 <= int(args.concurrency) <= 64:
        raise ValueError("--concurrency must be in [1, 64]")
    if not 2 <= int(args.rounds) <= 8:
        raise ValueError("--rounds must be in [2, 8]")
    if int(args.repair_cap) < 1:
        raise ValueError("--repair-cap must be positive")
    run(args)


if __name__ == "__main__":
    main()
