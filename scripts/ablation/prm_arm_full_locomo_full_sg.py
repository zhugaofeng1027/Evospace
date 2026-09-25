#!/usr/bin/env python3
"""Rerun selected full-LoCoMo arms with the complete cluster SG route.

The selected arms share one freshly evaluated R0 checkpoint.  R0 is the exact
``weak_initial_config`` (BM25-only, k=5, context budget=8).  For every later
round the diagnosis agent proposes one candidate for each action family that
the arm permits, and a manager LLM chooses exactly one family.  STOP is not a
manager action.  A candidate is committed iff its full-pool Token-F1 strictly
improves; otherwise configuration and memory are reverted.  Five consecutive
rejections stop an arm early, while ``rounds=8`` means R0 through R7.

The memory action calls ``sg_scoped_additions`` from the cluster package's
``run_frozen_memory_mechanism_ablation.py`` directly.  It targets every current
zero-F1 query (including category 5), locates two sessions per query, groups
targets by session, extracts in batches, and has no global repair-call cap.
The arms import the exact immutable shared R0 checkpoint from the previous
run and otherwise start over in a separate output directory.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("QWEN_EXPLICIT_CACHE_PAD", "0")

SOURCE_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = SOURCE_ROOT / "scripts"
sys.path[:0] = [
    str(SOURCE_ROOT),
    str(SCRIPTS),
    str(SCRIPTS / "ablation"),
    str(SCRIPTS / "coevo_qa300"),
]

ARMS: dict[str, tuple[str, ...]] = {
    "100": ("harness_category",),
    "010": ("theta_global",),
    "001": ("memory_question",),
    "101": ("harness_category", "memory_question"),
    "011": ("theta_global", "memory_question"),
    "110": ("harness_category", "theta_global"),
}
SETTING_TO_MECHANISM = {
    "harness_category": "harness",
    "theta_global": "retrieval",
    "memory_question": "memory",
}
DEFAULT_ARM_ORDER = ("101", "011")
MODEL = "Qwen/Qwen3.5-35B-A3B"
SEED = 20260919
TEMPERATURE = 0.0
ROUNDS = 8
MAX_CONSECUTIVE_NO_ACCEPT = 5
REPAIR_CAP = 150
CONCURRENCY = 8
SG_LOCATOR_CONCURRENCY = 8
SG_EXTRACTION_CONCURRENCY = 8
SG_EXTRACTION_BATCH_SIZE = 8

_base = None


def load_base():
    global _base
    if _base is not None:
        return _base
    path = Path(__file__).with_name("experience_full_locomo_base.py")
    if not path.exists():
        raise FileNotFoundError(
            f"qualified full-LoCoMo runtime base is missing: {path}"
        )
    spec = importlib.util.spec_from_file_location("experience_full_locomo_base", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import runtime base: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _base = module
    return module


def stable_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_rows(path: Path, values: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(value, ensure_ascii=False, default=str) + "\n"
            for value in values
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def score(values: list[dict[str, Any]]) -> float:
    return (
        statistics.fmean(float(value.get("f1", 0.0)) for value in values)
        if values
        else 0.0
    )


def parse_json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text.strip())
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("LLM response is not a JSON object")
    return value


def assert_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"unsupported arm {arm!r}; expected one of {sorted(ARMS)}")


def parse_arm_order(value: str) -> tuple[str, ...]:
    arms = tuple(item.strip() for item in value.split(",") if item.strip())
    if not arms:
        raise ValueError("--arms must select at least one arm")
    if len(set(arms)) != len(arms):
        raise ValueError(f"--arms contains duplicates: {value!r}")
    for arm in arms:
        assert_arm(arm)
    return arms


def frozen_state_letters(arm: str) -> tuple[str, ...]:
    assert_arm(arm)
    return {
        "100": ("R", "M"),
        "010": ("P", "M"),
        "001": ("P", "R"),
        "101": ("R",),
        "011": ("P",),
        "110": ("M",),
    }[arm]


def assert_r0_theta(theta: dict[str, Any]) -> None:
    expected = {
        "semantic_top_k": 0,
        "keyword_top_k": 5,
        "structured_top_k": 0,
        "max_context": 8,
        "enable_entity_swap": False,
        "fusion_mode": "keyword_only",
    }
    actual = {key: theta.get(key) for key in expected}
    if actual != expected:
        raise RuntimeError(f"R0 is not BM25-only k=5 Bctx=8: {actual}")


def allowed_config_fields(setting: str) -> frozenset[str]:
    from evolvemem.scaffold_actions import action_fields

    mechanism = SETTING_TO_MECHANISM[setting]
    fields = action_fields(mechanism)
    if setting == "theta_global":
        # This ablation's R route is (global, retrieval), never a category
        # override that happens to contain retrieval fields.
        fields = fields - {"per_category_overrides"}
    return fields


def mechanism_view(theta: dict[str, Any], setting: str) -> dict[str, Any]:
    fields = allowed_config_fields(setting)
    result: dict[str, Any] = {}
    for key in sorted(fields):
        if key not in theta:
            continue
        if key != "per_category_overrides":
            result[key] = copy.deepcopy(theta[key])
            continue
        nested_allowed = fields - {"per_category_overrides"}
        nested: dict[str, dict[str, Any]] = {}
        for category, values in (theta.get(key) or {}).items():
            if not isinstance(values, dict):
                continue
            filtered = {
                name: copy.deepcopy(value)
                for name, value in values.items()
                if name in nested_allowed
            }
            if filtered:
                nested[str(category)] = filtered
        result[key] = nested
    return result


def state_hashes(theta: dict[str, Any], memories: list[dict[str, Any]]) -> dict[str, str]:
    return {
        "P": stable_hash(mechanism_view(theta, "harness_category")),
        "R": stable_hash(mechanism_view(theta, "theta_global")),
        "M": stable_hash(memories),
    }


def assert_transition_isolated(
    selected: str,
    before_hashes: dict[str, str],
    after_hashes: dict[str, str],
    *,
    accepted: bool,
) -> None:
    selected_letter = {
        "harness_category": "P",
        "theta_global": "R",
        "memory_question": "M",
    }[selected]
    for letter in ("P", "R", "M"):
        if not accepted or letter != selected_letter:
            if before_hashes[letter] != after_hashes[letter]:
                raise RuntimeError(
                    f"cross-mechanism state leak: selected={selected} accepted={accepted} "
                    f"but {letter} changed"
                )


def next_no_accept(previous: int, accepted: bool) -> int:
    return 0 if accepted else previous + 1


def validate_manager_decision(
    decision: dict[str, Any], available: set[str]
) -> None:
    if decision.get("selected_setting") not in available:
        raise ValueError(
            f"invalid selected_setting={decision.get('selected_setting')!r}; "
            f"available={sorted(available)}"
        )
    if not isinstance(decision.get("expected_gain_pp"), (int, float)):
        raise ValueError("expected_gain_pp must be numeric")
    if not isinstance(decision.get("rationale"), str):
        raise ValueError("rationale must be a string")
    if "stop_recommended" in decision:
        raise ValueError("STOP is not an agent action in this protocol")


def manager_decision(
    ctx: Any,
    directory: Path,
    arm: str,
    state: dict[str, Any],
    candidates: dict[str, dict[str, Any]],
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    saved = directory / "manager_decision.json"
    if saved.exists():
        value = load(saved)["parsed"]
        validate_manager_decision(value, set(candidates))
        return value
    candidate_view = [
        {
            "setting": setting,
            "signature": candidate["signature"],
            "changed_keys": sorted(candidate.get("delta") or {}),
        }
        for setting, candidate in candidates.items()
    ]
    payload = {
        "role": "scheduler for a self-evolving QA system",
        "task": (
            "Choose exactly one available setting for this round. Never combine "
            "settings and never emit STOP. Use current observable state and prior "
            "accepted/reverted episodes to maximize the next strict Token-F1 gain."
        ),
        "arm": arm,
        "allowed_settings": list(ARMS[arm]),
        "state": state,
        "candidates": candidate_view,
        "experience": copy.deepcopy(episodes),
        "output_schema": {
            "selected_setting": "one exact value from allowed_settings",
            "expected_gain_pp": "number",
            "rationale": "string <= 80 words",
        },
    }
    llm = ctx.api(directory / "manager" / "requests", 3, TEMPERATURE)
    raw = llm(
        [
            {
                "role": "system",
                "content": "Return exactly one valid JSON object. No markdown.",
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        768,
        TEMPERATURE,
    )
    (directory / "manager_raw_response.txt").write_text(raw, encoding="utf-8")
    parsed = parse_json_object(raw)
    validate_manager_decision(parsed, set(candidates))
    save(saved, {"payload": payload, "parsed": parsed})
    return parsed


def diagnosis_report(
    ctx: Any,
    directory: Path,
    current: list[dict[str, Any]],
    memories: list[dict[str, Any]],
    theta: dict[str, Any],
    attempts: list[dict[str, Any]],
):
    from evolvemem.diagnosis import DiagnosisReport, MemoryDiagnostics

    path = directory / "diagnosis.json"
    if path.exists():
        saved = load(path)
        allowed = DiagnosisReport.__dataclass_fields__
        return DiagnosisReport(**{key: value for key, value in saved.items() if key in allowed})
    diagnostics = MemoryDiagnostics(
        ctx.api(directory / "diagnosis" / "requests", 10, TEMPERATURE)
    )
    report = diagnostics.diagnose(
        [load_base().quick.qaresult(value) for value in current],
        memories,
        benchmark_name="locomo",
        current_config=theta,
        attempt_history=attempts,
    )
    save(path, load_base().quick.asdict(report))
    return report


def _candidate_from_suggestions(
    report: Any,
    theta: dict[str, Any],
    setting: str,
    suggestions: dict[str, Any],
) -> dict[str, Any]:
    from evolvemem.diagnosis import MemoryDiagnostics
    from evolvemem.scaffold_actions import validate_action_patch

    allowed = allowed_config_fields(setting)
    filtered = {
        key: copy.deepcopy(value)
        for key, value in suggestions.items()
        if key in allowed
    }
    if not filtered:
        raise ValueError(f"no {setting} fields in route proposal")
    validate_action_patch(SETTING_TO_MECHANISM[setting], filtered)
    routed = copy.deepcopy(report)
    routed.parameter_suggestions = filtered
    routed.invoked_recipe = None
    candidate_theta = MemoryDiagnostics().suggest_config_update(
        routed,
        theta,
        benchmark="locomo",
        max_changes=2,
    )
    delta = {
        key: copy.deepcopy(value)
        for key, value in candidate_theta.items()
        if theta.get(key) != value
    }
    if not delta or not set(delta).issubset(allowed):
        raise ValueError(
            f"route proposal escaped {setting}: changed={sorted(delta)} "
            f"allowed={sorted(allowed)}"
        )
    validate_action_patch(SETTING_TO_MECHANISM[setting], delta)
    signature = f"{setting}:" + stable_hash(delta)[:20]
    return {
        "candidate_theta": candidate_theta,
        "delta": delta,
        "signature": signature,
    }


def route_candidate(
    ctx: Any,
    directory: Path,
    setting: str,
    report: Any,
    theta: dict[str, Any],
    attempts: list[dict[str, Any]],
) -> dict[str, Any]:
    saved = directory / f"{setting}_proposal.json"
    if saved.exists():
        value = load(saved)
        return _candidate_from_suggestions(
            report, theta, setting, value["parameter_suggestions"]
        )
    allowed = sorted(allowed_config_fields(setting))
    current = {key: copy.deepcopy(theta.get(key)) for key in allowed if key in theta}
    payload = {
        "role": "route-constrained action proposer",
        "task": (
            "Propose one concrete next-round action using only allowed_fields. "
            "Change one or at most two top-level fields, do not repeat an exact "
            "reverted action, and do not emit STOP or fields from another route."
        ),
        "setting": setting,
        "allowed_fields": allowed,
        "current_allowed_state": current,
        "diagnosis": report.summary(),
        "recent_attempts": attempts[-7:],
        "output_schema": {
            "parameter_suggestions": {"allowed_field": "new value"},
            "rationale": "string <= 80 words",
        },
    }
    last_error = None
    for attempt in (1, 2):
        request_payload = payload if attempt == 1 else {
            **payload,
            "repair_instruction": (
                f"The previous response was invalid: {last_error}. Return a non-empty "
                "proposal containing only allowed_fields and values different from current."
            ),
        }
        llm = ctx.api(
            directory / f"{setting}_proposal" / f"attempt_{attempt}",
            3,
            TEMPERATURE,
        )
        raw = llm(
            [
                {
                    "role": "system",
                    "content": "Return exactly one valid JSON object. No markdown.",
                },
                {
                    "role": "user",
                    "content": json.dumps(request_payload, ensure_ascii=False),
                },
            ],
            1024,
            TEMPERATURE,
        )
        (directory / f"{setting}_proposal_raw_{attempt}.txt").write_text(
            raw, encoding="utf-8"
        )
        try:
            parsed = parse_json_object(raw)
            suggestions = parsed.get("parameter_suggestions")
            if not isinstance(suggestions, dict):
                raise ValueError("parameter_suggestions must be an object")
            candidate = _candidate_from_suggestions(
                report, theta, setting, suggestions
            )
            save(
                saved,
                {
                    "parameter_suggestions": suggestions,
                    "rationale": parsed.get("rationale"),
                    "candidate": candidate,
                },
            )
            return candidate
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
    raise RuntimeError(f"unable to obtain valid {setting} proposal: {last_error}")


def build_candidates(
    ctx: Any,
    directory: Path,
    arm: str,
    report: Any,
    theta: dict[str, Any],
    attempts: list[dict[str, Any]],
    round_no: int,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for setting in ARMS[arm]:
        if setting == "memory_question":
            result[setting] = {
                "candidate_theta": copy.deepcopy(theta),
                "delta": {},
                "signature": f"memory_question:cluster_sg:r{round_no}",
            }
        else:
            result[setting] = route_candidate(
                ctx, directory, setting, report, theta, attempts
            )
    if set(result) != set(ARMS[arm]):
        raise RuntimeError(f"candidate set mismatch for arm {arm}: {sorted(result)}")
    return result


def evaluate_theta_candidate(
    ctx: Any,
    directory: Path,
    arm: str,
    round_no: int,
    selected: str,
    candidate: dict[str, Any],
    memories: list[dict[str, Any]],
    qa: list[dict[str, Any]],
    before: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], bool, dict[str, Any]]:
    runtime = load_base()
    candidate_rows = runtime.quick.eval_phase(
        ctx,
        f"arm_{arm}/rounds/r{round_no}/{selected}/candidate_eval",
        memories,
        qa,
        candidate["candidate_theta"],
        None,
    )
    gain_pp = 100.0 * (score(candidate_rows) - score(before))
    category_delta = runtime.reference.category_delta(before, candidate_rows)
    accepted = gain_pp > 0.0
    guard = {
        "rule": "strict_full_pool_token_f1_gain",
        "accepted": accepted,
        "candidate_gain_pp": gain_pp,
        "category_delta_pp": {
            key: 100.0 * value for key, value in category_delta.items()
        },
    }
    return (
        candidate_rows,
        memories,
        copy.deepcopy(candidate["candidate_theta"]),
        accepted,
        guard,
    )


def evaluate_memory_candidate(
    ctx: Any,
    directory: Path,
    arm: str,
    round_no: int,
    theta: dict[str, Any],
    memories: list[dict[str, Any]],
    qa: list[dict[str, Any]],
    before: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], bool, dict[str, Any]]:
    runtime = load_base()
    sg_arm = f"arm_{arm}"
    additions, target_qids = runtime.memory_runtime.sg_scoped_additions(
        arm=sg_arm,
        round_id=round_no,
        rows=before,
        memories=memories,
        sessions=ctx.sessions,
        locator_concurrency=int(ctx.sg_locator_concurrency),
        extraction_concurrency=int(ctx.sg_extraction_concurrency),
        batch_size=int(ctx.sg_extraction_batch_size),
    )
    sg_directory = runtime.memory_runtime.OUT / sg_arm / f"round_{round_no}_sg_scoped"
    sg_summary = load(sg_directory / "summary.json")
    saved_targets = rows(sg_directory / "targets.jsonl")
    observed_target_qids = {str(item["qid"]) for item in saved_targets}
    if observed_target_qids != set(target_qids):
        raise RuntimeError("full SG target checkpoint mismatch")
    expected_target_qids = {
        str(item["qid"]) for item in before if float(item.get("f1") or 0.0) == 0.0
    }
    if observed_target_qids != expected_target_qids:
        raise RuntimeError("full SG did not cover every current zero-F1 query")
    save(directory / "full_sg_binding.json", {
        "implementation": "run_frozen_memory_mechanism_ablation.sg_scoped_additions",
        "stage_directory": str(sg_directory),
        "target_qids_sha256": stable_hash(sorted(target_qids)),
        "summary": sg_summary,
    })
    candidate_memories = memories + additions
    candidate_rows = runtime.quick.eval_phase(
        ctx,
        f"arm_{arm}/rounds/r{round_no}/memory_question/candidate_eval",
        candidate_memories,
        qa,
        theta,
        before,
    )
    gain_pp = 100.0 * (score(candidate_rows) - score(before))
    accepted = gain_pp > 0.0
    old = {str(value["qid"]): value for value in before}
    improved = [
        str(value["qid"])
        for value in candidate_rows
        if float(value.get("f1", 0.0))
        > float(old[str(value["qid"])].get("f1", 0.0))
    ]
    harmed = [
        str(value["qid"])
        for value in candidate_rows
        if float(value.get("f1", 0.0))
        < float(old[str(value["qid"])].get("f1", 0.0))
    ]
    guard = {
        "rule": "strict_full_pool_token_f1_gain",
        "accepted": accepted,
        "candidate_gain_pp": gain_pp,
        "cluster_sg": True,
        "cluster_sg_route": "run_frozen_memory_mechanism_ablation.sg_scoped_additions",
        "global_repair_cap": None,
        "target_count": len(target_qids),
        "processed_target_count": len(target_qids),
        "category_5_target_count": sum(
            int(int(item.get("category") or 0) == 5) for item in saved_targets
        ),
        "locator_assignments": int(sg_summary["locator_assignments"]),
        "extraction_batches": int(sg_summary["extraction_batches"]),
        "new_memory_count": len(additions),
        "improved_qids": improved,
        "harmed_qids": harmed,
        "sg_usage": runtime.summarize_usage(sg_directory),
    }
    return candidate_rows, candidate_memories, copy.deepcopy(theta), accepted, guard


def round_complete(directory: Path) -> bool:
    return all(
        (directory / name).exists()
        for name in (
            "eval.jsonl",
            "theta.json",
            "memory_snapshot.json",
            "summary.json",
            "episodes.json",
            "completed.json",
        )
    )


def write_checkpoint(
    directory: Path,
    current: list[dict[str, Any]],
    theta: dict[str, Any],
    memories: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    write_rows(directory / "eval.jsonl", current)
    save(directory / "theta.json", theta)
    save(directory / "memory_snapshot.json", memories)
    save(directory / "episodes.json", episodes)
    save(directory / "summary.json", summary)
    save(directory / "completed.json", {"status": "completed", "round": summary["round"]})


def shared_r0_complete(directory: Path) -> bool:
    return round_complete(directory / "rounds/r0")


def import_shared_r0(
    output_root: Path,
    source: Path | None,
    memories_initial: list[dict[str, Any]],
) -> None:
    """Import one exact, complete R0 checkpoint before either arm starts."""
    if source is None:
        return
    source = source.resolve()
    destination = output_root / "shared_r0"
    if not shared_r0_complete(source):
        raise RuntimeError(f"shared R0 source is incomplete: {source}")
    source_round = source / "rounds/r0"
    source_hashes = {
        name: file_sha256(source_round / name)
        for name in (
            "eval.jsonl", "theta.json", "memory_snapshot.json", "episodes.json",
            "summary.json", "completed.json",
        )
    }
    source_memories = load(source_round / "memory_snapshot.json")
    if stable_hash(source_memories) != stable_hash(memories_initial):
        raise RuntimeError("shared R0 memory snapshot differs from canonical M0")
    if destination.exists():
        if not shared_r0_complete(destination):
            raise RuntimeError(f"existing shared R0 destination is incomplete: {destination}")
        destination_hashes = {
            name: file_sha256(destination / "rounds/r0" / name)
            for name in source_hashes
        }
        if destination_hashes != source_hashes:
            raise RuntimeError("existing shared R0 differs from requested source")
    else:
        output_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination)
    save(output_root / "shared_r0_import.json", {
        "source": str(source),
        "source_round_sha256": source_hashes,
        "canonical_m0_state_sha256": stable_hash(memories_initial),
    })


def ensure_shared_r0(
    ctx: Any,
    output_root: Path,
    qa: list[dict[str, Any]],
    memories_initial: list[dict[str, Any]],
    expected_percent: float | None,
    tolerance_pp: float,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    runtime = load_base()
    directory = output_root / "shared_r0"
    checkpoint = directory / "rounds/r0"
    from evolvemem.evolution import weak_initial_config

    theta = runtime.quick.asdict(weak_initial_config())
    assert_r0_theta(theta)
    if shared_r0_complete(directory):
        current = rows(checkpoint / "eval.jsonl")
        saved_theta = load(checkpoint / "theta.json")
        memories = load(checkpoint / "memory_snapshot.json")
        assert_r0_theta(saved_theta)
        if saved_theta != theta:
            raise RuntimeError("saved shared R0 theta differs from current weak config")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        ctx.out = directory
        save(directory / "status.json", {"status": "running", "round": 0})
        current = runtime.quick.eval_phase(
            ctx, "baseline_eval", memories_initial, qa, theta, None
        )
        memories = copy.deepcopy(memories_initial)
        summary = {
            "round": 0,
            "action": "baseline",
            "f1": score(current),
            "memory_count": len(memories),
            "state_hashes": state_hashes(theta, memories),
        }
        write_checkpoint(checkpoint, current, theta, memories, [], summary)
        save(directory / "status.json", {"status": "completed", **summary})
    if len(current) != len(qa) or len({str(row["qid"]) for row in current}) != len(qa):
        raise RuntimeError("shared R0 population mismatch")
    actual_percent = 100.0 * score(current)
    if expected_percent is not None and abs(actual_percent - expected_percent) > tolerance_pp:
        raise RuntimeError(
            f"R0 F1 mismatch: expected {expected_percent:.4f}% ± {tolerance_pp:.4f}pp, "
            f"observed {actual_percent:.4f}%"
        )
    return current, theta, memories


def arm_manifest(
    args: argparse.Namespace,
    arm: str,
    package: Path,
    shared_r0: Path,
) -> dict[str, Any]:
    runtime = load_base()
    return {
        "protocol": "full_locomo_prm_online_ablation_full_cluster_sg_v2",
        "arm": arm,
        "allowed_settings": list(ARMS[arm]),
        "seed": int(args.seed),
        "model": str(args.model),
        "temperature": 0.0,
        "reasoning": False,
        "rounds": int(args.rounds),
        "round_numbering": "R0 baseline; R1..R7 action evaluations",
        "max_consecutive_no_accept": int(args.max_consecutive_no_accept),
        "acceptance_rule": "candidate_full_pool_token_f1 > incumbent_full_pool_token_f1",
        "stop_is_manager_action": False,
        "memory_method": "complete cluster gold-free self-guided query-scoped targeted extraction",
        "memory_implementation": "run_frozen_memory_mechanism_ablation.sg_scoped_additions",
        "memory_global_repair_cap": None,
        "sg_locator_concurrency": int(args.sg_locator_concurrency),
        "sg_extraction_concurrency": int(args.sg_extraction_concurrency),
        "sg_extraction_batch_size": int(args.sg_extraction_batch_size),
        "qa_count": 1986 if args.max_qa is None else int(args.max_qa),
        "input_sha256": {
            "qa": runtime.sha256(package / "inputs/locomo_qa.json"),
            "sessions": runtime.sha256(package / "inputs/locomo_sessions.json"),
            "M0": runtime.sha256(package / "memory/M0.json"),
            "raw_dataset": runtime.sha256(package / "data/locomo10.json"),
            "shared_r0_eval": runtime.sha256(shared_r0 / "rounds/r0/eval.jsonl"),
        },
        "code_sha256": {
            "runner": runtime.sha256(Path(__file__).resolve()),
            "base_runner": runtime.sha256(Path(__file__).with_name("experience_full_locomo_base.py")),
            "evaluation": runtime.sha256(SCRIPTS / "table4_qa300/evaluate.py"),
            "scaffold_actions": runtime.sha256(SOURCE_ROOT / "evolvemem/scaffold_actions.py"),
            "cluster_sg": runtime.sha256(SCRIPTS / "run_frozen_memory_mechanism_ablation.py"),
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    }


def run_arm(
    args: argparse.Namespace,
    arm: str,
    output_root: Path,
    package: Path,
    embedder: Any,
    qa: list[dict[str, Any]],
    sessions: list[Any],
    r0_rows: list[dict[str, Any]],
    r0_theta: dict[str, Any],
    r0_memories: list[dict[str, Any]],
) -> dict[str, Any]:
    assert_arm(arm)
    runtime = load_base()
    arm_dir = output_root / f"arm_{arm}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = arm_dir / "run_manifest.json"
    manifest = arm_manifest(args, arm, package, output_root / "shared_r0")
    if manifest_path.exists():
        prior = load(manifest_path)
        stable = (
            "protocol",
            "arm",
            "allowed_settings",
            "seed",
            "model",
            "temperature",
            "reasoning",
            "rounds",
            "max_consecutive_no_accept",
            "acceptance_rule",
            "memory_method",
            "memory_implementation",
            "memory_global_repair_cap",
            "sg_locator_concurrency",
            "sg_extraction_concurrency",
            "sg_extraction_batch_size",
            "qa_count",
            "input_sha256",
            "code_sha256",
        )
        if any(prior.get(key) != manifest.get(key) for key in stable):
            raise RuntimeError(f"resume manifest mismatch for arm {arm}")
    else:
        save(manifest_path, manifest)

    ctx = runtime.build_context(
        arm_dir, embedder, qa, sessions, copy.deepcopy(r0_memories)
    )
    ctx.sg_locator_concurrency = int(args.sg_locator_concurrency)
    ctx.sg_extraction_concurrency = int(args.sg_extraction_concurrency)
    ctx.sg_extraction_batch_size = int(args.sg_extraction_batch_size)
    current = copy.deepcopy(r0_rows)
    theta = copy.deepcopy(r0_theta)
    memories = copy.deepcopy(r0_memories)
    episodes: list[dict[str, Any]] = []
    trajectory: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    consecutive_no_accept = 0

    r0_dir = arm_dir / "rounds/r0"
    if not round_complete(r0_dir):
        summary = {
            "round": 0,
            "action": "baseline",
            "f1": score(current),
            "memory_count": len(memories),
            "state_hashes": state_hashes(theta, memories),
            "consecutive_no_accept": 0,
        }
        write_checkpoint(r0_dir, current, theta, memories, episodes, summary)

    latest = 0
    for round_no in range(1, int(args.rounds)):
        directory = arm_dir / f"rounds/r{round_no}"
        if not round_complete(directory):
            break
        latest = round_no
        summary = load(directory / "summary.json")
        current = rows(directory / "eval.jsonl")
        theta = load(directory / "theta.json")
        memories = load(directory / "memory_snapshot.json")
        episodes = load(directory / "episodes.json")
        consecutive_no_accept = int(summary["consecutive_no_accept"])

    for round_no in range(0, latest + 1):
        summary = load(arm_dir / f"rounds/r{round_no}/summary.json")
        trajectory.append(summary)
        if round_no:
            attempts.append({
                "round": round_no,
                "diff": summary.get("delta") or {},
                "delta": float(summary.get("candidate_gain_pp") or 0.0) / 100.0,
                "accepted": bool(summary.get("accepted")),
                "action": summary.get("action"),
            })

    initial_hashes = state_hashes(r0_theta, r0_memories)
    stop_reason = None
    for round_no in range(latest + 1, int(args.rounds)):
        if consecutive_no_accept >= int(args.max_consecutive_no_accept):
            stop_reason = (
                f"STOP_CONVERGED: {consecutive_no_accept} consecutive REJECT_REVERT"
            )
            break
        directory = arm_dir / f"rounds/r{round_no}"
        directory.mkdir(parents=True, exist_ok=True)
        save(
            arm_dir / "status.json",
            {
                "status": "running",
                "round": round_no,
                "stage": "diagnosis",
                "f1": score(current),
                "consecutive_no_accept": consecutive_no_accept,
            },
        )
        report = diagnosis_report(
            ctx, directory, current, memories, theta, attempts
        )
        candidates = build_candidates(
            ctx, directory, arm, report, theta, attempts, round_no
        )
        state = runtime.reference.observable_state(current, round_no)
        state.update({
            "arm": arm,
            "allowed_settings": list(ARMS[arm]),
            "consecutive_no_accept": consecutive_no_accept,
            "max_consecutive_no_accept": int(args.max_consecutive_no_accept),
        })
        decision = manager_decision(
            ctx, directory, arm, state, candidates, episodes
        )
        selected = str(decision["selected_setting"])
        if selected not in ARMS[arm]:
            raise RuntimeError(f"manager escaped arm {arm}: {selected}")

        before_rows = copy.deepcopy(current)
        before_theta = copy.deepcopy(theta)
        before_memories = copy.deepcopy(memories)
        before_hashes = state_hashes(before_theta, before_memories)
        before_score = score(before_rows)
        save(
            arm_dir / "status.json",
            {
                "status": "running",
                "round": round_no,
                "stage": f"evaluate_{selected}",
                "f1": before_score,
                "consecutive_no_accept": consecutive_no_accept,
            },
        )
        if selected == "memory_question":
            (
                candidate_rows,
                candidate_memories,
                candidate_theta,
                accepted,
                guard,
            ) = evaluate_memory_candidate(
                ctx,
                directory,
                arm,
                round_no,
                theta,
                memories,
                qa,
                before_rows,
            )
        else:
            (
                candidate_rows,
                candidate_memories,
                candidate_theta,
                accepted,
                guard,
            ) = evaluate_theta_candidate(
                ctx,
                directory,
                arm,
                round_no,
                selected,
                candidates[selected],
                memories,
                qa,
                before_rows,
            )
        candidate_gain_pp = 100.0 * (score(candidate_rows) - before_score)
        accepted = bool(candidate_gain_pp > 0.0)
        if accepted:
            current = candidate_rows
            theta = copy.deepcopy(candidate_theta)
            memories = copy.deepcopy(candidate_memories)
            outcome = "ACCEPT"
        else:
            current = before_rows
            theta = before_theta
            memories = before_memories
            outcome = "REJECT_REVERT"
        consecutive_no_accept = next_no_accept(consecutive_no_accept, accepted)
        after_hashes = state_hashes(theta, memories)
        assert_transition_isolated(
            selected, before_hashes, after_hashes, accepted=accepted
        )
        for letter in frozen_state_letters(arm):
            if after_hashes[letter] != initial_hashes[letter]:
                raise RuntimeError(f"arm {arm} leaked into frozen {letter} state")
        committed_gain_pp = 100.0 * (score(current) - before_score)
        usage = runtime.summarize_usage(directory)
        if selected == "memory_question":
            sg_usage = guard.get("sg_usage") or {}
            usage = {
                key: int(usage.get(key) or 0) + int(sg_usage.get(key) or 0)
                for key in ("attempts", "prompt_tokens", "completion_tokens", "total_tokens")
            }
        episode = {
            "round": round_no,
            "action_class": selected,
            "signature": candidates[selected]["signature"],
            "candidate_gain_pp": candidate_gain_pp,
            "committed_gain_pp": committed_gain_pp,
            "accepted": accepted,
            "outcome": outcome,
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
        attempt = {
            "round": round_no,
            "diff": copy.deepcopy(candidates[selected].get("delta") or {}),
            "delta": candidate_gain_pp / 100.0,
            "accepted": accepted,
            "action": selected,
        }
        attempts.append(attempt)
        summary = {
            "round": round_no,
            "action": selected,
            "allowed_settings": list(ARMS[arm]),
            "signature": candidates[selected]["signature"],
            "delta": copy.deepcopy(candidates[selected].get("delta") or {}),
            "candidate_gain_pp": candidate_gain_pp,
            "committed_gain_pp": committed_gain_pp,
            "accepted": accepted,
            "outcome": outcome,
            "manager": decision,
            "f1": score(current),
            "memory_count": len(memories),
            "guard": guard,
            "consecutive_no_accept": consecutive_no_accept,
            "state_hashes_before": before_hashes,
            "state_hashes_after": after_hashes,
            "cost": episode["cost"],
        }
        write_checkpoint(directory, current, theta, memories, episodes, summary)
        trajectory.append(summary)
        save(
            arm_dir / "status.json",
            {
                "status": "running",
                "round": round_no,
                "stage": "round_complete",
                "f1": score(current),
                "action": selected,
                "outcome": outcome,
                "consecutive_no_accept": consecutive_no_accept,
            },
        )
        print(
            f"arm={arm} R{round_no}/R{int(args.rounds)-1} action={selected} "
            f"candidate={candidate_gain_pp:+.3f}pp committed={committed_gain_pp:+.3f}pp "
            f"F1={100*score(current):.3f}% outcome={outcome} "
            f"consecutive_no_accept={consecutive_no_accept}",
            flush=True,
        )

    if consecutive_no_accept >= int(args.max_consecutive_no_accept):
        stop_reason = (
            f"STOP_CONVERGED: {consecutive_no_accept} consecutive REJECT_REVERT"
        )
    if stop_reason is None:
        stop_reason = f"MAX_ROUNDS: R{int(args.rounds)-1} completed"
    write_rows(arm_dir / "final/query_results.jsonl", current)
    report = {
        "status": "completed",
        "arm": arm,
        "seed": int(args.seed),
        "model": str(args.model),
        "qa_count": len(qa),
        "r0_f1": score(r0_rows),
        "final_f1": score(current),
        "gain_pp": 100.0 * (score(current) - score(r0_rows)),
        "rounds_completed": len(trajectory),
        "actions_evaluated": max(0, len(trajectory) - 1),
        "stop_reason": stop_reason,
        "trajectory": trajectory,
        "usage": runtime.summarize_usage(arm_dir),
    }
    save(arm_dir / "REPORT.json", report)
    save(
        arm_dir / "completed.json",
        {
            "status": "completed",
            "arm": arm,
            "report_sha256": runtime.sha256(arm_dir / "REPORT.json"),
        },
    )
    save(
        arm_dir / "status.json",
        {
            "status": "completed",
            "round": trajectory[-1]["round"],
            "f1": score(current),
            "stop_reason": stop_reason,
        },
    )
    return report


def configure_runtime(args: argparse.Namespace, output_root: Path) -> Any:
    runtime = load_base()
    runtime.configure_runtime(args, output_root)
    runtime.quick.SEED = int(args.seed)
    runtime.quick.MODEL = str(args.model)
    return runtime


def run_all(args: argparse.Namespace) -> None:
    output_root = args.output_root.resolve()
    package = args.package_root.resolve()
    runtime = configure_runtime(args, output_root)
    qa_all = load(package / "inputs/locomo_qa.json")
    sessions = load(package / "inputs/locomo_sessions.json")
    memories_initial = load(package / "memory/M0.json")
    runtime.validate_inputs(qa_all, sessions, memories_initial, full=True)
    qa = qa_all[: int(args.max_qa)] if args.max_qa else qa_all
    if args.max_qa and args.shared_r0_source is not None:
        raise ValueError("--shared-r0-source cannot be used with --max-qa")
    import_shared_r0(
        output_root,
        args.shared_r0_source if not args.max_qa else None,
        memories_initial,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        api_key = os.environ.get("OPENAI_API_KEY", "")
        base_url = os.environ.get("OPENAI_API_BASE", "")
        if not api_key or not base_url:
            raise RuntimeError("OPENAI_API_KEY and OPENAI_API_BASE are required")
        endpoint = runtime.endpoint_metadata(base_url, api_key)
        if str(args.model) not in endpoint["models"]:
            raise RuntimeError(
                f"served model mismatch: requested={args.model}, served={endpoint['models']}"
            )
        from sentence_transformers import SentenceTransformer

        embed_path = args.embed.resolve()
        embedder = SentenceTransformer(str(embed_path), device="cpu")
        witness = embedder.encode(["witness", "witness"], normalize_embeddings=True)
        cosine = float((witness[0] * witness[1]).sum())
        if abs(cosine - 1.0) > 1e-5:
            raise RuntimeError(f"embedding witness failed: cosine={cosine}")
        ctx = runtime.build_context(
            output_root / "shared_r0", embedder, qa, sessions, memories_initial
        )
        expected = (
            None
            if args.expected_r0_percent is None or args.max_qa
            else float(args.expected_r0_percent)
        )
        save(
            output_root / "status.json",
            {"status": "running", "stage": "shared_r0", "seed": int(args.seed)},
        )
        try:
            r0_rows, r0_theta, r0_memories = ensure_shared_r0(
                ctx,
                output_root,
                qa,
                memories_initial,
                expected,
                float(args.r0_tolerance_pp),
            )
        except Exception as exc:
            failure = {
                "status": "failed",
                "stage": "shared_r0_gate",
                "seed": int(args.seed),
                "error": f"{type(exc).__name__}: {exc}",
            }
            save(output_root / "status.json", failure)
            save(output_root / "FAILED.json", failure)
            raise
        reports = {}
        for arm in parse_arm_order(args.arms):
            save(
                output_root / "status.json",
                {
                    "status": "running",
                    "stage": "arm",
                    "arm": arm,
                    "seed": int(args.seed),
                    "r0_f1": score(r0_rows),
                },
            )
            reports[arm] = run_arm(
                args,
                arm,
                output_root,
                package,
                embedder,
                qa,
                sessions,
                r0_rows,
                r0_theta,
                r0_memories,
            )
        aggregate = {
            "status": "completed",
            "protocol": "full_locomo_prm_online_ablation_full_cluster_sg_v2",
            "seed": int(args.seed),
            "model": str(args.model),
            "temperature": 0.0,
            "reasoning": False,
            "qa_count": len(qa),
            "r0_f1": score(r0_rows),
            "arms": {
                arm: {
                    "final_f1": report["final_f1"],
                    "gain_pp": report["gain_pp"],
                    "actions_evaluated": report["actions_evaluated"],
                    "stop_reason": report["stop_reason"],
                }
                for arm, report in reports.items()
            },
            "endpoint": endpoint,
            "embedding": {
                "path": str(embed_path),
                "device": "cpu",
                "witness_cosine": cosine,
            },
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        save(output_root / "REPORT.json", aggregate)
        save(output_root / "completed.json", {"status": "completed"})
        save(output_root / "status.json", aggregate)
        print(json.dumps(aggregate, ensure_ascii=False, indent=2), flush=True)


def preflight(args: argparse.Namespace) -> None:
    package = args.package_root.resolve()
    qa = load(package / "inputs/locomo_qa.json")
    sessions = load(package / "inputs/locomo_sessions.json")
    memories = load(package / "memory/M0.json")
    if (len(qa), len(sessions), len(memories)) != (1986, 272, 5149):
        raise RuntimeError(
            f"unexpected inputs qa={len(qa)} sessions={len(sessions)} memories={len(memories)}"
        )
    from evolvemem.evolution import weak_initial_config
    from dataclasses import asdict

    theta = asdict(weak_initial_config())
    assert_r0_theta(theta)
    for arm, settings in ARMS.items():
        assert_arm(arm)
        if any(SETTING_TO_MECHANISM[item] not in {"harness", "retrieval", "memory"} for item in settings):
            raise RuntimeError(f"bad mechanism mapping for arm {arm}")
    before = state_hashes(theta, memories)
    assert_transition_isolated(
        "harness_category", before, before, accepted=False
    )
    if next_no_accept(4, False) != 5 or next_no_accept(4, True) != 0:
        raise RuntimeError("no-accept counter semantics changed")
    print(
        json.dumps(
            {
                "status": "PREFLIGHT_PASS",
                "provider_calls": 0,
                "qa": len(qa),
                "sessions": len(sessions),
                "memories": len(memories),
                "arms": ARMS,
                "executed_arms": list(parse_arm_order(args.arms)),
                "selected_action_families": {
                    arm: list(ARMS[arm]) for arm in parse_arm_order(args.arms)
                },
                "frozen_state_letters": {
                    arm: list(frozen_state_letters(arm))
                    for arm in parse_arm_order(args.arms)
                },
                "r0": {
                    "retriever": "BM25-only",
                    "k": theta["keyword_top_k"],
                    "Bctx": theta["max_context"],
                },
                "acceptance": "strict delta > 0",
                "cluster_sg": {
                    "implementation": "run_frozen_memory_mechanism_ablation.sg_scoped_additions",
                    "all_zero_f1_targets_including_category_5": True,
                    "session_top_k": 2,
                    "global_repair_cap": None,
                    "batch_size": int(args.sg_extraction_batch_size),
                },
                "max_consecutive_no_accept": int(args.max_consecutive_no_accept),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def print_status(args: argparse.Namespace) -> None:
    path = args.output_root.resolve() / "status.json"
    if not path.exists():
        raise FileNotFoundError(path)
    print(json.dumps(load(path), ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("command", choices=("preflight", "run-all", "status"))
    result.add_argument("--package-root", type=Path, required=True)
    result.add_argument("--output-root", type=Path)
    result.add_argument("--embed", type=Path, required=True)
    result.add_argument(
        "--key-file",
        type=Path,
        default=Path("__env_only_key_file_does_not_exist__.yaml"),
    )
    result.add_argument("--model", default=MODEL)
    result.add_argument("--arms", default=",".join(DEFAULT_ARM_ORDER))
    result.add_argument("--seed", type=int, default=SEED)
    result.add_argument("--concurrency", type=int, default=CONCURRENCY)
    result.add_argument("--rounds", type=int, default=ROUNDS)
    # The imported base runtime still expects this compatibility field. The
    # complete SG action never reads it and is explicitly uncapped globally.
    result.add_argument("--repair-cap", type=int, default=REPAIR_CAP, help=argparse.SUPPRESS)
    result.add_argument("--sg-locator-concurrency", type=int, default=SG_LOCATOR_CONCURRENCY)
    result.add_argument("--sg-extraction-concurrency", type=int, default=SG_EXTRACTION_CONCURRENCY)
    result.add_argument("--sg-extraction-batch-size", type=int, default=SG_EXTRACTION_BATCH_SIZE)
    result.add_argument(
        "--max-consecutive-no-accept",
        type=int,
        default=MAX_CONSECUTIVE_NO_ACCEPT,
    )
    result.add_argument("--max-qa", type=int)
    result.add_argument("--shared-r0-source", type=Path)
    result.add_argument("--expected-r0-percent", type=float, default=33.47070178073443)
    result.add_argument("--r0-tolerance-pp", type=float, default=0.05)
    result.add_argument("--resume", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    if not 1 <= int(args.concurrency) <= 64:
        raise ValueError("--concurrency must be in [1, 64]")
    if not 2 <= int(args.rounds) <= 8:
        raise ValueError("--rounds must be in [2, 8]")
    if not 1 <= int(args.max_consecutive_no_accept) <= int(args.rounds) - 1:
        raise ValueError("invalid --max-consecutive-no-accept")
    if not 1 <= int(args.sg_locator_concurrency) <= 64:
        raise ValueError("--sg-locator-concurrency must be in [1, 64]")
    if not 1 <= int(args.sg_extraction_concurrency) <= 64:
        raise ValueError("--sg-extraction-concurrency must be in [1, 64]")
    if not 1 <= int(args.sg_extraction_batch_size) <= 64:
        raise ValueError("--sg-extraction-batch-size must be in [1, 64]")
    if args.command == "preflight":
        preflight(args)
        return
    if args.output_root is None:
        raise ValueError("--output-root is required")
    if args.command == "status":
        print_status(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
