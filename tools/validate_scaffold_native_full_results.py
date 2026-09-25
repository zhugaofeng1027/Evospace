#!/usr/bin/env python3
"""Validate one paired native-full Arm D/F9 Scaffold v3 experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


ARMS = ("D", "F9")
ROUTES = (
    "category:harness", "category:memory", "category:retrieval",
    "global:harness", "global:memory", "global:retrieval",
    "query:harness", "query:memory", "query:retrieval",
)
NATIVE_ROUTES = ("global:retrieval", "category:harness")
PROTOCOL = "live_scaffold_dynamic_vs_full9_native_full_v3"
MODEL = "Qwen/Qwen3.5-35B-A3B"
SEED = 20260919
PATIENCE = 2
GLOBAL_ROUTES = tuple(route for route in ROUTES if route.startswith("global:"))


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def qid(row: dict[str, Any]) -> str:
    value = row.get("qid")
    if value in (None, "") and isinstance(row.get("meta"), dict):
        value = row["meta"].get("qid")
    assert value not in (None, ""), "row is missing qid"
    return str(value)


def category(row: dict[str, Any]) -> str:
    value = row.get("category")
    if value in (None, "") and isinstance(row.get("meta"), dict):
        value = row["meta"].get("category")
    assert value not in (None, ""), f"{qid(row)} is missing category"
    return str(value)


def score(values: list[dict[str, Any]]) -> float:
    assert values
    return statistics.fmean(float(row.get("f1", 0.0)) for row in values)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")).hexdigest()


def resolve_run_configuration(
    root_report: dict[str, Any],
) -> tuple[tuple[str, ...], str, int]:
    arms = tuple(str(arm) for arm in (
        root_report.get("selected_arms") or root_report.get("arms") or ()
    ))
    if not arms:
        raise AssertionError("root report does not identify any executed arms")
    if len(arms) != len(set(arms)):
        raise AssertionError(f"duplicate executed arms: {arms}")
    unsupported = [arm for arm in arms if arm not in ARMS]
    if unsupported:
        raise AssertionError(f"unsupported executed arms: {unsupported}")
    reported = set((root_report.get("arms") or {}).keys())
    if reported != set(arms):
        raise AssertionError(
            f"root report arm mismatch: selected={arms} reported={sorted(reported)}"
        )
    return arms, str(root_report["model"]), int(root_report["seed"])


def close(actual: float, expected: float, label: str) -> None:
    assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12), (
        f"{label}: actual={actual!r} expected={expected!r}"
    )


def exact_population(values: list[dict[str, Any]], expected: set[str], label: str) -> None:
    found = [qid(row) for row in values]
    assert len(found) == 1986, f"{label}: rows={len(found)}"
    assert len(set(found)) == 1986, f"{label}: duplicate qids"
    assert set(found) == expected, f"{label}: canonical qid mismatch"


def expected_policy(
    arm: str,
    *,
    active_routes: list[str],
    prior_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Independently replay the v3 proposal-eligibility state machine."""

    if arm == "D":
        rejection_streak = 0
        for summary in reversed(prior_summaries):
            if bool(summary["accepted"]):
                break
            rejection_streak += 1
        expansion_open = rejection_streak >= PATIENCE
        eligible = list(ROUTES) if expansion_open else [
            route for route in ROUTES if route in set(active_routes)
        ]
        return {
            "mode": "expansion_open" if expansion_open else "active_only",
            "eligible_routes": eligible,
            "rejection_streak": rejection_streak,
            "patience": PATIENCE,
            "unlock_is_sticky": False,
        }

    global_rejection_streak = 0
    lower_scopes_unlocked = False
    for summary in prior_summaries:
        route = str(summary["route"])
        if not route.startswith("global:"):
            lower_scopes_unlocked = True
            break
        if bool(summary["accepted"]):
            global_rejection_streak = 0
        else:
            global_rejection_streak += 1
            if global_rejection_streak >= PATIENCE:
                lower_scopes_unlocked = True
                break
    return {
        "mode": "full9" if lower_scopes_unlocked else "global_only",
        "eligible_routes": list(ROUTES if lower_scopes_unlocked else GLOBAL_ROUTES),
        "rejection_streak": global_rejection_streak,
        "patience": PATIENCE,
        "unlock_is_sticky": True,
    }


def validate_arm(
    root: Path,
    arm: str,
    canonical_qids: set[str],
    *,
    model: str,
    seed: int,
) -> dict[str, Any]:
    arm_root = root / f"arm_{arm}"
    completed = load(arm_root / "completed.json")
    report = load(arm_root / "REPORT.json")
    status = load(arm_root / "status.json")
    assert completed["status"] == status["status"] == report["status"] == "completed"
    assert completed["report_sha256"] == sha256_file(arm_root / "REPORT.json")
    manifest = load(arm_root / "run_manifest.json")
    assert manifest["protocol"] == PROTOCOL
    assert manifest["data_flow"] == "native_full"
    assert manifest["arm"] == arm and manifest["seed"] == seed
    assert manifest["model"] == model and manifest["rounds"] == 8
    assert manifest["split_performed"] is False
    assert manifest["full_population_count"] == 1986
    assert manifest["candidate_registry"] == list(ROUTES)
    assert manifest["initial_active_routes"] == list(NATIVE_ROUTES if arm == "D" else ROUTES)
    assert manifest["proposal_policy"] == {
        "dynamic": {
            "rule": "active_only_until_consecutive_rejections",
            "patience": PATIENCE,
            "acceptance_resets_to_active_only": True,
        },
        "full9": {
            "rule": "global_only_until_consecutive_global_rejections",
            "patience": PATIENCE,
            "lower_scope_unlock_is_sticky": True,
        },
    }
    assert manifest["promotion_guard"] == {
        "rule": "strict_full_pool_token_f1_gain",
        "mean_gain": "> 0",
        "population": "all_1986_qids",
        "harm_rate_constraint": None,
    }

    summaries: list[dict[str, Any]] = []
    action_summaries: list[dict[str, Any]] = []
    active_routes = list(NATIVE_ROUTES if arm == "D" else ROUTES)
    policy_trace: list[dict[str, Any]] = []
    prior_rows: list[dict[str, Any]] | None = None
    prior_root: Path | None = None
    for round_no in range(8):
        round_root = arm_root / f"rounds/r{round_no}"
        assert load(round_root / "completed.json") == {"status": "completed", "round": round_no}
        values = read_rows(round_root / "eval.jsonl")
        exact_population(values, canonical_qids, f"arm={arm} R{round_no}")
        summary = load(round_root / "summary.json")
        assert summary["round"] == round_no
        episodes = load(round_root / "episodes.json")
        assert len(episodes) == round_no
        if round_no:
            assert prior_rows is not None and prior_root is not None
            policy = expected_policy(
                arm,
                active_routes=active_routes,
                prior_summaries=action_summaries,
            )
            assert load(round_root / "proposal_eligibility.json") == policy
            assert summary["proposal_policy"] == policy
            assert episodes[-1]["proposal_policy"] == policy
            assert summary["route"] in policy["eligible_routes"]
            availability_path = round_root / "candidate_availability.json"
            if availability_path.exists():
                availability = load(availability_path)
                assert summary["candidate_availability"] == availability
                assert episodes[-1]["candidate_availability"] == availability
                assert set(availability["manager_routes"]).issubset(
                    policy["eligible_routes"]
                )
                assert summary["route"] in availability["manager_routes"]
            else:
                # Checkpoints committed before the runner-only recovery repair
                # predate the explicit availability receipt.
                assert "candidate_availability" not in summary
                assert "candidate_availability" not in episodes[-1]
            assert summary["manager"]["selected_route"] == summary["route"]
            assert summary["scope"] == summary["route"].split(":", 1)[0]
            assert summary["mechanism"] == summary["route"].split(":", 1)[1]
            guard = summary["guard"]
            assert guard["rule"] == "strict_full_pool_token_f1_gain"
            assert guard["population_count"] == 1986
            assert guard["population_qids_sha256"] == stable_hash(sorted(canonical_qids))
            close(guard["incumbent_f1"], score(prior_rows), f"arm={arm} R{round_no} incumbent")
            assert bool(summary["accepted"]) == bool(guard["accepted"])
            assert guard["accepted"] == (guard["mean_gain_pp"] > 0.0)
            close(
                guard["mean_gain_pp"],
                100.0 * (guard["candidate_f1"] - guard["incumbent_f1"]),
                f"arm={arm} R{round_no} candidate gain",
            )
            if guard["accepted"]:
                close(score(values), guard["candidate_f1"], f"arm={arm} R{round_no} commit")
            else:
                close(score(values), score(prior_rows), f"arm={arm} R{round_no} rollback score")
                assert sha256_file(round_root / "theta.json") == sha256_file(prior_root / "theta.json")
                assert sha256_file(round_root / "memory_snapshot.json") == sha256_file(
                    prior_root / "memory_snapshot.json"
                )
            was_active = summary["route"] in active_routes
            expected_outcome = "REJECT_REVERT"
            if summary["accepted"]:
                expected_outcome = (
                    "ROUTE_PROMOTED_AND_ACTION_ACCEPTED"
                    if arm == "D" and not was_active
                    else "ACTION_ACCEPTED"
                )
                if arm == "D":
                    active_set = set(active_routes) | {summary["route"]}
                    active_routes = [route for route in ROUTES if route in active_set]
            assert summary["outcome"] == expected_outcome
            assert summary["active_routes"] == active_routes
            assert episodes[-1]["accepted"] == summary["accepted"]
            assert episodes[-1]["outcome"] == summary["outcome"]
            assert episodes[-1]["was_active"] == was_active
            policy_trace.append({
                "round": round_no,
                "mode": policy["mode"],
                "eligible_routes": policy["eligible_routes"],
                "selected_route": summary["route"],
                "accepted": bool(summary["accepted"]),
            })
            action_summaries.append(summary)
        summaries.append(summary)
        prior_rows = values
        prior_root = round_root

    final_rows = read_rows(arm_root / "final/query_results.jsonl")
    exact_population(final_rows, canonical_qids, f"arm={arm} final")
    assert not (arm_root / "future").exists(), f"arm={arm}: future artifact exists"
    assert sha256_file(arm_root / "final/query_results.jsonl") == sha256_file(
        arm_root / "rounds/r7/eval.jsonl"
    )
    assert report["protocol"] == PROTOCOL and report["data_flow"] == "native_full"
    assert report["split_performed"] is False and report["full_population_count"] == 1986
    assert report["actions_evaluated"] == 7 and report["trajectory"] == summaries
    assert report["proposal_policy"] == {
        "dynamic_expansion_patience": PATIENCE,
        "f9_global_patience": PATIENCE,
    }
    assert report["final_active_routes"] == active_routes
    assert len(report["route_events"]) == 7
    for event, summary in zip(report["route_events"], action_summaries, strict=True):
        assert event["round"] == summary["round"]
        assert event["route"] == summary["route"]
        assert event["outcome"] == summary["outcome"]
        assert event["active_after"] == (summary["route"] in summary["active_routes"])
    close(report["r0_full_f1"], score(read_rows(arm_root / "rounds/r0/eval.jsonl")), "r0")
    close(report["final_full_f1"], score(final_rows), f"arm={arm} final")
    close(
        report["full_gain_pp"],
        100.0 * (report["final_full_f1"] - report["r0_full_f1"]),
        f"arm={arm} gain",
    )
    category_scores = {
        cat: score([row for row in final_rows if category(row) == cat])
        for cat in sorted({category(row) for row in final_rows})
    }
    assert set(category_scores) == set(report["final_full_category_f1"])
    for cat, value in category_scores.items():
        close(report["final_full_category_f1"][cat], value, f"arm={arm} cat={cat}")
    accepted = [event["route"] for event in report["route_events"] if event["outcome"] != "REJECT_REVERT"]
    return {
        "arm": arm,
        "r0_full_f1": report["r0_full_f1"],
        "final_full_f1": report["final_full_f1"],
        "full_gain_pp": report["full_gain_pp"],
        "accepted_routes": accepted,
        "proposal_policy_trace": policy_trace,
        "trajectory": [summary.get("f1", summary.get("f1_full")) for summary in summaries],
        "report_sha256": sha256_file(arm_root / "REPORT.json"),
        "usage": report["usage"],
    }


def active_failure_markers(root: Path) -> list[Path]:
    """Return live failure markers while retaining archived failure evidence."""

    preserved_directories = {"_preflight", "_failures"}
    return sorted(
        path
        for path in root.rglob("FAILED.json")
        if preserved_directories.isdisjoint(path.relative_to(root).parts)
    )


def validate(root: Path, qa_path: Path) -> dict[str, Any]:
    assert not active_failure_markers(root), "active FAILED marker present"
    assert not (root / "split_manifest.json").exists(), "split manifest exists"
    qa = load(qa_path)
    canonical_qids = {qid(item) for item in qa}
    assert len(qa) == len(canonical_qids) == 1986
    population = load(root / "full_population_manifest.json")
    assert population["data_flow"] == "native_full" and population["split_performed"] is False
    assert population["qa_count"] == 1986
    assert population["qid_sha256"] == stable_hash(sorted(canonical_qids))
    unhashed = dict(population)
    recorded_hash = unhashed.pop("sha256")
    assert recorded_hash == stable_hash(unhashed)

    root_report = load(root / "REPORT.json")
    root_status = load(root / "status.json")
    assert load(root / "completed.json")["status"] == "completed"
    assert root_report["status"] == root_status["status"] == "completed"
    assert root_report["protocol"] == PROTOCOL and root_report["data_flow"] == "native_full"
    assert root_report["split_performed"] is False and root_report["full_population_count"] == 1986
    arms, model, seed = resolve_run_configuration(root_report)
    results = {
        arm: validate_arm(
            root,
            arm,
            canonical_qids,
            model=model,
            seed=seed,
        )
        for arm in arms
    }
    shared_r0: bool | None = None
    if {"D", "F9"}.issubset(arms):
        for name in ("eval.jsonl", "theta.json", "memory_snapshot.json"):
            assert sha256_file(root / "arm_D/rounds/r0" / name) == sha256_file(
                root / "arm_F9/rounds/r0" / name
            ), f"shared R0 mismatch: {name}"
        shared_r0 = True
    for arm in arms:
        close(root_report["arms"][arm]["final_full_f1"], results[arm]["final_full_f1"], arm)
        close(root_report["arms"][arm]["full_gain_pp"], results[arm]["full_gain_pp"], arm)
    summary = {
        "status": "PASS",
        "protocol": PROTOCOL,
        "seed": seed,
        "model": model,
        "split_performed": False,
        "qa_count": 1986,
        "full_population_qids_sha256": population["qid_sha256"],
        "checkpoint_count": 8 * len(arms),
        "shared_r0": shared_r0,
        "arms": results,
    }
    if {"D", "F9"}.issubset(results):
        summary["F9_minus_D_pp"] = 100.0 * (
            results["F9"]["final_full_f1"] - results["D"]["final_full_f1"]
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate(args.root.resolve(), args.qa.resolve())
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
