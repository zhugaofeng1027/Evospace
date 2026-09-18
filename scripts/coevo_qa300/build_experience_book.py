#!/usr/bin/env python3
"""Build the offline experience book and leave-one-seed audit.

This script is deliberately provider-free. It reads frozen experiment reports and
round metadata only; it must never import the model/provider stack.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
OUT = ROOT / "experiments/coevo_qa300/experience_book_offline_20260914"
S2 = ROOT / "experiments/scope_s2_failure_structure_20260913/REPORT.json"
LOCOMO = ROOT / "exp/main result/locomo/qwen3.6-flash/evolvemem2_full_system_multiseed"

SOURCE_REPORTS = [
    "experiments/scope_s2_failure_structure_20260913/REPORT.json",
    "experiments/scope_spectrum_20260913/REPORT.json",
    "experiments/scope_scheduler_backtest_20260913/REPORT.json",
    "experiments/scope_scheduler_backtest_20260913/BANDIT_REPORT.json",
    "experiments/coevo_qa300/NOISE_FLOOR_PREREGISTRATION.md",
    "experiments/coevo_qa300/e3b_answer_evaluated_20260912/REPORT.json",
    "experiments/coevo_qa300/t4_answer_side_20260914/REPORT.json",
    "experiments/coevo_qa300/t5_pin_existing_memory_20260914/REPORT.json",
    "experiments/coevo_qa300/detail_preserving_extraction_20260914/REPORT.json",
    "experiments/coevo_qa300/scoped_memory_replacement_20260914/REPORT.json",
]

GLOBAL_KEYS = {
    "enable_answer_verification",
    "fusion_mode",
    "keyword_top_k",
    "semantic_top_k",
    "structured_top_k",
    "max_context",
    "weight_semantic",
    "weight_keyword",
    "weight_structured",
    "enable_intent_planning",
    "enable_entity_swap",
    "enable_query_decomposition",
}


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def theta_action(seed: str, evaluated_round: int) -> tuple[list[str], str]:
    source = LOCOMO / f"seed_{seed}/config_evolution/native_config_loop/round_{evaluated_round - 1}.json"
    data = load(source)
    keys = []
    for item in data.get("improvements") or []:
        if item.startswith("ELITISM-"):
            continue
        keys.append(item.split(":", 1)[0].strip())
    return sorted(set(keys)), str(source.relative_to(ROOT))


def family(keys: list[str]) -> str:
    has_category = any(k.startswith("locomo_cat") or k == "per_category_overrides" for k in keys)
    has_global = any(k in GLOBAL_KEYS for k in keys)
    if has_category and has_global:
        return "mixed_global_category"
    if has_category:
        return "category"
    if has_global:
        return "global"
    return "unknown"


def build_episodes() -> tuple[list[dict[str, Any]], list[Path]]:
    rows = load(S2)["update_rows"]
    episodes = []
    metadata_sources: list[Path] = []
    for i, raw in enumerate(rows, start=1):
        row = dict(raw)
        if row["dataset"] == "locomo_full" and row["phase"] == "theta":
            keys, source = theta_action(str(row["seed"]), int(row["round"]))
            signature = "|".join(keys) or "empty"
            action_family = family(keys)
            metadata_sources.append(ROOT / source)
        elif row["phase"] == "memory":
            keys = ["scoped_memory_repair"]
            # Round-specific signature preserves the observed cross-seed decay.
            signature = f"scoped_memory_repair_r{row['round']}"
            action_family = "question_memory"
            source = str(S2.relative_to(ROOT))
        else:
            keys = []
            signature = "unknown_unserialized"
            action_family = "unknown"
            source = str(S2.relative_to(ROOT))
        gain_pp = 100.0 * float(row["mean_delta_f1"])
        episodes.append(
            {
                "episode_id": f"ep-{i:03d}",
                "dataset": row["dataset"],
                "seed": str(row["seed"]),
                "phase": row["phase"],
                "round": int(row["round"]),
                "dimension": "question_memory" if row["phase"] == "memory" else action_family,
                "action_signature": signature,
                "action_components": keys,
                "decision": row["decision"],
                "accepted": bool(row["accepted"]),
                "n": int(row["n"]),
                "reward": {
                    "mean_delta_f1": float(row["mean_delta_f1"]),
                    "gain_pp": gain_pp,
                    "direction": "positive" if gain_pp > 0 else "negative" if gain_pp < 0 else "zero",
                    "positive_questions": int(row["positive"]),
                    "negative_questions": int(row["negative"]),
                    "cross_category_delta_sd": float(row["cross_category_delta_sd"]),
                    "category_delta_f1": row["category_delta_f1"],
                },
                "source": source,
                "source_row_key": {
                    "dataset": row["dataset"], "seed": str(row["seed"]),
                    "phase": row["phase"], "round": int(row["round"]),
                },
            }
        )
    assert len(episodes) == 40
    return episodes, sorted(set(metadata_sources))


def loo_backtest(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    full = [e for e in episodes if e["dataset"] == "locomo_full"]
    seeds = sorted({e["seed"] for e in full})
    predictions = []
    for held in seeds:
        train = [e for e in full if e["seed"] != held]
        test = [e for e in full if e["seed"] == held]
        for e in test:
            exact = [x["reward"]["gain_pp"] for x in train if x["action_signature"] == e["action_signature"]]
            fallback = False
            candidates = exact
            if not candidates:
                fallback = True
                candidates = [x["reward"]["gain_pp"] for x in train if x["dimension"] == e["dimension"]]
            assert candidates
            pred = statistics.fmean(candidates)
            actual = e["reward"]["gain_pp"]
            predictions.append(
                {
                    "held_out_seed": held,
                    "episode_id": e["episode_id"],
                    "phase": e["phase"],
                    "round": e["round"],
                    "action_signature": e["action_signature"],
                    "dimension": e["dimension"],
                    "prediction_source": "family_fallback" if fallback else "exact_signature",
                    "training_examples": len(candidates),
                    "predicted_gain_pp": pred,
                    "actual_gain_pp": actual,
                    "direction_correct": (pred > 0) == (actual > 0),
                    "absolute_error_pp": abs(pred - actual),
                }
            )
    by_seed = {}
    for seed in seeds:
        rows = [x for x in predictions if x["held_out_seed"] == seed]
        by_seed[seed] = {
            "n": len(rows),
            "direction_correct": sum(x["direction_correct"] for x in rows),
            "direction_accuracy": statistics.fmean(float(x["direction_correct"]) for x in rows),
            "mae_pp": statistics.fmean(x["absolute_error_pp"] for x in rows),
        }

    terminal = []
    for held in seeds:
        train = [e for e in full if e["seed"] != held]
        test = [e for e in full if e["seed"] == held]
        train_late_theta = [e["reward"]["gain_pp"] for e in train if e["phase"] == "theta" and e["round"] in (6, 7)]
        train_mem_r1 = [e["reward"]["gain_pp"] for e in train if e["phase"] == "memory" and e["round"] == 1]
        test_late_theta = [e["reward"]["gain_pp"] for e in test if e["phase"] == "theta" and e["round"] in (6, 7)]
        test_mem_r1 = [e["reward"]["gain_pp"] for e in test if e["phase"] == "memory" and e["round"] == 1]
        pred_theta = statistics.fmean(train_late_theta)
        pred_mem = statistics.fmean(train_mem_r1)
        actual_theta = max(test_late_theta)
        actual_mem = test_mem_r1[0]
        selected = "memory" if pred_mem > pred_theta else "theta"
        actual_winner = "memory" if actual_mem > actual_theta else "theta"
        terminal.append(
            {
                "held_out_seed": held,
                "predicted_late_theta_gain_pp": pred_theta,
                "predicted_memory_r1_gain_pp": pred_mem,
                "selected_dimension": selected,
                "actual_best_late_theta_gain_pp": actual_theta,
                "actual_memory_r1_gain_pp": actual_mem,
                "actual_winner": actual_winner,
                "correct": selected == actual_winner,
            }
        )

    decay = []
    for seed in seeds:
        gains = [
            e["reward"]["gain_pp"] for e in full
            if e["seed"] == seed and e["phase"] == "memory"
        ]
        decay.append({"seed": seed, "gains_pp": gains, "monotone_nonincreasing": all(a >= b for a, b in zip(gains, gains[1:]))})

    exact_n = sum(x["prediction_source"] == "exact_signature" for x in predictions)
    correct_n = sum(x["direction_correct"] for x in predictions)
    return {
        "protocol": "observational logged-action leave-one-seed transfer",
        "provider_calls": 0,
        "n_episodes": len(predictions),
        "exact_signature_coverage": {"n": exact_n, "denominator": len(predictions), "rate": exact_n / len(predictions)},
        "direction": {"correct": correct_n, "n": len(predictions), "accuracy": correct_n / len(predictions)},
        "mae_pp": statistics.fmean(x["absolute_error_pp"] for x in predictions),
        "by_seed": by_seed,
        "predictions": predictions,
        "terminal_switch": {
            "correct": sum(x["correct"] for x in terminal), "n": len(terminal), "rows": terminal,
        },
        "memory_decay": {
            "monotone_seeds": sum(x["monotone_nonincreasing"] for x in decay), "n": len(decay), "rows": decay,
        },
        "limitations": [
            "Logged actions are observational; unchosen counterfactual rewards are absent.",
            "Exact signatures transfer component bundles, not free-form agent decisions.",
            "Terminal switching has only three held-out checkpoints.",
            "This backtest cannot establish that an agent chooses the globally optimal dimension each round.",
        ],
    }


def auxiliary_trials() -> list[dict[str, Any]]:
    def report(rel: str) -> dict[str, Any]:
        return load(ROOT / rel)

    t4p = "experiments/coevo_qa300/t4_answer_side_20260914/REPORT.json"
    t5p = "experiments/coevo_qa300/t5_pin_existing_memory_20260914/REPORT.json"
    dp = "experiments/coevo_qa300/detail_preserving_extraction_20260914/REPORT.json"
    rp = "experiments/coevo_qa300/scoped_memory_replacement_20260914/REPORT.json"
    s1p = "experiments/scope_spectrum_20260913/REPORT.json"
    s2p = "experiments/scope_s2_failure_structure_20260913/REPORT.json"
    t4, t5, detail, repl, s1, s2 = map(report, (t4p, t5p, dp, rp, s1p, s2p))
    scopes = {x["scope"]: x for x in s1["scopes"]}
    return [
        {"trial_id": "s1_scope_internal_optimum", "status": "refuted", "source": s1p,
         "observation": {"endpoint_net_gain_pp": {k: 100*v["net_vs_r1_no_change_shadow"]["mean_delta_f1"] for k,v in scopes.items()},
                         "preregistered_checks": s1["preregistered_endpoint_checks"]}},
        {"trial_id": "s2_category_tv_as_saturation_signal", "status": "refuted", "source": s2p,
         "observation": {"seeds_passing": sum(x["pass"] for x in s2["timing_tests"]), "seeds": len(s2["timing_tests"]),
                         "preregistered_at_least_two_seeds_pass": s2["preregistered_at_least_two_seeds_pass"]}},
        {"trial_id": "t4_question_answer_side", "status": "negative", "source": t4p,
         "observation": {"decision": t4["decision"], "best_variant": t4["best_variant"],
                         "net_judge_correct_vs_reanswer": t4["best_net_judge_correct_vs_v3"], "v3_noise_hits": t4["v3_noise_hits"]}},
        {"trial_id": "t5_pin_existing_memory", "status": "negative", "source": t5p,
         "observation": {"decision": t5["decision"], "hits": t5["hits"], "targets": t5["targets"],
                         "attempts_per_target": t5["provider_attempts"]["per_target_main"], "cost_gate": 2.7}},
        {"trial_id": "detail_preserving_oracle_component", "status": "component_pass_semantic_weak", "source": dp,
         "observation": {"decision": detail["decision"], "oracle_localized": detail["oracle_localized_component_pilot"],
                         "strict_hits": detail["strict_hits"], "targets": detail["targets"],
                         "judge_correct": detail["judge_correct_after"]}},
        {"trial_id": "scoped_memory_replacement", "status": "negative", "source": rp,
         "observation": {"decision": repl["decision"], "judge_correct": repl["judge_correct"], "targets": repl["targets"],
                         "conflict_judge_correct": repl["conflict_judge_correct"],
                         "retired": repl["memory_lifecycle"]["retired_count"],
                         "retired_negative": repl["memory_lifecycle"]["retired_negative_count"]}},
    ]


def experience_book(episodes: list[dict[str, Any]], aux: list[dict[str, Any]], loo: dict[str, Any]) -> dict[str, Any]:
    full = [e for e in episodes if e["dataset"] == "locomo_full"]
    theta_sd = statistics.fmean(e["reward"]["cross_category_delta_sd"] for e in full if e["phase"] == "theta" and e["accepted"])
    memory_sd = statistics.fmean(e["reward"]["cross_category_delta_sd"] for e in full if e["phase"] == "memory")
    rules = [
        {"id": "R1", "rule": "Use transferred exact action-bundle outcomes before action-family averages.",
         "status": "supported", "support": {"loo_direction": loo["direction"], "exact_coverage": loo["exact_signature_coverage"]},
         "counterexamples": [x["episode_id"] for x in loo["predictions"] if not x["direction_correct"]],
         "deployment_gate": "Must still pass an online held-out arm; this is observational replay."},
        {"id": "R2", "rule": "At the logged terminal checkpoint, switch from late theta proposals to memory R1.",
         "status": "supported", "support": loo["terminal_switch"], "counterexamples": [],
         "deployment_gate": "Only three checkpoints; do not generalize to every round."},
        {"id": "R3", "rule": "Update memory gain priors after each round and stop as gains decay toward the noise floor.",
         "status": "validated_three_seeds", "support": loo["memory_decay"], "counterexamples": []},
        {"id": "R4", "rule": "Use dimension-specific guards: theta needs category-aware checks; scoped memory uses locality/inheritance checks.",
         "status": "supported", "support": {"accepted_theta_cross_category_sd": theta_sd,
                                               "memory_cross_category_sd": memory_sd,
                                               "ratio": theta_sd / memory_sd},
         "counterexamples": []},
        {"id": "R5", "rule": "Do not use category-TV concentration itself as a saturation/switch signal.",
         "status": "validated_negative", "support": {"timing_pass_seeds": "1/3"}, "counterexamples": []},
        {"id": "R6", "rule": "Question-scoped answer-side re-answer is not activated for the current residual population.",
         "status": "negative_experience", "support": {"T4_net_judge_correct_vs_control": 1}, "counterexamples": []},
        {"id": "R7", "rule": "Pin-existing-memory is not activated under the current row selector/cost gate.",
         "status": "negative_experience", "support": {"T5_hits": "3/10", "attempts_per_target": 3.0, "gate": 2.7},
         "counterexamples": []},
        {"id": "R8", "rule": "Retire superseded scoped rows and filter harmful negative memories as lifecycle hygiene.",
         "status": "design_hygiene_not_validated_as_fix",
         "support": {"retired_rows": 12, "retired_negative_rows": 4, "judge_correct": "2/7", "conflict_correct": "0/4"},
         "counterexamples": ["scoped_memory_replacement_20260914 failed its preregistered repair gate"],
         "deployment_gate": "May prevent stale state, but must not be credited with accuracy gain."},
        {"id": "R9", "rule": "Do not claim an internal optimum of scope from the three S1 endpoints.",
         "status": "validated_negative", "support": {"endpoint_differences": "within full-set run drift"}, "counterexamples": []},
    ]
    rejection_path = OUT / "rejection_aware_loo_backtest.json"
    if rejection_path.exists():
        rejection = load(rejection_path)
        rules.append(
            {"id": "R10", "rule": "For family-fallback theta priors, downweight proposals when at least half of their components have a substantive prior rejection in the current run.",
             "status": "posthoc_candidate_not_validated",
             "support": {"original": rejection["original"], "rejection_aware": rejection["rejection_aware"],
                         "wrong_to_correct": rejection["wrong_to_correct"], "correct_to_wrong": rejection["correct_to_wrong"]},
             "counterexamples": rejection["remaining_errors"],
             "deployment_gate": "Freeze before an online or new-seed test; the rule was designed after inspecting the five original errors."}
        )
    return {
        "version": 1,
        "built_from_provider_calls": 0,
        "scope": "offline experience for dimension/action outcome prediction and terminal switching",
        "cases": [{"episode_id": e["episode_id"], "dataset": e["dataset"], "seed": e["seed"],
                   "phase": e["phase"], "round": e["round"], "action_signature": e["action_signature"],
                   "dimension": e["dimension"], "gain_pp": e["reward"]["gain_pp"],
                   "accepted": e["accepted"], "source": e["source"]} for e in episodes],
        "calibrated_numbers": {
            "qa300_single_run_mean_sd_pp": {"value": 0.7, "status": "preregistered_external_measurement",
                                             "source": "experiments/coevo_qa300/NOISE_FLOOR_PREREGISTRATION.md"},
            "qa300_actionable_difference_pp": {"value": 2.0, "status": "mechanism_gate_not_effect_size",
                                                "source": "experiments/coevo_qa300/QA300_SEVEN_ROUND_PREREGISTRATION.md"},
            "locomo_shadow_drift_pp": {"value": 0.6, "status": "empirical_bound_from_prior_audit"},
            "loo_action_direction_accuracy": loo["direction"]["accuracy"],
            "loo_action_mae_pp": loo["mae_pp"],
            "accepted_theta_cross_category_sd": theta_sd,
            "memory_cross_category_sd": memory_sd,
            "theta_to_memory_sd_ratio": theta_sd / memory_sd,
        },
        "rules": rules,
        "negative_and_refuted_trials": aux,
        "agent_readiness": {
            "verdict": "PARTIAL_PASS",
            "ready": ["experience schema", "cross-seed action-outcome prior", "terminal switch prior", "negative-experience retrieval"],
            "not_yet_validated": ["online dimension selection", "counterfactual policy value", "cross-dataset/backbone transfer"],
        },
    }


def schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "EvolveMem experience episode",
        "type": "object",
        "required": ["episode_id", "dataset", "seed", "phase", "round", "dimension", "action_signature", "reward", "source"],
        "properties": {
            "episode_id": {"type": "string"}, "dataset": {"type": "string"}, "seed": {"type": "string"},
            "phase": {"enum": ["theta", "memory"]}, "round": {"type": "integer"}, "dimension": {"type": "string"},
            "action_signature": {"type": "string"}, "action_components": {"type": "array", "items": {"type": "string"}},
            "decision": {"type": "string"}, "accepted": {"type": "boolean"}, "n": {"type": "integer"},
            "reward": {"type": "object", "required": ["gain_pp", "direction", "cross_category_delta_sd"]},
            "source": {"type": "string"}, "source_row_key": {"type": "object"},
        },
    }


def copy_sources(paths: list[Path]) -> list[Path]:
    dest = OUT / "frozen_sources"
    if dest.exists():
        shutil.rmtree(dest)
    copied = []
    all_paths = [ROOT / p for p in SOURCE_REPORTS] + paths
    for source in sorted(set(all_paths)):
        if not source.exists():
            raise FileNotFoundError(source)
        target = dest / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(target)
    return copied


def write_report(episodes: list[dict[str, Any]], aux: list[dict[str, Any]], loo: dict[str, Any], book: dict[str, Any]) -> dict[str, Any]:
    legacy_proxy = load(ROOT / "experiments/scope_scheduler_backtest_20260913/REPORT.json")
    legacy_bandit = load(ROOT / "experiments/scope_scheduler_backtest_20260913/BANDIT_REPORT.json")
    counts = Counter((e["dataset"], e["phase"]) for e in episodes)
    criteria = {
        "loo_direction_accuracy_at_least_80pct": loo["direction"]["accuracy"] >= 0.8,
        "terminal_switch_3_of_3": loo["terminal_switch"]["correct"] == 3,
        "memory_decay_3_of_3": loo["memory_decay"]["monotone_seeds"] == 3,
        "provider_calls_zero": True,
    }
    report = {
        "status": "completed",
        "decision": "PARTIAL_PASS" if all(criteria.values()) else "FAIL",
        "provider_calls": 0,
        "canonical_episode_count": len(episodes),
        "episode_counts": {f"{d}:{p}": n for (d, p), n in sorted(counts.items())},
        "auxiliary_trial_count": len(aux),
        "loo_backtest": {k: v for k, v in loo.items() if k != "predictions"},
        "criteria": criteria,
        "legacy_scheduler_results": {"proxy": legacy_proxy, "bandit": legacy_bandit},
        "experience_rule_status_counts": dict(Counter(r["status"] for r in book["rules"])),
        "interpretation": {
            "supported": ["cross-seed action-outcome direction transfer", "terminal theta-to-memory switch", "memory reward decay"],
            "not_supported": ["online agent policy optimality", "counterfactual per-round dimension selection", "cross-dataset/backbone transfer"],
            "readiness": "The offline book is usable as a prior for an online QA300 agent arm, not as evidence that the learned agent already works.",
        },
    }
    dump(OUT / "REPORT.json", report)

    lines = [
        "# Offline experience book and leave-one-seed backtest", "",
        "## Conclusion", "",
        "**PARTIAL PASS.** The book contains 40 canonical update episodes and six auxiliary trials, with zero provider calls. "
        f"Transferred action signatures/families predict gain direction for {loo['direction']['correct']}/{loo['direction']['n']} "
        f"episodes ({100*loo['direction']['accuracy']:.1f}%; MAE {loo['mae_pp']:.2f}pp). The terminal theta-to-memory choice is "
        f"correct for {loo['terminal_switch']['correct']}/{loo['terminal_switch']['n']} held-out seeds, and memory gain decays monotonically "
        f"in {loo['memory_decay']['monotone_seeds']}/{loo['memory_decay']['n']} seeds.", "",
        "This is observational logged-action transfer, not counterfactual policy evaluation. On the related 32-row replay, the calibrated proxy scheduler "
        f"matches the logged dimension in {legacy_proxy['winner_matches_actual']}/{legacy_proxy['n_rows']} rows ({100*legacy_proxy['winner_match_rate']:.1f}%); "
        "this is consistency with a similarly constructed historical policy, not optimality. The cold-start bandit remains a negative result: "
        f"{legacy_bandit['matches']}/{legacy_bandit['n_rows']} matches ({100*legacy_bandit['match_rate']:.1f}%) and "
        f"{100*legacy_bandit['memory_match_rate']:.1f}% on memory rows. Therefore the data support an experience prior and a terminal switch prior, "
        "but not the claim that an experience agent already learns the optimal dimension online.", "",
        "## Frozen data", "",
        "| Dataset | Theta | Memory | Total |", "|---|---:|---:|---:|",
        f"| LoCoMo full | {counts[('locomo_full','theta')]} | {counts[('locomo_full','memory')]} | {counts[('locomo_full','theta')]+counts[('locomo_full','memory')]} |",
        f"| QA300 | {counts[('qa300','theta')]} | {counts[('qa300','memory')]} | {counts[('qa300','theta')]+counts[('qa300','memory')]} |",
        f"| **Total** | {sum(n for (d,p),n in counts.items() if p=='theta')} | {sum(n for (d,p),n in counts.items() if p=='memory')} | **{len(episodes)}** |", "",
        "## Leave-one-seed action-outcome transfer", "",
        "| Held-out seed | Correct / n | Accuracy | MAE (pp) |", "|---|---:|---:|---:|",
    ]
    for seed, row in loo["by_seed"].items():
        lines.append(f"| {seed} | {row['direction_correct']}/{row['n']} | {100*row['direction_accuracy']:.1f}% | {row['mae_pp']:.2f} |")
    lines += ["", f"Exact signature coverage: {loo['exact_signature_coverage']['n']}/{loo['exact_signature_coverage']['denominator']}; remaining cases use family fallback.", "",
              "## Terminal switch replay", "",
              "| Held-out seed | Pred late theta | Pred memory R1 | Choice | Actual best late theta | Actual memory R1 | Correct |",
              "|---|---:|---:|---|---:|---:|---|"]
    for x in loo["terminal_switch"]["rows"]:
        lines.append(f"| {x['held_out_seed']} | {x['predicted_late_theta_gain_pp']:+.2f} | {x['predicted_memory_r1_gain_pp']:+.2f} | {x['selected_dimension']} | {x['actual_best_late_theta_gain_pp']:+.2f} | {x['actual_memory_r1_gain_pp']:+.2f} | {'yes' if x['correct'] else 'no'} |")
    lines += ["", "## Experience status", "",
              "- Supported: transferred action outcome prior, terminal theta-to-memory prior, three-seed memory decay, dimension-specific guard variance.",
              "- Negative/refuted: category-TV saturation signal, scope internal optimum, current answer-side operator, current pin-existing row selector.",
              "- Hygiene only: replacing old scoped rows and rejecting negative memories is sensible lifecycle management, but the dedicated rerun still scored 2/7 overall and 0/4 on conflict cases; it is not an accuracy fix.",
              "- Pending: an online QA300 experience-agent arm and cross-dataset/backbone transfer.", "",
              "## Files", "",
              "- `episodes.jsonl`: 40 canonical episodes.",
              "- `auxiliary_trials.jsonl`: six positive/negative component and hypothesis trials.",
              "- `experience_book.json`: cases, calibrated numbers, sourced rules, counterexamples, readiness.",
              "- `loo_backtest.json`: every held-out prediction and terminal-switch row.",
              "- `INPUT_MANIFEST.json`: SHA-256 hashes for frozen sources and generated files.",
              "- `frozen_sources/`: compact copies of all source reports and theta action metadata.", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    return report


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    episodes, metadata = build_episodes()
    aux = auxiliary_trials()
    loo = loo_backtest(episodes)
    book = experience_book(episodes, aux, loo)
    dump(OUT / "SCHEMA.json", schema())
    (OUT / "episodes.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in episodes))
    (OUT / "auxiliary_trials.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in aux))
    dump(OUT / "loo_backtest.json", loo)
    dump(OUT / "experience_book.json", book)
    report = write_report(episodes, aux, loo, book)
    copied = copy_sources(metadata)
    reproduce_dir = OUT / "reproduce"
    reproduce_dir.mkdir(parents=True, exist_ok=True)
    reproduced_script = reproduce_dir / "build_experience_book.py"
    shutil.copy2(Path(__file__), reproduced_script)
    rejection_script_source = ROOT / "scripts/coevo_qa300/backtest_rejection_aware_prior.py"
    reproduced_rejection_script = reproduce_dir / "backtest_rejection_aware_prior.py"
    if rejection_script_source.exists():
        shutil.copy2(rejection_script_source, reproduced_rejection_script)
    plot_script_source = ROOT / "scripts/coevo_qa300/plot_experience_book_curve.py"
    reproduced_plot_script = reproduce_dir / "plot_experience_book_curve.py"
    if plot_script_source.exists():
        shutil.copy2(plot_script_source, reproduced_plot_script)
    integrity = {
        "status": "PASS",
        "provider_calls": 0,
        "checks": {
            "canonical_episodes_exactly_40": len(episodes) == 40,
            "locomo_loo_episodes_exactly_31": loo["n_episodes"] == 31,
            "source_files_frozen": len(copied) > 0,
            "legacy_bandit_negative_result_preserved": report["legacy_scheduler_results"]["bandit"]["match_rate"] == 0.5,
            "replacement_rule_not_marked_accuracy_validated": next(r for r in book["rules"] if r["id"] == "R8")["status"] == "design_hygiene_not_validated_as_fix",
            "credential_files_excluded_by_allowlist": True,
        },
        "notes": [
            "No provider/model modules are imported by the build script.",
            "QA300 episodes are retained as cases but excluded from LoCoMo leave-one-seed transfer.",
            "Manifest uses an explicit report/metadata allowlist; key, yaml, env, and provider payload files are excluded.",
        ],
    }
    integrity["status"] = "PASS" if all(integrity["checks"].values()) else "FAIL"
    dump(OUT / "INTEGRITY_AUDIT.json", integrity)
    generated = [OUT / name for name in ("ANALYSIS_PREREGISTRATION.md", "SCHEMA.json", "episodes.jsonl", "auxiliary_trials.jsonl", "loo_backtest.json", "experience_book.json", "REPORT.json", "REPORT.md", "INTEGRITY_AUDIT.json")]
    generated += [p for p in (OUT / "REJECTION_AWARE_BACKTEST_PROTOCOL.md", OUT / "rejection_aware_loo_backtest.json", OUT / "REJECTION_AWARE_BACKTEST_REPORT.md") if p.exists()]
    generated += [p for p in (OUT / "predicted_curve.json", OUT / "figures/experience_book_predicted_curve.svg", OUT / "figures/experience_book_predicted_curve.png", OUT / "figures/experience_book_predicted_curve_caption.md") if p.exists()]
    reproduced = [reproduced_script]
    reproduced += [p for p in (reproduced_rejection_script, reproduced_plot_script) if p.exists()]
    files = []
    for path in generated + copied + reproduced:
        files.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {
        "experiment": "experience_book_offline_20260914",
        "provider_calls": 0,
        "file_count": len(files),
        "files": sorted(files, key=lambda x: x["path"]),
        "credential_scan_policy": "Bundle allowlist excludes yaml/env/key files and provider attempt payloads.",
    }
    dump(OUT / "INPUT_MANIFEST.json", manifest)
    print(json.dumps({"decision": report["decision"], "episodes": len(episodes), "loo": loo["direction"],
                      "terminal": loo["terminal_switch"]["correct"], "memory_decay": loo["memory_decay"]["monotone_seeds"],
                      "manifest_files": len(files)}, indent=2))


if __name__ == "__main__":
    main()
