"""Zero-leakage R0..R7 EvoSpace v2 evolution loop and frozen test deployment.

Enforces strict data isolation and Exploit-Before-Expand progressive regularization:
- `evolve_arm()` accepts ONLY `train_bundle` and `val_bundle` — test data is NEVER passed in!
- R1 exploits E_0 = {R0, P0} before admitting advanced capabilities.
- R>=2 expands at most 1 capability ONLY on rollback/stagnation (< +0.5 pp Val) or uncovered component.
- Atomic edit budget default `max_edits=1`, Train safety guardrail `-2.0 pp`.
"""

from __future__ import annotations

import json
import logging
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .capabilities import (
    ARM_SPECS,
    CAPABILITY_FIELDS,
    CAPABILITY_REGISTRY,
    E0_CAPABILITIES,
    SCHEDULED_ORDER,
    ArmSpec,
    HarnessState,
    default_h0,
    format_capability_menu,
    gate1_static_harnesses,
    validate_and_apply_patch,
)
from .data_splits import SplitBundle
from .harness_runner import ConversationMemoryStore, SplitEvalSummary, evaluate_split
from .llm_client import LLMClient
from .scoring import evaluate_predictions, export_mr1_predictions
from .trace_miner import RollbackRecord, diagnose_train

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _weighted_dev_f1(train_f1: float, val_f1: float, n_train: int, n_val: int) -> float:
    total = max(1, int(n_train) + int(n_val))
    return (int(n_train) * float(train_f1) + int(n_val) * float(val_f1)) / total


def _evaluate_acceptance_gate(
    *,
    cur_train_f1: float,
    cand_train_f1: float,
    cur_val_f1: float,
    cand_val_f1: float,
    train_regression_tol: float,
    m2_enabled: bool,
    cand_val_escalation: float,
    val_escalation_cap: float = 0.40,
    n_train: int = 152,
    n_val: int = 81,
) -> tuple[bool, list[str], str, float]:
    """Sample-weighted dual-split anti-noise acceptance gate (Train + Val ONLY, zero Test access).

    DevF1 = (n_train * TrainF1 + n_val * ValF1) / (n_train + n_val)
    dDev  = (cand_DevF1 - cur_DevF1) * 100

    Candidate is accepted ONLY if all 3 hold:
      1. Train safety guardrail: cand_train_f1 >= cur_train_f1 - train_regression_tol (-2.0 pp).
      2. M2 budget guardrail (when enabled): val_escalation <= 0.40 (5 pp small-sample buffer).
      3. Anti-noise positive condition (any 1 of 3):
         (a) dVal >= +0.80 pp AND dDev >= 0.00 pp  -> accept_reason="val_gain"
         (b) dVal >= +0.50 pp AND dTrain >= +0.50 pp -> accept_reason="dual_gain"
         (c) dVal >= 0.00 pp AND dDev >= +0.80 pp -> accept_reason="weighted_dev_gain"
    """
    delta_val_pp = (cand_val_f1 - cur_val_f1) * 100.0
    delta_train_pp = (cand_train_f1 - cur_train_f1) * 100.0
    cur_dev_f1 = _weighted_dev_f1(cur_train_f1, cur_val_f1, n_train, n_val)
    cand_dev_f1 = _weighted_dev_f1(cand_train_f1, cand_val_f1, n_train, n_val)
    delta_dev_pp = (cand_dev_f1 - cur_dev_f1) * 100.0

    train_safe = cand_train_f1 >= (cur_train_f1 - train_regression_tol - 1e-9)
    esc_safe = (not m2_enabled) or (cand_val_escalation <= val_escalation_cap + 1e-9)

    accept_reason = ""
    if delta_val_pp >= 0.8 - 1e-9 and delta_dev_pp >= -1e-9:
        accept_reason = "val_gain"
    elif delta_val_pp >= 0.5 - 1e-9 and delta_train_pp >= 0.5 - 1e-9:
        accept_reason = "dual_gain"
    elif delta_val_pp >= -1e-9 and delta_dev_pp >= 0.8 - 1e-9:
        accept_reason = "weighted_dev_gain"
    val_positive = bool(accept_reason)

    reject_reasons: list[str] = []
    if not val_positive:
        reject_reasons.append(
            f"val_gain_below_noise_floor (dVal={delta_val_pp:+.2f}pp, dTrain={delta_train_pp:+.2f}pp, "
            f"dDev={delta_dev_pp:+.2f}pp; need [dVal>=+0.80pp & dDev>=0.00pp] "
            "or [dVal>=+0.50pp & dTrain>=+0.50pp] or [dVal>=0.00pp & dDev>=+0.80pp])"
        )
    if not train_safe:
        reject_reasons.append(
            f"train_regressed ({cand_train_f1*100:.2f} < {(cur_train_f1 - train_regression_tol)*100:.2f})"
        )
    if not esc_safe:
        reject_reasons.append(
            f"val_escalation_exceeded ({cand_val_escalation:.3f} > {val_escalation_cap:.2f})"
        )
    accepted = bool(train_safe and val_positive and esc_safe)
    return accepted, reject_reasons, (accept_reason if accepted else ""), delta_dev_pp


def _build_component_status(
    *,
    bottleneck_vector: dict[str, float],
    active_caps: list[str],
    unopened: list[str],
    consecutive_rollbacks_by_comp: dict[str, int],
    saturated_caps: set[str],
) -> dict[str, dict[str, Any]]:
    status: dict[str, dict[str, Any]] = {}
    for comp in ("R", "P", "M"):
        admitted_new = [
            c
            for c in active_caps
            if c in CAPABILITY_REGISTRY
            and CAPABILITY_REGISTRY[c].component == comp
            and not CAPABILITY_REGISTRY[c].in_e0
        ]
        comp_unopened = [
            c
            for c in unopened
            if c in CAPABILITY_REGISTRY and CAPABILITY_REGISTRY[c].component == comp
        ]
        comp_sat = [
            c
            for c in sorted(saturated_caps)
            if c in CAPABILITY_REGISTRY and CAPABILITY_REGISTRY[c].component == comp
        ]
        status[comp] = {
            "residual_share": float(bottleneck_vector.get(f"p_{comp}", 0.0)),
            "admitted_beyond_e0_count": len(admitted_new),
            "admitted_beyond_e0": admitted_new,
            "saturated_capabilities": comp_sat,
            "unopened_capabilities": [
                {
                    "id": cid,
                    "name": CAPABILITY_REGISTRY[cid].name,
                    "summary": CAPABILITY_REGISTRY[cid].summary,
                }
                for cid in comp_unopened
            ],
            "unopened_ids": comp_unopened,
            "recent_consecutive_rollbacks": int(consecutive_rollbacks_by_comp.get(comp, 0)),
        }
    return status


def _meta_evolve_step(
    *,
    arm: ArmSpec,
    round_idx: int,
    diagnosis: dict[str, Any],
    active_caps: list[str],
    rollback_history: list[RollbackRecord],
    prev_accepted: bool,
    prev_delta_val_pp: float,
    consecutive_rollbacks_by_comp: dict[str, int],
    saturated_caps: set[str],
    admitted_comp_history: list[str],
    accepted_rounds: int = 0,
    tried_e0_caps: set[str] | list[str] | tuple[str, ...] | None = None,
    llm: LLMClient,
    rng: random.Random,
    seed: int,
) -> dict[str, Any]:
    """Execute META-EVOLVE with Exploit-Before-Expand + capability-level saturation awareness."""
    active_set = set(active_caps)
    unopened = [c for c in arm.registry_pool if c not in active_set]
    bvec = diagnosis["attribution"]["bottleneck_vector"]
    comp_status = _build_component_status(
        bottleneck_vector=bvec,
        active_caps=active_caps,
        unopened=unopened,
        consecutive_rollbacks_by_comp=consecutive_rollbacks_by_comp,
        saturated_caps=saturated_caps,
    )

    if not unopened or arm.mode in ("limited", "full", "gepa_prompt_only", "all_on"):
        return {
            "decision": "keep",
            "admitted_capability": None,
            "priority_hint": None,
            "rationale": f"Arm '{arm.arm_id}' keeps edit space fixed ({len(unopened)} unopened).",
            "gate_trigger": "fixed_arm",
            "component_status": comp_status,
            "saturation_redirect_comps": [],
            "saturated_capabilities": sorted(saturated_caps),
            "json_valid": True,
        }

    if arm.mode in ("scheduled_no_hint", "scheduled_hint"):
        sched = [c for c in SCHEDULED_ORDER if c in unopened]
        chosen = sched[0] if sched else unopened[0]
        return {
            "decision": "expand",
            "admitted_capability": chosen,
            "priority_hint": chosen if arm.use_priority_hint else None,
            "rationale": f"Scheduled expansion round {round_idx}: admit {chosen}.",
            "gate_trigger": "scheduled",
            "component_status": comp_status,
            "saturation_redirect_comps": [],
            "saturated_capabilities": sorted(saturated_caps),
            "json_valid": True,
        }

    if arm.mode == "random":
        if rng.random() < 0.65:
            chosen = rng.choice(unopened)
            return {
                "decision": "expand",
                "admitted_capability": chosen,
                "priority_hint": None,
                "rationale": f"Random budget-matched expansion round {round_idx}: admit {chosen}.",
                "gate_trigger": "random",
                "component_status": comp_status,
                "saturation_redirect_comps": [],
                "saturated_capabilities": sorted(saturated_caps),
                "json_valid": True,
            }
        return {
            "decision": "keep",
            "admitted_capability": None,
            "priority_hint": None,
            "rationale": f"Random schedule chose keep at round {round_idx}.",
            "gate_trigger": "random_keep",
            "component_status": comp_status,
            "saturation_redirect_comps": [],
            "saturated_capabilities": sorted(saturated_caps),
            "json_valid": True,
        }

    # ── Dynamic arms (`dynamic_hint` and `dynamic_no_hint`): Strict Exploit-Before-Expand ──
    dom = diagnosis["dominant_component"]
    # Rule 1: Round 1 ALWAYS exploits E_0 = {R0, P0} first before expanding!
    if round_idx == 1:
        return {
            "decision": "keep",
            "admitted_capability": None,
            "priority_hint": None,
            "rationale": "Exploit-Before-Expand (R1): first optimize foundational E_0 capabilities (P0/R0) before expanding.",
            "gate_trigger": "exploit_r1_e0",
            "component_status": comp_status,
            "saturation_redirect_comps": [],
            "saturated_capabilities": sorted(saturated_caps),
            "json_valid": True,
        }

    # Rule 1b: E_0 basis closure — if round <= 2, no edit has been accepted yet, and at least one
    # foundational E_0 capability has never been tried, hold 1 extra keep round to finish E_0 exploration
    # before triggering the first expand (prevents premature lock-out after an R1 rollback).
    tried_e0 = {str(c).strip() for c in (tried_e0_caps or ()) if str(c).strip()}
    untried_e0 = [c for c in E0_CAPABILITIES if c in active_set and c not in tried_e0]
    if round_idx <= 2 and accepted_rounds == 0 and untried_e0:
        return {
            "decision": "keep",
            "admitted_capability": None,
            "priority_hint": None,
            "rationale": (
                f"Exploit-Before-Expand (R{round_idx}): no positive gain yet and foundational E_0 "
                f"capability(ies) {untried_e0} remain untried; finish E_0 basis exploration before expanding."
            ),
            "gate_trigger": "exploit_e0_basis",
            "component_status": comp_status,
            "saturation_redirect_comps": [],
            "saturated_capabilities": sorted(saturated_caps),
            "json_valid": True,
        }

    # Rule 2: Round >= 2 allows expansion ONLY if:
    #   (a) previous round rolled back OR Val improvement stagnated (< +0.5 pp), OR
    #   (b) dominant_component has NO capability currently unlocked in active_caps.
    stagnated_or_rolled_back = (not prev_accepted) or (prev_delta_val_pp < 0.5)
    uncovered_dominant = not any(CAPABILITY_REGISTRY[c].component == dom for c in active_caps)

    if not stagnated_or_rolled_back and not uncovered_dominant:
        return {
            "decision": "keep",
            "admitted_capability": None,
            "priority_hint": None,
            "rationale": (
                f"Exploit-Before-Expand: previous round succeeded (+{prev_delta_val_pp:.2f} pp Val >= +0.5 pp) "
                f"and component '{dom}' is already covered in E_t; keep exploiting before expanding."
            ),
            "gate_trigger": "exploit_productive_keep",
            "component_status": comp_status,
            "saturation_redirect_comps": [],
            "saturated_capabilities": sorted(saturated_caps),
            "json_valid": True,
        }

    trigger_reason = (
        "uncovered_dominant_component"
        if uncovered_dominant and not stagnated_or_rolled_back
        else ("rollback_previous_round" if not prev_accepted else f"stagnated_delta_val_{prev_delta_val_pp:.2f}pp")
    )

    # Rule 3: Capability-Level Saturation (NEVER hides orthogonal unopened capabilities in `dom`, e.g., M2 after M1!)
    # Redirect to secondary components ONLY when:
    #   (a) ALL capabilities of `dom` are already unlocked in E_t (true component exhaustion), OR
    #   (b) `dom` has already unlocked >= 2 extension capabilities beyond E_0, OR
    #   (c) the last 2 consecutive `expand` steps BOTH chose `dom` AND another component d' has
    #       residual_share >= 0.15 with 0 newly unlocked extension capabilities.
    dom_fully_exhausted = (
        len(comp_status[dom]["unopened_ids"]) == 0
        or comp_status[dom]["admitted_beyond_e0_count"] >= 2
    )
    two_consec_dom_expands = (
        len(admitted_comp_history) >= 2
        and admitted_comp_history[-1] == dom
        and admitted_comp_history[-2] == dom
    )
    underserved_comps = sorted(
        [
            comp
            for comp in ("R", "P", "M")
            if comp != dom
            and comp_status[comp]["residual_share"] >= 0.15
            and comp_status[comp]["admitted_beyond_e0_count"] == 0
            and bool(comp_status[comp]["unopened_ids"])
        ],
        key=lambda c: comp_status[c]["residual_share"],
        reverse=True,
    )
    other_open_comps = sorted(
        [
            comp
            for comp in ("R", "P", "M")
            if comp != dom and bool(comp_status[comp]["unopened_ids"])
        ],
        key=lambda c: comp_status[c]["residual_share"],
        reverse=True,
    )

    saturation_redirect_comps: list[str] = []
    if dom_fully_exhausted and other_open_comps:
        saturation_redirect_comps = underserved_comps if underserved_comps else other_open_comps
    elif two_consec_dom_expands and underserved_comps:
        saturation_redirect_comps = underserved_comps

    if saturation_redirect_comps:
        eligible_unopened = [
            c for c in unopened if CAPABILITY_REGISTRY[c].component in set(saturation_redirect_comps)
        ]
        saturation_instruction = (
            f"COMPONENT EXHAUSTION / BALANCE GUARD: Component '{dom}' is fully expanded or was expanded twice "
            f"consecutively. You MUST now expand an underserved component with remaining gap: "
            f"{saturation_redirect_comps} (eligible capabilities: {eligible_unopened}). "
            f"Prefer the component with the highest residual share first.\n"
        )
    else:
        eligible_unopened = list(unopened)
        dom_unopened_ids = comp_status[dom]["unopened_ids"]
        sat_note = (
            f" Note: already-unlocked capability(ies) {sorted(saturated_caps)} rolled back and are marked saturated, "
            f"so admitting an ORTHOGONAL unopened capability (such as {dom_unopened_ids} in dominant component '{dom}') "
            "is strongly preferred over keeping."
            if saturated_caps and dom_unopened_ids
            else ""
        )
        saturation_instruction = (
            f"- Prioritize admitting an unopened capability aligned with dominant_component='{dom}' "
            f"(available in '{dom}': {dom_unopened_ids}) or a high-residual underserved component "
            f"based on bottleneck_vector (p_M={bvec.get('p_M')}, p_R={bvec.get('p_R')}, p_P={bvec.get('p_P')})."
            f"{sat_note}\n"
        )

    aligned_unopened = [c for c in eligible_unopened if CAPABILITY_REGISTRY[c].component == dom]
    payload = {
        "round": round_idx,
        "expansion_trigger": trigger_reason,
        "dominant_component": dom,
        "bottleneck_vector": bvec,
        "saturated_capabilities": sorted(saturated_caps),
        "component_status": comp_status,
        "saturation_redirect_comps": saturation_redirect_comps,
        "error_stats": diagnosis["attribution"]["error_stats"],
        "mined_failure_patterns": diagnosis["mined_failure_patterns"],
        "active_capabilities": sorted(active_caps),
        "unopened_capabilities": [
            {
                "id": cid,
                "component": CAPABILITY_REGISTRY[cid].component,
                "name": CAPABILITY_REGISTRY[cid].name,
                "summary": CAPABILITY_REGISTRY[cid].summary,
            }
            for cid in eligible_unopened
        ],
        "recent_rollbacks": [rb.to_dict() for rb in rollback_history[-4:]],
    }
    prompt = (
        "Expansion is now eligible because of `expansion_trigger`. Decide whether to KEEP E_t or EXPAND it by "
        "admitting ONE high-impact capability from `unopened_capabilities`.\n"
        f"{saturation_instruction}"
        "- Review each component's residual share (p_M, p_R, p_P) and each unopened capability's distinct mechanism "
        "(e.g., M1 post-write consolidation/linking vs M2 read-time evidence-gated source lookup vs R1 multi-view hybrid retrieval).\n"
        "- Choose 'keep' ONLY if an already-unlocked, non-saturated capability in E_t still has an obvious untried improvement.\n\n"
        f"{json.dumps(payload, ensure_ascii=False)}\n\n"
        "Return ONLY a JSON object:\n"
        '{"decision": "expand" or "keep", "admitted_capability": "<cap_id from unopened_capabilities or null>", "rationale": "<= 35 words"}'
    )

    def _validate(obj: Any) -> tuple[bool, str]:
        if not isinstance(obj, dict):
            return False, "Output must be a JSON object"
        dec = str(obj.get("decision") or "").strip().lower()
        if dec not in ("expand", "keep"):
            return False, "decision must be 'expand' or 'keep'"
        cap = obj.get("admitted_capability")
        if dec == "expand":
            if str(cap) not in set(eligible_unopened):
                return (
                    False,
                    f"admitted_capability={cap!r} must be one of {eligible_unopened} "
                    f"(respecting component balance guidance if active)",
                )
        return True, ""

    res = llm.chat_json(
        [
            {"role": "system", "content": "You govern progressive capability admission for self-evolution. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        validator=_validate,
        max_tokens=256,
        temperature=0.0,
        phase="evolution_meta_evolve",
        max_retries=2,
        seed=seed + round_idx * 10,
    )

    if res.json_valid and isinstance(res.parsed, dict):
        dec = str(res.parsed["decision"]).strip().lower()
        admitted = str(res.parsed["admitted_capability"]) if dec == "expand" else None
        rationale = str(res.parsed.get("rationale") or "").strip()
    else:
        if saturation_redirect_comps:
            top_comp = saturation_redirect_comps[0]
            admitted = comp_status[top_comp]["unopened_ids"][0]
        else:
            admitted = aligned_unopened[0] if aligned_unopened else eligible_unopened[0]
        dec = "expand"
        rationale = f"Fallback aligned admission ({admitted}) after JSON parse error."

    return {
        "decision": dec,
        "admitted_capability": admitted,
        "priority_hint": admitted if (dec == "expand" and arm.use_priority_hint) else None,
        "rationale": rationale,
        "gate_trigger": trigger_reason,
        "component_status": comp_status,
        "saturation_redirect_comps": saturation_redirect_comps,
        "saturated_capabilities": sorted(saturated_caps),
        "json_valid": res.json_valid,
        "retries_used": res.retries_used,
    }


def _check_revert_just_accepted(
    harness: HarnessState,
    cand: HarnessState,
    patch: dict[str, Any],
    prev_accepted_caps: set[str],
) -> str | None:
    """Deterministic anti-revert guard applied uniformly across ALL arms.

    If the immediately preceding round was accepted and modified capability c,
    block obvious disable/reset-to-default operations on capability c so the
    optimizer proposes a constructive complementary edit instead.
    """
    if not prev_accepted_caps:
        return None
    for edit in patch.get("edits") or []:
        if not isinstance(edit, dict):
            continue
        cap_id = str(edit.get("capability") or "").strip()
        if cap_id not in prev_accepted_caps:
            continue
        for field_name in sorted(CAPABILITY_FIELDS.get(cap_id, set())):
            if field_name.startswith("enable_") and (
                getattr(harness, field_name, False) is True
                and getattr(cand, field_name, False) is False
            ):
                return (
                    f"revert_just_accepted_capability: cannot disable '{field_name}' (True -> False) "
                    f"on capability '{cap_id}' which was just accepted with positive gain in the previous round. "
                    "Prefer tuning a complementary active capability or refining another active lever."
                )
        if cap_id == "M1":
            if harness.dedup_sim_threshold < 1.0 and cand.dedup_sim_threshold >= 1.0:
                return (
                    "revert_just_accepted_capability: cannot reset M1 dedup_sim_threshold to 1.0 (off) "
                    "immediately after M1 was accepted in the previous round. "
                    "Prefer tuning a complementary active capability or refining another active lever."
                )
            if harness.neighbor_link_hops > 0 and cand.neighbor_link_hops == 0:
                return (
                    "revert_just_accepted_capability: cannot reset M1 neighbor_link_hops to 0 (off) "
                    "immediately after M1 was accepted in the previous round. "
                    "Prefer tuning a complementary active capability or refining another active lever."
                )
            if harness.include_rich_provenance is True and cand.include_rich_provenance is False:
                return (
                    "revert_just_accepted_capability: cannot disable M1 include_rich_provenance (True -> False) "
                    "immediately after M1 was accepted in the previous round. "
                    "Prefer tuning a complementary active capability or refining another active lever."
                )
    return None


def _propose_edit_step(
    *,
    round_idx: int,
    harness: HarnessState,
    active_caps: list[str],
    diagnosis: dict[str, Any],
    priority_hint: str | None,
    rollback_history: list[RollbackRecord],
    seen_signatures: set[str],
    consecutive_p1_rejects: int,
    saturated_caps: set[str] | None = None,
    prev_accepted_caps: list[str] | set[str] | None = None,
    prev_round_accepted: bool | None = None,
    llm: LLMClient,
    max_edits: int,
    seed: int,
) -> tuple[bool, HarnessState, dict[str, Any]]:
    """Call frozen backbone EDIT to propose 1..max_edits valid atomic edits within active_caps."""
    menu = format_capability_menu(active_caps)
    hint_line = (
        f"MANDATORY PRIORITY HINT: Your edit in this round MUST target capability '{priority_hint}' "
        f"(edits[0].capability == '{priority_hint}').\n"
        if priority_hint
        else ""
    )
    prev_acc_set = {str(c).strip() for c in (prev_accepted_caps or ()) if str(c).strip()}
    prev_was_accepted = bool(prev_acc_set) if prev_round_accepted is None else bool(prev_round_accepted)
    just_accepted_note = (
        f"JUST-ACCEPTED CAPABILITY GUARD: Capability(ies) {sorted(prev_acc_set)} were just enabled/modified "
        "and accepted with positive gain in the previous round — do NOT disable them or reset their knobs back to off/default.\n"
        if (prev_was_accepted and prev_acc_set)
        else ""
    )
    sat_list = sorted(c for c in (saturated_caps or set()) if c in set(active_caps))
    sat_note = (
        f"SATURATED CAPABILITIES NOTE: {sat_list} recently rolled back on the current incumbent. "
        "Prefer targeting another non-saturated active capability unless you have a genuinely distinct parameter change.\n"
        if (sat_list and priority_hint is None)
        else ""
    )
    p1_stall_note = (
        "DIAGNOSTIC NOTE: Edits to P1 have been rejected 2+ consecutive times on the current incumbent. "
        "Consider exploring other unlocked capabilities in active_caps (e.g., R0, R1, R2, M1, M2, P0, P2) "
        "instead of repeating minor P1 rewrites.\n"
        if (consecutive_p1_rejects >= 2 and priority_hint is None)
        else ""
    )

    rule6_keep_guidance = (
        " On a 'keep' round after a productive edit, prefer tuning a complementary active capability "
        "that has not yet been tuned (another untried active capability) or refining another active lever."
        if prev_was_accepted
        else ""
    )

    edit_word = "1 single atomic edit" if max_edits == 1 else f"1 to {max_edits} concrete edits"
    state_view = harness.to_dict()
    err_stats = diagnosis["attribution"]["error_stats"]
    prompt = (
        f"Propose {edit_word} to improve the agent harness on the mined failure patterns.\n"
        f"{hint_line}"
        f"{just_accepted_note}"
        f"{sat_note}"
        f"{p1_stall_note}"
        "STRICT RULES:\n"
        f"1. You may ONLY edit capabilities in active_caps = {sorted(active_caps)} (at most {max_edits} edit(s) in 'edits').\n"
        "2. Every parameter value MUST strictly obey the allowed domain shown below.\n"
        "3. Do NOT repeat ANY previously evaluated harness state (including R0 baseline or prior accepted/rejected configs) or produce a no-op.\n"
        "4. For P1 (reflective_prompt_rules): ONLY write direct imperative answering rules (<=25 words) for the QA model "
        "(e.g., concise yet complete phrasing, exact entity/natural-date preservation, full comma-separated lists). "
        "NEVER start with meta-commands like 'Add a rule to...' or 'Revise...' and NEVER mention retrieval/system terms "
        "(dense retrieval, BM25, top-k, vector, RRF) in P1!\n"
        "5. For P1, pass "
        '`"changes": {"rule_op": {"op": "add_rule"|"revise_rule"|"remove_rule", "rule": "<=25 words direct answering rule>", "index": 0}}`.\n'
        "6. Do NOT disable or revert a capability parameter that was just enabled and accepted with positive gain in the previous round "
        "(e.g., do not flip an enabled feature back to False or reset dedup_sim_threshold to 1.0 / neighbor_link_hops to 0)."
        f"{rule6_keep_guidance}\n\n"
        f"Allowed Capabilities & Parameter Domains:\n{menu}\n\n"
        f"Current Harness State:\n{json.dumps(state_view, ensure_ascii=False)}\n\n"
        f"Train Diagnosis & Length Stats:\n{json.dumps({'dominant_component': diagnosis['dominant_component'], 'error_stats': err_stats, 'mined_failure_patterns': diagnosis['mined_failure_patterns'], 'evidence_summary': diagnosis['evidence_summary'], 'bottleneck_vector': diagnosis['attribution']['bottleneck_vector']}, ensure_ascii=False)}\n\n"
        f"Recent Rollbacks (DO NOT REPEAT):\n{json.dumps([rb.to_dict() for rb in rollback_history[-5:]], ensure_ascii=False)}\n\n"
        "Return ONLY a JSON object:\n"
        '{\n'
        '  "edits": [\n'
        '    {"capability": "<cap_id>", "changes": {"<param>": "<value>"}}\n'
        '  ],\n'
        '  "rationale": "<= 40 words"\n'
        '}'
    )

    validated_holder: dict[str, HarnessState] = {}

    def _validate(obj: Any) -> tuple[bool, str]:
        ok, cand, err = validate_and_apply_patch(harness, active_caps, obj, max_edits=max_edits)
        if not ok:
            return False, err
        if priority_hint is not None:
            edited_caps = [str(e.get("capability") or "").strip() for e in (obj.get("edits") or [])]
            if not edited_caps or edited_caps[0] != priority_hint:
                return (
                    False,
                    f"priority_hint='{priority_hint}' is active this round. "
                    f"Your edit MUST target capability '{priority_hint}' (got {edited_caps}).",
                )
        revert_err = _check_revert_just_accepted(harness, cand, obj, prev_acc_set)
        if revert_err:
            return False, revert_err
        if cand.signature() in seen_signatures:
            return (
                False,
                "Proposed patch reproduces an already-evaluated harness state (such as R0 or a prior round). "
                "Propose a genuinely new parameter value or capability change.",
            )
        validated_holder["cand"] = cand
        return True, ""

    res = llm.chat_json(
        [
            {"role": "system", "content": "You propose strictly valid structured harness edits. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        validator=_validate,
        max_tokens=640,
        temperature=0.2,
        phase="evolution_meta_edit",
        max_retries=2,
        seed=seed + round_idx * 100,
    )

    if res.json_valid and "cand" in validated_holder:
        cand = validated_holder["cand"]
        return True, cand, {
            "raw_patch": res.parsed,
            "valid": True,
            "retries_used": res.retries_used,
            "capabilities_edited": [str(e.get("capability")) for e in (res.parsed.get("edits") or [])],
            "rationale": str(res.parsed.get("rationale") or ""),
            "candidate_signature": cand.signature(),
        }

    return False, harness.clone(), {
        "raw_patch": res.parsed,
        "raw_content": res.content[:800],
        "valid": False,
        "retries_used": res.retries_used,
        "capabilities_edited": [],
        "rationale": "Failed schema/domain validation after retries.",
        "candidate_signature": harness.signature(),
    }


def _find_regressed_examples(
    prev_eval: SplitEvalSummary,
    cand_eval: SplitEvalSummary,
) -> tuple[int, list[dict[str, str]]]:
    prev_by_q = {r.qid: r for r in prev_eval.rows}
    regressed = []
    for r in cand_eval.rows:
        p = prev_by_q.get(r.qid)
        if p is not None and (p.f1 - r.f1) >= 0.2:
            regressed.append((p.f1 - r.f1, r, p))
    regressed.sort(key=lambda x: -x[0])
    top2 = [
        {
            "qid": r.qid,
            "question": r.question[:120],
            "prev_pred": p.response[:80],
            "new_pred": r.response[:80],
            "f1_drop": f"{p.f1:.2f}->{r.f1:.2f}",
        }
        for _, r, p in regressed[:2]
    ]
    return len(regressed), top2


def evolve_arm(
    *,
    arm_id: str,
    train_bundle: SplitBundle,
    val_bundle: SplitBundle,
    store: ConversationMemoryStore,
    llm: LLMClient,
    output_dir: Path,
    rounds: int = 7,
    max_edits: int = 1,
    train_regression_tol: float = 0.02,
    seed: int = 42,
    concurrency: int = 16,
    initial_harness: HarnessState | None = None,
) -> dict[str, Any]:
    """Run R0..R{rounds} evolution STRICTLY on train_bundle + val_bundle (ZERO test access)."""
    for b in (train_bundle, val_bundle):
        if "test" in b.name.lower():
            raise ValueError(f"Zero-leakage guard violated: test bundle '{b.name}' passed into evolve_arm!")

    arm = ARM_SPECS[arm_id]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    t_start = time.perf_counter()
    ledger_before = llm.ledger.snapshot()

    if arm.mode == "all_on":
        h_all = gate1_static_harnesses()["S4_AllOn"]
        tr0 = evaluate_split(
            bundle=train_bundle, harness=h_all, store=store, llm=llm,
            concurrency=concurrency, phase_prefix="evolution_eval", extract_phase="evolution_extract",
        )
        va0 = evaluate_split(
            bundle=val_bundle, harness=h_all, store=store, llm=llm,
            concurrency=concurrency, phase_prefix="evolution_eval", extract_phase="evolution_extract",
        )
        _write_json(out_dir / "best_harness.json", h_all.to_dict())
        _write_json(out_dir / "admission_timeline.json", [])
        summary = {
            "arm_id": arm_id,
            "seed": seed,
            "rounds": 0,
            "best_round": 0,
            "r0_train_f1": round(tr0.mean_f1 * 100.0, 2),
            "r0_val_f1": round(va0.mean_f1 * 100.0, 2),
            "best_val_f1": round(va0.mean_f1 * 100.0, 2),
            "best_train_f1": round(tr0.mean_f1 * 100.0, 2),
            "rollback_rate": 0.0,
            "admitted_capabilities": [],
            "n_distinct_admitted": 0,
            "admitted_components": [],
            "final_active_capabilities": list(arm.initial_caps),
            "meta_json_valid_rate": 1.0,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "evolution_tokens": llm.ledger.phase_delta(ledger_before),
        }
        _write_json(out_dir / "evolution_summary.json", summary)
        return {"best_harness": h_all, "summary": summary, "timeline": []}

    harness = initial_harness.clone() if initial_harness is not None else default_h0()
    active_caps: list[str] = list(arm.initial_caps)
    rollback_history: list[RollbackRecord] = []
    timeline: list[dict[str, Any]] = []

    logger.info("[%s seed=%d] R0 baseline eval on Train (%d) & Val (%d)...", arm_id, seed, len(train_bundle.qas), len(val_bundle.qas))
    cur_train = evaluate_split(
        bundle=train_bundle, harness=harness, store=store, llm=llm,
        concurrency=concurrency, phase_prefix="evolution_eval", extract_phase="evolution_extract",
    )
    cur_val = evaluate_split(
        bundle=val_bundle, harness=harness, store=store, llm=llm,
        concurrency=concurrency, phase_prefix="evolution_eval", extract_phase="evolution_extract",
    )

    best_harness = harness.clone()
    best_val_f1 = cur_val.mean_f1
    best_train_f1 = cur_train.mean_f1
    best_dev_f1 = _weighted_dev_f1(cur_train.mean_f1, cur_val.mean_f1, cur_train.n_qas, cur_val.n_qas)
    best_round = 0

    r0_dir = out_dir / "rounds" / "r0"
    _write_json(r0_dir / "harness_state.json", harness.to_dict())
    _write_json(r0_dir / "train_eval.json", cur_train.to_summary_dict())
    _write_json(r0_dir / "val_eval.json", cur_val.to_summary_dict())
    _write_json(
        r0_dir / "summary.json",
        {
            "round": 0,
            "active_caps": list(active_caps),
            "train_f1": round(cur_train.mean_f1 * 100.0, 2),
            "val_f1": round(cur_val.mean_f1 * 100.0, 2),
            "dev_f1": round(best_dev_f1 * 100.0, 2),
            "val_escalation_rate": round(cur_val.escalation_rate, 4),
            "val_avg_words": round(cur_val.avg_pred_words, 2),
            "accepted": True,
        },
    )

    accepted_count = 0
    rejected_count = 0
    admitted_log: list[dict[str, Any]] = []
    prev_accepted = True
    prev_round_accepted = False
    prev_delta_val_pp = 0.0
    prev_accepted_caps: list[str] = []
    tried_e0_caps: set[str] = set()
    # Global deduplication across R0 and ALL previously evaluated candidates (accepted or rejected)
    seen_harness_signatures: set[str] = {harness.signature()}
    consecutive_p1_rejects = 0
    consecutive_rollbacks_by_comp: dict[str, int] = {"R": 0, "P": 0, "M": 0}
    saturated_caps: set[str] = set()
    admitted_comp_history: list[str] = []

    for r in range(1, rounds + 1):
        r_dir = out_dir / "rounds" / f"r{r}"
        train_mems_by_conv = {
            cid: store.get_index(conv, harness, phase="evolution_extract", llm=llm)[0]
            for cid, conv in train_bundle.conversations.items()
        }

        # 1. DIAGNOSE (strictly on D_train)
        diag = diagnose_train(
            train_eval=cur_train,
            train_memories_by_conv=train_mems_by_conv,
            harness=harness,
            active_caps=active_caps,
            registry_pool=arm.registry_pool,
            rollback_history=rollback_history,
            llm=llm,
            seed=seed + r,
        )
        _write_json(r_dir / "diagnosis.json", diag)

        # 2. META-EVOLVE (Exploit-Before-Expand + E_0 Basis Closure + Capability-Level Saturation)
        meta = _meta_evolve_step(
            arm=arm,
            round_idx=r,
            diagnosis=diag,
            active_caps=active_caps,
            rollback_history=rollback_history,
            prev_accepted=prev_accepted,
            prev_delta_val_pp=prev_delta_val_pp,
            consecutive_rollbacks_by_comp=consecutive_rollbacks_by_comp,
            saturated_caps=saturated_caps,
            admitted_comp_history=admitted_comp_history,
            accepted_rounds=accepted_count,
            tried_e0_caps=tried_e0_caps,
            llm=llm,
            rng=rng,
            seed=seed + r * 31,
        )
        _write_json(r_dir / "meta_evolve.json", meta)

        admitted = meta.get("admitted_capability")
        if meta.get("decision") == "expand" and admitted and admitted not in active_caps:
            active_caps.append(admitted)
            admitted_comp = CAPABILITY_REGISTRY[admitted].component
            admitted_comp_history.append(admitted_comp)
            admitted_log.append(
                {
                    "round": r,
                    "capability": admitted,
                    "component": admitted_comp,
                    "name": CAPABILITY_REGISTRY[admitted].name,
                }
            )

        # 3. EDIT (atomic max_edits=1, global seen_harness_signatures dedup, anti-revert guard, hard priority_hint)
        edit_ok, cand_harness, edit_meta = _propose_edit_step(
            round_idx=r,
            harness=harness,
            active_caps=active_caps,
            diagnosis=diag,
            priority_hint=meta.get("priority_hint"),
            rollback_history=rollback_history,
            seen_signatures=seen_harness_signatures,
            consecutive_p1_rejects=consecutive_p1_rejects,
            saturated_caps=saturated_caps,
            prev_accepted_caps=prev_accepted_caps,
            prev_round_accepted=prev_round_accepted,
            llm=llm,
            max_edits=max_edits,
            seed=seed + r * 97,
        )
        _write_json(r_dir / "edit.json", edit_meta)
        _write_json(r_dir / "harness_state.json", cand_harness.to_dict())

        if not edit_ok:
            rejected_count += 1
            prev_accepted = False
            prev_round_accepted = False
            prev_delta_val_pp = 0.0
            prev_accepted_caps = []
            cur_dev_f1 = _weighted_dev_f1(cur_train.mean_f1, cur_val.mean_f1, cur_train.n_qas, cur_val.n_qas)
            rb = RollbackRecord(
                round_idx=r,
                capabilities_edited=[],
                patch_summary="invalid_json_or_noop",
                patch_signature=cand_harness.signature(),
                delta_train=0.0,
                delta_val=0.0,
                reason="invalid_edit_proposal",
                regressed_count_train=0,
            )
            rollback_history.append(rb)
            r_sum = {
                "round": r,
                "dominant_component": diag["dominant_component"],
                "bottleneck_vector": diag["attribution"]["bottleneck_vector"],
                "bottleneck_counts": diag["attribution"]["bottleneck_counts"],
                "meta_decision": meta["decision"],
                "gate_trigger": meta.get("gate_trigger"),
                "saturation_redirect_comps": meta.get("saturation_redirect_comps", []),
                "active_caps": list(active_caps),
                "admitted": admitted,
                "priority_hint": meta.get("priority_hint"),
                "capabilities_edited": [],
                "delta_dev_pp": 0.0,
                "accepted": False,
                "accept_reason": "",
                "reject_reason": "invalid_edit_proposal",
                "incumbent_train_f1": round(cur_train.mean_f1 * 100.0, 2),
                "incumbent_val_f1": round(cur_val.mean_f1 * 100.0, 2),
                "incumbent_dev_f1": round(cur_dev_f1 * 100.0, 2),
            }
            _write_json(r_dir / "summary.json", r_sum)
            timeline.append(r_sum)
            continue

        # Record EVERY evaluated candidate signature globally (whether accepted or rejected)
        seen_harness_signatures.add(cand_harness.signature())

        # 4. Dual-Split Validation Gate (D_train + D_val ONLY; -2.0 pp train tolerance)
        cand_train = evaluate_split(
            bundle=train_bundle, harness=cand_harness, store=store, llm=llm,
            concurrency=concurrency, phase_prefix="evolution_eval", extract_phase="evolution_extract",
        )
        cand_val = evaluate_split(
            bundle=val_bundle, harness=cand_harness, store=store, llm=llm,
            concurrency=concurrency, phase_prefix="evolution_eval", extract_phase="evolution_extract",
        )
        _write_json(r_dir / "train_eval.json", cand_train.to_summary_dict())
        _write_json(r_dir / "val_eval.json", cand_val.to_summary_dict())

        delta_val_pp = (cand_val.mean_f1 - cur_val.mean_f1) * 100.0
        delta_train_pp = (cand_train.mean_f1 - cur_train.mean_f1) * 100.0
        cand_dev_f1 = _weighted_dev_f1(cand_train.mean_f1, cand_val.mean_f1, cand_train.n_qas, cand_val.n_qas)
        accepted, reject_reasons, accept_reason, delta_dev_pp = _evaluate_acceptance_gate(
            cur_train_f1=cur_train.mean_f1,
            cand_train_f1=cand_train.mean_f1,
            cur_val_f1=cur_val.mean_f1,
            cand_val_f1=cand_val.mean_f1,
            train_regression_tol=train_regression_tol,
            m2_enabled=cand_harness.enable_source_lookup,
            cand_val_escalation=cand_val.escalation_rate,
            val_escalation_cap=0.40,
            n_train=cur_train.n_qas,
            n_val=cur_val.n_qas,
        )

        edited_caps = list(edit_meta.get("capabilities_edited") or [])
        for c in edited_caps:
            if c in E0_CAPABILITIES:
                tried_e0_caps.add(c)
        edited_comps = {
            CAPABILITY_REGISTRY[c].component
            for c in edited_caps
            if c in CAPABILITY_REGISTRY
        }
        if accepted:
            accepted_count += 1
            prev_accepted = True
            prev_round_accepted = True
            prev_delta_val_pp = delta_val_pp
            prev_accepted_caps = list(edited_caps)
            consecutive_p1_rejects = 0
            for c in edited_caps:
                saturated_caps.discard(c)
            for comp in edited_comps:
                consecutive_rollbacks_by_comp[comp] = 0
            harness = cand_harness
            cur_train = cand_train
            cur_val = cand_val
            if (cand_val.mean_f1 > best_val_f1 + 1e-9) or (
                abs(cand_val.mean_f1 - best_val_f1) <= 1e-9 and cand_dev_f1 > best_dev_f1 + 1e-9
            ):
                best_harness = cand_harness.clone()
                best_val_f1 = cand_val.mean_f1
                best_train_f1 = cand_train.mean_f1
                best_dev_f1 = cand_dev_f1
                best_round = r
        else:
            rejected_count += 1
            prev_accepted = False
            prev_round_accepted = False
            prev_delta_val_pp = 0.0
            prev_accepted_caps = []
            for c in edited_caps:
                saturated_caps.add(c)
            for comp in edited_comps:
                consecutive_rollbacks_by_comp[comp] = consecutive_rollbacks_by_comp.get(comp, 0) + 1
            if "P1" in edited_caps:
                consecutive_p1_rejects += 1
            else:
                consecutive_p1_rejects = 0
            reg_cnt, reg_top2 = _find_regressed_examples(cur_train, cand_train)
            rollback_history.append(
                RollbackRecord(
                    round_idx=r,
                    capabilities_edited=edited_caps,
                    patch_summary=edit_meta.get("rationale", "")[:120],
                    patch_signature=cand_harness.signature(),
                    delta_train=cand_train.mean_f1 - cur_train.mean_f1,
                    delta_val=cand_val.mean_f1 - cur_val.mean_f1,
                    reason="; ".join(reject_reasons),
                    regressed_count_train=reg_cnt,
                    top_regressed_examples=reg_top2,
                )
            )

        incumbent_dev_f1 = _weighted_dev_f1(cur_train.mean_f1, cur_val.mean_f1, cur_train.n_qas, cur_val.n_qas)
        r_sum = {
            "round": r,
            "dominant_component": diag["dominant_component"],
            "bottleneck_vector": diag["attribution"]["bottleneck_vector"],
            "bottleneck_counts": diag["attribution"]["bottleneck_counts"],
            "meta_decision": meta["decision"],
            "gate_trigger": meta.get("gate_trigger"),
            "saturation_redirect_comps": meta.get("saturation_redirect_comps", []),
            "saturated_capabilities": sorted(saturated_caps),
            "admitted": admitted,
            "priority_hint": meta.get("priority_hint"),
            "active_caps": list(active_caps),
            "capabilities_edited": edited_caps,
            "patch": edit_meta.get("raw_patch"),
            "cand_train_f1": round(cand_train.mean_f1 * 100.0, 2),
            "cand_val_f1": round(cand_val.mean_f1 * 100.0, 2),
            "cand_dev_f1": round(cand_dev_f1 * 100.0, 2),
            "delta_train_pp": round(delta_train_pp, 2),
            "delta_val_pp": round(delta_val_pp, 2),
            "delta_dev_pp": round(delta_dev_pp, 2),
            "cand_val_escalation": round(cand_val.escalation_rate, 4),
            "cand_val_avg_words": round(cand_val.avg_pred_words, 2),
            "incumbent_train_f1": round(cur_train.mean_f1 * 100.0, 2),
            "incumbent_val_f1": round(cur_val.mean_f1 * 100.0, 2),
            "incumbent_dev_f1": round(incumbent_dev_f1 * 100.0, 2),
            "accepted": accepted,
            "accept_reason": accept_reason,
            "reject_reason": "; ".join(reject_reasons) if not accepted else "",
        }
        _write_json(r_dir / "summary.json", r_sum)
        timeline.append(r_sum)
        bv = diag["attribution"]["bottleneck_vector"]
        logger.info(
            "[%s R%d] dom=%s (M=%.2f/R=%.2f/P=%.2f) dec=%s(%s,redir=%s) admit=%s edit=%s cand_tr=%.2f cand_val=%.2f(d=%+.2f,dDev=%+.2f) esc=%.2f -> %s (best_val=%.2f@R%d)",
            arm_id,
            r,
            diag["dominant_component"],
            bv["p_M"],
            bv["p_R"],
            bv["p_P"],
            meta["decision"],
            meta.get("gate_trigger"),
            meta.get("saturation_redirect_comps", []),
            admitted,
            edit_meta.get("capabilities_edited", []),
            cand_train.mean_f1 * 100.0,
            cand_val.mean_f1 * 100.0,
            delta_val_pp,
            delta_dev_pp,
            cand_val.escalation_rate,
            f"ACCEPT({accept_reason})" if accepted else "REJECT",
            best_val_f1 * 100.0,
            best_round,
        )

    total_attempts = accepted_count + rejected_count
    rollback_rate = (rejected_count / total_attempts) if total_attempts else 0.0
    distinct_admitted = sorted({a["capability"] for a in admitted_log})
    distinct_components = sorted({a["component"] for a in admitted_log})

    snap = llm.ledger.snapshot()
    r0_summary = json.loads((r0_dir / "summary.json").read_text(encoding="utf-8"))
    summary = {
        "arm_id": arm_id,
        "seed": seed,
        "rounds": rounds,
        "max_edits": max_edits,
        "train_regression_tol_pp": round(train_regression_tol * 100.0, 2),
        "best_round": best_round,
        "r0_train_f1": round(r0_summary["train_f1"], 2),
        "r0_val_f1": round(r0_summary["val_f1"], 2),
        "best_train_f1": round(best_train_f1 * 100.0, 2),
        "best_val_f1": round(best_val_f1 * 100.0, 2),
        "val_gain_pp": round(best_val_f1 * 100.0 - r0_summary["val_f1"], 2),
        "accepted_rounds": accepted_count,
        "rejected_rounds": rejected_count,
        "rollback_rate": round(rollback_rate, 4),
        "admitted_capabilities": admitted_log,
        "n_distinct_admitted": len(distinct_admitted),
        "admitted_components": distinct_components,
        "final_active_capabilities": list(active_caps),
        "best_reflective_rules": list(best_harness.reflective_rules),
        "best_m1_consolidation": {
            "enable_memory_consolidation": best_harness.enable_memory_consolidation,
            "dedup_sim_threshold": best_harness.dedup_sim_threshold,
            "include_rich_provenance": best_harness.include_rich_provenance,
            "neighbor_link_hops": best_harness.neighbor_link_hops,
        },
        "meta_json_valid_rate": snap["totals"]["meta_json_valid_rate"],
        "evolution_tokens": llm.ledger.phase_delta(ledger_before),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "frozen_at": _utc_now(),
    }

    _write_json(out_dir / "best_harness.json", best_harness.to_dict())
    _write_json(out_dir / "admission_timeline.json", timeline)
    _write_json(out_dir / "evolution_summary.json", summary)
    return {"best_harness": best_harness, "summary": summary, "timeline": timeline}


def evaluate_frozen_harness(
    *,
    harness: HarnessState,
    test_bundle: SplitBundle,
    store: ConversationMemoryStore,
    llm: LLMClient,
    output_dir: Path,
    concurrency: int = 16,
    judge_client: LLMClient | None = None,
    judge_concurrency: int = 16,
) -> dict[str, Any]:
    """Single-pass zero-leakage evaluation of a frozen HarnessState on held-out Test."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    before_snap = llm.ledger.snapshot()

    mem_counts: dict[str, int] = {}
    for conv_id, conv in test_bundle.conversations.items():
        mems, _ = store.get_index(conv, harness, phase="test_ingestion", llm=llm)
        mem_counts[conv_id] = len(mems)
    after_ingest = llm.ledger.snapshot()
    ingest_tokens = llm.ledger.phase_delta(before_snap, "test_ingestion")

    eval_summary = evaluate_split(
        bundle=test_bundle,
        harness=harness,
        store=store,
        llm=llm,
        concurrency=concurrency,
        phase_prefix="test_infer",
        extract_phase="test_ingestion",
    )
    infer_tokens = llm.ledger.phase_delta(after_ingest, "test_infer")

    pred_rows = [
        {
            "qid": r.qid,
            "conv_id": r.conv_id,
            "question": r.question,
            "answer": r.answer,
            "response": r.response,
            "category": r.category,
        }
        for r in eval_summary.rows
    ]
    export_mr1_predictions(pred_rows, out_dir / "predictions.json")

    eval_metrics_by_conv, scores = evaluate_predictions(
        pred_rows,
        judge_client=judge_client,
        judge_concurrency=judge_concurrency,
    )
    _write_json(out_dir / "eval_metrics.json", eval_metrics_by_conv)
    _write_json(out_dir / "scores.json", scores)

    from collections import Counter
    esc_reasons = dict(Counter(r.escalation_reason for r in eval_summary.rows if r.escalated))

    n = max(1, eval_summary.n_qas)
    telemetry = {
        "split_name": test_bundle.name,
        "conv_ids": test_bundle.conv_ids,
        "memory_counts_by_conv": mem_counts,
        "n_test": eval_summary.n_qas,
        "harness_signature": harness.signature(),
        "escalation_rate": round(eval_summary.escalation_rate, 4),
        "escalation_reasons": esc_reasons,
        "abstention_rate": round(eval_summary.abstention_rate, 4),
        "avg_pred_words": round(eval_summary.avg_pred_words, 2),
        "test_ingestion_tokens": ingest_tokens,
        "test_inference_tokens": infer_tokens,
        "avg_infer_tokens": round(infer_tokens["total_tokens"] / n, 1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "evaluated_at": _utc_now(),
        "ledger_snapshot": llm.ledger.snapshot(),
    }
    _write_json(out_dir / "telemetry.json", telemetry)
    _write_json(out_dir / "per_query_details.json", [r.to_dict() for r in eval_summary.rows])

    return {
        "scores": scores,
        "telemetry": telemetry,
        "eval_summary": eval_summary.to_summary_dict(),
    }
