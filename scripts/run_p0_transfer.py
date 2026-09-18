#!/usr/bin/env python3
"""P0-C conversation-held-out transfer for the experience agent.

The adaptation phase is run on the 252-question adaptation split only.  The
48 held-out questions are never passed to the agent until the final two fresh
evaluations (baseline and frozen post-adaptation state).  This wrapper uses
the same qwen3.6-flash answer/retrieval operators as the online agent and
keeps a separate freeze manifest and lossless data bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import statistics
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
BASE = ROOT / "experiments/p0_p1_completion_20260915/transfer"
INPUT = BASE / "adaptation_input"
AGENT_OUT = BASE / "adaptation_agent"
EVAL_OUT = BASE / "heldout_eval"
PREREG = BASE.parent / "PREREGISTRATION.md"
SPLIT_PREP = ROOT / "scripts/prepare_p0_transfer.py"
QA_SOURCE = ROOT / "refine-logs/subset_ablation_20260910_v3/locomo_qa.json"
SESSIONS_SOURCE = ROOT / "refine-logs/subset_ablation_20260910_v3/locomo_sessions.json"
R0_SOURCE = ROOT / "experiments/coevo_qa300/quick_r0_minimal_20260912/rounds/r0/eval.jsonl"
M0_SOURCE = ROOT / "refine-logs/repair_strategy_step0_v2_20260907/inputs/M0.json"
BOOK_DIR = ROOT / "experiments/coevo_qa300/experience_book_offline_20260914"
AGENT_SCRIPT = ROOT / "scripts/coevo_qa300/run_experience_agent_online.py"
MODEL = "qwen3.6-flash"
SEED = 20260910


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text())


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def qid(item: dict) -> str:
    return str((item.get("meta") or {}).get("qid") or item.get("qid") or "")


def conv(item: dict) -> str:
    return qid(item).rsplit("-", 1)[0]


def prepare() -> dict:
    """Create the split-local inputs and freeze their hashes, provider-free."""
    # Re-run the deterministic split helper so a stale hand-edited split cannot
    # silently enter the transfer experiment.
    import subprocess
    subprocess.run([sys.executable, str(SPLIT_PREP)], check=True, cwd=ROOT)
    qa = load(QA_SOURCE)
    adaptation_ids = set(load(BASE / "adaptation_qids.json"))
    heldout_ids = set(load(BASE / "heldout_qids.json"))
    if adaptation_ids & heldout_ids or len(adaptation_ids) != 252 or len(heldout_ids) != 48:
        raise RuntimeError("unexpected or overlapping transfer split")
    if len(qa) != 300 or {qid(x) for x in qa} != adaptation_ids | heldout_ids:
        raise RuntimeError("split qids do not cover the frozen QA300 population")

    INPUT.mkdir(parents=True, exist_ok=True)
    adaptation_qa = [x for x in qa if qid(x) in adaptation_ids]
    # Keep the complete session file byte-for-byte: the retrieval/memory
    # implementation expects its normal session catalog, while target choice
    # is controlled exclusively by the adaptation QA list.
    (INPUT / "locomo_qa.json").write_text(json.dumps(adaptation_qa, ensure_ascii=False, indent=2) + "\n")
    shutil.copy2(SESSIONS_SOURCE, INPUT / "locomo_sessions.json")
    # Retain a filtered R0 as an audit artifact even though the transfer run
    # uses a fresh R0 evaluation to avoid inheriting held-out answers.
    r0 = rows(R0_SOURCE)
    r0_adapt = [x for x in r0 if str(x.get("qid")) in adaptation_ids]
    (INPUT / "r0_adaptation.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in r0_adapt))

    required = [
        PREREG, SPLIT_PREP, QA_SOURCE, SESSIONS_SOURCE, R0_SOURCE, M0_SOURCE,
        Path(__file__).resolve(), AGENT_SCRIPT,
        BOOK_DIR / "experience_book.json", BOOK_DIR / "episodes.jsonl",
        BOOK_DIR / "loo_backtest.json", BOOK_DIR / "rejection_aware_loo_backtest.json",
        INPUT / "locomo_qa.json", INPUT / "locomo_sessions.json", INPUT / "r0_adaptation.jsonl",
        BASE / "adaptation_qids.json", BASE / "heldout_qids.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("missing transfer input(s): " + ", ".join(missing))
    manifest = {
        "experiment": "p0_c_conversation_heldout_transfer",
        "seed": SEED,
        "model": MODEL,
        "temperature": 0.0,
        "adaptation_n": len(adaptation_qa),
        "heldout_n": len(heldout_ids),
        "split_rule": "sorted conversation IDs, every fifth conversation held out",
        "policy": "experience-agent component_guard_v2; fresh adaptation R0; frozen before held-out eval",
        "provider_calls_before_prepare": 0,
        "heldout_exclusion": "held-out qids are not passed to diagnosis, target selection, manager, book update, prompt selection, or guard calibration",
        "files": {str(p.relative_to(ROOT)): sha(p) for p in required},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    save(BASE / "freeze_manifest.json", manifest)
    save(BASE / "status.json", {"status": "prepared", "provider_calls": 0,
                                 "adaptation_n": len(adaptation_qa), "heldout_n": len(heldout_ids)})
    return manifest


def verify() -> dict:
    manifest = load(BASE / "freeze_manifest.json")
    for rel, expected in manifest["files"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"freeze mismatch: {rel}")
    return manifest


def _configure_agent():
    """Import and configure the existing online agent without changing it."""
    # The module reads these at import time, but explicit assignment below also
    # makes the protocol obvious and protects callers that already imported it.
    os.environ["EXPERIENCE_AGENT_RUN_NAME"] = "p0_c_transfer_adaptation_agent"
    os.environ["EXPERIENCE_AGENT_POLICY"] = "component_guard_v2"
    os.environ["EXPERIENCE_AGENT_FRESH_R0"] = "1"
    import importlib
    # The online runner is a script module under scripts/coevo_qa300 rather
    # than an installed package.  Add that directory explicitly before the
    # import; this keeps the transfer invocation reproducible from the project
    # root and makes the provider-free prepare failure-safe.
    agent_dir = ROOT / "scripts" / "coevo_qa300"
    if str(agent_dir) not in sys.path:
        sys.path.insert(0, str(agent_dir))
    agent = importlib.import_module("run_experience_agent_online")
    agent.OUT = AGENT_OUT
    agent.SUBSET = INPUT
    agent.R0_PATH = INPUT / "r0_adaptation.jsonl"
    agent.SEED = SEED
    agent.POLICY = "component_guard_v2"
    agent.FRESH_R0 = True
    agent.PREREG = PREREG
    return agent


def _eval_subset(label: str, qa_items: list[dict], memories: list[dict], theta: dict,
                 out: Path) -> list[dict]:
    """Freshly evaluate only the supplied qids with frozen state."""
    from sentence_transformers import SentenceTransformer
    import run_frozen_memory_mechanism_ablation as base
    import run_staged_a1r2_m as mstep
    import run_quick_a1_a3 as q

    sessions = load(SESSIONS_SOURCE)
    embed = SentenceTransformer(str(base.EMBED), device="cpu")
    ctx = mstep.context(out, embed, qa_items, sessions, memories)
    ctx.seed = SEED
    return q.eval_phase(ctx, label, memories, qa_items, theta, None)


def _metrics(before: list[dict], after: list[dict]) -> dict:
    b = {str(x["qid"]): x for x in before}
    a = {str(x["qid"]): x for x in after}
    if set(a) != set(b):
        raise RuntimeError("baseline/final qid sets differ")
    deltas = [float(a[k].get("f1", 0.0)) - float(b[k].get("f1", 0.0)) for k in sorted(a)]
    by_conv: dict[str, list[float]] = {}
    for k, d in zip(sorted(a), deltas):
        by_conv.setdefault(k.rsplit("-", 1)[0], []).append(d)
    return {
        "n": len(deltas),
        "baseline_f1_percent": 100 * statistics.fmean(float(b[k].get("f1", 0.0)) for k in sorted(b)),
        "final_f1_percent": 100 * statistics.fmean(float(a[k].get("f1", 0.0)) for k in sorted(a)),
        "delta_pp": 100 * statistics.fmean(deltas),
        "improved_n": sum(x > 0 for x in deltas),
        "harmed_n": sum(x < 0 for x in deltas),
        "unchanged_n": sum(x == 0 for x in deltas),
        "conversation_deltas_pp": {k: 100 * statistics.fmean(v) for k, v in sorted(by_conv.items())},
    }


def run() -> dict:
    verify()
    save(BASE / "status.json", {"status": "running", "stage": "adaptation", "time": time.time()})
    agent = _configure_agent()
    # This call is provider-free and writes the agent-local manifest.  The
    # outer freeze manifest was already written before it.
    agent.prepare()
    agent.run()
    if not (AGENT_OUT / "completed.json").exists():
        raise RuntimeError("adaptation agent did not produce completed.json")

    full_qa = load(QA_SOURCE)
    adaptation_ids = set(load(BASE / "adaptation_qids.json"))
    heldout_ids = set(load(BASE / "heldout_qids.json"))
    adaptation_qa = [x for x in full_qa if qid(x) in adaptation_ids]
    heldout_qa = [x for x in full_qa if qid(x) in heldout_ids]
    completed = load(AGENT_OUT / "completed.json")
    trajectory = completed.get("trajectory") or []
    if not trajectory:
        raise RuntimeError("adaptation trajectory is empty")
    final_round = max(int(x["round"]) for x in trajectory)
    final_memories = load(AGENT_OUT / f"rounds/r{final_round}/memory_snapshot.json")
    final_theta = load(AGENT_OUT / f"rounds/r{final_round}/theta.json")
    from evolvemem.evolution import weak_initial_config
    initial_theta = __import__("run_quick_a1_a3", fromlist=["asdict"]).asdict(weak_initial_config())
    initial_memories = load(M0_SOURCE)

    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    save(BASE / "status.json", {"status": "running", "stage": "heldout_baseline", "time": time.time()})
    heldout_before = _eval_subset("heldout/baseline", heldout_qa, initial_memories, initial_theta,
                                  EVAL_OUT / "baseline")
    save(BASE / "status.json", {"status": "running", "stage": "heldout_final", "time": time.time()})
    heldout_after = _eval_subset("heldout/final", heldout_qa, final_memories, final_theta,
                                 EVAL_OUT / "final")
    adaptation_final = rows(AGENT_OUT / f"rounds/r{final_round}/eval.jsonl")
    # Save lossless, explicit evaluation records rather than only aggregates.
    def write_rows(path: Path, values: list[dict]):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(v, ensure_ascii=False, default=str) + "\n" for v in values))
    write_rows(BASE / "heldout_baseline.jsonl", heldout_before)
    write_rows(BASE / "heldout_final.jsonl", heldout_after)
    write_rows(BASE / "adaptation_final.jsonl", adaptation_final)
    result = {
        "status": "completed",
        "experiment": "p0_c_conversation_heldout_transfer",
        "seed": SEED,
        "model": MODEL,
        "adaptation": {
            "n": len(adaptation_final),
            "r0_f1_percent": 100 * float(trajectory[0]["f1"]),
            "r7_f1_percent": 100 * statistics.fmean(float(x.get("f1", 0.0)) for x in adaptation_final),
            "trajectory": trajectory,
            "actions": load(AGENT_OUT / "decision_history.json"),
        },
        "heldout": _metrics(heldout_before, heldout_after),
        "policy_freeze": {
            "heldout_outcomes_read_after_adaptation": True,
            "heldout_qids_in_adaptation_input": 0,
            "book_updates_from_heldout": 0,
            "guard_calibration_from_heldout": 0,
        },
        "claim_boundary": "Conversation-held-out transfer of one frozen experience-agent policy; held-out qids are fresh evaluations and never influence adaptation.",
    }
    save(BASE / "REPORT.json", result)
    lines = ["# P0-C conversation-held-out transfer", "", "Status: **COMPLETED**", "",
             f"Adaptation: {result['adaptation']['r0_f1_percent']:.2f}% → {result['adaptation']['r7_f1_percent']:.2f}% ({result['adaptation']['n']} qids).",
             f"Held-out: {result['heldout']['baseline_f1_percent']:.2f}% → {result['heldout']['final_f1_percent']:.2f}% ({result['heldout']['delta_pp']:+.2f} pp; {result['heldout']['n']} qids).", "",
             "| Split | n | Baseline F1 | Final F1 | Δ (pp) | Improved | Harmed |", "|---|---:|---:|---:|---:|---:|---:|"]
    h = result["heldout"]
    lines.append(f"| held-out conversations | {h['n']} | {h['baseline_f1_percent']:.2f}% | {h['final_f1_percent']:.2f}% | {h['delta_pp']:+.2f} | {h['improved_n']} | {h['harmed_n']} |")
    lines += ["", result["claim_boundary"]]
    (BASE / "REPORT.md").write_text("\n".join(lines) + "\n")
    save(BASE / "status.json", {"status": "completed", "stage": "done", "time": time.time(),
                                 "heldout_n": h["n"]})
    return result


def package() -> dict:
    if not (BASE / "REPORT.json").exists() or load(BASE / "REPORT.json").get("status") != "completed":
        raise RuntimeError("transfer is not complete")
    artifact_dir = ROOT / "artifacts/experiment_bundles"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    dest = artifact_dir / "p0_p1_p0_c_transfer_ALL_DATA.tar.xz"
    files = []
    for p in sorted(BASE.rglob("*")):
        if not p.is_file() or p.name == "bundle_verification.json" or ".DS_Store" in p.name:
            continue
        rel = p.relative_to(ROOT)
        if re.search(r"(^|/)[^/]*(key|secret|credential)[^/]*$", str(rel), re.I) or p.suffix in {".env", ".yaml", ".yml"}:
            raise RuntimeError(f"credential-like file in bundle: {rel}")
        files.append(p)
    manifest = {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in files}
    with tarfile.open(dest, "w:xz", preset=6) as tf:
        for p in files:
            tf.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        payload = json.dumps({"lossless": True, "files": manifest}, ensure_ascii=False, indent=2).encode()
        info = tarfile.TarInfo("FILE_MANIFEST.json"); info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with tarfile.open(dest, "r:xz") as tf:
        for rel, expected in manifest.items():
            data = tf.extractfile(tf.getmember(rel)).read()
            if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise RuntimeError(f"bundle verification failed: {rel}")
    result = {"archive": str(dest), "bytes": dest.stat().st_size, "sha256": sha(dest),
              "source_files": len(files), "within_100MB": dest.stat().st_size <= 100_000_000,
              "credentials_included": False, "lossless": True}
    save(BASE / "bundle_verification.json", result)
    if not result["within_100MB"]:
        raise RuntimeError("ALL_DATA exceeds 100MB; no data were removed")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "run", "report", "package"])
    args = p.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(), indent=2, ensure_ascii=False))
    elif args.command == "run":
        print(json.dumps(run(), indent=2, ensure_ascii=False))
    elif args.command == "report":
        print((BASE / "REPORT.json").read_text())
    else:
        print(json.dumps(package(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
