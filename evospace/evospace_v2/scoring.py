"""Exact Memory-R1 scoring alignment bridge (F1, BLEU-1, LLM-as-a-Judge) & predictions exporter.

Ported directly from yansikuan/memory-r1/eval/metrics/utils.py and llm_judge.py so
internal Train/Val F1 and final Test F1/B1/J match Memory-R1 to the last decimal.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .llm_client import LLMClient, parse_json_robust

# Official LoCoMo category mapping (Memory-R1 Table 1, Cat 5 excluded)
LOCOMO_CATEGORY_NAMES: dict[int, str] = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
}

MR1_ACCURACY_PROMPT = """
Your task is to label an answer to a question as ’CORRECT’ or ’WRONG’. You will be given the following data:
    (1) a question (posed by one user to another user), 
    (2) a ’gold’ (ground truth) answer, 
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT. 

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG. 
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label".
"""


def simple_tokenize(text: Any) -> list[str]:
    """Exact tokenizer from memory-r1/eval/metrics/utils.py."""
    s = str(text)
    return s.lower().replace(".", " ").replace(",", " ").replace("!", " ").replace("?", " ").split()


def mr1_token_f1(prediction: Any, reference: Any) -> float:
    """Exact set-based token F1 from memory-r1/eval/metrics/utils.py."""
    if not prediction or not reference:
        return 0.0
    pred = str(prediction).strip()
    ref = str(reference).strip()
    pred_tokens = set(simple_tokenize(pred))
    ref_tokens = set(simple_tokenize(ref))
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = pred_tokens & ref_tokens
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(ref_tokens)
    return (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def _nltk_word_tokenize(text: str) -> list[str]:
    try:
        import nltk
        nltk_dir = os.environ.get("NLTK_DATA")
        if nltk_dir and nltk_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_dir)
        return nltk.word_tokenize(text)
    except Exception:
        return re.findall(r"\w+|[^\w\s]", text)


def mr1_bleu1(prediction: Any, reference: Any) -> float:
    """Exact BLEU-1 from memory-r1/eval/metrics/utils.py (SmoothingFunction.method1)."""
    if not prediction or not reference:
        return 0.0
    pred_clean = str(prediction).strip().replace(".", " ")
    ref_clean = str(reference).strip().replace(".", " ")
    pred_tokens = _nltk_word_tokenize(pred_clean.lower())
    ref_tokens = [_nltk_word_tokenize(ref_clean.lower())]
    if not pred_tokens or not ref_tokens[0]:
        return 0.0
    try:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
        return float(
            sentence_bleu(
                ref_tokens,
                pred_tokens,
                weights=(1, 0, 0, 0),
                smoothing_function=SmoothingFunction().method1,
            )
        )
    except Exception:
        # Pure-Python BLEU-1 with SmoothingFunction.method1 fallback (epsilon=0.1)
        from collections import Counter
        import math
        p_counts = Counter(pred_tokens)
        r_counts = Counter(ref_tokens[0])
        clipped = sum(min(c, r_counts[w]) for w, c in p_counts.items())
        p_len = len(pred_tokens)
        r_len = len(ref_tokens[0])
        prec = (clipped / p_len) if clipped > 0 else (0.1 / p_len)
        bp = 1.0 if p_len > r_len else math.exp(1.0 - r_len / max(p_len, 1))
        return float(bp * prec)


def mr1_metrics(prediction: Any, reference: Any) -> dict[str, float]:
    """Exact Memory-R1 per-item F1, BLEU-1, and exact_match."""
    if not prediction or not reference:
        return {"exact_match": 0.0, "f1": 0.0, "bleu1": 0.0}
    pred = str(prediction).strip()
    ref = str(reference).strip()
    return {
        "exact_match": float(int(pred.lower() == ref.lower())),
        "f1": mr1_token_f1(pred, ref),
        "bleu1": mr1_bleu1(pred, ref),
    }


def export_mr1_predictions(rows: list[dict[str, Any]], out_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Export predictions.json matching yansikuan/memory-r1/eval/evals.py schema."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cat = int(row.get("category", 0))
        if cat == 5:
            continue
        conv_id = str(row["conv_id"])
        grouped[conv_id].append(
            {
                "qid": str(row.get("qid", "")),
                "conv_id": conv_id,
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "response": str(row["response"]),
                "category": cat,
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(grouped, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(grouped)


def _extract_judge_label(raw: str) -> int:
    parsed = parse_json_robust(raw)
    if isinstance(parsed, dict):
        lbl = str(parsed.get("label") or "").strip().upper()
        if lbl == "CORRECT":
            return 1
        if lbl == "WRONG":
            return 0
    upper = str(raw or "").upper()
    has_correct = bool(re.search(r"\bCORRECT\b", upper))
    has_wrong = bool(re.search(r"\bWRONG\b", upper))
    if has_correct and not has_wrong:
        return 1
    if has_wrong and not has_correct:
        return 0
    if has_correct and has_wrong:
        # Take the last occurrence
        return 1 if upper.rfind("CORRECT") > upper.rfind("WRONG") else 0
    return 0


def evaluate_predictions(
    rows: list[dict[str, Any]],
    *,
    judge_client: LLMClient | None = None,
    judge_concurrency: int = 16,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Compute exact Memory-R1 F1, B1, and optional LLM-as-a-Judge (J) over rows.

    Returns (eval_metrics_by_conv, summary_scores).
    """
    filtered = [r for r in rows if int(r.get("category", 0)) != 5]

    def _score_one(row: dict[str, Any]) -> dict[str, Any]:
        gt = str(row["answer"])
        pred = str(row["response"])
        q = str(row["question"])
        cat = int(row.get("category", 0))
        m = mr1_metrics(pred, gt)
        j_score: float | None = None
        if judge_client is not None:
            res = judge_client.chat(
                [
                    {
                        "role": "user",
                        "content": MR1_ACCURACY_PROMPT.format(
                            question=q,
                            gold_answer=gt,
                            generated_answer=pred,
                        ),
                    }
                ],
                max_tokens=160,
                temperature=0.0,
                json_mode=True,
                phase="judge",
            )
            j_score = float(_extract_judge_label(res.content))
        return {
            "qid": str(row.get("qid", "")),
            "conv_id": str(row["conv_id"]),
            "question": q,
            "answer": gt,
            "response": pred,
            "category": cat,
            "f1_score": m["f1"],
            "bleu_score": m["bleu1"],
            "exact_match": m["exact_match"],
            "llm_score": j_score,
        }

    scored_items: list[dict[str, Any]] = []
    if judge_client is not None and judge_concurrency > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=judge_concurrency) as ex:
            scored_items = list(ex.map(_score_one, filtered))
    else:
        scored_items = [_score_one(r) for r in filtered]

    by_conv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in scored_items:
        by_conv[item["conv_id"]].append(item)
        by_cat[item["category"]].append(item)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"n": 0, "f1": 0.0, "bleu1": 0.0, "llm_judge": None}
        f1 = sum(x["f1_score"] for x in items) / n
        b1 = sum(x["bleu_score"] for x in items) / n
        j_vals = [x["llm_score"] for x in items if x["llm_score"] is not None]
        j = (sum(j_vals) / len(j_vals)) if j_vals else None
        return {
            "n": n,
            "f1": round(f1 * 100.0, 2),
            "bleu1": round(b1 * 100.0, 2),
            "llm_judge": round(j * 100.0, 2) if j is not None else None,
            "f1_raw": round(f1, 6),
            "bleu1_raw": round(b1, 6),
            "llm_judge_raw": round(j, 6) if j is not None else None,
        }

    summary = {
        "n_total": len(scored_items),
        "judge_model": judge_client.model if judge_client is not None else None,
        "overall": _agg(scored_items),
        "by_category": {
            str(cat): {
                "name": LOCOMO_CATEGORY_NAMES.get(cat, f"cat_{cat}"),
                **_agg(items),
            }
            for cat, items in sorted(by_cat.items())
        },
    }
    return dict(by_conv), summary
