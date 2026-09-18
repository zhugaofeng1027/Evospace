#!/usr/bin/env python3
"""Probe an OpenAI-compatible endpoint's stable request concurrency."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import yaml
from openai import AsyncOpenAI


async def run_level(client, model: str, reasoning_effort: str, concurrency: int):
    gate = asyncio.Event()

    async def one(index: int):
        await gate.wait()
        started = time.perf_counter()
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[{
                    "role": "user",
                    "content": (
                        f"Load-test request {concurrency}-{index}. "
                        "Reply with one concise sentence about reliable experiments."
                    ),
                }],
                max_completion_tokens=64,
                reasoning_effort=reasoning_effort,
            )
            content = (response.choices[0].message.content or "").strip()
            return {
                "success": bool(content),
                "empty": not bool(content),
                "latency_s": time.perf_counter() - started,
                "error": None if content else "empty_content",
            }
        except Exception as exc:  # noqa: BLE001 - error types are probe output
            return {
                "success": False,
                "empty": False,
                "latency_s": time.perf_counter() - started,
                "error": f"{type(exc).__name__}: {exc}",
            }

    tasks = [asyncio.create_task(one(i)) for i in range(concurrency)]
    level_started = time.perf_counter()
    gate.set()
    rows = await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - level_started
    latencies = [row["latency_s"] for row in rows]
    successes = sum(row["success"] for row in rows)
    errors: dict[str, int] = {}
    for row in rows:
        if row["error"]:
            key = row["error"]
            errors[key] = errors.get(key, 0) + 1
    return {
        "concurrency": concurrency,
        "requests": len(rows),
        "successes": successes,
        "failures": len(rows) - successes,
        "success_rate": successes / len(rows),
        "elapsed_s": elapsed,
        "throughput_rps": len(rows) / elapsed,
        "latency_p50_s": statistics.median(latencies),
        "latency_p95_s": sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)],
        "errors": errors,
    }


async def main_async(args):
    cfg = yaml.safe_load(Path(args.key_file).read_text(encoding="utf-8"))
    client = AsyncOpenAI(
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        max_retries=0,
        timeout=args.timeout,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for concurrency in args.levels:
        result = await run_level(
            client, args.model, args.reasoning_effort, concurrency
        )
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        output.write_text(
            json.dumps({"settings": vars(args), "results": results}, indent=2),
            encoding="utf-8",
        )
        if result["success_rate"] < args.minimum_success_rate:
            break
        await asyncio.sleep(args.cooldown)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument(
        "--levels", type=int, nargs="+", default=[16, 32, 48, 64, 96, 128, 192, 256]
    )
    parser.add_argument("--minimum-success-rate", type=float, default=0.99)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--cooldown", type=float, default=3.0)
    parser.add_argument("--output", required=True)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
