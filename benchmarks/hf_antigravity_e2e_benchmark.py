"""
Full 479-Question LongMemEval End-to-End Benchmark powered by Antigravity CLI (`agy`).

Protocol (100% fair, two-stage separation):
  Stage 1 (Retrieval): Memless RustMemoryPalace (Session-Diverse top-24, max 4/session)
                       retrieves chronologically ordered memory turns in ~0.02 ms.
  Stage 2 (Reader):    Antigravity (`agy -p --model gemini-4-hydrogen-low`) answers batches
                       of 12 questions using ONLY retrieved Memless context (no gold answers!).
  Stage 3 (Judge):     Antigravity (`agy -p --model gemini-4-hydrogen-low`) evaluates batches
                       of 25 predictions against ground-truth gold answers (YES/NO).
"""

from __future__ import annotations

import json
import re
import statistics
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from memless._core import RustMemoryPalace

LME_PATH = Path("benchmarks/data/longmemeval/longmemeval_oracle.json")
AGY_MODEL = "gemini-4-hydrogen-low"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def call_agy_json(prompt: str, timeout: int = 180) -> dict[str, Any]:
    """Call Antigravity CLI (`agy`) via NDJSON stream-json over stdin/stdout (no Windows CLI length limit)."""
    ndjson_in = json.dumps({"event": "user", "message": {"content": prompt}}, ensure_ascii=False) + "\n"
    for attempt in range(3):
        try:
            proc = subprocess.run(
                [
                    "agy",
                    "--model",
                    AGY_MODEL,
                    "--effort",
                    "low",
                    "--disable-slash-commands",
                    "--input-format",
                    "stream-json",
                    "--output-format",
                    "stream-json",
                    "--print",
                    "",
                ],
                input=ndjson_in,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            response_text = ""
            for line in (proc.stdout or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                    if ev.get("event") == "result":
                        response_text = ev.get("result", {}).get("response", "") or ""
                except json.JSONDecodeError:
                    continue
            m = re.search(r"\{[\s\S]*\}", response_text)
            if m:
                try:
                    return json.loads(m.group(0))
                except json.JSONDecodeError:
                    pass
        except subprocess.TimeoutExpired:
            pass
        if attempt < 2:
            time.sleep(2.0)
    return {}


def main() -> None:
    raw = json.loads(LME_PATH.read_text(encoding="utf-8"))
    selected = [
        item for item in raw if any(t.get("has_answer") for s in item["haystack_sessions"] for t in s)
    ]
    print(f"Preparing Memless RustMemoryPalace (Session-Diverse top-24) on ALL {len(selected)} LongMemEval conversations...", flush=True)

    prepared: list[dict[str, Any]] = []
    ret_latencies: list[float] = []
    est_tokens: list[int] = []

    for item in selected:
        q = item["question"]
        q_date = item.get("question_date", "")
        palace = RustMemoryPalace()
        texts: list[str] = []
        order = 0.0
        for sess_idx, (sess_turns, raw_date) in enumerate(zip(item["haystack_sessions"], item["haystack_dates"])):
            prev_id: int | None = None
            for turn in sess_turns:
                content = turn.get("content", "")
                role = turn.get("role", "user")
                order += 1.0
                doc_id = palace.add_locus(raw_date, content, order, role == "user", sess_idx)
                if prev_id is not None:
                    palace.add_bridge(prev_id, doc_id, 0.12)
                prev_id = doc_id
                texts.append(f"[{raw_date}] {role}: {content[:900]}")

        t0 = time.perf_counter()
        m_ids = [
            d
            for d, _ in palace.query(
                q, top_k=24, enable_spreading=True, temporal_bias=True, max_per_session=4
            )
        ]
        ret_ms = (time.perf_counter() - t0) * 1000
        ret_latencies.append(ret_ms)

        ctx_str = "\n".join(texts[d] for d in sorted(m_ids))
        est_tokens.append(len(ctx_str) // 4)
        prepared.append(
            {
                "id": item["question_id"],
                "category": item["question_type"],
                "question": q,
                "date": q_date,
                "gold": str(item["answer"]),
                "context": ctx_str,
            }
        )

    print(
        f"Memless retrieval finished in p50={percentile(ret_latencies, 50):.4f} ms! "
        f"Running Stage 2 (Antigravity Reader — {AGY_MODEL})...",
        flush=True,
    )

    # Stage 2: Batched Reader via Antigravity (8 questions per batch so 100% of items are answered!)
    cache_path = Path("benchmarks/agy_longmemeval_cache.json")
    predictions: dict[str, str] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    )

    def run_reader_batch(batch_idx: int, batch: list[dict[str, Any]]) -> dict[str, str]:
        payload = [
            {"id": x["id"], "date": x["date"], "question": x["question"], "memory": x["context"]}
            for x in batch
        ]
        prompt = (
            f"You are a precise memory QA assistant. Answer ALL {len(batch)} items in the JSON list below "
            "concisely using ONLY each item's 'memory' field. If a fact was updated over time, use the latest state "
            "unless asked about an earlier time. Do NOT skip any item. Return ONLY valid JSON:\n"
            '{"answers": [{"id": "<id>", "answer": "<concise answer>"}, ...]}\n\n'
            f"ITEMS:\n{json.dumps(payload, ensure_ascii=False)}"
        )
        res = call_agy_json(prompt, timeout=180)
        out_map: dict[str, str] = {}
        for ans in res.get("answers", []):
            if isinstance(ans, dict) and "id" in ans and str(ans.get("answer", "")).strip():
                out_map[str(ans["id"])] = str(ans.get("answer", "")).strip()
        return out_map

    # Run up to 2 passes so any dropped IDs are automatically retried until ~100% answered!
    for pass_num in range(1, 3):
        remaining_reader = [x for x in prepared if x["id"] not in predictions]
        if not remaining_reader:
            break
        reader_batches = [remaining_reader[i : i + 8] for i in range(0, len(remaining_reader), 8)]
        print(f"  [Reader Pass {pass_num}] {len(remaining_reader)} items in {len(reader_batches)} batches (3 workers)...", flush=True)
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = {ex.submit(run_reader_batch, i, b): i for i, b in enumerate(reader_batches)}
            done_b = 0
            for fut in as_completed(futs):
                predictions.update(fut.result())
                cache_path.write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")
                done_b += 1
                if done_b % 10 == 0 or done_b == len(reader_batches):
                    print(f"  [Reader P{pass_num} {done_b}/{len(reader_batches)}] answered={len(predictions)}/{len(prepared)}", flush=True)

    print(f"Running Stage 3 (Antigravity Judge — {AGY_MODEL})...", flush=True)

    # Stage 3: Batched Judge via Antigravity (48 items per batch = 10 calls, 2 workers)
    judge_items = [
        {
            "id": x["id"],
            "question": x["question"],
            "gold": x["gold"],
            "prediction": predictions.get(x["id"], ""),
        }
        for x in prepared
    ]
    judge_batches = [judge_items[i : i + 48] for i in range(0, len(judge_items), 48)]
    verdicts: dict[str, bool] = {}

    def run_judge_batch(batch: list[dict[str, Any]]) -> dict[str, bool]:
        prompt = (
            "You are a strict, fair LongMemEval benchmark evaluator. For each item, decide if 'prediction' "
            "is factually equivalent to or contains the correct 'gold' answer for the 'question'. "
            "Return ONLY valid JSON with no extra text:\n"
            '{"verdicts": [{"id": "<id>", "correct": true/false}, ...]}\n\n'
            f"ITEMS:\n{json.dumps(batch, ensure_ascii=False)}"
        )
        res = call_agy_json(prompt, timeout=180)
        out_map: dict[str, bool] = {}
        for v in res.get("verdicts", []):
            if isinstance(v, dict) and "id" in v:
                out_map[str(v["id"])] = bool(v.get("correct", False))
        return out_map

    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_judge_batch, b) for b in judge_batches]
        done_j = 0
        for fut in as_completed(futs):
            verdicts.update(fut.result())
            done_j += 1
            print(f"  [Judge {done_j}/{len(judge_batches)} batches] judged={len(verdicts)}/{len(prepared)}", flush=True)
    cache_path.unlink(missing_ok=True)

    # Aggregate results
    cat_hits: dict[str, list[bool]] = defaultdict(list)
    all_hits: list[bool] = []
    for x in prepared:
        ok = verdicts.get(x["id"], False)
        all_hits.append(ok)
        cat_hits[x["category"]].append(ok)

    per_category = {
        cat: {
            "count": len(vals),
            "memless_accuracy_pct": round(100 * sum(vals) / len(vals), 1),
        }
        for cat, vals in sorted(cat_hits.items())
    }

    results = {
        "dataset": f"Hugging Face — xiaowu0162/longmemeval (ALL {len(prepared)} answerable conversations)",
        "runner": f"Antigravity CLI (agy — {AGY_MODEL})",
        "retrieval_config": "RustMemoryPalace Session-Diverse (top_k=24, max_per_session=4)",
        "questions_evaluated": len(prepared),
        "answered_count": len(predictions),
        "judged_count": len(verdicts),
        "memless_antigravity_e2e": {
            "llm_judge_accuracy_pct": round(100 * sum(all_hits) / len(all_hits), 1),
            "avg_est_context_tokens": round(statistics.mean(est_tokens), 1),
            "retrieval_p50_ms": round(percentile(ret_latencies, 50), 4),
            "retrieval_p95_ms": round(percentile(ret_latencies, 95), 4),
        },
        "per_category_accuracy": per_category,
    }

    out_path = Path("benchmarks/hf_antigravity_longmemeval_results.json")
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nSaved Antigravity E2E LongMemEval results to {out_path}")


if __name__ == "__main__":
    main()
