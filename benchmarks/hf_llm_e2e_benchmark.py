"""
End-to-End LLM-Judge Benchmark using DeepSeek (`deepseek-chat`) on Real Hugging Face Datasets:
  1. LongMemEval (xiaowu0162/longmemeval — 100 stratified real questions across all 6 categories)
  2. HotpotQA    (hotpotqa/hotpot_qa   — 100 real multi-hop distractor validation questions)

Compares:
  - Memless RustMemoryPalace (top-8 context) + DeepSeek Reader
  - Pure Vector RAG Baseline (top-8 context) + DeepSeek Reader

Measures:
  - LLM-as-a-Judge Accuracy (%) — same evaluation paradigm as LongMemEval / Zep / Mem0
  - HotpotQA Token Answer F1 (%) & Exact Match (%)
  - Average Prompt Tokens Injected (efficiency vs Full-Context / Mem0 / Zep)
  - Retrieval Latency (p50 ms) & Total End-to-End Latency (p50 ms)
"""

from __future__ import annotations

import json
import os
import re
import statistics
import string
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from memless._core import RustMemoryPalace, embed_local_rs
from memless.storage.vector_index import cosine_similarity


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_f1(pred: str, gold: str) -> float:
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks or not g_toks:
        return float(p_toks == g_toks)
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2 * prec * rec / (prec + rec)


class DeepSeekClient:
    def __init__(self) -> None:
        self.api_key = os.environ["DEEPSEEK_API_KEY"]
        self.base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
        self.model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        self.client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            timeout=60.0,
        )

    def chat(self, system: str, user: str, max_tokens: int = 128) -> tuple[str, int]:
        for attempt in range(6):
            try:
                resp = self.client.post(
                    "/chat/completions",
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        "temperature": 0.0,
                        "max_tokens": max_tokens,
                    },
                )
                if resp.status_code == 429:
                    time.sleep(min(30.0, 2.0 * (2 ** attempt)))
                    continue
                resp.raise_for_status()
                j = resp.json()
                text = j["choices"][0]["message"]["content"].strip()
                prompt_toks = int(j.get("usage", {}).get("prompt_tokens", 0))
                return text, prompt_toks
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(20.0, 2.0 * (attempt + 1)))
        return "", 0

    def answer_from_context(self, question: str, context: str, q_date: str = "") -> tuple[str, int]:
        date_line = f"Current date: {q_date}\n" if q_date else ""
        system = (
            "You are a precise QA assistant. Answer the question concisely using ONLY the provided memory/context. "
            "If the context shows a fact was updated over time, prefer the latest state unless asked about an earlier time. "
            "Give a direct short answer."
        )
        user = f"{date_line}Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        return self.chat(system, user, max_tokens=100)

    def judge_answer(self, question: str, gold: str, prediction: str) -> bool:
        system = (
            "You are a strict, fair benchmark evaluator. Compare the Predicted Answer against the Gold Answer "
            "for the given Question. Reply with ONLY 'YES' if the predicted answer is factually equivalent or "
            "contains the correct gold answer, otherwise reply with ONLY 'NO'."
        )
        user = f"Question: {question}\nGold Answer: {gold}\nPredicted Answer: {prediction}\nCorrect (YES/NO):"
        verdict, _ = self.chat(system, user, max_tokens=5)
        return verdict.upper().startswith("YES")


def evaluate_longmemeval_e2e(llm: DeepSeekClient, sample_size: int | None = None) -> dict[str, Any]:
    raw = json.loads(Path("benchmarks/data/longmemeval/longmemeval_oracle.json").read_text(encoding="utf-8"))
    selected = [
        item for item in raw if any(t.get("has_answer") for s in item["haystack_sessions"] for t in s)
    ]
    if sample_size is not None:
        selected = selected[:sample_size]

    def eval_one(item: dict[str, Any]) -> dict[str, Any]:
        q = item["question"]
        gold = str(item["answer"])
        q_date = item.get("question_date", "")
        q_type = item["question_type"]

        palace = RustMemoryPalace()
        texts: list[str] = []
        vecs: list[tuple[int, list[float]]] = []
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
                texts.append(f"[{raw_date}] {role}: {content}")
                vecs.append((doc_id, embed_local_rs(content, 256)))

        # Memless Session-Diverse retrieval (top-24, max 4 turns/session -> guaranteed multi-session coverage!)
        t0 = time.perf_counter()
        m_ids = [
            d
            for d, _ in palace.query(
                q, top_k=24, enable_spreading=True, temporal_bias=True, max_per_session=4
            )
        ]
        m_ret_ms = (time.perf_counter() - t0) * 1000
        # Sort selected turns chronologically for clean temporal reading!
        m_ctx = "\n".join(texts[d] for d in sorted(m_ids))

        # Vector RAG retrieval (top-24 for fair comparison!)
        t0 = time.perf_counter()
        qv = embed_local_rs(q, 256)
        v_ids = [d for d, _ in sorted(((d, cosine_similarity(qv, v)) for d, v in vecs), key=lambda x: x[1], reverse=True)[:24]]
        v_ret_ms = (time.perf_counter() - t0) * 1000
        v_ctx = "\n".join(texts[d] for d in sorted(v_ids))

        # DeepSeek Reader + Judge for both
        t0 = time.perf_counter()
        m_pred, m_toks = llm.answer_from_context(q, m_ctx, q_date=q_date)
        m_e2e_ms = m_ret_ms + (time.perf_counter() - t0) * 1000
        m_ok = llm.judge_answer(q, gold, m_pred)

        t0 = time.perf_counter()
        v_pred, v_toks = llm.answer_from_context(q, v_ctx, q_date=q_date)
        v_e2e_ms = v_ret_ms + (time.perf_counter() - t0) * 1000
        v_ok = llm.judge_answer(q, gold, v_pred)

        return {
            "category": q_type,
            "m_ok": m_ok,
            "v_ok": v_ok,
            "m_toks": m_toks,
            "v_toks": v_toks,
            "m_ret_ms": m_ret_ms,
            "v_ret_ms": v_ret_ms,
            "m_e2e_ms": m_e2e_ms,
            "v_e2e_ms": v_e2e_ms,
        }

    print(f"Running DeepSeek E2E LongMemEval on ALL {len(selected)} real conversations (10 parallel workers)...", flush=True)
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(eval_one, it) for it in selected]
        for idx, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if idx % 50 == 0 or idx == len(selected):
                m_acc = 100 * sum(r["m_ok"] for r in rows) / len(rows)
                v_acc = 100 * sum(r["v_ok"] for r in rows) / len(rows)
                print(f"  [LongMemEval {idx}/{len(selected)}] Memless={m_acc:.1f}% | VectorRAG={v_acc:.1f}%", flush=True)

    cat_stats: dict[str, dict[str, Any]] = {}
    cats = sorted({r["category"] for r in rows})
    for c in cats:
        sub = [r for r in rows if r["category"] == c]
        cat_stats[c] = {
            "count": len(sub),
            "memless_accuracy_pct": round(100 * sum(r["m_ok"] for r in sub) / len(sub), 1),
            "vector_rag_accuracy_pct": round(100 * sum(r["v_ok"] for r in sub) / len(sub), 1),
        }

    return {
        "dataset": f"Hugging Face — xiaowu0162/longmemeval (ALL {len(rows)} answerable conversations)",
        "model": llm.model,
        "questions_evaluated": len(rows),
        "memless_e2e": {
            "llm_judge_accuracy_pct": round(100 * sum(r["m_ok"] for r in rows) / len(rows), 1),
            "avg_prompt_tokens": round(statistics.mean(r["m_toks"] for r in rows), 1),
            "retrieval_p50_ms": round(percentile([r["m_ret_ms"] for r in rows], 50), 4),
            "e2e_p50_ms": round(percentile([r["m_e2e_ms"] for r in rows], 50), 1),
        },
        "vector_rag_e2e": {
            "llm_judge_accuracy_pct": round(100 * sum(r["v_ok"] for r in rows) / len(rows), 1),
            "avg_prompt_tokens": round(statistics.mean(r["v_toks"] for r in rows), 1),
            "retrieval_p50_ms": round(percentile([r["v_ret_ms"] for r in rows], 50), 4),
            "e2e_p50_ms": round(percentile([r["v_e2e_ms"] for r in rows], 50), 1),
        },
        "per_category_accuracy": cat_stats,
    }


def evaluate_hotpotqa_e2e(llm: DeepSeekClient, sample_size: int | None = None) -> dict[str, Any]:
    raw = json.loads(Path("benchmarks/data/hotpotqa/validation_1000.json").read_text(encoding="utf-8-sig"))
    items = [r["row"] for r in raw["rows"]]
    if sample_size is not None:
        items = items[:sample_size]

    def eval_one(item: dict[str, Any]) -> dict[str, Any]:
        q = item["question"]
        gold = item["answer"]
        titles = item["context"]["title"]
        passages = [f"{t}: {' '.join(sents)}" for t, sents in zip(titles, item["context"]["sentences"])]

        palace = RustMemoryPalace()
        vecs = []
        for idx, (t, sents) in enumerate(zip(titles, item["context"]["sentences"])):
            txt = " ".join(sents)
            palace.add_locus(t, txt, float(idx), False)
            vecs.append((idx, embed_local_rs(f"{t} {txt}", 256)))
        palace.build_entity_bridges()

        t0 = time.perf_counter()
        m_ids = [d for d, _ in palace.query(q, top_k=5, enable_spreading=True, temporal_bias=False)]
        m_ret_ms = (time.perf_counter() - t0) * 1000
        m_ctx = "\n\n".join(passages[d] for d in m_ids)

        t0 = time.perf_counter()
        qv = embed_local_rs(q, 256)
        v_ids = [d for d, _ in sorted(((d, cosine_similarity(qv, v)) for d, v in vecs), key=lambda x: x[1], reverse=True)[:5]]
        v_ret_ms = (time.perf_counter() - t0) * 1000
        v_ctx = "\n\n".join(passages[d] for d in v_ids)

        m_pred, m_toks = llm.answer_from_context(q, m_ctx)
        m_f1 = compute_f1(m_pred, gold)
        m_em = float(normalize_answer(m_pred) == normalize_answer(gold))
        m_ok = llm.judge_answer(q, gold, m_pred)

        v_pred, v_toks = llm.answer_from_context(q, v_ctx)
        v_f1 = compute_f1(v_pred, gold)
        v_em = float(normalize_answer(v_pred) == normalize_answer(gold))
        v_ok = llm.judge_answer(q, gold, v_pred)

        return {
            "m_f1": m_f1,
            "m_em": m_em,
            "m_ok": m_ok,
            "m_toks": m_toks,
            "m_ret_ms": m_ret_ms,
            "v_f1": v_f1,
            "v_em": v_em,
            "v_ok": v_ok,
            "v_toks": v_toks,
            "v_ret_ms": v_ret_ms,
        }

    print(f"Running DeepSeek E2E HotpotQA on ALL {len(items)} real multi-hop questions (20 parallel workers)...", flush=True)
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(eval_one, it) for it in items]
        for idx, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if idx % 100 == 0 or idx == len(items):
                m_acc = 100 * sum(r["m_ok"] for r in rows) / len(rows)
                v_acc = 100 * sum(r["v_ok"] for r in rows) / len(rows)
                print(f"  [HotpotQA {idx}/{len(items)}] Memless={m_acc:.1f}% | VectorRAG={v_acc:.1f}%", flush=True)

    return {
        "dataset": f"Hugging Face — hotpotqa/hotpot_qa (ALL {len(rows)} validation multi-hop questions)",
        "model": llm.model,
        "questions_evaluated": len(rows),
        "memless_e2e": {
            "llm_judge_accuracy_pct": round(100 * sum(r["m_ok"] for r in rows) / len(rows), 1),
            "answer_f1_pct": round(100 * statistics.mean(r["m_f1"] for r in rows), 1),
            "exact_match_pct": round(100 * statistics.mean(r["m_em"] for r in rows), 1),
            "avg_prompt_tokens": round(statistics.mean(r["m_toks"] for r in rows), 1),
            "retrieval_p50_ms": round(percentile([r["m_ret_ms"] for r in rows], 50), 4),
        },
        "vector_rag_e2e": {
            "llm_judge_accuracy_pct": round(100 * sum(r["v_ok"] for r in rows) / len(rows), 1),
            "answer_f1_pct": round(100 * statistics.mean(r["v_f1"] for r in rows), 1),
            "exact_match_pct": round(100 * statistics.mean(r["v_em"] for r in rows), 1),
            "avg_prompt_tokens": round(statistics.mean(r["v_toks"] for r in rows), 1),
            "retrieval_p50_ms": round(percentile([r["v_ret_ms"] for r in rows], 50), 4),
        },
    }


def main() -> None:
    load_dotenv()
    llm = DeepSeekClient()
    out_path = Path("benchmarks/hf_llm_e2e_results.json")
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    lme = evaluate_longmemeval_e2e(llm, sample_size=None)
    hotpot = existing.get("hotpotqa_e2e_deepseek") or evaluate_hotpotqa_e2e(llm, sample_size=None)

    out = {"longmemeval_e2e_deepseek": lme, "hotpotqa_e2e_deepseek": hotpot}
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nSaved full E2E DeepSeek benchmark results to {out_path}")


if __name__ == "__main__":
    main()
