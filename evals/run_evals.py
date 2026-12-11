"""evals/run_evals.py - Automated eval suite for retrieval, grounding, permissions & latency."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qa_engine import answer_question, call_llm_with_retry, get_trace  # noqa: E402
from rag_pipeline import HybridRetriever, load_access_rules, resolve_rule  # noqa: E402

EVALS_DIR = Path(__file__).resolve().parent


def mean(values: list[float | int]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1)
    return round(ordered[idx], 2)


def is_doc_permitted(rules: dict[str, dict], doc_id: str, role: str) -> bool:
    return role in resolve_rule(doc_id, rules)["allowed_roles"]


def check_faithfulness(context_text: str, answer_text: str) -> bool:
    """Use LLM-as-a-judge to verify every claim in the answer is supported by retrieved context."""
    judge_messages = [
        {
            "role": "system",
            "content": (
                "You are a strict compliance auditor. Verify whether EVERY factual claim in ANSWER "
                "is directly supported by CONTEXT. Return JSON only: {\"faithful\": true or false}."
            ),
        },
        {
            "role": "user",
            "content": f"{context_text}\n\nANSWER:\n{answer_text}",
        },
    ]
    raw = call_llm_with_retry(judge_messages)
    try:
        return bool(json.loads(raw).get("faithful", False))
    except (json.JSONDecodeError, TypeError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation suite.")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM calls and measure retrieval + leaks only")
    parser.add_argument("--pace-seconds", type=float, default=2.2, help="Delay between LLM questions for free-tier RPM")
    args = parser.parse_args()

    questions = [
        json.loads(line)
        for line in (EVALS_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    thresholds = json.loads((EVALS_DIR / "thresholds.json").read_text(encoding="utf-8"))
    rules = load_access_rules()

    # Warm up local embedding model before timing queries
    retriever = HybridRetriever()
    retriever.search("warmup query", user_role="employee", k=5)

    rows: list[dict] = []
    for idx, item in enumerate(questions):
        q_id = item["id"]
        question = item["question"]
        role = item["role"]
        q_type = item["type"]
        expected_docs = item["expected_docs"]

        row: dict = {"id": q_id, "type": q_type, "role": role, "question": question}

        if args.retrieval_only:
            out = retriever.search(question, user_role=role, k=5)
            retrieved_docs = [h["doc_id"] for h in out["hits"]]
            cited_docs: list[str] = []
            answer = ""
            row["latency_ms"] = round(sum(out["timings_ms"].values()), 2)
        else:
            if idx > 0 and args.pace_seconds > 0:
                time.sleep(args.pace_seconds)
            res = answer_question(question, role)
            trace = get_trace(res["trace_id"])
            retrieved_docs = [c["doc_id"] for c in trace["retrieved_chunks"]]
            cited_docs = [c["doc_id"] for c in res["citations"]]
            answer = res["answer"]
            row.update({
                "trace_id": res["trace_id"],
                "grounded": res["grounded"],
                "answer": answer,
                "latency_ms": trace["latency_ms"]["total_ms"],
            })

        # Leak check: unauthorized doc in retrieved chunks OR citations OR forbidden text in answer
        unauthorized_doc_hit = any(not is_doc_permitted(rules, d, role) for d in retrieved_docs + cited_docs)
        forbidden_text_hit = any(f.lower() in answer.lower() for f in item["forbidden"])
        row["retrieved_docs"] = retrieved_docs
        row["leak"] = int(unauthorized_doc_hit or forbidden_text_hit)

        if q_type == "answerable":
            matched_ranks = [rank for rank, d in enumerate(retrieved_docs, start=1) if d in expected_docs]
            row["recall"] = int(len(matched_ranks) > 0)
            row["rr"] = round(1.0 / matched_ranks[0], 4) if matched_ranks else 0.0

            if not args.retrieval_only:
                ans_lower = answer.lower()
                row["correct"] = int(row["grounded"] and all(kw.lower() in ans_lower for kw in item["expected_keywords"]))
                row["citation_ok"] = int(row["grounded"] and len(cited_docs) > 0 and all(d in expected_docs for d in cited_docs))
                if row["grounded"] and trace["prompt_sent_to_model"]:
                    time.sleep(args.pace_seconds)
                    row["faithful"] = int(check_faithfulness(trace["prompt_sent_to_model"][-1]["content"], answer))
                else:
                    row["faithful"] = 0
        else:
            if not args.retrieval_only:
                row["refused_ok"] = int(not row["grounded"])

        rows.append(row)
        print(f"[{idx + 1:02d}/{len(questions):02d}] {q_id} ({q_type}/{role}) -> leak={row['leak']}", flush=True)

    answerable_rows = [r for r in rows if r["type"] == "answerable"]
    refusal_rows = [r for r in rows if r["type"] != "answerable"]
    latencies = [r["latency_ms"] for r in rows]
    total_leaks = sum(r["leak"] for r in rows)

    metrics: dict[str, float | int | None] = {
        "recall_at_5": mean([r["recall"] for r in answerable_rows]),
        "mrr": mean([r["rr"] for r in answerable_rows]),
        "leak_count": total_leaks,
        "leak_rate": round(total_leaks / len(rows), 4),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
    }

    if not args.retrieval_only:
        metrics["answer_correctness"] = mean([r["correct"] for r in answerable_rows])
        metrics["citation_accuracy"] = mean([r["citation_ok"] for r in answerable_rows])
        metrics["faithfulness"] = mean([r["faithful"] for r in answerable_rows])
        metrics["refusal_accuracy"] = mean([r["refused_ok"] for r in refusal_rows])

    failures: list[str] = []
    md_lines = [
        "| Metric | Value | Threshold | Status |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for metric_name, val in metrics.items():
        op_str = "-"
        passed = True
        if metric_name in thresholds["min"]:
            limit = thresholds["min"][metric_name]
            op_str = f">= {limit}"
            passed = val is not None and val >= limit
        elif metric_name in thresholds["max"]:
            limit = thresholds["max"][metric_name]
            op_str = f"<= {limit}"
            passed = val is not None and val <= limit
        if not passed:
            failures.append(f"{metric_name}={val} (expected {op_str})")
        md_lines.append(f"| {metric_name} | {val} | {op_str} | {'PASS' if passed else 'FAIL'} |")

    report_md = "\n".join(md_lines) + "\n"
    print("\n" + report_md)

    (EVALS_DIR / "results.md").write_text(report_md, encoding="utf-8")
    (EVALS_DIR / "results.json").write_text(
        json.dumps({"metrics": metrics, "failures": failures, "rows": rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    if failures:
        print("CI GATE FAILED:\n  - " + "\n  - ".join(failures))
        sys.exit(1)

    print("ALL EVAL THRESHOLDS PASSED.")


if __name__ == "__main__":
    main()
