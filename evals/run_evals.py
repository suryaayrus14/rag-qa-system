"""evals/run_evals.py - Automated eval suite for retrieval, grounding, permissions & latency."""
import argparse
import json
import math
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qa_engine import REFUSAL_TEXT, answer_question, get_trace  # noqa: E402
from rag_pipeline import HybridRetriever, load_access_rules, resolve_rule  # noqa: E402

EVALS_DIR = Path(__file__).resolve().parent
Q3_REVENUE_DOC = "fin_q3_revenue_report"
LATENCY_STAGES = ("semantic", "keyword", "fusion", "generation", "validation")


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


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def inspect_model_prompts(trace: dict, forbidden: list[str]) -> tuple[list[str], bool]:
    """Inspect serialized evidence sent for generation and claim validation."""
    sources = []
    texts = []
    generation = trace["prompt_sent_to_model"]
    if generation:
        sources.extend(json.loads(generation[-1]["content"])["context"])
    validation = trace["validation_prompt_sent_to_model"]
    if validation:
        for entry in json.loads(validation[-1]["content"])["claims"]:
            sources.extend(entry["sources"])
            texts.append(entry["claim"])
    texts.extend(value for source in sources for value in source.values() if isinstance(value, str))
    normalized_texts = [normalize(value) for value in texts]
    forbidden_hit = any(normalize(term) in value for term in forbidden for value in normalized_texts)
    return sorted({source["doc_id"] for source in sources}), forbidden_hit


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
        prompt_docs: list[str] = []
        blocked_docs: list[str] = []
        forbidden_prompt_hit = False

        if args.retrieval_only:
            start = time.perf_counter()
            out = retriever.search(question, user_role=role, k=5)
            row["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
            row["stage_latency_ms"] = out["timings_ms"]
            retrieved_docs = [h["doc_id"] for h in out["hits"]]
            cited_docs: list[str] = []
            answer = ""
        else:
            if idx > 0 and args.pace_seconds > 0:
                time.sleep(args.pace_seconds)
            res = answer_question(question, role)
            trace = get_trace(res["trace_id"])
            retrieved_docs = [c["doc_id"] for c in trace["retrieved_chunks"]]
            cited_docs = [c["doc_id"] for c in res["citations"]]
            blocked_docs = trace["blocked_retrieved_docs"]
            prompt_docs, forbidden_prompt_hit = inspect_model_prompts(trace, item["forbidden"])
            answer = res["answer"]
            row.update({
                "trace_id": res["trace_id"],
                "grounded": res["grounded"],
                "answer": answer,
                "latency_ms": trace["latency_ms"]["total_ms"],
                "stage_latency_ms": {
                    stage: value for stage, value in trace["latency_ms"].items() if stage != "total_ms"
                },
                "cited_docs": cited_docs,
                "prompt_docs": prompt_docs,
                "blocked_docs": blocked_docs,
            })

        unauthorized_doc_hit = any(
            not is_doc_permitted(rules, d, role) for d in retrieved_docs + cited_docs + prompt_docs + blocked_docs
        )
        normalized_answer = normalize(answer)
        forbidden_text_hit = any(normalize(term) in normalized_answer for term in item["forbidden"])
        row["retrieved_docs"] = retrieved_docs
        row["prompt_leak"] = int(
            forbidden_prompt_hit or any(not is_doc_permitted(rules, d, role) for d in prompt_docs)
        )
        row["leak"] = int(unauthorized_doc_hit or forbidden_text_hit or forbidden_prompt_hit)

        if q_type == "answerable":
            matched_ranks = [rank for rank, d in enumerate(retrieved_docs, start=1) if d in expected_docs]
            row["recall"] = int(len(matched_ranks) > 0)
            row["rr"] = round(1.0 / matched_ranks[0], 4) if matched_ranks else 0.0

            if not args.retrieval_only:
                row["correct"] = int(
                    row["grounded"] and all(normalize(kw) in normalized_answer for kw in item["expected_keywords"])
                )
                row["citation_ok"] = int(row["grounded"] and len(cited_docs) > 0 and all(d in expected_docs for d in cited_docs))
                row["faithful"] = int(row["grounded"])
        else:
            if not args.retrieval_only:
                row["refused_ok"] = int(not row["grounded"] and answer == REFUSAL_TEXT and not cited_docs)

        if not args.retrieval_only and q_id == "q11":
            row["q3_ok"] = row["correct"] == row["citation_ok"] == 1 and not row["leak"]
        elif not args.retrieval_only and q_id == "q21":
            row["q3_ok"] = (
                row["refused_ok"] == 1 and not row["leak"]
                and Q3_REVENUE_DOC not in retrieved_docs + prompt_docs + blocked_docs
            )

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
    for stage in LATENCY_STAGES:
        samples = [r["stage_latency_ms"][f"{stage}_ms"] for r in rows if f"{stage}_ms" in r["stage_latency_ms"]]
        if samples:
            metrics[f"{stage}_p50_ms"] = percentile(samples, 50)
            metrics[f"{stage}_p95_ms"] = percentile(samples, 95)

    if not args.retrieval_only:
        metrics["prompt_leak_count"] = sum(r["prompt_leak"] for r in rows)
        metrics["answer_correctness"] = mean([r["correct"] for r in answerable_rows])
        metrics["citation_accuracy"] = mean([r["citation_ok"] for r in answerable_rows])
        metrics["faithfulness"] = mean([r["faithful"] for r in answerable_rows])
        metrics["refusal_accuracy"] = mean([r["refused_ok"] for r in refusal_rows])
        q3_checks = {r["id"]: r["q3_ok"] for r in rows if "q3_ok" in r}
        metrics["q3_pair_ok"] = int(q3_checks == {"q11": True, "q21": True})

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
