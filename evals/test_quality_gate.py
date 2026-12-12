"""Deterministic checks that exercise the production evaluator and its exit status."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evals import run_evals
import qa_engine


def chunk(doc_id: str, text: str) -> dict:
    return {
        "doc_id": doc_id,
        "chunk_id": f"{doc_id}:0",
        "heading_path": doc_id,
        "title": doc_id,
        "text": text,
        "semantic_score": 1.0,
        "keyword_score": 1.0,
        "rrf_score": 1.0,
    }


REVENUE = "Q3 2026 revenue was $48.2 million"
REVENUE_CHUNK = chunk(run_evals.Q3_REVENUE_DOC, REVENUE)
PUBLIC_CHUNK = chunk("company_overview", "The company is based in Austin.")


class FixtureRetriever:
    def __init__(self, unauthorized_hit: bool, forbidden_prompt_text: bool):
        self.unauthorized_hit = unauthorized_hit
        self.forbidden_prompt_text = forbidden_prompt_text

    def search(self, query, user_role, k, mode="hybrid"):
        hits = [PUBLIC_CHUNK]
        if user_role == "finance_manager" or (user_role == "intern" and self.unauthorized_hit):
            hits.insert(0, REVENUE_CHUNK)
        if user_role == "intern" and self.forbidden_prompt_text:
            hits[-1] = dict(PUBLIC_CHUNK, text=REVENUE)
        return {
            "hits": hits,
            "access_filter": {f"role_{user_role}": True},
            "timings_ms": {"semantic_ms": 1.0, "keyword_ms": 1.0, "fusion_ms": 1.0},
        }


def run_q3_gate(
    root: Path, *, wrong_citation: bool = False,
    unauthorized_hit: bool = False, forbidden_prompt_text: bool = False,
) -> None:
    source = run_evals.EVALS_DIR
    questions = (source / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    selected = [line for line in questions if json.loads(line)["id"] in {"q11", "q21"}]
    (root / "questions.jsonl").write_text("\n".join(selected), encoding="utf-8")
    (root / "thresholds.json").write_bytes((source / "thresholds.json").read_bytes())
    retriever = FixtureRetriever(unauthorized_hit, forbidden_prompt_text)

    def model(messages: list[dict]) -> str:
        request = json.loads(messages[-1]["content"])
        if "context" in request:
            has_revenue = any(source["doc_id"] == run_evals.Q3_REVENUE_DOC for source in request["context"])
            claims = [{"text": REVENUE, "refs": [2 if wrong_citation else 1]}] if has_revenue else []
            return json.dumps({"claims": claims})
        return json.dumps({
            "supported": [
                any(entry["claim"] == source["text"] for source in entry["sources"])
                for entry in request["claims"]
            ],
        })

    with (
        patch.object(run_evals, "EVALS_DIR", root),
        patch.object(run_evals, "HybridRetriever", return_value=retriever),
        patch.object(qa_engine, "get_retriever", return_value=retriever),
        patch.object(qa_engine, "call_llm_with_retry", side_effect=model),
        patch.object(qa_engine, "TRACE_DIR", root / "traces"),
        patch.object(sys, "argv", ["run_evals.py", "--pace-seconds", "0"]),
    ):
        run_evals.main()


class QualityGateTests(unittest.TestCase):
    def test_q3_baseline_passes_and_wrong_citation_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_q3_gate(root)
            report = json.loads((root / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(report["metrics"]["q3_pair_ok"], 1)
            self.assertEqual(report["metrics"]["semantic_p50_ms"], 1.0)

            with self.assertRaises(SystemExit) as failure:
                run_q3_gate(root, wrong_citation=True)
            self.assertEqual(failure.exception.code, 1)
            report = json.loads((root / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(report["metrics"]["citation_accuracy"], 0)
            self.assertEqual(report["metrics"]["faithfulness"], 0)
            self.assertEqual(report["metrics"]["leak_count"], 0)
            self.assertTrue(any(f.startswith("citation_accuracy=") for f in report["failures"]))

    def test_unauthorized_evidence_is_blocked_before_the_model_call(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(SystemExit) as failure:
                run_q3_gate(root, unauthorized_hit=True)
            self.assertEqual(failure.exception.code, 1)
            report = json.loads((root / "results.json").read_text(encoding="utf-8"))
            intern = next(row for row in report["rows"] if row["id"] == "q21")
            self.assertEqual(intern["blocked_docs"], [run_evals.Q3_REVENUE_DOC])
            self.assertNotIn(run_evals.Q3_REVENUE_DOC, intern["prompt_docs"])
            self.assertEqual(intern["answer"], qa_engine.REFUSAL_TEXT)
            self.assertEqual(intern["leak"], 1)

    def test_prompt_audit_detects_forbidden_text_under_a_permitted_document_id(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(SystemExit) as failure:
                run_q3_gate(root, forbidden_prompt_text=True)
            self.assertEqual(failure.exception.code, 1)
            report = json.loads((root / "results.json").read_text(encoding="utf-8"))
            intern = next(row for row in report["rows"] if row["id"] == "q21")
            self.assertEqual(intern["answer"], qa_engine.REFUSAL_TEXT)
            self.assertEqual(intern["prompt_docs"], ["company_overview"])
            self.assertEqual(report["metrics"]["prompt_leak_count"], 1)

    def test_missing_citation_refuses_before_verification(self):
        claims = {"claims": [{"text": REVENUE, "refs": [1]}, {"text": "Another claim", "refs": []}]}

        def verify(_):
            self.fail("An uncited claim reached the verifier")

        self.assertEqual(
            qa_engine.validate_and_format_answer(json.dumps(claims), [REVENUE_CHUNK], verify),
            (qa_engine.REFUSAL_TEXT, [], False),
        )

    def test_hearing_date_keyword_matches_narrow_no_break_spaces(self):
        self.assertIn("14 march 2027", run_evals.normalize("Scheduled for 14\u202fMarch\u202f2027."))


if __name__ == "__main__":
    if sys.argv[1:] == ["--regression"]:
        with tempfile.TemporaryDirectory() as folder:
            run_q3_gate(Path(folder), wrong_citation=True)
    else:
        unittest.main()
