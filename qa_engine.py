"""qa_engine.py - Part B: Permission-aware cited Q&A engine with full execution tracing."""
import argparse
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from groq import Groq, RateLimitError

from rag_pipeline import ROOT, VALID_ROLES, HybridRetriever, elapsed_ms

load_dotenv()

TRACE_DIR = ROOT / "traces"
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
REFUSAL_TEXT = "I don't have enough information to answer that."
TOP_K = 5

SYSTEM_PROMPT = """You are a precise enterprise Q&A assistant. Answer the user's question using ONLY the numbered CONTEXT chunks below.
Strict Rules:
1. Rely exclusively on facts explicitly stated in the CONTEXT chunks. Never use outside knowledge or extrapolate.
2. Every factual claim or sentence in "answer" MUST include inline citation markers like [1] or [1][2] matching the context chunk numbers.
3. If the CONTEXT does not contain enough information to directly answer the question, set "supported" to false and "answer" to "".
4. Never mention permissions, access restrictions, or missing documents.
Output valid JSON ONLY matching this exact schema:
{"supported": true or false, "answer": "string with [n] citations", "used_chunks": [1]}"""

_retriever: HybridRetriever | None = None
_groq_client: Groq | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY is not set in environment or .env file.")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


def call_llm_with_retry(messages: list[dict], max_retries: int = 4) -> str:
    """Call Groq JSON mode with exponential backoff for free-tier 429 rate limits."""
    client = get_groq_client()
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            return resp.choices[0].message.content or "{}"
        except RateLimitError:
            if attempt == max_retries - 1:
                raise
            time.sleep(2.5 * (2 ** attempt))
    return "{}"


def build_prompt_messages(question: str, hits: list[dict]) -> list[dict]:
    context_blocks = [
        f"[{idx}] (doc_id: {h['doc_id']} | chunk_id: {h['chunk_id']} | path: {h['heading_path']})\n{h['text']}"
        for idx, h in enumerate(hits, start=1)
    ]
    user_prompt = "CONTEXT:\n\n" + "\n\n".join(context_blocks) + f"\n\nQUESTION: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def validate_and_format_answer(raw_json: str, hits: list[dict]) -> tuple[str, list[dict], bool]:
    """Verify grounding and map [n] markers strictly to retrieved chunk metadata."""
    try:
        parsed = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError):
        return REFUSAL_TEXT, [], False

    supported = bool(parsed.get("supported", False))
    answer_text = str(parsed.get("answer", "")).strip()
    if not supported or not answer_text:
        return REFUSAL_TEXT, [], False

    cited_indices = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer_text)})
    if not cited_indices:
        return REFUSAL_TEXT, [], False
    if any(idx < 1 or idx > len(hits) for idx in cited_indices):
        return REFUSAL_TEXT, [], False

    citations = []
    for idx in cited_indices:
        chunk = hits[idx - 1]
        excerpt = chunk["text"].replace("\n", " ").strip()
        if len(excerpt) > 220:
            excerpt = excerpt[:217] + "..."
        citations.append({
            "ref": idx,
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "chunk_id": chunk["chunk_id"],
            "excerpt": excerpt,
        })
    return answer_text, citations, True


def answer_question(question: str, user_role: str) -> dict:
    """Answer a question under user_role permissions and persist a complete execution trace."""
    t_start = time.perf_counter()
    trace_id = f"tr_{uuid.uuid4().hex[:6]}"

    retrieval_out = get_retriever().search(query=question, user_role=user_role, k=TOP_K, mode="hybrid")
    hits = retrieval_out["hits"]
    access_filter = retrieval_out["access_filter"]
    latency_ms = dict(retrieval_out["timings_ms"])

    answer = REFUSAL_TEXT
    citations: list[dict] = []
    grounded = False
    prompt_messages: list[dict] | None = None
    llm_raw_output: str | None = None

    if hits:
        prompt_messages = build_prompt_messages(question, hits)
        t_gen = time.perf_counter()
        llm_raw_output = call_llm_with_retry(prompt_messages)
        latency_ms["generation_ms"] = elapsed_ms(t_gen)
        answer, citations, grounded = validate_and_format_answer(llm_raw_output, hits)
    else:
        latency_ms["generation_ms"] = 0.0

    latency_ms["total_ms"] = elapsed_ms(t_start)

    response_payload = {
        "question": question,
        "user_role": user_role,
        "answer": answer,
        "citations": citations,
        "grounded": grounded,
        "trace_id": trace_id,
    }

    trace_record = {
        "trace_id": trace_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "user_role": user_role,
        "access_filter_applied": access_filter,
        "retrieved_chunks": [
            {
                "chunk_id": h["chunk_id"],
                "doc_id": h["doc_id"],
                "title": h["title"],
                "heading_path": h["heading_path"],
                "semantic_score": h["semantic_score"],
                "keyword_score": h["keyword_score"],
                "rrf_score": h["rrf_score"],
            }
            for h in hits
        ],
        "prompt_sent_to_model": prompt_messages,
        "llm_raw_response": llm_raw_output,
        "final_answer": answer,
        "citations": citations,
        "grounded": grounded,
        "latency_ms": latency_ms,
    }

    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    (TRACE_DIR / f"{trace_id}.json").write_text(
        json.dumps(trace_record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return response_payload


def get_trace(trace_id: str) -> dict:
    return json.loads((TRACE_DIR / f"{trace_id}.json").read_text(encoding="utf-8"))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Ask a permission-checked question over company documents.")
    parser.add_argument("question", type=str)
    parser.add_argument("--role", type=str, default="employee", choices=VALID_ROLES)
    args = parser.parse_args()
    result = answer_question(args.question, args.role)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
