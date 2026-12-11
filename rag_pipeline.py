"""rag_pipeline.py - Part A: Document ingestion, structure-aware chunking, access control & hybrid search."""
import argparse
import json
import re
import time
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from fs_tools import list_company_documents, load_document_content

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "data" / "docs"
RULES_PATH = ROOT / "data" / "access_rules.json"
CHROMA_DIR = str(ROOT / "chroma_db")
COLLECTION_NAME = "company_docs"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

VALID_ROLES = ["intern", "employee", "hr_manager", "finance_manager", "executive"]

# Any document missing from access_rules.json defaults to the most restrictive setting
DEFAULT_RESTRICTED_RULE = {
    "department": "restricted_unassigned",
    "sensitivity": "restricted",
    "allowed_roles": ["admin_lockout"],
    "last_updated": "1970-01-01",
}

MAX_CHUNK_CHARS = 1200
RRF_K = 60
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")

_embedder: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL_NAME)
    return _embedder


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


# ---------------------------------------------------------------------------
# Structure-Aware Chunking
# ---------------------------------------------------------------------------
def split_by_headings(md_text: str, fallback_title: str) -> list[tuple[str, str]]:
    """Split Markdown text into (heading_path, section_body) tuples preserving hierarchy."""
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_code_fence = False

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            heading_path = " > ".join(h for _, h in heading_stack) or fallback_title
            sections.append((heading_path, body))
        buffer.clear()

    for line in md_text.splitlines():
        if line.strip().startswith("```"):
            in_code_fence = not in_code_fence
        match = None if in_code_fence else HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
        else:
            buffer.append(line)

    flush()
    return sections


def split_oversized_section(body: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split sections exceeding max_chars only at double-newline paragraph boundaries (tables stay intact)."""
    if len(body) <= max_chars:
        return [body]
    blocks = re.split(r"\n\s*\n", body)
    pieces: list[str] = []
    current = ""
    for block in blocks:
        if current and len(current) + len(block) + 2 > max_chars:
            pieces.append(current)
            current = block
        else:
            current = f"{current}\n\n{block}" if current else block
    if current:
        pieces.append(current)
    return pieces


def chunk_document(doc_id: str, md_text: str, title: str) -> list[dict]:
    """Produce structured chunks with deterministic chunk_ids and heading paths."""
    chunks: list[dict] = []
    for heading_path, body in split_by_headings(md_text, title):
        for piece in split_oversized_section(body):
            idx = len(chunks)
            chunks.append({
                "chunk_id": f"{doc_id}:{idx}",
                "chunk_index": idx,
                "heading_path": heading_path,
                "text": piece,
            })
    return chunks


def fixed_size_chunk_document(doc_id: str, text: str, window: int = 400, overlap: int = 50) -> list[dict]:
    """Baseline fixed-window chunker used in analysis.ipynb for empirical comparison."""
    step = max(1, window - overlap)
    chunks: list[dict] = []
    for start in range(0, len(text), step):
        piece = text[start:start + window].strip()
        if piece:
            idx = len(chunks)
            chunks.append({
                "chunk_id": f"{doc_id}:{idx}",
                "chunk_index": idx,
                "heading_path": "fixed_window",
                "text": piece,
            })
    return chunks


# ---------------------------------------------------------------------------
# Metadata & Access Control
# ---------------------------------------------------------------------------
def load_access_rules(rules_path: Path = RULES_PATH) -> dict[str, dict]:
    if not rules_path.exists():
        return {}
    return json.loads(rules_path.read_text(encoding="utf-8"))


def resolve_rule(doc_id: str, rules: dict[str, dict]) -> dict:
    """Resolve access rule for a doc_id, defaulting strictly to restricted if missing or empty."""
    raw = rules.get(doc_id)
    if not raw or not raw.get("allowed_roles"):
        return {**DEFAULT_RESTRICTED_RULE, "title": (raw or {}).get("title", doc_id)}
    return {**DEFAULT_RESTRICTED_RULE, **raw}


def build_chunk_metadata(doc_id: str, rule: dict, chunk: dict, source_path: Path) -> dict:
    """Construct ChromaDB metadata containing all 6 required fields plus role boolean flags."""
    allowed = list(rule["allowed_roles"])
    meta = {
        "doc_id": doc_id,
        "title": rule["title"],
        "department": rule["department"],
        "sensitivity": rule["sensitivity"],
        "allowed_roles": ",".join(allowed),
        "last_updated": rule["last_updated"],
        "heading_path": chunk["heading_path"],
        "chunk_id": chunk["chunk_id"],
        "chunk_index": chunk["chunk_index"],
        "source_file": str(source_path.relative_to(ROOT)),
    }
    for role in set(VALID_ROLES) | set(allowed):
        meta[f"role_{role}"] = role in allowed
    return meta


def ingest_documents(
    docs_dir: Path = DOCS_DIR,
    rules_path: Path = RULES_PATH,
    chroma_dir: str = CHROMA_DIR,
) -> int:
    """Ingest all company documents into ChromaDB with structure-aware chunks and access metadata."""
    rules = load_access_rules(rules_path)
    client = chromadb.PersistentClient(path=chroma_dir)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    ids: list[str] = []
    documents: list[str] = []
    embed_inputs: list[str] = []
    metadatas: list[dict] = []

    files = list_company_documents(docs_dir)
    for path in files:
        doc_id = path.stem
        if doc_id not in rules:
            print(f"[ACCESS DEFAULT] '{doc_id}' has no declared rule -> defaulting to RESTRICTED")
        rule = resolve_rule(doc_id, rules)
        content = load_document_content(path)
        for chunk in chunk_document(doc_id, content, rule["title"]):
            ids.append(chunk["chunk_id"])
            documents.append(chunk["text"])
            embed_inputs.append(f"{chunk['heading_path']}\n{chunk['text']}")
            metadatas.append(build_chunk_metadata(doc_id, rule, chunk, path))

    embeddings = embed_texts(embed_inputs)
    collection.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
    print(f"Ingested {len(files)} documents into {len(ids)} structured chunks in '{COLLECTION_NAME}'.")
    return len(ids)


# ---------------------------------------------------------------------------
# Hybrid Retrieval (Semantic + BM25 via Reciprocal Rank Fusion)
# ---------------------------------------------------------------------------
class HybridRetriever:
    def __init__(self, chroma_dir: str = CHROMA_DIR):
        self.client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = self.client.get_collection(COLLECTION_NAME)
        self._bm25_cache: dict[str, dict] = {}

    @staticmethod
    def build_access_filter(user_role: str) -> dict:
        return {f"role_{user_role}": True}

    def _get_role_bm25(self, user_role: str) -> dict:
        """Build BM25 index exclusively over chunks authorized for user_role."""
        if user_role not in self._bm25_cache:
            where_filter = self.build_access_filter(user_role)
            allowed_data = self.collection.get(where=where_filter, include=["documents", "metadatas"])
            corpus_tokens = [
                tokenize(f"{meta['heading_path']} {doc}")
                for doc, meta in zip(allowed_data["documents"], allowed_data["metadatas"])
            ]
            bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None
            self._bm25_cache[user_role] = {
                "ids": allowed_data["ids"],
                "docs": allowed_data["documents"],
                "metas": allowed_data["metadatas"],
                "bm25": bm25,
            }
        return self._bm25_cache[user_role]

    def search(
        self,
        query: str,
        user_role: str,
        k: int = 5,
        mode: str = "hybrid",
        candidate_pool: int = 20,
    ) -> dict:
        """
        Execute permission-filtered search.
        mode: 'hybrid' | 'semantic' | 'keyword'
        """
        access_filter = self.build_access_filter(user_role)
        timings: dict[str, float] = {}

        if user_role not in VALID_ROLES:
            return {"hits": [], "access_filter": access_filter, "timings_ms": {"retrieval_total": 0.0}}

        chunks_by_id: dict[str, tuple[str, dict]] = {}
        sem_ranks: dict[str, int] = {}
        kw_ranks: dict[str, int] = {}
        sem_scores: dict[str, float] = {}
        kw_scores: dict[str, float] = {}

        # 1. Semantic search with pre-retrieval role filter
        t0 = time.perf_counter()
        if mode in {"hybrid", "semantic"}:
            sem_res = self.collection.query(
                query_embeddings=embed_texts([query]),
                n_results=candidate_pool,
                where=access_filter,
                include=["documents", "metadatas", "distances"],
            )
            for rank, (cid, doc, meta, dist) in enumerate(
                zip(sem_res["ids"][0], sem_res["documents"][0], sem_res["metadatas"][0], sem_res["distances"][0]),
                start=1,
            ):
                chunks_by_id[cid] = (doc, meta)
                sem_ranks[cid] = rank
                sem_scores[cid] = round(1.0 - float(dist), 4)
        timings["semantic_ms"] = elapsed_ms(t0)

        # 2. Keyword (BM25) search over role-authorized chunks
        t1 = time.perf_counter()
        if mode in {"hybrid", "keyword"}:
            role_idx = self._get_role_bm25(user_role)
            if role_idx["bm25"] is not None:
                raw_scores = role_idx["bm25"].get_scores(tokenize(query))
                top_indices = sorted(range(len(raw_scores)), key=lambda i: -raw_scores[i])[:candidate_pool]
                rank = 0
                for idx in top_indices:
                    if raw_scores[idx] <= 0:
                        break
                    rank += 1
                    cid = role_idx["ids"][idx]
                    chunks_by_id.setdefault(cid, (role_idx["docs"][idx], role_idx["metas"][idx]))
                    kw_ranks[cid] = rank
                    kw_scores[cid] = round(float(raw_scores[idx]), 4)
        timings["keyword_ms"] = elapsed_ms(t1)

        # 3. Reciprocal Rank Fusion (RRF)
        t2 = time.perf_counter()
        rrf_scores: dict[str, float] = {}
        for cid in chunks_by_id:
            score = 0.0
            if cid in sem_ranks:
                score += 1.0 / (RRF_K + sem_ranks[cid])
            if cid in kw_ranks:
                score += 1.0 / (RRF_K + kw_ranks[cid])
            rrf_scores[cid] = score

        ordered_ids = [cid for cid in sorted(rrf_scores, key=rrf_scores.get, reverse=True) if rrf_scores[cid] > 0][:k]
        hits: list[dict] = []
        for cid in ordered_ids:
            doc, meta = chunks_by_id[cid]
            hits.append({
                "chunk_id": cid,
                "doc_id": meta["doc_id"],
                "title": meta["title"],
                "department": meta["department"],
                "sensitivity": meta["sensitivity"],
                "last_updated": meta["last_updated"],
                "heading_path": meta["heading_path"],
                "text": doc,
                "semantic_score": sem_scores.get(cid, 0.0),
                "keyword_score": kw_scores.get(cid, 0.0),
                "rrf_score": round(rrf_scores[cid], 6),
            })
        timings["fusion_ms"] = elapsed_ms(t2)
        return {"hits": hits, "access_filter": access_filter, "timings_ms": timings}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents or run hybrid retrieval.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Ingest documents from data/docs into ChromaDB")

    search_p = sub.add_parser("search", help="Run a permission-filtered search query")
    search_p.add_argument("query", type=str)
    search_p.add_argument("--role", type=str, default="employee")
    search_p.add_argument("--mode", type=str, default="hybrid", choices=["hybrid", "semantic", "keyword"])
    search_p.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    if args.command == "ingest":
        ingest_documents()
    elif args.command == "search":
        res = HybridRetriever().search(args.query, user_role=args.role, k=args.k, mode=args.mode)
        print(f"Filter: {res['access_filter']} | Timings: {res['timings_ms']}")
        for h in res["hits"]:
            print(
                f"{h['chunk_id']:<34} sem={h['semantic_score']:<7} "
                f"kw={h['keyword_score']:<7} rrf={h['rrf_score']:<9} | {h['heading_path']}"
            )


if __name__ == "__main__":
    main()
