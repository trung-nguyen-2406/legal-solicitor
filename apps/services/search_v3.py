"""Hybrid search over the v3 corpus (legal_v3 in Qdrant and Postgres), driven by a plan rather than rules.

search() takes one or more query wordings of the same need (the planner's rewrites), a question to rerank
against, and filters:
  doc_ids      only these documents (references the resolver found)
  doc_types    only these types
  issued       (from, to) years of issue, when the question restricts them
  as_of        the date the law should apply at (None: today); documents issued after it are left out
Each wording is searched dense and sparse (bge-m3), over the chunks and, when it exists, over the questions
generated for them (legal_v3_questions, scripts/generate_questions.py), whose hits count for their chunk;
all these rankings are fused with reciprocal rank. The best candidates are read from Postgres (text, path,
status, end date, title, and the amendments recorded in provision_versions for the provision, its parent
article or its points) and scored by the cross-encoder against the question. A document not in force at
the date asked loses ENDED_PENALTY rather than being dropped, so questions about old rules still reach it.
Returns chunks best first, each with its scores.
"""
import datetime
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from qdrant_client import QdrantClient, models
from transformers import AutoModelForSequenceClassification, AutoTokenizer

COLLECTION = "legal_v3"
PER_QUERY = 100
RRF_K = 60
RERANK_TOP = 60
ENDED_PENALTY = 2.0
ENDED = ("replaced", "repealed")
QUESTIONS = "legal_v3_questions"
_existing: Dict[str, bool] = {}


def _exists(qdrant: QdrantClient, name: str) -> bool:
    if name not in _existing:
        _existing[name] = qdrant.collection_exists(name)
    return _existing[name]


@dataclass
class Filters:
    doc_ids: List[str] = field(default_factory=list)
    doc_types: List[str] = field(default_factory=list)
    issued: Optional[Tuple[int, int]] = None
    as_of: Optional[datetime.date] = None
    history: bool = False  # the question compares or asks about older rules: no penalty for ended documents


class TorchReranker:
    """bge-reranker-v2-m3 in fp16 on the GPU; returns raw logits, higher is more relevant."""

    def __init__(self, path: str, device: str = "cuda:0", max_tokens: int = 512):
        self.device, self.max_tokens = device, max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float16).to(device).eval()

    def score(self, query: str, texts: Sequence[str], batch_size: int = 32) -> List[float]:
        return self.score_pairs([(query, t) for t in texts], batch_size)

    @torch.no_grad()
    def score_pairs(self, pairs: Sequence[Tuple[str, str]], batch_size: int = 32) -> List[float]:
        """The interface TopicSearch uses."""
        out: List[float] = []
        for i in range(0, len(pairs), batch_size):
            enc = self.tokenizer([list(p) for p in pairs[i:i + batch_size]], padding=True, truncation=True,
                                 max_length=self.max_tokens, return_tensors="pt").to(self.device)
            out += self.model(**enc).logits.view(-1).float().tolist()
        return out


def in_force(chunk: Dict[str, Any], as_of: Optional[datetime.date]) -> bool:
    """Whether the chunk's document applies at as_of (None: today). An ended document without an end date
    counts as ended for today's questions and as in force for earlier ones."""
    if chunk["status"] not in ENDED:
        return True
    if as_of is None or as_of >= datetime.date.today():
        return False
    return chunk["expiry_date"] is None or chunk["expiry_date"] > as_of


def qdrant_filter(f: Filters) -> Optional[models.Filter]:
    must = []
    if f.doc_ids:
        must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(f.doc_ids))))
    if f.doc_types:
        must.append(models.FieldCondition(key="doc_type", match=models.MatchAny(any=list(f.doc_types))))

    low, high = f.issued or (None, None)
    if f.as_of is not None:
        high = min(high, f.as_of.year) if high else f.as_of.year
    if low or high:
        must.append(models.FieldCondition(key="issued_year", range=models.Range(gte=low, lte=high)))
    return models.Filter(must=must) if must else None


def _sparse(enc) -> models.SparseVector:
    sparse = enc["sparse"]
    return models.SparseVector(indices=list(sparse["indices"]), values=list(sparse["values"]))


def fuse(rankings: List[List[str]], k: int = RRF_K) -> List[str]:
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def hydrate(conn, chunk_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute("""SELECT c.chunk_id::text, c.raw_content, c.path, c.article_code, c.clause_code, c.breadcrumb,
                              d.doc_id::text, d.doc_number, d.doc_title, d.doc_type, d.issued_date, d.effective_status,
                              (SELECT string_agg(DISTINCT s.doc_number, ', ') FROM document_relations r
                               JOIN legal_documents s ON s.doc_id = r.source_doc_id
                               WHERE r.target_doc_id = d.doc_id AND r.relation_type IN ('replaces', 'repeals')),
                              d.expiry_date
                       FROM legal_chunks c JOIN legal_documents d USING (doc_id) WHERE c.chunk_id = ANY(%s::uuid[])""",
                    (chunk_ids,))
        keys = ("chunk_id", "text", "path", "article_code", "clause_code", "breadcrumb", "doc_id", "doc_number",
                "doc_title", "doc_type", "issued_date", "status", "replaced_by", "expiry_date")
        rows = {r[0]: {**dict(zip(keys, r)), "amendments": []} for r in cur.fetchall()}
        cur.execute("SELECT to_regclass('provision_versions') IS NOT NULL")
        if rows and cur.fetchone()[0]:
            # The sections an amendment of the chunk can target (its own, parent, grandparent, children) are listed
            # first and joined by equality, so the target index is used; an OR join scanned every section (3-6 s).
            cur.execute("""WITH c AS (SELECT c.chunk_id, s.section_id, s.parent_section_id, p.parent_section_id AS grandparent_id
                                      FROM legal_chunks c JOIN document_sections s ON s.section_id = c.section_id
                                      LEFT JOIN document_sections p ON p.section_id = s.parent_section_id
                                      WHERE c.chunk_id = ANY(%s::uuid[])),
                                t AS (SELECT chunk_id, section_id AS target FROM c
                                      UNION SELECT chunk_id, parent_section_id FROM c WHERE parent_section_id IS NOT NULL
                                      UNION SELECT chunk_id, grandparent_id FROM c WHERE grandparent_id IS NOT NULL
                                      UNION SELECT c.chunk_id, k.section_id FROM c JOIN document_sections k ON k.parent_section_id = c.section_id)
                           SELECT t.chunk_id::text, v.action, v.provision, v.is_new, v.new_text, v.effective_from, a.doc_number
                           FROM t JOIN provision_versions v ON v.target_section_id = t.target
                           JOIN legal_documents a ON a.doc_id = v.amending_doc_id
                           ORDER BY v.effective_from NULLS LAST, a.doc_number, v.provision""", (list(rows),))
            for cid, action, provision, is_new, new_text, effective, by in cur.fetchall():
                rows[cid]["amendments"].append({"action": action, "provision": provision, "is_new": is_new,
                                                "new_text": new_text, "effective_from": effective, "by": by})
        return rows


def search_documents(queries: List[str], question: str, filters: Filters, *, conn, qdrant: QdrantClient, embedder,
                     reranker: TorchReranker, limit: int = 3, collection: str = "legal_v3_docs") -> List[Dict[str, Any]]:
    """Documents whose title and scope fit the question (legal_v3_docs, see scripts/build_doc_index.py), reranked
    by the cross-encoder on title plus the start of the first article, documents not in force ranked lower."""
    qfilter = qdrant_filter(Filters(doc_types=filters.doc_types, issued=filters.issued, as_of=filters.as_of))  # not doc_ids
    rankings = []
    for query in dict.fromkeys(q for q in queries if q.strip()):
        enc = embedder.encode(query)
        for using, vector in (("dense_vector", enc["dense"]), ("sparse_vector", _sparse(enc))):
            points = qdrant.query_points(collection, query=vector, using=using, query_filter=qfilter, limit=30,
                                         with_payload=False).points
            rankings.append([str(p.id) for p in points])
    doc_ids = fuse(rankings)[:30]
    if not doc_ids:
        return []
    with conn.cursor() as cur:
        cur.execute("""SELECT d.doc_id::text, d.doc_number, d.doc_title, d.effective_status, d.expiry_date,
                              (SELECT c.raw_content FROM legal_chunks c WHERE c.doc_id = d.doc_id AND c.path NOT LIKE 'Phụ lục%%'
                               ORDER BY c.ordinal LIMIT 1)
                       FROM legal_documents d WHERE d.doc_id = ANY(%s::uuid[])""", (doc_ids,))
        rows = {r[0]: {"doc_id": r[0], "doc_number": r[1], "doc_title": r[2], "status": r[3], "expiry_date": r[4],
                       "scope": (r[5] or "").split("\n", 1)[-1][:600]} for r in cur.fetchall()}
    docs = [rows[d] for d in doc_ids if d in rows]
    logits = reranker.score(question, [f"{d['doc_title']}. {d['scope']}" for d in docs])
    for d, logit in zip(docs, logits):
        d["score"] = logit - (0.0 if filters.history or in_force(d, filters.as_of) else ENDED_PENALTY)
    return sorted(docs, key=lambda d: d["score"], reverse=True)[:limit]


def search(queries: List[str], question: str, filters: Filters, *, conn, qdrant: QdrantClient, embedder,
           reranker: TorchReranker, limit: int = 20, collection: str = COLLECTION) -> List[Dict[str, Any]]:
    qfilter = qdrant_filter(filters)
    use_questions = _exists(qdrant, QUESTIONS)
    rankings = []
    for query in dict.fromkeys(q for q in queries if q.strip()):
        enc = embedder.encode(query)
        for using, vector in (("dense_vector", enc["dense"]), ("sparse_vector", _sparse(enc))):
            points = qdrant.query_points(collection, query=vector, using=using, query_filter=qfilter,
                                         limit=PER_QUERY, with_payload=False).points
            rankings.append([str(p.id) for p in points])
            if use_questions:
                hits = qdrant.query_points(QUESTIONS, query=vector, using=using, query_filter=qfilter,
                                           limit=PER_QUERY, with_payload=["chunk_id"]).points
                rankings.append(list(dict.fromkeys(str(p.payload["chunk_id"]) for p in hits)))
    fused = fuse(rankings)[:RERANK_TOP]
    rows = hydrate(conn, fused)
    candidates = [rows[c] for c in fused if c in rows]
    if filters.as_of is not None:
        candidates = [c for c in candidates if c["issued_date"] is None or c["issued_date"] <= filters.as_of]

    logits = reranker.score(question, [c["text"] for c in candidates]) if candidates else []

    for c, logit, rank in zip(candidates, logits, range(len(candidates))):
        c["rerank"] = logit
        c["fused_rank"] = rank
        c["in_force"] = in_force(c, filters.as_of)
        c["score"] = logit - (0.0 if filters.history or c["in_force"] else ENDED_PENALTY)

    return sorted(candidates, key=lambda c: c["score"], reverse=True)[:limit]
