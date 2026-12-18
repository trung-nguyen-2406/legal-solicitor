"""topic_match for structured queries: which indexed documents are about a topic.

A document is about a topic when its title says so, since a Vietnamese legal title states the
document's scope. Mentioning the topic in one article does not count.
The structured query passes the documents its other filters allow ("within"). Up to MAX_JUDGED of
them are scored directly; a larger or unknown set is first cut to the CANDIDATES most similar titles
by bge-m3 dense similarity. The cross-encoder reranker then scores each title subject against the
topic and keeps those at or above THRESHOLD, calibrated on the dev topic questions.
With context="scope", the reranker also reads the first SCOPE_CHARS of the document's Điều 1,
which in most documents is "Phạm vi điều chỉnh" and states what the document covers; with
context="summary", the one-sentence summary written by scripts/summarize_documents.py. THRESHOLD was
calibrated on titles alone, so another context needs its own threshold.
Title vectors are computed once and cached on disk, keyed by a hash of the titles.
"""
import hashlib
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import psycopg2

CANDIDATES = 300
MAX_JUDGED = 1000
SCOPE_CHARS = 400
THRESHOLD = -2.0  # best count-in-range on the 7 dev topics with fp16 on GPU (int8 on CPU peaked at -3)

RE_PREFIX = re.compile(r"^\s*(?:Thông tư|Nghị định|Luật)(?:\s+liên tịch)?\s+(?:số\s+)?[\w./\-–]*\d[\w./\-–]*(?:\s+năm\s+\d{4})?\s*", re.IGNORECASE)
RE_ARTICLE_HEADING = re.compile(r"^Điều 1\.?[^\n]*\n")
RE_SUFFIX = re.compile(r"\s+do\s+(?:(?!\s+do\s+).){3,200}?\s+ban hành\s*$", re.IGNORECASE)


def subject_of(title: str) -> str:
    """'Thông tư 01/2019/TT-BTC hướng dẫn X do Bộ trưởng Bộ Tài chính ban hành' -> 'hướng dẫn X'."""
    subject = RE_SUFFIX.sub("", RE_PREFIX.sub("", title or "", count=1)).strip()
    return subject or (title or "")


class TopicSearch:
    def __init__(self, dsn: str, embedder, reranker, cache_dir: str = "models/cache",
                 candidates: int = CANDIDATES, threshold: float = THRESHOLD, context: str = "title"):
        self.embedder, self.reranker = embedder, reranker
        self.candidates, self.threshold = candidates, threshold
        conn = psycopg2.connect(dsn)
        conn.set_session(readonly=True)

        with conn.cursor() as cur:
            cur.execute("""SELECT d.doc_id::text, d.doc_title FROM legal_documents d
                           WHERE d.doc_id IN (SELECT doc_id FROM legal_chunks) ORDER BY d.doc_id""")
            rows = cur.fetchall()
            scopes = {}
            if context == "scope":
                cur.execute(r"""SELECT DISTINCT ON (doc_id) doc_id::text, raw_content FROM legal_chunks
                                WHERE breadcrumb ~ '> Điều 1([.\s]|$)' ORDER BY doc_id, chunk_id""")
                scopes = {d: RE_ARTICLE_HEADING.sub("", text or "")[:SCOPE_CHARS] for d, text in cur.fetchall()}
            elif context == "summary":
                cur.execute("SELECT doc_id::text, summary FROM document_summaries")
                scopes = dict(cur.fetchall())
        conn.close()

        self.doc_ids = [r[0] for r in rows]
        self.subjects = [subject_of(r[1]) for r in rows]
        self.texts = [f"{s}. {scopes[d]}" if scopes.get(d) else s for d, s in zip(self.doc_ids, self.subjects)]
        self.position = {d: i for i, d in enumerate(self.doc_ids)}
        self.pair_scores: Dict[str, Dict[int, float]] = {}
        self.vectors = self._title_vectors(cache_dir)

    def _title_vectors(self, cache_dir: str) -> np.ndarray:
        digest = hashlib.sha256("\n".join(i + s for i, s in zip(self.doc_ids, self.subjects)).encode()).hexdigest()[:16]
        path = os.path.join(cache_dir, f"title_dense_{digest}.npy")
        if os.path.exists(path):
            return np.load(path)

        encoded = self.embedder.encode(self.subjects, batch_size=64)
        vectors = np.asarray([e["dense"] for e in encoded], dtype=np.float32)
        os.makedirs(cache_dir, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def _pick(self, topic: str, within: Optional[Sequence[str]]) -> List[int]:
        rows = [self.position[d] for d in within if d in self.position] if within is not None else range(len(self.doc_ids))
        if len(rows) <= MAX_JUDGED:
            return list(rows)
        rows = np.asarray(rows)
        query = np.asarray(self.embedder.encode(topic)["dense"], dtype=np.float32)
        return rows[np.argsort(-(self.vectors[rows] @ query))[: self.candidates]].tolist()

    def scored(self, topic: str, within: Optional[Sequence[str]] = None) -> List[Tuple[str, float]]:
        """(doc_id, reranker logit) for the judged documents, best first. Pair scores are cached."""
        cache = self.pair_scores.setdefault(topic, {})
        rows = self._pick(topic, within)
        todo = [i for i in rows if i not in cache]
        for i, logit in zip(todo, self.reranker.score_pairs([(topic, self.texts[i]) for i in todo], batch_size=32)):
            cache[i] = logit
        return sorted(((self.doc_ids[i], cache[i]) for i in rows), key=lambda x: -x[1])

    def __call__(self, topic: str, within: Optional[Sequence[str]] = None) -> List[str]:
        return [doc_id for doc_id, logit in self.scored(topic, within) if logit >= self.threshold]
