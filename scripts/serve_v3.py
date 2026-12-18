"""Serves apps.pipeline_v3 on 127.0.0.1 for trying questions by hand: POST /api/v3/query {"query", "history"}.
POST /api/v3/query/stream takes the same body and sends the answer while it is written, one JSON event a line
(Pipeline.answer_stream): sources, then token pieces, then replace (rarely) and done.

bge-m3 and bge-reranker-v2-m3 run fp16 on the GPU from local paths; Postgres (the v3 database), Qdrant
(legal_v3) and Ollama (the planner model) come from the environment. Reach it through an SSH tunnel and use
/docs.
"""
import argparse
import json
import os
import sys
import threading
from typing import List, Literal

import psycopg2
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

sys.path.insert(0, os.getcwd())

from apps.pipeline_v3 import Pipeline, Serialized
from apps.services.doc_resolver import ensure_search_indexes
from apps.services.embedding_service import EmbeddingService
from apps.services.search_v3 import TorchReranker
from apps.services.structured_query import StructuredQuery
from apps.services.topic_search import TopicSearch


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Query(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, examples=["không đội mũ bảo hiểm bị phạt bao nhiêu"])
    history: List[Turn] = Field(default_factory=list, description="Earlier turns, oldest first; leave empty for a new question")


def build(embedder_path: str, reranker_path: str, parallel: bool = False, reranker_cls=TorchReranker,
          model_check: bool = False) -> Pipeline:
    dsn = os.environ["DATABASE_DSN"]
    conn = psycopg2.connect(dsn)
    ensure_search_indexes(conn)
    conn.close()
    gpu = threading.RLock()
    embedder = Serialized(EmbeddingService(embedder_path, use_fp16=True, device="cuda:0"), gpu)
    reranker = Serialized(reranker_cls(reranker_path), gpu)
    structured = Serialized(StructuredQuery(dsn, resolver=TopicSearch(dsn, embedder, reranker)))
    qdrant = QdrantClient(url=os.environ["QDRANT_HOST"], api_key=os.environ.get("QDRANT_API_KEY"), timeout=60)
    return Pipeline(dsn, qdrant, embedder, reranker, structured=structured, parallel=parallel, model_check=model_check)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", required=True)
    parser.add_argument("--reranker", required=True)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to let others on the network use it")
    parser.add_argument("--parallel", action="store_true", help="run a question's sub-questions at the same time")
    parser.add_argument("--model-check", action="store_true", help="also have the 30B check the answer against its sources")
    args = parser.parse_args()
    pipeline = build(args.embedder, args.reranker, parallel=args.parallel, model_check=args.model_check)
    app = FastAPI(title="Vietnamese legal QA, pipeline v3")

    @app.post("/api/v3/query")
    def query(req: Query):
        result = pipeline.answer(req.query, [t.model_dump() for t in req.history] or None)
        return {**result, "sources": [{k: str(v) if k == "issued_date" else v for k, v in s.items()} for s in result["sources"]],
                "plan": {**result["plan"], "as_of": str(result["plan"]["as_of"] or "")}}

    @app.post("/api/v3/query/stream")
    def query_stream(req: Query):
        events = pipeline.answer_stream(req.query, [t.model_dump() for t in req.history] or None)
        # dates (issued_date, as_of) go out as strings, as in /api/v3/query
        return StreamingResponse((json.dumps(e, ensure_ascii=False, default=str) + "\n" for e in events),
                                 media_type="application/x-ndjson")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
