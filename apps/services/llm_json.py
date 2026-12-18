"""Calls to the planner model, through Ollama or an OpenAI-compatible server such as vLLM.

chat_json: an answer that is JSON constrained by a schema (Ollama's format field, or response_format
json_schema), greedy, parsed to a dict; shared by the offline extraction passes and the query-time planner,
so every structured call is made the same way. chat_text: a plain answer, for writing the reply;
chat_text_stream: the same answer in pieces as the model writes them, for a client that shows it as it comes.
The backend comes from the environment: LLM_BACKEND "ollama" (default; OLLAMA_HOST) or "openai"
(LLM_BASE_URL, e.g. http://127.0.0.1:8300). PLANNER_MODEL_NAME names the model on either.
"""
import json
import os
from typing import Any, Dict, Iterator, List, Optional

import httpx

DEFAULT_MODEL = "qwen3:30b-a3b-instruct-2507-q4_K_M"
NUM_CTX = int(os.getenv("PLANNER_NUM_CTX", "16384"))


def _openai() -> bool:
    return os.getenv("LLM_BACKEND", "ollama") == "openai"


def _base() -> str:
    if _openai():
        return os.environ["LLM_BASE_URL"].rstrip("/")
    base = os.getenv("OLLAMA_HOST", "127.0.0.1:11434")
    return base if base.startswith("http") else f"http://{base}"


def _post(path: str, payload: Dict[str, Any], timeout: float, client: Optional[httpx.Client]) -> Dict[str, Any]:
    post = client.post if client is not None else httpx.post
    resp = post(f"{_base()}{path}", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _chat(messages: List[Dict[str, str]], schema: Optional[Dict[str, Any]], model: Optional[str], num_predict: int,
          temperature: float, timeout: float, client: Optional[httpx.Client]) -> str:
    model = model or os.getenv("PLANNER_MODEL_NAME", DEFAULT_MODEL)

    if _openai():
        payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": num_predict}
        if schema is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
        data = _post("/v1/chat/completions", payload, timeout, client)
        return (data["choices"][0]["message"].get("content") or "").strip()

    payload = {"model": model, "messages": messages, "stream": False, "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "60m"),
               "options": {"temperature": temperature, "num_ctx": NUM_CTX, "num_predict": num_predict}}
    if schema is not None:
        payload["format"] = schema
    data = _post("/api/chat", payload, timeout, client)
    return ((data.get("message") or {}).get("content") or "").strip()


def chat_json(messages: List[Dict[str, str]], schema: Dict[str, Any], model: Optional[str] = None,
              num_predict: int = 512, timeout: float = 120.0, client: Optional[httpx.Client] = None) -> Dict[str, Any]:
    return json.loads(_chat(messages, schema, model, num_predict, 0.0, timeout, client) or "{}")


def chat_text(messages: List[Dict[str, str]], model: Optional[str] = None, num_predict: int = 1200,
              temperature: float = 0.1, timeout: float = 300.0, client: Optional[httpx.Client] = None) -> str:
    return _chat(messages, None, model, num_predict, temperature, timeout, client)


def chat_text_stream(messages: List[Dict[str, str]], model: Optional[str] = None, num_predict: int = 1200,
                     temperature: float = 0.1, timeout: float = 300.0) -> Iterator[str]:
    """chat_text in pieces as the model writes them. Joined and stripped, they are chat_text's reply.
    vLLM sends server-sent events ("data: {...}" lines, then "data: [DONE]"); Ollama sends one JSON object a line."""
    model = model or os.getenv("PLANNER_MODEL_NAME", DEFAULT_MODEL)
    if _openai():
        path = "/v1/chat/completions"
        payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": num_predict,
                   "stream": True}
    else:
        path = "/api/chat"
        payload = {"model": model, "messages": messages, "stream": True, "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "60m"),
                   "options": {"temperature": temperature, "num_ctx": NUM_CTX, "num_predict": num_predict}}
    with httpx.stream("POST", f"{_base()}{path}", json=payload, timeout=timeout) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            line = line.strip()
            if not line:
                continue
            if _openai():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    return
                choices = json.loads(data).get("choices") or []  # a closing usage chunk has none
                piece = ((choices[0].get("delta") or {}).get("content") or "") if choices else ""
                done = False
            else:
                chunk = json.loads(line)
                piece, done = (chunk.get("message") or {}).get("content") or "", bool(chunk.get("done"))
            if piece:
                yield piece
            if done:
                return
