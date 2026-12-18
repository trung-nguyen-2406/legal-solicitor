"""The cuts that run_cuts.py tests. Each one makes pipeline v3 cheaper in one way. A cut is applied by patching
the pipeline's module constants, the planner or the pipeline object for the length of one call, and the
original is put back afterwards, so nothing under apps/ changes.

A setting is a dict with any of these keys. A key that is left out keeps the pipeline as it is today.
  words      int         the answer prompt asks for at most about this many words
  cap        int         the answer (and a rewrite) stops after this many tokens (today 1200)
  plan       str         "short": the plan JSON uses short keys and no spaces; "short_nonorm": the same, and the
                         planner also no longer rewrites the question; "none": no planner at all, and the
                         message is searched as written (document numbers in it are still looked up)
  check      str         "rounds1": at most one extra search after the sufficiency check (today 2);
                         "off": no sufficiency check at all
  rerank     int         how many candidates each search sends to the reranker (today 60)
  docsearch  str         "off": no second search inside the best-fitting documents when the question names none
  sources    [n, chars]  sources kept per sub-question (today 8), and the source budget of the answer prompt
                         (today 32000 characters)
FAMILIES lists the levels tested for each key, from the mildest cut to the deepest.
"""
import contextlib
import json
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

import apps.pipeline_v3 as pv
import apps.services.search_v3 as sv
from apps.services import planner

FAMILIES: Dict[str, List[Any]] = {
    "words": [250, 150, 80],
    "cap": [700, 450, 300],
    "plan": ["short", "short_nonorm", "none"],
    "check": ["rounds1", "off"],
    "rerank": [40, 20],
    "docsearch": ["off"],
    "sources": [[5, 24000], [4, 16000]],
}
# The first pipeline step each cut changes. The steps before it can reuse the reference run's output.
FIRST_STEP = {"plan": "plan", "check": "retrieve", "rerank": "retrieve", "docsearch": "retrieve", "sources": "retrieve",
              "words": "answer", "cap": "answer"}
STEPS = ("plan", "retrieve", "answer")

LENGTH_RULE = ("\n9. Độ dài: không quá khoảng {n} từ. Nêu kết luận và căn cứ trước, "
               "bỏ phần diễn giải không cần thiết.")

SHORT = {"normalized": "n", "scope": "sc", "as_of": "at", "subquestions": "sq", "question": "q", "tasks": "t",
         "subject": "s", "topic": "tp", "references": "r", "doc_types": "dt", "issuer": "is", "issued_from": "y1",
         "issued_to": "y2", "queries": "w"}
LONG = {v: k for k, v in SHORT.items()}
RE_KEY = re.compile(r"\b(" + "|".join(sorted(SHORT, key=len, reverse=True)) + r")\b")
RE_DOC = re.compile(r"(?:(?:Bộ luật|Luật|Nghị định|Thông tư|Quyết định|Nghị quyết|Pháp lệnh)\s+)?"
                    r"\d+[a-zA-Z]?/\d{4}(?:/[A-ZĐa-zđ0-9\-]+)?")
_MISSING = object()


def name(setting: Dict[str, Any]) -> str:
    """A stable name for a setting, e.g. "words=150+check=off"; "" for today's pipeline."""
    def show(v):
        return "x".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)
    return "+".join(f"{k}={show(setting[k])}" for k in FAMILIES if k in setting)


def first_step(setting: Dict[str, Any]) -> str:
    """The earliest step the setting changes; "answer" when it changes none."""
    return min((FIRST_STEP[k] for k in setting), key=STEPS.index, default="answer")


def fixed_plan(message: str) -> Dict[str, Any]:
    """The plan used when there is no planner: one sub-question, the message as written, searched as is."""
    return {"normalized": message, "scope": "vietnamese_law", "as_of": None, "subquestions": [{
        "question": message, "tasks": ["rule"], "subject": "", "topic": "",
        "references": list(dict.fromkeys(RE_DOC.findall(message))), "doc_types": [], "issuer": "",
        "issued_from": None, "issued_to": None, "queries": [message]}]}


def _rename(value: Any, names: Dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {names.get(k, k): _rename(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [_rename(v, names) for v in value]
    return value


def _rename_schema(schema: Dict[str, Any], names: Dict[str, str]) -> Dict[str, Any]:
    out = dict(schema)
    if "properties" in out:
        out["properties"] = {names.get(k, k): _rename_schema(v, names) for k, v in out["properties"].items()}
    if "required" in out:
        out["required"] = [names.get(k, k) for k in out["required"]]
    if "items" in out:
        out["items"] = _rename_schema(out["items"], names)
    return out


def short_planner(drop_normalized: bool) -> Tuple[str, Dict[str, Any], List[Tuple[str, Dict[str, Any]]]]:
    """The planner's prompt, schema and examples with short keys, optionally without the rewritten question."""
    system, schema, examples = planner.SYSTEM, planner.PLAN_SCHEMA, planner.EXAMPLES
    if drop_normalized:
        lines = system.split("\n")
        kept = [line for line in lines if not line.startswith("normalized:")]
        assert len(kept) == len(lines) - 1, "expected one normalized line in the planner prompt"
        system = "\n".join(kept)
        schema = {**schema, "properties": {k: v for k, v in schema["properties"].items() if k != "normalized"},
                  "required": [k for k in schema["required"] if k != "normalized"]}
        examples = [(q, {k: v for k, v in a.items() if k != "normalized"}) for q, a in examples]
    found = set(RE_KEY.findall(system))
    expected = set(SHORT) - ({"normalized"} if drop_normalized else set())
    assert found == expected, f"planner prompt keys changed: missing {expected - found}, extra {found - expected}"
    return (RE_KEY.sub(lambda m: SHORT[m.group(1)], system), _rename_schema(schema, SHORT),
            [(q, _rename(a, SHORT)) for q, a in examples])


@contextlib.contextmanager
def applied(pipe, setting: Dict[str, Any], cached: Optional[Tuple[list, list]] = None) -> Iterator[None]:
    """The pipeline with the setting's cuts in place. cached: (sources, tools) to return instead of retrieving."""
    saved = []

    def put(obj, attr, value):
        saved.append((obj, attr, vars(obj).get(attr, _MISSING)))
        setattr(obj, attr, value)

    try:
        if setting.get("words"):
            put(pv, "ANSWER_SYSTEM", pv.ANSWER_SYSTEM + LENGTH_RULE.format(n=int(setting["words"])))
        if setting.get("cap"):
            inner_text, cap = pv.chat_text, int(setting["cap"])

            def capped(messages, **kw):  # the SQL writer passes its own num_predict, which is kept
                kw.setdefault("num_predict", cap)
                return inner_text(messages, **kw)
            put(pv, "chat_text", capped)
            if hasattr(pv, "chat_text_stream"):  # Pipeline.answer_stream (experiments/ttft)
                inner_stream = pv.chat_text_stream

                def capped_stream(messages, **kw):
                    kw.setdefault("num_predict", cap)
                    return inner_stream(messages, **kw)
                put(pv, "chat_text_stream", capped_stream)
        plan_cut = setting.get("plan")
        if plan_cut == "none":
            put(planner, "plan", lambda message, history=None, **kw: fixed_plan(message))
        elif plan_cut in ("short", "short_nonorm"):
            system, schema, examples = short_planner(plan_cut == "short_nonorm")
            inner_conversation, inner_json = planner.conversation, planner.chat_json

            def compact(message, history=None):  # the examples without spaces, as the model should write
                messages = inner_conversation(message, history)
                return [{**m, "content": json.dumps(json.loads(m["content"]), ensure_ascii=False, separators=(",", ":"))}
                        if m["role"] == "assistant" else m for m in messages]
            put(planner, "SYSTEM", system)
            put(planner, "PLAN_SCHEMA", schema)
            put(planner, "EXAMPLES", examples)
            put(planner, "conversation", compact)
            put(planner, "chat_json", lambda messages, schema, **kw: _rename(inner_json(messages, schema, **kw), LONG))
        elif plan_cut:
            raise ValueError(f"unknown plan cut {plan_cut}")
        if setting.get("check") == "rounds1":
            put(pv, "MAX_ROUNDS", 1)
        elif setting.get("check") == "off":
            put(pipe, "_sufficient", lambda question, found: {"answered": True, "skipped": True})
        elif setting.get("check"):
            raise ValueError(f"unknown check cut {setting['check']}")
        if setting.get("rerank"):
            put(sv, "RERANK_TOP", int(setting["rerank"]))
        if setting.get("docsearch") == "off":
            put(pv, "search_documents", lambda *a, **kw: [])
        if setting.get("sources"):
            per_sub, chars = setting["sources"]
            put(pv, "SOURCES_PER_SUBQUESTION", int(per_sub))
            put(pv, "SOURCE_BLOCK_CHARS", int(chars))
        if cached is not None:
            sources, tools = cached
            put(pipe, "retrieve", lambda the_plan, parallel=None: (json.loads(json.dumps(sources)), json.loads(json.dumps(tools))))
        yield
    finally:
        for obj, attr, old in reversed(saved):
            if old is _MISSING:
                delattr(obj, attr)
            else:
                setattr(obj, attr, old)
