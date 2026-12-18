"""Cut tests for pipeline v3: how far can steps be dropped or shortened to save time before accuracy falls by
more than THRESHOLD_PTS points?

Where the time goes (bench_v2 test split, 306 questions, the server as it runs now, means):
  - Writing the answer: 11.4 s. That is about 1.0 s plus 7 s per 1,000 characters written, so the answer's
    length is what costs.
  - Planning: 6.3 s, about 0.7 s plus 5.5 s per 1,000 characters of plan JSON.
  - Search and tools: 4.5 s, of which the sufficiency check is about 2 s and the reranker about 1.5 s.
The cuts and their levels are listed in experiments/cuts/knobs.py.

The rule, fixed before any result: cuts are stacked one at a time, and the stack stops before the first cut
that brings accuracy more than THRESHOLD_PTS (3) points below today's pipeline, on the same questions.
Accuracy is the share of questions answered correctly:
  - A question with a reference answer is graded by the 30B with eval_sft's prompt (correct, partial or wrong).
  - A count, list or amendment question without one is graded by rule: it is correct when the answer states
    the expected count with its noun ("12 điều", "6 nghị định"), or names every expected document number.
Today's accuracy is the mean of two full runs, base and repeat; how far those two differ is the noise.

Stages, with results in --out-dir:
  base    today's pipeline on every question, keeping its plan, sources and tools for reuse.
  screen  every level of every cut alone, plus a repeat of today's pipeline, in rotating order per question.
          A cut reruns only the steps it changes: an answer cut reuses base's plan and sources, and a search
          cut reuses base's plan.
  judge   grades any answer still ungraded. Answers are normally graded as soon as they are written; this
          stage catches up after a grading error.
  order   from the screen, writes ladder.json: the order to stack the cuts in. Cuts that cost no accuracy come
          first, then the most seconds saved per point lost; the levels of one cut stay in order.
          ladder.json can be edited before the ladder runs.
  ladder  a repeat of today's pipeline, then each rung of ladder.json (every cut up to that rung). A rung is
          decided only once every question has run, and the ladder stops at the first rung over the threshold.
  status  what is done and what is left, with a time estimate. Needs no GPU.
  report  tables for whatever has run.

Running in pieces: every answer is written, and graded, as soon as it is made, and a rerun of the same command
skips what is done. With --max-minutes N the run stops before a question that would not finish in time (judged
from the questions done so far). Killing the job loses only the question in progress; a line cut off
mid-write is ignored. In the screen, all the arms of one question run in the same session, so they share the
same load. After 3 failures in a row (vLLM, Postgres or Qdrant down) the run stops rather than skip every
question.

Seconds saved compare the steps a cut reruns with the same steps in base and repeat. In the screen, the cuts
and the repeat take turns, so load on the shared GPU affects them alike. Ladder rungs run one after another,
so their times can drift with load.

    python experiments/cuts/run_cuts.py base screen --max-minutes 100 --dataset benchmark_dev.json \\
        --out-dir cuts/dev --embedder M/bge-m3 --reranker M/bge-reranker-v2-m3     (repeat until done)
    python experiments/cuts/run_cuts.py judge order report --dataset benchmark_dev.json --out-dir cuts/dev
    python experiments/cuts/run_cuts.py base ladder --max-minutes 100 --dataset benchmark_test.json \\
        --out-dir cuts/test --ladder cuts/dev/ladder.json --embedder ... --reranker ...   (repeat until done)
    python experiments/cuts/run_cuts.py status --dataset benchmark_test.json --out-dir cuts/test --ladder cuts/dev/ladder.json
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
import re
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.getcwd())

from experiments.cuts import knobs  # noqa: E402
from scripts.exp_latency import REFUSALS, RE_MARK, describe, hit_rank, load_plan, mcnemar  # noqa: E402

THRESHOLD_PTS = 3.0
TIMED_STEPS = ("plan", "retrieve", "answer", "verify", "revise")
RERUN = {"plan": TIMED_STEPS, "retrieve": TIMED_STEPS[1:], "answer": TIMED_STEPS[2:]}
MIN_STEP_SECONDS = 0.2  # a deeper level that saves less than this over the level before it is left out of the ladder
FAILURES_IN_A_ROW = 3
COUNT_NOUN = r"(?:văn bản|bộ luật|luật|nghị định|thông tư|quyết định|nghị quyết|pháp lệnh|điều|chương|phụ lục|lần)"
NUMBER_WORDS = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10}
# the number is followed directly by a space: list numbering ("1. Luật ...") and a sentence that ends on a number
# ("... Điều 5. Nghị định ...") are not counts; until 2026-12-05 they were, so a long numbered list of documents
# passed a count question by chance
RE_COUNT = re.compile(r"(\d+(?:[.,]\d+)*|" + "|".join(NUMBER_WORDS) + r")\s+" + COUNT_NOUN, re.IGNORECASE)
COUNT_SETS = {"structural", "corpus_count", "topic_count"}  # graded by the count stated
LISTED_SETS = {"corpus_count", "topic_count"}  # ... or by naming every expected document, which gives the count too
DOCUMENT_SETS = {"amendment_history", "temporal"}  # graded by the documents named


# ---------------------------------------------------------------- files, time budget, failures

def path(args, name: str) -> str:
    return os.path.join(args.out_dir, name)


def read_rows(file: str) -> List[Dict[str, Any]]:
    """The rows of a JSON-lines file; a line cut off when the job was killed mid-write is skipped."""
    rows = []
    if not os.path.exists(file):
        return rows
    with open(file, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def append_row(file: str, row: Dict[str, Any]) -> None:
    """One row, flushed to disk; after a cut-off line, on a line of its own."""
    cut_off = False
    if os.path.exists(file) and os.path.getsize(file):
        with open(file, "rb") as f:
            f.seek(-1, os.SEEK_END)
            cut_off = f.read(1) != b"\n"
    with open(file, "a", encoding="utf-8") as f:
        f.write(("\n" if cut_off else "") + json.dumps(row, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def log_error(args, stage: str, query_id: str, error: Exception) -> None:
    append_row(path(args, "errors.jsonl"), {"stage": stage, "query_id": query_id, "error": repr(error)[:500],
                                            "at": datetime.datetime.now().isoformat(timespec="seconds")})
    print("error", stage, query_id, repr(error)[:200], flush=True)


class Budget:
    """--max-minutes: work stops before a unit that would not finish in time, judged from the median time of
    the last units of the same kind in this session (or a default before the first one)."""

    def __init__(self, minutes: float):
        self.end = time.time() + 60 * minutes if minutes else None
        self.times = collections.defaultdict(list)

    def allows(self, kind: str, default_s: float) -> bool:
        if self.end is None:
            return True
        recent = self.times[kind][-20:]
        return time.time() + (statistics.median(recent) if recent else default_s) <= self.end

    def took(self, kind: str, seconds: float) -> None:
        self.times[kind].append(seconds)


# ---------------------------------------------------------------- running the pipeline

def ends_mid_sentence(text: str) -> bool:
    """A rough sign that a token cap cut the answer off: it does not end like a sentence, a list item or a citation."""
    t = text.rstrip()
    return bool(t) and t[-1] not in ".!?:;)]\"”’…*"


def run_one(pipe, item: Dict[str, Any], arm: str, setting: Dict[str, Any], base: Optional[Dict[str, Any]] = None,
            full: bool = False) -> Dict[str, Any]:
    """One question with the setting. Without base, or with full, every step runs. Otherwise the steps before
    the first one the setting changes reuse base's output."""
    start = "plan" if full or base is None else knobs.first_step(setting)
    plan = load_plan(base["plan"]) if start != "plan" else None
    cached = (base["sources"], base["tools"]) if start == "answer" else None
    began = time.time()
    with knobs.applied(pipe, setting, cached):
        result = pipe.answer(item["query"], plan=plan)
    row = {"query_id": item["query_id"], "set": item["set"], "arm": arm, "setting": setting, "start": start,
           "timings": result["timings"], "wall": round(time.time() - began, 2), "answer": result["answer"],
           "first_answer": result.get("first_answer"), "unsupported_numbers": result.get("unsupported_numbers") or [],
           "chars": len(result["answer"]), "ends_mid_sentence": ends_mid_sentence(result["answer"]),
           "n_sources": len(result["sources"]),
           "in_sources": hit_rank(result["sources"], item) > 0 if item.get("expected_targets") else None,
           "scope": result["plan"]["scope"], "tasks": [sorted(s["tasks"]) for s in result["plan"]["subquestions"]],
           "at": datetime.datetime.now().isoformat(timespec="seconds")}
    if start == "plan":
        row["plan"] = result["plan"]
    if arm == "base":
        row["sources"], row["tools"] = result["sources"], result["tools"]
    return row


Unit = Tuple[str, Dict[str, Any], Optional[Dict[str, Any]], bool]  # arm, setting, base row, full


def work(args, items, pipe, groups: List[Tuple[Dict[str, Any], List[Unit]]], kind: str, default_s: float,
         out_name: str = "runs.jsonl") -> bool:
    """Runs each question's units, writing and grading every answer as soon as it is made. A question's units run
    together. Returns False when the time budget stopped the work early."""
    for n, (item, units) in enumerate(groups):
        if not args.budget.allows(kind, default_s):
            print(f"time budget reached: stopped before {kind} {item['query_id']} ({len(groups) - n} questions left); "
                  "rerun the same command to continue", flush=True)
            return False
        began = time.time()
        for arm, setting, base_row, full in units:
            try:
                row = run_one(pipe, item, arm, setting, base_row, full)
            except Exception as e:  # noqa: BLE001
                log_error(args, arm, item["query_id"], e)
                args.failures += 1
                if args.failures >= FAILURES_IN_A_ROW:
                    raise SystemExit(f"{FAILURES_IN_A_ROW} failures in a row: is vLLM, Postgres or Qdrant down? See errors.jsonl")
                continue
            args.failures = 0
            append_row(path(args, out_name), row)
            judge_rows(args, items, [row])
        args.budget.took(kind, time.time() - began)
        print(kind, n + 1, len(groups), item["query_id"], f"{time.time() - began:.0f}s", flush=True)
    return True


def load_base(args) -> Dict[str, Dict[str, Any]]:
    return {r["query_id"]: r for r in read_rows(path(args, "base.jsonl"))}


def screen_arms(only: Optional[str]) -> List[Tuple[str, Dict[str, Any], bool]]:
    arms = [("repeat", {}, True)] + [(knobs.name({f: v}), {f: v}, False) for f, levels in knobs.FAMILIES.items() for v in levels]
    if only:
        wanted = set(only.split(","))
        unknown = wanted - {a[0] for a in arms}
        assert not unknown, f"unknown arms {unknown}; known: {[a[0] for a in arms]}"
        arms = [a for a in arms if a[0] in wanted]
    return arms


def arm_groups(args, items, base, arm: str, setting: Dict[str, Any], full: bool = False):
    done = {r["query_id"] for r in read_rows(path(args, "runs.jsonl")) if r["arm"] == arm}
    return [(i, [(arm, setting, base[i["query_id"]], full)]) for i in items if i["query_id"] in base and i["query_id"] not in done]


def stage_base(args, items, pipe):
    done = set(load_base(args))
    groups = [(i, [("base", {}, None, False)]) for i in items if i["query_id"] not in done]
    return work(args, items, pipe, groups, "base", 40, out_name="base.jsonl")


def stage_screen(args, items, pipe):
    base = load_base(args)
    done = {(r["query_id"], r["arm"]) for r in read_rows(path(args, "runs.jsonl"))}
    arms = screen_arms(args.arms)
    groups = []
    for n, item in enumerate(items):  # the rotation follows the question's place in the dataset, so it survives restarts
        if item["query_id"] not in base:
            continue
        shift = n % len(arms)
        units = [(arm, setting, base[item["query_id"]], full) for arm, setting, full in arms[shift:] + arms[:shift]
                 if (item["query_id"], arm) not in done]
        if units:
            groups.append((item, units))
    return work(args, items, pipe, groups, "screen", 20 * len(arms))


def stage_ladder(args, items, pipe):
    assert args.ladder, "--ladder names the ladder.json made by the order stage on the dev split"
    with open(args.ladder, encoding="utf-8") as f:
        ladder = json.load(f)
    base = load_base(args)
    failed = {r["query_id"] for r in read_rows(path(args, "errors.jsonl")) if r["stage"] == "base"}
    unfinished = [i["query_id"] for i in items if i["query_id"] not in base and i["query_id"] not in failed]
    if unfinished:
        print(f"base has {len(unfinished)} questions still to run; run base first", flush=True)
        return False
    judge_rows(args, items, list(base.values()))
    if not work(args, items, pipe, arm_groups(args, items, base, "repeat", {}, full=True), "repeat", 40):
        return False
    judge_rows(args, items, [r for r in read_rows(path(args, "runs.jsonl")) if r["arm"] == "repeat"])  # any grading errors
    log, kept = [], "none (today's pipeline)"
    for rung in ladder["rungs"]:
        arm = knobs.name(rung["setting"])
        if not work(args, items, pipe, arm_groups(args, items, base, arm, rung["setting"]), "rung", 30):
            return False
        judge_rows(args, items, [r for r in read_rows(path(args, "runs.jsonl")) if r["arm"] == arm])  # any grading errors
        s = summarize(args, items).get(arm)
        over = s is None or s["loss_pts"] is None or s["loss_pts"] > args.threshold
        log.append({"rung": rung["rung"], "add": rung["add"], "arm": arm, "saved_mean_s": s and s["saved_mean_s"],
                    "est_total_mean_s": s and s["est_total_mean_s"], "loss_pts": s and s["loss_pts"], "over_threshold": over})
        with open(path(args, "ladder_log.json"), "w", encoding="utf-8") as f:
            json.dump({"threshold_pts": args.threshold, "ladder": args.ladder, "rungs": log}, f, ensure_ascii=False, indent=1)
        print("rung", rung["rung"], arm, log[-1], flush=True)
        if over:  # the ladder file may skip rungs, so name the last one that passed rather than rung - 1
            print("stopped: rung", rung["rung"], "is over the threshold; keep", kept, flush=True)
            break
        kept = f"rung {rung['rung']} ({arm})"
    return True


# ---------------------------------------------------------------- grading

def reference_for(item: Dict[str, Any]) -> Optional[str]:
    return REFUSALS.get(item["set"]) if item.get("should_abstain") else item.get("answer")


def judge_key(query_id: str, text: str) -> str:
    return query_id + ":" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def judge_rows(args, items, rows, budgeted: bool = False) -> bool:
    """The 30B's verdict on every answer with a reference answer that has none yet (eval_sft's prompt).
    budgeted: stop when the time budget runs out (returns False)."""
    from apps.services.llm_json import chat_json
    from scripts.eval_sft import JUDGE_SCHEMA, JUDGE_SYSTEM
    judge_path = path(args, "judge.jsonl")
    done = {r["key"] for r in read_rows(judge_path)}
    by_id = {i["query_id"]: i for i in items}
    for row in rows:
        item = by_id.get(row["query_id"])
        reference = reference_for(item) if item else None
        key = judge_key(row["query_id"], row["answer"])
        if not reference or key in done:
            continue
        if budgeted and not args.budget.allows("judge", 5):
            print("time budget reached during grading; rerun to continue", flush=True)
            return False
        began = time.time()
        prompt = (f"Câu hỏi: {item['query']}\n\nĐáp án chuẩn:\n{reference}\n\n"
                  f"Câu trả lời cần chấm:\n{RE_MARK.sub('', row['answer'])[:6000] or '(trống)'}")
        verdict = None
        for attempt in range(3):
            try:
                verdict = chat_json([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
                                    JUDGE_SCHEMA, num_predict=300)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    log_error(args, "judge", row["query_id"], e)
                else:
                    time.sleep(5)
        args.budget.took("judge", time.time() - began)
        if verdict is None:
            continue
        append_row(judge_path, {"key": key, "query_id": row["query_id"], **verdict})
        done.add(key)
    return True


def stage_judge(args, items, pipe=None):
    rows = read_rows(path(args, "base.jsonl")) + read_rows(path(args, "runs.jsonl"))
    finished = judge_rows(args, items, rows, budgeted=True)
    print("judged", len(read_rows(path(args, "judge.jsonl"))), flush=True)
    return finished


def stated_counts(answer: str) -> set:
    """Numbers the answer gives as a count of something: "12 điều", "6 nghị định", "hai văn bản"."""
    values = set()
    for number in RE_COUNT.findall(answer):
        word = number.lower()
        if word in NUMBER_WORDS:
            values.add(NUMBER_WORDS[word])
        else:
            digits = number.replace(".", "").replace(",", "")
            if digits.isdigit():
                values.add(int(digits))
    return values


def _flat(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def grade(item: Dict[str, Any], answer: str, verdicts: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """{"correct", "loose" (correct or partial), "how"}; None when the question cannot be graded yet."""
    if reference_for(item):
        verdict = verdicts.get(judge_key(item["query_id"], answer))
        return None if verdict is None else {"correct": verdict == "correct", "loose": verdict in ("correct", "partial"), "how": "judge"}
    named = [_flat(t["doc_number"]) in _flat(answer) for t in item.get("expected_targets") or []]
    if item["set"] in DOCUMENT_SETS and named:
        return {"correct": all(named), "loose": any(named), "how": "rule"}
    if item["set"] in COUNT_SETS and item.get("expected_count") is not None:
        low, high = item.get("count_range") or (item["expected_count"], item["expected_count"])
        ok = any(low <= v <= high for v in stated_counts(answer)) or (item["set"] in LISTED_SETS and bool(named) and all(named))
        return {"correct": ok, "loose": ok, "how": "rule"}
    return None


# ---------------------------------------------------------------- summaries, order, status and report

def _score(graded, key: str, how: Optional[str] = None) -> Optional[Dict[str, Any]]:
    picked = [(refs, got) for _, refs, got in graded if how is None or got["how"] == how]
    if not picked:
        return None
    reference = statistics.mean(statistics.mean(r[key] for r in refs) for refs, _ in picked)
    arm = statistics.mean(got[key] for _, got in picked)
    return {"n": len(picked), "reference_pct": round(100 * reference, 1), "arm_pct": round(100 * arm, 1),
            "loss_pts": round(100 * (reference - arm), 1)}


def summarize(args, items) -> Dict[str, Any]:
    """Per arm, on the questions it shares with base (and repeat): seconds saved and accuracy lost. The reference
    is the mean of base and repeat; for repeat itself it is base, which makes repeat the noise."""
    by_id = {i["query_id"]: i for i in items}
    base = load_base(args)
    runs = collections.defaultdict(dict)
    for r in read_rows(path(args, "runs.jsonl")):
        runs[r["arm"]][r["query_id"]] = r
    verdicts = {r["key"]: r["verdict"] for r in read_rows(path(args, "judge.jsonl"))}
    repeat = runs.get("repeat", {})

    def grade_row(row):
        return grade(by_id[row["query_id"]], row["answer"], verdicts)

    def steps_time(row, steps):
        return sum(row["timings"].get(s, 0.0) for s in steps)

    out = {}
    for arm, rows in runs.items():
        refs = [base] if arm == "repeat" or not repeat else [base, repeat]
        qs = [q for q in rows if q in by_id and all(q in ref for ref in refs)]
        if not qs:
            continue
        steps = RERUN[rows[qs[0]]["start"]]
        saved = [statistics.mean(steps_time(ref[q], steps) for ref in refs) - steps_time(rows[q], steps) for q in qs]
        reference_total = [statistics.mean(steps_time(ref[q], TIMED_STEPS) for ref in refs) for q in qs]
        moved = [s for s in saved if s != 0]
        timing = mcnemar([s < 0 for s in moved], [s > 0 for s in moved])  # gained: faster, lost: slower
        graded = [(q, [grade_row(ref[q]) for ref in refs], grade_row(rows[q])) for q in qs]
        graded = [(q, rs, got) for q, rs, got in graded if got is not None and all(r is not None for r in rs)]
        accuracy = _score(graded, "correct")
        sources = [(base[q]["in_sources"], rows[q]["in_sources"]) for q in qs if base[q]["in_sources"] is not None]
        stats = {"arm": arm, "setting": rows[qs[0]]["setting"], "start": rows[qs[0]]["start"], "n": len(qs),
                 "saved_mean_s": round(statistics.mean(saved), 2), "saved_median_s": round(statistics.median(saved), 2),
                 "saved_p90_question_s": describe(saved).get("p90"),
                 "faster": timing["gained"], "slower": timing["lost"], "time_p": timing["p"],
                 "reference_total_mean_s": round(statistics.mean(reference_total), 2),
                 "est_total_mean_s": round(statistics.mean(reference_total) - statistics.mean(saved), 2),
                 "accuracy": accuracy, "loss_pts": accuracy["loss_pts"] if accuracy else None,
                 "judged": _score(graded, "correct", "judge"), "rule": _score(graded, "correct", "rule"),
                 "loose": _score(graded, "loose"),
                 "vs_base": mcnemar([rs[0]["correct"] for _, rs, _ in graded], [got["correct"] for _, _, got in graded]),
                 "in_sources_pct": round(100 * statistics.mean(b for _, b in sources), 1) if sources else None,
                 "base_in_sources_pct": round(100 * statistics.mean(a for a, _ in sources), 1) if sources else None,
                 "ends_mid_sentence": sum(rows[q]["ends_mid_sentence"] for q in qs),
                 "base_ends_mid_sentence": sum(base[q]["ends_mid_sentence"] for q in qs),
                 "chars_mean": round(statistics.mean(rows[q]["chars"] for q in qs)),
                 "base_chars_mean": round(statistics.mean(base[q]["chars"] for q in qs))}
        if rows[qs[0]]["start"] == "plan":
            stats["same_tasks_as_base"] = sum(rows[q]["scope"] == base[q]["scope"] and rows[q]["tasks"] == base[q]["tasks"] for q in qs)
        out[arm] = stats
    return out


def stage_order(args, items, pipe=None):
    """ladder.json from the screen. Per cut, the next untried level counts by what it adds over the level
    already taken. Steps that cost no accuracy come first, the biggest saving first; then the most seconds saved
    per point lost."""
    arms = summarize(args, items)
    levels = {f: [(v, arms.get(knobs.name({f: v}))) for v in vs] for f, vs in knobs.FAMILIES.items()}
    taken = {f: (0.0, 0.0) for f in levels}
    nxt = {f: 0 for f in levels}
    setting, rungs, left_out = {}, [], []
    while True:
        candidates = []
        for f, options in levels.items():
            while nxt[f] < len(options):
                value, s = options[nxt[f]]
                cut = knobs.name({f: value})
                if not s or s["loss_pts"] is None:
                    left_out.append({"cut": cut, "why": "not screened or not graded"})
                    nxt[f] += 1
                    continue
                gain, loss = s["saved_mean_s"] - taken[f][0], s["loss_pts"] - taken[f][1]
                if gain < MIN_STEP_SECONDS:
                    left_out.append({"cut": cut, "why": f"saves {gain:.2f} s over the level before"})
                    nxt[f] += 1
                    continue
                candidates.append((f, value, gain, loss, s))
                break
        if not candidates:
            break
        f, value, gain, loss, s = max(candidates, key=lambda c: (c[3] <= 0, c[2] if c[3] <= 0 else c[2] / c[3]))
        setting = {**setting, f: value}
        taken[f] = (s["saved_mean_s"], s["loss_pts"])
        nxt[f] += 1
        rungs.append({"rung": len(rungs) + 1, "add": knobs.name({f: value}), "setting": setting,
                      "dev_step_saved_s": round(gain, 2), "dev_step_loss_pts": round(loss, 1),
                      "dev_seconds_per_point": None if loss <= 0 else round(gain / loss, 2)})
    ladder_path = args.ladder or path(args, "ladder.json")
    with open(ladder_path, "w", encoding="utf-8") as f:
        json.dump({"made_from": args.out_dir, "threshold_pts": args.threshold, "rungs": rungs, "left_out": left_out},
                  f, ensure_ascii=False, indent=1)
    for r in rungs:
        print(r["rung"], r["add"], r["dev_step_saved_s"], r["dev_step_loss_pts"], flush=True)
    print("left out", left_out, "->", ladder_path, flush=True)


def stage_status(args, items, pipe=None):
    """What is done and left, with a time estimate from the mean time of the runs done so far."""
    base = load_base(args)
    runs = read_rows(path(args, "runs.jsonl"))
    judged = {r["key"] for r in read_rows(path(args, "judge.jsonl"))}
    errors = read_rows(path(args, "errors.jsonl"))
    by_id = {i["query_id"]: i for i in items}
    walls = collections.defaultdict(list)
    for r in runs:
        walls[r["arm"]].append(r["wall"])
    every = [w for ws in walls.values() for w in ws]

    def mean_or(values, default):
        return statistics.mean(values) if values else default

    def hours(seconds):
        return f"{seconds / 3600:.1f} h"

    lines = [f"{args.out_dir}:"]
    left = sum(1 for i in items if i["query_id"] not in base)
    lines.append(f"- base: {len(base)}/{len(items)} questions" + (
        f", about {hours(left * mean_or([r['wall'] for r in base.values()], 25))} left" if left else ", done"))
    done = {(r["query_id"], r["arm"]) for r in runs}
    if args.ladder:
        with open(args.ladder, encoding="utf-8") as f:
            ladder = json.load(f)
        log_path = path(args, "ladder_log.json")
        decided = {}
        if os.path.exists(log_path):
            with open(log_path, encoding="utf-8") as f:
                decided = {r["rung"]: r for r in json.load(f)["rungs"]}
        steps = [("repeat", "repeat of today's pipeline", None)] + [
            (knobs.name(r["setting"]), f"rung {r['rung']} +{r['add']}", r["rung"]) for r in ladder["rungs"]]
        for arm, label, number in steps:
            n = sum(1 for i in items if (i["query_id"], arm) in done)
            line = f"- {label}: {n}/{len(items)}"
            if n < len(items):
                line += f", about {hours((len(items) - n) * mean_or(walls[arm], mean_or(every, 20)))} left"
            if number in decided:
                d = decided[number]
                line += f"; saved {d['saved_mean_s']} s, loss {d['loss_pts']} pts" + (" — OVER, the ladder stops here" if d["over_threshold"] else "")
            lines.append(line)
            if number in decided and decided[number]["over_threshold"]:
                break
    else:
        arms = screen_arms(args.arms)
        every_q = [i["query_id"] for i in items]  # all questions, not only those base has reached
        pending = [(q, a) for q in every_q for a, _, _ in arms if (q, a) not in done]
        complete = sum(all((q, a) in done for a, _, _ in arms) for q in every_q)
        seconds = sum(mean_or(walls[a], mean_or(every, 20)) for _, a in pending)
        lines.append(f"- screen: {complete}/{len(every_q)} questions have all {len(arms)} arms; {len(pending)} runs left, "
                     f"about {hours(seconds)}" + ("" if every else " (guessed at 20 s a run until runs are timed)"))
    rows = list(base.values()) + runs
    ungraded = sum(1 for r in rows if r["query_id"] in by_id and reference_for(by_id[r["query_id"]])
                   and judge_key(r["query_id"], r["answer"]) not in judged)
    lines.append(f"- answers waiting for a grade: {ungraded}")
    if errors:
        counts = collections.Counter(e["stage"] for e in errors)
        lines.append(f"- errors logged: {dict(counts)}; last: {errors[-1]['at']} {errors[-1]['stage']} {errors[-1]['error'][:120]}")
    print("\n".join(lines), flush=True)


def stage_report(args, items, pipe=None):
    arms = summarize(args, items)
    lines = [f"# Cut tests, {os.path.basename(os.path.normpath(args.out_dir))} (threshold {args.threshold} points)"]
    noise = arms.get("repeat")
    if noise and noise["accuracy"]:
        a = noise["accuracy"]
        lines.append(f"- Noise, today's pipeline run twice: {a['reference_pct']}% then {a['arm_pct']}% correct on {a['n']} questions; "
                     f"{noise['vs_base']['gained']} answers turned right and {noise['vs_base']['lost']} wrong; "
                     f"the second run {-noise['saved_mean_s']} s slower on average")
    lines += ["", "| arm | n | saved s (mean) | faster/slower | est. total s | loss pts (all / judged / rule) | gained/lost, p | "
              "mid-sentence | chars |", "|---|---|---|---|---|---|---|---|---|"]
    for arm, s in sorted(arms.items(), key=lambda kv: (kv[0] != "repeat", kv[0])):
        def pts(x):
            return "-" if not x else f"{x['loss_pts']}"
        lines.append(f"| {arm} | {s['n']} | {s['saved_mean_s']} | {s['faster']}/{s['slower']} | {s['est_total_mean_s']} | "
                     f"{pts(s['accuracy'])} / {pts(s['judged'])} / {pts(s['rule'])} | "
                     f"{s['vs_base']['gained']}/{s['vs_base']['lost']}, p={s['vs_base']['p']} | "
                     f"{s['ends_mid_sentence']} (base {s['base_ends_mid_sentence']}) | {s['chars_mean']} (base {s['base_chars_mean']}) |")
    log_path = path(args, "ladder_log.json")
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            log = json.load(f)
        lines += ["", "## Ladder"] + [f"- rung {r['rung']} +{r['add']}: saved {r['saved_mean_s']} s, est. total "
                                      f"{r['est_total_mean_s']} s, loss {r['loss_pts']} pts"
                                      + (" — over the threshold, stop" if r["over_threshold"] else "") for r in log["rungs"]]
    with open(path(args, "report.json"), "w", encoding="utf-8") as f:
        json.dump(arms, f, ensure_ascii=False, indent=1)
    with open(path(args, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


STAGES = {"base": stage_base, "screen": stage_screen, "judge": stage_judge, "order": stage_order,
          "ladder": stage_ladder, "status": stage_status, "report": stage_report}
NEEDS_GPU = {"base", "screen", "ladder"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=list(STAGES))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--embedder")
    parser.add_argument("--reranker")
    parser.add_argument("--ladder", help="ladder.json: written by order (default <out-dir>/ladder.json), read by ladder and status")
    parser.add_argument("--threshold", type=float, default=THRESHOLD_PTS, help="points of accuracy the stacked cuts may lose")
    parser.add_argument("--max-minutes", type=float, default=0, help="stop before work that would not finish within this time")
    parser.add_argument("--arms", help="screen only these arms, comma-separated, e.g. repeat,words=150")
    parser.add_argument("--limit", type=int, default=0, help="first N questions only, for a smoke test")
    args = parser.parse_args()
    args.budget, args.failures = Budget(args.max_minutes), 0
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.dataset, encoding="utf-8") as f:
        items = json.load(f)
    items = items[: args.limit] if args.limit else items
    seen = set()
    for item in items:  # results are keyed by id, and the dev set has two different questions called T016
        while item["query_id"] in seen:
            item["query_id"] += "b"
        seen.add(item["query_id"])
    pipe = None
    if NEEDS_GPU & set(args.stages):
        from scripts.serve_v3 import build
        pipe = build(args.embedder, args.reranker)  # today's server: sequential sub-questions, no 30B answer check
    for name in args.stages:
        started = time.time()
        finished = STAGES[name](args, items, pipe)
        print(f"stage {name} {'stopped early' if finished is False else 'done'} in {time.time() - started:.0f}s", flush=True)
        if finished is False:
            break  # the stages after it depend on it


if __name__ == "__main__":
    main()
