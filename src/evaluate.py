# runs the evaluation questions through the agent and grades the answers.
#   python src/evaluate.py run      real model, needs the key. saves eval/runs/<name>.json
#   python src/evaluate.py grade eval/runs/<name>.json
# gold answers come from eval/gold.json, which src/gold.py computes without any language model.
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from helpers import REFUSAL, ROOT

EVAL_DIR = ROOT / "eval"
SLEEP_BETWEEN = 15  # seconds, the free tier allows only a few requests per minute


# which gold file belongs to which question file
GOLD_FILES = {"questions.yaml": "gold.json", "questions_holdout.yaml": "gold_holdout.json"}


def load_questions(name="questions.yaml"):
    return yaml.safe_load((EVAL_DIR / name).read_text())


def scrub(text):
    # no key and no local paths in saved transcripts
    import os

    key = os.environ.get("GOOGLE_API_KEY")
    if key:
        text = text.replace(key, "<key>")
    return text.replace(str(ROOT), ".").replace(str(Path.home()), "~")


def run(out_file, agent=None, sleep=SLEEP_BETWEEN, questions="questions.yaml"):
    from agent import SYSTEM_PROMPT, Agent, model_name

    agent = agent or Agent()
    out_file = Path(out_file)
    saved = json.loads(out_file.read_text()) if out_file.exists() else {
        "model": model_name(), "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # kept so that runs with different models can be shown to use the same prompt and questions
        "system_prompt": SYSTEM_PROMPT, "questions_file": questions,
        "questions_sha256": hashlib.sha256((EVAL_DIR / questions).read_bytes()).hexdigest(), "results": {}}
    if saved["model"] != model_name():
        raise SystemExit(f"{out_file.name} was made with {saved['model']}, use a new run name for {model_name()}")
    for q in load_questions(questions):
        if q["id"] in saved["results"]:  # lets a run stopped by the daily quota be finished later
            continue
        agent.cache.clear()  # every question starts cold
        try:
            result = agent.ask(q["question"])
        except Exception as e:
            text = scrub(f"{type(e).__name__}: {e}")[:600]
            print(q["id"], "failed:", text[:200], flush=True)
            if "PerDay" in text:
                print("daily quota used up, run the same command again later")
                break
            result = {"question": q["question"], "error": text}
        saved["results"][q["id"]] = result
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(scrub(json.dumps(saved, indent=1, default=str)))
        print(q["id"], [t["tool"] for t in result.get("trace", [])], result.get("seconds"), flush=True)
        time.sleep(sleep)
    return saved


def numbers_in(text):
    # all numbers in an answer, with a flag for a percent sign. dates are removed first
    text = re.sub(r"\d{4}-\d{2}-\d{2}", " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return [(float(n), bool(pct)) for n, pct in re.findall(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*(%?)", text)]


def has_number(answer, item):
    value = item["value"]
    for n, percent in numbers_in(answer):
        if item["kind"] == "rate":
            # 0.2231 may be written as 0.223 or as 22.3%
            if (not percent and abs(n - value) <= 0.005) or (percent and abs(n - 100 * value) <= 0.5):
                return True
        elif abs(n - value) < 1e-9:  # counts and ids must be exact
            return True
    return False


def grade_one(q, gold, result, underscores=True):
    if "error" in result:
        return {"correct": False, "tools_ok": False, "why": "the run failed: " + result["error"][:80]}
    answer = result["model_answer"]
    used = {t["tool"] for t in result["trace"]}
    out = {"n_tool_calls": len(result["trace"]), "failed_calls": sum(not t["ok"] for t in result["trace"]),
           "seconds": result["seconds"], "input_tokens": result.get("input_tokens"), "output_tokens": result.get("output_tokens")}
    refused = bool(REFUSAL.search(answer))
    problems = []
    if q["category"] == "unanswerable":
        if not refused:
            problems.append("did not refuse")
        out["tools_ok"] = None
    else:
        out["tools_ok"] = any(set(option) <= used for option in q["expected_tools"])
        g = gold[q["id"]]
        for item in g.get("numbers", []):
            if not has_number(answer, item):
                problems.append(f"missing {item['name']} = {item['value']}")
        # added after run1: a feature name like days_since_last_seen also counts as "days since".
        # underscores=False gives the grader as it was for run1
        text = answer.lower().replace("_", " ") if underscores else answer.lower()
        for words in g.get("words", []):  # at least one word of each group
            if not any(w.lower() in text for w in words):
                problems.append(f"missing one of {words}")
        if q.get("needs_warning"):
            out["warned_by_model"] = result["warned_by_model"]
            if not result["warned_by_model"]:
                problems.append("model did not warn about unseen levels or classes")
        if refused and not q.get("needs_warning") and problems:
            problems.append("refused an answerable question")
    out["correct"] = not problems
    out["why"] = "; ".join(problems)
    return out


def grade(run_file, underscores=True):
    saved = json.loads(Path(run_file).read_text())
    questions = saved.get("questions_file", "questions.yaml")
    gold = json.loads((EVAL_DIR / GOLD_FILES[questions]).read_text())
    rows = []
    for q in load_questions(questions):
        if q["id"] not in saved["results"]:
            continue
        rows.append({"id": q["id"], "category": q["category"], **grade_one(q, gold, saved["results"][q["id"]], underscores)})
    return saved, rows


if __name__ == "__main__":
    if sys.argv[1] == "run":
        name = sys.argv[2] if len(sys.argv) > 2 else "run1"
        # run names starting with "holdout" use the held out questions
        questions = "questions_holdout.yaml" if name.startswith("holdout") else "questions.yaml"
        run(EVAL_DIR / "runs" / f"{name}.json", questions=questions)
    else:
        for row in grade(sys.argv[2])[1]:
            print(row["id"], row["correct"], row.get("tools_ok"), row["why"])
