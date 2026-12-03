import json

import evaluate as E


def test_rates_match_as_fraction_or_percent():
    item = {"name": "rate", "value": 0.2231, "kind": "rate"}
    assert E.has_number("the rate was 22.3%", item)
    assert E.has_number("the rate was 0.223.", item)
    assert not E.has_number("the rate was 24%", item)


def test_counts_must_be_exact_and_dates_are_ignored():
    item = {"name": "n", "value": 3894, "kind": "count"}
    assert E.has_number("There were 3,894 characters.", item)
    assert not E.has_number("There were 3,890 characters.", item)
    assert not E.has_number("In the week of 2008-09-01 ...", {"name": "n", "value": 2008, "kind": "count"})


def test_refusal_wording():
    assert E.REFUSAL.search("The data can't answer this: there is no revenue.")
    assert not E.REFUSAL.search("The churn rate was 20%.")


def test_questions_and_gold_fit_together():
    questions = E.load_questions()
    gold = json.loads((E.EVAL_DIR / "gold.json").read_text())
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)) and len(ids) >= 25
    answerable = {q["id"] for q in questions if q["category"] != "unanswerable"}
    assert answerable == set(gold)
    assert 3 <= len(ids) - len(answerable) <= 4
    assert sum(bool(q.get("needs_warning")) for q in questions) >= 2


def test_feature_names_with_underscores_count_since_the_second_grader():
    q = {"id": "X", "category": "why", "expected_tools": [["explain_player"]]}
    gold = {"X": {"words": [["days since"]]}}
    result = {"model_answer": "mainly days_since_last_seen", "trace": [], "seconds": 1.0}
    assert E.grade_one(q, gold, result)["correct"]
    assert not E.grade_one(q, gold, result, underscores=False)["correct"]


def test_holdout_questions_and_gold_fit_together():
    questions = E.load_questions("questions_holdout.yaml")
    gold = json.loads((E.EVAL_DIR / "gold_holdout.json").read_text())
    assert 6 <= len(questions) <= 8
    assert set(gold) == {q["id"] for q in questions if q["category"] != "unanswerable"}
    assert any(q["category"] == "unanswerable" for q in questions) and any(q.get("needs_warning") for q in questions)
    assert not {q["question"] for q in questions} & {q["question"] for q in E.load_questions()}
