import pytest

from agent import MAX_TOOL_CALLS, Agent, call_with_retry
from fake_llm import FakeLLM, calls, says

COUNT = ("run_sql", {"query": "SELECT COUNT(*) AS n FROM players"})


def test_agent_runs_a_tool_and_answers(app):
    out = Agent(llm=FakeLLM([calls(COUNT), says("There are some. Tools used: run_sql")])).ask("How many characters?")
    assert [t["tool"] for t in out["trace"]] == ["run_sql"] and out["trace"][0]["ok"]
    assert out["answer"].startswith("There are some")


def test_agent_stops_at_six_tool_calls(app):
    out = Agent(llm=FakeLLM([calls(COUNT, COUNT, COUNT, COUNT)] * 2 + [says("done")])).ask("loop")
    assert len(out["trace"]) == MAX_TOOL_CALLS


def test_identical_calls_are_cached(app):
    out = Agent(llm=FakeLLM([calls(COUNT), calls(COUNT), says("done")])).ask("twice")
    assert [t["cached"] for t in out["trace"]] == [False, True]


def test_bad_tool_call_goes_back_to_the_model(app):
    llm = FakeLLM([calls(("no_such_tool", {}), ("explain_player", {"player_id": "abc"})), says("sorry")])
    out = Agent(llm=llm).ask("broken")
    assert [t["ok"] for t in out["trace"]] == [False, False]
    assert out["answer"] == "sorry"


def test_warning_added_when_model_leaves_it_out(app):
    out = Agent(llm=FakeLLM([says("They are at risk.")])).ask("Which Death Knights are at risk?")
    assert out["warning_needed"] and not out["warned_by_model"] and "never saw" in out["answer"]
    out = Agent(llm=FakeLLM([says("The model never saw Death Knights.")])).ask("level 75 players?")
    assert out["warned_by_model"] and out["answer"].count("never saw") == 1
    assert not Agent(llm=FakeLLM([says("ok")])).ask("level 61-70 players?")["warning_needed"]


def test_retry_waits_on_rate_limit_only():
    waits = []
    llm = FakeLLM([RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: '7s'"), says("ok")])
    reply, retries = call_with_retry(lambda: llm.invoke([]), sleep=waits.append)
    assert reply.content == "ok" and waits == [8] and len(retries) == 1
    with pytest.raises(ValueError):
        call_with_retry(lambda: (_ for _ in ()).throw(ValueError("bad request")), sleep=waits.append)
    with pytest.raises(RuntimeError):  # daily quota: waiting a minute does not help
        call_with_retry(lambda: (_ for _ in ()).throw(RuntimeError("429 GenerateRequestsPerDay")), sleep=waits.append)


@pytest.mark.parametrize("name,args,words", [
    ("run_sql", {"queries": ["SELECT 1"]}, "it takes query, got queries"),
    ("run_sql", {"query": "SELECT 1", "limit": 3}, "it takes query"),
    ("churn_risk", {"segment": {"level": "61-70"}}, "segment.level"),  # was silently ignored before
    ("churn_risk", {"segment": {"class": "*"}}, "class must be one of"),
    ("churn_risk", {"segment": {"week": "*"}}, "is not a date"),
    ("explain_player", {"player_id": 1, "week": "last week"}, "is not a date"),
])
def test_bad_arguments_give_a_short_error(app, name, args, words):
    result, _ = Agent(llm=FakeLLM([])).run_tool(name, args)
    assert words in result["error"] and len(result["error"]) < 250


def test_segment_keys_are_all_optional_for_the_model(app):
    from langchain_google_genai._function_utils import convert_to_genai_function_declarations

    tool = Agent(llm=FakeLLM([])).tools["churn_risk"]
    declared = convert_to_genai_function_declarations([tool])[0]
    declared = declared.function_declarations[0] if hasattr(declared, "function_declarations") else declared
    segment = declared.parameters.properties["segment"]
    assert set(segment.properties) == {"week", "class", "race", "level_band", "guild"} and not segment.required


def test_segment_filter_works_through_the_agent(app):
    result, _ = Agent(llm=FakeLLM([])).run_tool("churn_risk", {"segment": {"class": "Mage"}, "top_k": 2})
    assert result["filters"] == {"class": "Mage"} and all(r["class"] == "Mage" for r in result["top"])
