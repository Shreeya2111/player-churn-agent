# replays the recorded real runs (eval/runs/) through the agent with a fake model and the recorded
# tool results. no key and no data needed, so it also runs in CI.
import json

import pytest
from langchain_core.messages import AIMessage

import evaluate as E
from agent import Agent
from fake_llm import FakeLLM

RUNS = sorted((E.EVAL_DIR / "runs").glob("*.json"))


class ReplayAgent(Agent):
    def __init__(self, record):
        replies = [AIMessage(content=t["text"], tool_calls=[{"name": c["name"], "args": c["args"], "id": f"{i}-{j}"}
                                                            for j, c in enumerate(t["tool_calls"])])
                   for i, t in enumerate(record["turns"])]
        super().__init__(llm=FakeLLM(replies))
        self.recorded = [t for t in record["trace"]]

    def run_tool(self, name, args):
        call = self.recorded.pop(0)
        assert (call["tool"], call["args"]) == (name, args)
        return call["result"], call["cached"]


@pytest.mark.skipif(not RUNS, reason="no recorded runs yet")
@pytest.mark.parametrize("run_file", RUNS, ids=lambda p: p.stem)
def test_replay_gives_the_recorded_answers(run_file):
    saved = json.loads(run_file.read_text())
    replayed = 0
    for qid, record in saved["results"].items():
        if "error" in record:
            continue
        out = ReplayAgent(record).ask(record["question"])
        assert out["answer"] == record["answer"], qid
        assert [t["tool"] for t in out["trace"]] == [t["tool"] for t in record["trace"]], qid
        replayed += 1
    assert replayed > 0
