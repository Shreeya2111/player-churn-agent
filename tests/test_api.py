import json

import pytest
from fastapi.testclient import TestClient

from agent import Agent
from api import app as api
from fake_llm import FakeLLM, calls, says


@pytest.fixture
def client(app):
    with TestClient(api) as c:
        yield c


def a_player(client):
    import tools as T

    with T.connect() as con:
        player_id, week = con.execute("SELECT player_id, week FROM player_weeks ORDER BY week DESC, player_id LIMIT 1").fetchone()
    return int(player_id), str(week)[:10]


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["data_found"]


def test_score_returns_risk_and_reasons(client):
    player_id, week = a_player(client)
    body = client.post("/score", json={"player_id": player_id, "week": week}).json()
    assert 0 <= body["risk"] <= 1 and len(body["reasons"]) == 5


def test_score_unknown_player_is_404(client):
    assert client.post("/score", json={"player_id": 999999, "week": "2006-08-07"}).status_code == 404


@pytest.mark.parametrize("bad", [{"player_id": -1, "week": "2006-08-07"}, {"player_id": 1, "week": "last week"},
                                 {"player_id": 1}, {"player_id": 1, "week": "2006-08-07", "extra": 1}])
def test_score_rejects_bad_input(client, bad):
    assert client.post("/score", json=bad).status_code == 422


def test_ask_returns_answer_and_trace_and_logs_it(client, tmp_path):
    llm = FakeLLM([calls(("run_sql", {"query": "SELECT COUNT(*) AS n FROM players"})), says("The data can't answer this.")])
    api.state.agent = Agent(llm=llm)
    body = client.post("/ask", json={"question": "How much money?"}).json()
    assert body["answer"].startswith("The data") and body["trace"][0]["tool"] == "run_sql"
    line = json.loads((tmp_path / "requests.jsonl").read_text().splitlines()[-1])
    assert line["tools"] == ["run_sql"] and line["refused"] and line["question"] == "How much money?"


def test_ask_model_error_is_502_without_details(client):
    api.state.agent = Agent(llm=FakeLLM([ValueError("secret detail")]))
    reply = client.post("/ask", json={"question": "anything"})
    assert reply.status_code == 502 and "secret detail" not in reply.text


def test_ask_rejects_empty_question(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
