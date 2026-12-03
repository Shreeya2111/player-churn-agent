# small API around the agent and the churn model.
# run from the repo folder:  uvicorn api:app --app-dir src
import json
import threading
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

import tools as T
from agent import Agent
from helpers import REFUSAL

log_lock = threading.Lock()


class AskRequest(BaseModel):
    """A question for the agent."""
    model_config = ConfigDict(extra="forbid")  # a misspelled field should be an error, not ignored

    question: str = Field(min_length=3, max_length=500)


class ToolCall(BaseModel):
    tool: str
    args: dict
    ok: bool
    result: dict


class AskResponse(BaseModel):
    """The answer and every tool call behind it, so it can be checked."""
    answer: str
    trace: list[ToolCall]
    seconds: float


class ScoreRequest(BaseModel):
    """One character in one week. Any day of the week can be given."""
    model_config = ConfigDict(extra="forbid")

    player_id: int = Field(ge=0, le=10**9)
    week: date


class Reason(BaseModel):
    feature: str
    meaning: str
    value: float | int | str | bool | None
    effect: str
    strength_log_odds: float


class ScoreResponse(BaseModel):
    """Churn risk for ranking, with the main reasons."""
    player_id: int
    week: date
    risk: float
    above_threshold: bool
    reasons: list[Reason]
    warning: str | None = None


def log_request(entry):
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
    with log_lock:
        T.log_dir().mkdir(parents=True, exist_ok=True)
        with open(T.log_dir() / "requests.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")


@asynccontextmanager
async def lifespan(app):
    # the model is loaded once. the agent is made on the first question, because only it needs the key
    app.state.info = T.load_model()[1]
    app.state.agent = None
    yield


app = FastAPI(title="Player churn agent", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": app.state.info["model"], "model_version": app.state.info["version"],
            "data_found": (T.data_dir() / "agent.duckdb").exists()}


def get_agent():
    if app.state.agent is None:
        try:
            app.state.agent = Agent()
        except SystemExit as e:  # no key
            raise HTTPException(503, str(e))
    return app.state.agent


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    start = time.time()
    agent = get_agent()
    try:
        out = agent.ask(req.question)
    except Exception as e:
        # only the type of the error is logged and returned
        log_request({"endpoint": "ask", "question": req.question, "error": type(e).__name__,
                     "seconds": round(time.time() - start, 2)})
        raise HTTPException(502, f"the language model could not be reached ({type(e).__name__}), try again later")
    log_request({"endpoint": "ask", "question": req.question, "tools": [t["tool"] for t in out["trace"]],
                 "failed_tool_calls": sum(not t["ok"] for t in out["trace"]),
                 "refused": bool(REFUSAL.search(out["answer"])), "seconds": round(time.time() - start, 2)})
    return out


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    start = time.time()
    found = T.explain_player(req.player_id, str(req.week))
    log_request({"endpoint": "score", "player_id": req.player_id, "week": str(req.week), "found": "error" not in found,
                 "seconds": round(time.time() - start, 3)})
    if "error" in found:
        raise HTTPException(404, found["error"])
    return {**found, "reasons": found["top_reasons"]}
