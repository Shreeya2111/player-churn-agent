# a small ReAct style agent in LangGraph: the model asks for tools, we run them, it reads the results,
# until it answers. the limits (6 tool calls, retries, cache) are plain code here.
import inspect
import json
import os
import re
import time
from operator import add
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

import tools as T
from helpers import ROOT, SEED

# the newer free tier Flash models (3.8 and 3.6) answered 503 "high demand" every time I tried,
# so the first evaluation uses Flash-Lite. set GEMINI_MODEL to use another one
DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_TOOL_CALLS = 6
MAX_RETRIES = 6

SYSTEM_PROMPT = """You answer questions about player churn using World of Warcraft activity data from one realm.

Rules:
- Answer only from tool results. Quote the numbers the tools returned and do not invent or estimate any.
- Do not calculate new numbers yourself: no sums, differences, ratios, averages or counts of your own. Only quote
  numbers that appear in tool results. If you need another number, get it from a tool.
- End your answer with a line "Tools used: ..." naming the tools you called.
- If the data cannot answer the question (money, real-world age or country, anything not in the tables), say
  "The data can't answer this" and explain briefly. Do not guess.
- The data is historical and ends in January 2009. You cannot see anything live. If the user says "this week" or
  gives no week, use the latest complete week, 2008-12-29, and say so.
- "Churn" means not seen in the 28 days after a week. It does not mean the player quit for good.
- Model scores are estimates for ranking who is at risk, not certainties. Say this when you report scores.
- For questions about how good or fair the model is, or what drives it overall, call model_card.
- Whenever you discuss how good the model is, quote the PR-AUC for all test weeks and also the PR-AUC without
  the two unusual weeks of October 2008.
- The model never saw characters ABOVE level 70 (levels 71 to 80) or Death Knights in training. Whenever a
  question or a result involves them, warn the user that those scores are not reliable. Level 70 itself and
  the 61-70 band were seen in training, so they need no warning.
- A player_id is one anonymised character.
- You can make at most 6 tool calls per question."""

# questions that need the warning even if no tool result mentions it
UNSEEN_IN_QUESTION = re.compile(r"death\s*knight|level[\s-]*(7[1-9]|80)\b|71\s*(-|to|–)\s*80|above (level )?70", re.I)
WARNED = re.compile(r"never (saw|seen)|not (seen|present) (in|during) training|no training data|unseen|"
                    r"(not|n't) reliable|unreliable|did(n't| not) see", re.I)


class State(TypedDict):
    messages: Annotated[list, add_messages]
    trace: Annotated[list, add]
    llm_calls: Annotated[list, add]


def make_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI

    load_dotenv(ROOT / ".env")
    if not os.environ.get("GOOGLE_API_KEY"):
        raise SystemExit("GOOGLE_API_KEY is not set. Copy .env.example to .env and put your key in it.")
    # temperature is left at the model default. retries are done in call_with_retry
    return ChatGoogleGenerativeAI(model=model_name(), seed=SEED, max_retries=0, timeout=90)


def model_name():
    load_dotenv(ROOT / ".env")
    return os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL


def call_with_retry(fn, sleep=time.sleep):
    # free tier: wait and try again on rate limits and busy servers. a used up daily quota is not retried
    retries = []
    for attempt in range(MAX_RETRIES):
        try:
            return fn(), retries
        except Exception as e:
            text = str(e)
            transient = any(s in text for s in ["429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "INTERNAL", "504", "DEADLINE_EXCEEDED",
                                                "timed out", "Timeout"])
            if not transient or "PerDay" in text or attempt == MAX_RETRIES - 1:
                raise
            asked = re.search(r"retry(?:Delay| in)\D{0,5}(\d+)", text, re.I)
            wait = min(max(int(asked.group(1)) + 1 if asked else 0, 5 * 2 ** attempt), 90)
            retries.append({"error": type(e).__name__, "waited_s": wait})
            sleep(wait)


def text_of(message):
    # gemini can return a list of blocks instead of a string
    if isinstance(message.content, str):
        return message.content
    return "".join(b.get("text", "") for b in message.content if isinstance(b, dict) and b.get("type") == "text")


def wrong_arguments(function, args):
    # a short message if an argument name is unknown or a needed one is missing, otherwise None
    known = inspect.signature(function).parameters
    missing = [n for n, p in known.items() if p.default is p.empty and n not in args]
    if missing or set(args) - set(known):
        names = ", ".join(known) or "no arguments"
        return f"wrong arguments for {function.__name__}: it takes {names}, got {', '.join(args) or 'nothing'}"
    return None


class Agent:
    def __init__(self, llm=None, tools=None):
        functions = tools or T.TOOLS
        self.functions = {f.__name__: f for f in functions}
        self.tools = {f.__name__: StructuredTool.from_function(f) for f in functions}
        self.llm = llm or make_llm()
        self.llm_with_tools = self.llm.bind_tools(list(self.tools.values()))
        # TODO: clear this when the data is rebuilt, a running API would keep the old results
        self.cache = {}

        graph = StateGraph(State)
        graph.add_node("model", self.model_step)
        graph.add_node("tools", self.tool_step)
        graph.set_entry_point("model")
        graph.add_conditional_edges("model", self.next_step)
        graph.add_edge("tools", "model")
        self.graph = graph.compile()

    def model_step(self, state):
        # once the limit is reached the model gets no tools any more, so it has to answer
        llm = self.llm_with_tools if len(state["trace"]) < MAX_TOOL_CALLS else self.llm
        start = time.time()
        reply, retries = call_with_retry(lambda: llm.invoke(state["messages"]))
        usage = getattr(reply, "usage_metadata", None) or {}
        call = {"seconds": round(time.time() - start, 2), "retries": retries,
                "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}
        return {"messages": [reply], "llm_calls": [call]}

    def next_step(self, state):
        if not state["messages"][-1].tool_calls:
            return END
        # after the limit the model was called without tools. if it still asks for one, stop here
        asked_before = sum(len(getattr(m, "tool_calls", [])) for m in state["messages"][:-1])
        return END if asked_before >= MAX_TOOL_CALLS + 1 else "tools"

    def run_tool(self, name, args):
        key = name + json.dumps(args, sort_keys=True, default=str)
        if key in self.cache:
            return self.cache[key], True
        if name not in self.tools:
            return {"error": f"there is no tool called {name}"}, False
        wrong = wrong_arguments(self.functions[name], args)
        if wrong:
            return {"error": wrong}, False
        try:
            result = self.tools[name].invoke(args)
        except ValidationError as e:  # wrong types or an unknown filter, said in one short line
            first = e.errors()[0]
            return {"error": f"bad value for {'.'.join(str(x) for x in first['loc'])}: {first['msg']}"}, False
        except Exception as e:  # anything else also goes back to the model as text
            return {"error": f"{type(e).__name__}: {str(e)[:200]}"}, False
        if "error" not in result:
            self.cache[key] = result
        return result, False

    def tool_step(self, state):
        done = len(state["trace"])
        messages, trace = [], []
        for call in state["messages"][-1].tool_calls:
            start = time.time()
            if done + len(trace) >= MAX_TOOL_CALLS:
                result, cached = {"error": f"limit of {MAX_TOOL_CALLS} tool calls reached, answer with what you have"}, False
                messages.append(ToolMessage(json.dumps(result), tool_call_id=call["id"], name=call["name"]))
                continue
            result, cached = self.run_tool(call["name"], call["args"])
            trace.append({"tool": call["name"], "args": call["args"], "ok": "error" not in result, "cached": cached,
                          "ms": int(1000 * (time.time() - start)), "result": result})
            messages.append(ToolMessage(json.dumps(result, default=str), tool_call_id=call["id"], name=call["name"]))
        return {"messages": messages, "trace": trace}

    def ask(self, question):
        start = time.time()
        state = self.graph.invoke({"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)],
                                   "trace": [], "llm_calls": []}, {"recursion_limit": 20})
        answer = text_of(state["messages"][-1]).strip() or "I could not finish an answer within the tool limit."

        # safety net: the warning must reach the user even if the model leaves it out
        needed = bool(UNSEEN_IN_QUESTION.search(question)) or any("warning" in t["result"] for t in state["trace"])
        warned = bool(WARNED.search(answer))
        model_answer = answer
        if needed and not warned:
            answer += "\n\nWarning: " + T.UNSEEN_WARNING

        # what the model said in each turn, so a run can be replayed without the model
        turns = [{"text": text_of(m), "tool_calls": [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]}
                 for m in state["messages"] if m.type == "ai"]
        calls = state["llm_calls"]
        tokens = lambda k: sum(c[k] or 0 for c in calls) or None
        return {"question": question, "answer": answer, "model_answer": model_answer, "turns": turns, "trace": state["trace"],
                "warning_needed": needed, "warned_by_model": warned,
                "seconds": round(time.time() - start, 2), "llm_calls": calls,
                "input_tokens": tokens("input_tokens"), "output_tokens": tokens("output_tokens")}
