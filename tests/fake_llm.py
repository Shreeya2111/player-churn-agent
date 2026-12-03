# stands in for the language model: gives back prepared messages one after another
from langchain_core.messages import AIMessage


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.i = 0
        self.seen = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        reply = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        if isinstance(reply, Exception):
            raise reply
        # a fresh copy, LangGraph treats a message with the same id as the same message
        return reply.model_copy(update={"id": None})


def calls(*tool_calls):
    # AIMessage that asks for tools, tool_calls = (name, args) pairs
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"c{i}-{n}"} for i, (n, a) in enumerate(tool_calls)])


def says(text):
    return AIMessage(content=text)
