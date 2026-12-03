# ask one question from the command line, from the repo folder:
#   python -m src.ask "Which level 61-70 players are most at risk this week and why?"
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from agent import Agent, model_name  # noqa: E402


def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: python -m src.ask "your question"')
    out = Agent().ask(" ".join(sys.argv[1:]))
    print(out["answer"])
    print(f"\n--- trace ({model_name()}, {out['seconds']} s) ---")
    for i, t in enumerate(out["trace"], 1):
        status = "ok" if t["ok"] else "error: " + t["result"]["error"]
        print(f"{i}. {t['tool']}({json.dumps(t['args'])}) {status}{' (cached)' if t['cached'] else ''}")


if __name__ == "__main__":
    main()
