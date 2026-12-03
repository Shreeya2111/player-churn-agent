# stops an api key from being pushed by accident. looks at every file that git would pick up.
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# folders and files that are git-ignored
SKIP_DIRS = {"data", "logs", ".git", ".venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}
SKIP_FILES = {".env"}

# written in two parts so this file does not match itself
OLD_PREFIX = "AI" + "za"
# any "word" that starts with the newer prefix (the look-behind keeps words like FAQ. out)
NEW_PREFIX = re.compile(r"(?<![A-Za-z0-9_\-])A" + r"Q\.[A-Za-z0-9_\-]+")


def repo_files():
    for p in ROOT.rglob("*"):
        parts = p.relative_to(ROOT).parts
        if p.is_file() and not SKIP_DIRS.intersection(parts) and p.name not in SKIP_FILES:
            yield p


def text_of(path):
    if path.suffix == ".png":
        return ""
    text = path.read_text(errors="ignore")
    if path.suffix == ".ipynb":
        # the base64 of a plot can contain any four letters by chance, so pictures are left out
        nb = json.loads(text)
        for cell in nb["cells"]:
            for out in cell.get("outputs", []):
                out.get("data", {}).pop("image/png", None)
        text = json.dumps(nb)
    return text


def env_key():
    env = ROOT / ".env"
    if not env.exists():
        return None
    for line in env.read_text().splitlines():
        if line.startswith("GOOGLE_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'") or None


def test_no_aiza_strings():
    bad = [p.name for p in repo_files() if OLD_PREFIX in text_of(p)]
    assert bad == [], "possible API key in these files"


def test_no_aq_strings():
    bad = [p.name for p in repo_files() if NEW_PREFIX.search(text_of(p))]
    assert bad == [], "possible API key in these files"


def test_own_key_not_in_repo():
    key = env_key()
    # only a yes/no is kept, so a failure message can never show the key
    bad = [p.name for p in repo_files() if key and key in text_of(p)]
    assert bad == [], "the key from .env is in these files"
