"""Shared offline validation and IDs for the SelfAware 1.1 release."""
import hashlib
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "SelfAware-v1.1.json"
PLAN = ROOT / "review/decisions.json"


def require(test, message):
    if not test:
        raise ValueError(message)


def unique_dict(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_dict)


def item_id(row):
    # The label, answer, order, source and original ID do not enter this identifier.
    content = ("SelfAware-1.1\n" + row["question"]).encode("utf-8")
    return "sa11_" + hashlib.sha256(content).hexdigest()[:20]


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().replace("’", "'").split())
