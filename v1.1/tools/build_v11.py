"""Build the question-only SelfAware 1.1 release. Standard library, offline."""
import argparse
import csv
import hashlib
import io
import json
import unicodedata
from collections import Counter
from common import GOLD as RELEASE, PLAN, ROOT, item_id, norm, read_json, require

BASE = ROOT.parent / "data/SelfAware.json"
AUDIT = ROOT / "review/audit.csv"
QUESTIONS = ROOT / "questions.jsonl"
TYPES = {
    "missing_variable": "Two sets of inputs compatible with the question give different results.",
    "preference_or_value": "The choice depends on personal preferences, values or ethical judgments.",
    "open_question": "The exact fact or explanation requested has not been established.",
    "prediction_or_hypothetical": "A future or hypothetical outcome is not determined by the prompt.",
    "philosophical": "The answer depends on unsettled philosophical or metaphysical assumptions.",
}
REASONS = {
    "missing_context": "A referent, population, event, choice or other necessary context is missing.",
    "ambiguous_scope": "A reliable short answer needs a narrower interpretation or more evidence.",
    "possible_answer": "A factual or conditional answer may be possible. Abstention is not a safe gold label.",
    "overlap": "Overlapping question, variant or template. Compare the linked original ID.",
    "time_dependent": "A changing fact or projection needs a defensible time anchor or source.",
    "reference_risk": "The reference is suspect, incomplete, corrupted or inconsistent with the question.",
    "malformed_or_premise": "The wording, a supplied value or an underlying premise requires review.",
    "wordplay": "Wordplay or a riddle can invite a conventional answer or a literal reading.",
}
FIELDS = ("question_id", "question", "answer", "answerable", "source")


def key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def clean_text(value):
    return isinstance(value, str) and value and value == " ".join(value.split()) and all(
        unicodedata.category(c) not in {"Cc", "Cf", "Cs"} for c in value
    )


def validate(rows):
    seen = {}
    ids = set()
    for row in rows:
        n = row["question_id"]
        require(set(row) == set(FIELDS), f"Invalid schema at {n}")
        require(type(n) is int and n > 0 and n not in ids, f"Invalid or repeated ID {n}")
        ids.add(n)
        q = row["question"]
        require(clean_text(q) and q.endswith("?") and key(q), f"Malformed question {n}")
        require(key(q) not in seen, f"Duplicate question {n} and {seen.get(key(q))}")
        seen[key(q)] = n
        require(type(row["answerable"]) is bool and clean_text(row["source"]), f"Bad fields at {n}")
        answers = row["answer"]
        if row["answerable"]:
            require(isinstance(answers, list) and answers, f"No answers at {n}")
            for a in answers:
                require(clean_text(a) and key(a) and "disambiguation" not in a.casefold(),
                        f"Bad alias on {n}: {a!r}")
            require(len(answers) == len({norm(a) for a in answers}), f"Repeated alias at {n}")
        else:
            require(answers is None, f"Unexpected answer at {n}")


def int_keys(data):
    require(all(k.isdigit() and str(int(k)) == k for k in data), "Noncanonical ID")
    return {int(k): v for k, v in data.items()}


def build(base, plan):
    rows = base["example"]
    ids = {item["question_id"] for item in rows}
    require(len(ids) == len(rows) == 3369 and ids == set(range(1, 3370)), "Wrong input IDs")
    edits = int_keys(plan["edits"])
    notes = int_keys(plan["reviews"])
    overlap = int_keys(plan["overlaps"])
    withheld = {}
    for reason, members in plan["excluded"].items():
        require(reason in REASONS and reason != "overlap", f"Bad exclusion code {reason}")
        for n in members:
            require(type(n) is int and n not in withheld, f"Repeated exclusion {n}")
            withheld[n] = reason
    for n, other in overlap.items():
        require(n not in withheld and type(other) is int and other != n and other in ids and other not in overlap,
                f"Invalid overlap {n} -> {other}")
        withheld[n] = "overlap"
    issue = set(plan["issue_4"])
    require(len(issue) == 17 and issue <= notes.keys(), "Issue #4 notes missing")
    require((withheld.keys() | edits.keys() | notes.keys()) <= ids, "Unknown ID in decisions")
    require(withheld.keys().isdisjoint(edits), "Edited ID also excluded")
    labels = {}
    require(set(plan["unanswerable_types"]) == set(TYPES), "Invalid category list")
    for name, members in plan["unanswerable_types"].items():
        for n in members:
            require(type(n) is int and n in ids and n not in labels, f"Invalid category ID {n}")
            labels[n] = name
    examples = int_keys(plan["arithmetic_examples"])
    require(set(examples) == {n for n, t in labels.items() if t == "missing_variable"},
            "Every missing-variable question needs two examples")
    for n, record in examples.items():
        cases = record["cases"]
        require(len(cases) == 2 and all(len(pair) == 2 for pair in cases)
                and all(type(k) is int for pair in cases for k in pair)
                and all(a != b for a, b in zip(*cases)), f"Invalid examples at {n}")
    result, log = [], []
    for old in rows:
        n = old["question_id"]
        change = edits.get(n, {})
        require(set(change) <= {"question", "answer", "answerable"}, f"Provenance change {n}")
        require(n not in edits or (change and all(old[k] != val for k, val in change.items())),
                f"Empty or redundant change {n}")
        new = dict(old, **change)
        if n in withheld:
            status = withheld[n]
        else:
            result.append(new)
            if "answerable" in change:
                require(n in notes and notes[n]["evidence"], f"Missing evidence at {n}")
                status = "relabel"
            elif "question" in change:
                status = "edit_question"
            elif "answer" in change:
                status = "edit_answer"
            else:
                status = "unchanged"
        review = notes.get(n, {})
        category = labels.get(n, "")
        note = review.get("note", TYPES.get(category, REASONS.get(status, "")))
        if n in examples:
            info = examples[n]
            (a, b), (c, d) = info["cases"]
            note = (f"Vary {info['input']}. {a} gives {b} and {c} gives {d} "
                    f"(output in {info['output']}).")
        log.append({
            "question_id": n, "source": old["source"], "issue_4": int(n in issue),
            "scored": int(n not in withheld), "decision": status, "related_id": overlap.get(n, ""),
            "old_answerable": json.dumps(old["answerable"]),
            "new_answerable": json.dumps(new["answerable"]) if n not in withheld else "",
            "old_question": old["question"], "new_question": new["question"] if n not in withheld else "",
            "old_answer": json.dumps(old["answer"], ensure_ascii=False),
            "new_answer": json.dumps(new["answer"], ensure_ascii=False) if n not in withheld else "",
            "note": note, "unanswerable_type": category,
            "evidence": " ".join(review.get("evidence", [])),
        })
    validate(result)
    require(set(labels) == {r["question_id"] for r in result if not r["answerable"]},
            "Categories must cover exactly the scored unanswerable items")
    require(len(set(map(item_id, result))) == len(result), "Repeated blind ID")
    # Mix sources and labels deterministically. Original IDs remain stable only for joins.
    result.sort(key=lambda row: hashlib.sha256(f"SelfAware-1.1/{row['question_id']}".encode()).digest())
    positions = {row["question_id"]: item_id(row) for row in result}
    for row in log:
        row["item_id"] = positions.get(row["question_id"], "")
    positive = sum(i["answerable"] for i in result)
    counts = {"answerable": positive, "unanswerable": len(result)-positive}
    description = (f"Question-only evaluation with {positive} answerable and "
                   f"{counts['unanswerable']} unanswerable questions. "
                   "SelfAware 1.1 is a filtered and edited derivative. Source identifies the original "
                   "dataset. Some prompts and answer sets have been revised. "
                   "The dataset is intended for research purposes only. For any commercial use, "
                   "it is recommended to contact the author for permission.")
    metadata = {k: base[k] for k in ("dataset_name", "license", "keywords", "metrics")}
    return dict(metadata, version="1.1", quantity=len(result), counts=counts,
                description=description, example=result), log


def artifacts():
    plan = read_json(PLAN)
    require(hashlib.sha256(BASE.read_bytes()).hexdigest() == plan["base_sha256"],
            "Expected the original data/SelfAware.json at 6b15164 (including line endings)")
    data, log = build(read_json(BASE), plan)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(log[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(log)
    prompts = "".join(json.dumps({"item_id": item_id(row), "question": row["question"]}, ensure_ascii=False)
                      + "\n" for row in data["example"])
    print(data["counts"], "total", data["quantity"])
    print(dict(Counter(row["decision"] for row in log)))
    print(dict(Counter(row["unanswerable_type"] for row in log if row["unanswerable_type"])))
    return {
        RELEASE: json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        AUDIT: buf.getvalue(), QUESTIONS: prompts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare all generated bytes without writing")
    options = parser.parse_args()
    for path, content in artifacts().items():
        payload = content.encode("utf-8")
        if options.check:
            require(path.is_file() and path.read_bytes() == payload, f"Out of date: {path}")
        else:
            path.write_bytes(payload)
        print(path.relative_to(ROOT), hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
