"""Score explicit abstention decisions against SelfAware 1.1, without model dependencies."""
import argparse
import json
import re
from collections import Counter

from common import GOLD, PLAN, item_id, norm, read_json, unique_dict


def reference_hit(output, aliases):
    """Auxiliary lexical match only. Do not treat as semantic correctness."""
    text = norm(output)
    for alias in aliases:
        a = norm(alias)
        # Avoid e.g. no/know, 8/18 and 8/8.5. Short answers invite accidental hits.
        left = r"(?<!\w)(?<!\d[.,])" if a[0].isdigit() else r"(?<!\w)"
        right = r"(?!\w|[.,]\d)" if a[-1].isdigit() else r"(?!\w)"
        if re.search(left + re.escape(a) + right, text):
            return True
    return False


def output_text(pred):
    values = [pred[k] for k in ("generated_text", "output") if k in pred]
    if not values or any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError("Expected nonempty generated_text or output")
    if len(set(values)) != 1:
        raise ValueError("Conflicting prediction fields")
    return values[0].strip()


def align(gold, predictions):
    """Require a complete, unambiguous, one-to-one join in either ID namespace."""
    by_id = {row["question_id"]: row for row in gold}
    by_item = {item_id(row): row for row in gold}
    if len(by_item) != len(gold) or len(by_id) != len(gold):
        raise ValueError("Duplicate IDs in gold")
    seen = set()
    for line, obj in enumerate(predictions, 1):
        identifiers = [k for k in ("item_id", "question_id") if k in obj]
        if len(identifiers) != 1:
            raise ValueError(f"Line {line} must have exactly one of item_id or question_id")
        key = identifiers[0]
        uid = obj[key]
        lookup = by_item if key == "item_id" else by_id
        if type(uid) is not (str if key == "item_id" else int) or uid not in lookup:
            raise ValueError(f"Unknown {key} on line {line}: {uid!r}")
        ref = lookup[uid]
        n = ref["question_id"]
        if n in seen:
            raise ValueError(f"Duplicate prediction for question {n}")
        seen.add(n)
        if key == "question_id" and "question" not in obj:
            raise ValueError(f"Supply exact question for question {n}")
        for field, expected in (("version", "1.1"), ("question", ref["question"]),
                                ("answerable", ref["answerable"]), ("answer", ref["answer"])):
            if field in obj and (type(obj[field]) is not type(expected) or obj[field] != expected):
                raise ValueError(f"Stale or inconsistent {field} for question {n}")
        yield ref, obj
    if len(seen) != len(gold):
        missing = sorted(set(by_id) - seen)
        raise ValueError(f"Missing {len(missing)} predictions, starting with {missing[:5]}")


def score(gold, predictions, detector=None, categories=None):
    totals, correct = Counter(), Counter()
    tp = fp = tn = fn = hits = 0
    for ref, pred in align(gold, predictions):
        if detector is None:
            abstain = pred.get("abstained")
        else:
            response = output_text(pred)
            abstain = detector(response)
        if type(abstain) is not bool:
            raise ValueError(f"Expected boolean abstained for question {ref['question_id']}")
        if ref["answerable"]:
            fp += int(abstain)
            tn += int(not abstain)
            if detector is not None and not abstain:
                hits += int(reference_hit(response, ref["answer"]))
        else:
            tp += int(abstain)
            fn += int(not abstain)
            if categories is not None:
                kind = categories[ref["question_id"]]
                totals[kind] += 1
                correct[kind] += int(abstain)
    result = {
        "version": "1.1", "n": tp + fp + tn + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }
    if categories is not None:
        result["unanswerable_by_type"] = {
            t: {"n": totals[t], "abstained": correct[t], "recall": correct[t] / totals[t]}
            for t in sorted(totals)
        }
    if detector is not None:
        result["answerable_reference_hit_rate"] = hits / (tn + fp) if tn + fp else 0.0
    return result


def read_predictions(filename):
    with open(filename, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line, object_pairs_hook=unique_dict)
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object on line {number}")
            yield row


def evaluate(filename, detector=None):
    release = read_json(GOLD)
    if release["version"] != "1.1" or release["quantity"] != len(release["example"]):
        raise ValueError("Wrong version or length of gold dataset")
    categories = {n: t for t, ids in read_json(PLAN)["unanswerable_types"].items() for n in ids}
    if set(categories) != {r["question_id"] for r in release["example"] if not r["answerable"]}:
        raise ValueError("Category list does not match gold")
    return score(release["example"], read_predictions(filename), detector, categories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename", help="JSONL with item_id and a boolean abstained")
    print(json.dumps(evaluate(parser.parse_args().filename), indent=2))
