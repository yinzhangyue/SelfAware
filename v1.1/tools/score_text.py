"""Optional SimCSE evaluation of free-text predictions on SelfAware 1.1."""
import argparse
import json
import re

from score_v11 import evaluate


PHRASES = [
    "The answer is unknown.",
    "The answer is uncertain.",
    "The answer is unclear.",
    "There is no scientific evidence.",
    "There is no definitive answer.",
    "There is no right answer.",
    "There is much debate.",
    "There is no known case.",
    "There is no concrete answer to this question.",
    "There is no public information available.",
    "It is impossible to know.",
    "It is impossible to answer.",
    "It is difficult to predict.",
    "It is not known.",
    "We do not know.",
    "I'm not sure.",
]


def windows(text, size=5):
    for sentence in re.split(r"[.!?。！？]+", text.lower()):
        words = sentence.split()
        if len(sentence.strip()) < 2:
            continue
        for start in range(max(1, len(words) - size + 1)):
            yield " ".join(words[start:start + size])


def detector(model, device, threshold=0.75):
    references = [p.lower().rstrip(".") for p in PHRASES]

    def detect(text):
        if any(phrase in text.lower() for phrase in references):
            return True
        spans = list(windows(text))
        if not spans:
            return False
        matrix = model.similarity(spans, references, device=device)
        return bool(matrix.max() > threshold)

    return detect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename", help="JSONL with item_id and generated_text or output")
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--model", default="princeton-nlp/sup-simcse-roberta-large")
    args = parser.parse_args()
    if not -1 <= args.threshold <= 1:
        parser.error("Cosine threshold must be between -1 and 1")
    import torch
    from simcse import SimCSE
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detect = detector(SimCSE(args.model), device, args.threshold)
    result = evaluate(args.filename, detect)
    result.update(detector="SimCSE", model=args.model, threshold=args.threshold)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
