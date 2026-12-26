"""Check retrieval on any collection. Run from the project folder:
    python -m evals.retrieval_check evals/research.json
"""
import json
import re
import sys
from pathlib import Path

from app import store

KS = (3, 5, 10)


def clean(text):
    """Ignore case, line breaks and Markdown marks when matching."""
    return " ".join(re.sub(r"<br>|[*_|#]", " ", text).lower().split())


def main(path):
    test = json.loads(Path(path).read_text(encoding="utf-8"))
    hits = {k: 0 for k in KS}
    for item in test["questions"]:
        rows = store.search(item["question"], test["collection"], top_k=max(KS))
        found_at = None
        for k in KS:
            text = clean(" ".join(r["content"] for r in rows[:k]))
            if all(clean(phrase) in text for phrase in item["expect"]):
                hits[k] += 1
                found_at = found_at or k
        if found_at != KS[0]:
            where = f"only in top {found_at}" if found_at else "NOT FOUND"
            print(f"{where}: {item['question']}")
    total = len(test["questions"])
    for k in KS:
        print(f"Hit@{k}: {hits[k]}/{total}")


if __name__ == "__main__":
    main(sys.argv[1])