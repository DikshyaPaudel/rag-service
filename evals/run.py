"""Run from the project folder: python -m evals.run"""
import json
from pathlib import Path

from app import store

store.setup()
store.add_file("docs/policy.md", "eval")
questions = json.loads(Path("evals/questions.json").read_text(encoding="utf-8"))
scored = [q for q in questions if q["sections"]]
recall1 = recall3 = mrr = 0
for q in scored:
    need = q["sections"]
    found = [r["section"] for r in store.search(q["question"], "eval")]
    recall1 += len(set(need) & set(found[:1])) / len(need)
    recall3 += len(set(need) & set(found)) / len(need)
    ranks = [i for i, s in enumerate(found, 1) if s in need]
    mrr += 1 / ranks[0] if ranks else 0
    if set(need) - set(found):
        print("MISSED:", q["question"])
n = len(scored)
print(f"Recall@1: {recall1/n:.2f}  Recall@3: {recall3/n:.2f}  MRR: {mrr/n:.2f}")
