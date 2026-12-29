"""Markdown table of every reports/eval_*.json (used for the GitHub Actions job summary)."""
import json
import sys
from pathlib import Path

rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(sys.argv[1]).glob("eval_*.json"))]
print("| Reader | EM (gold paragraph) | F1 (gold paragraph) | EM (open, BM25 top-3) | F1 (open, BM25 top-3) |")
print("|---|---|---|---|---|")
for r in rows:
    g, o = r["reading_with_gold_paragraph"], r["open_domain_top3"]
    print(f"| {r['reader']} | {g['em']:.1f} | {g['f1']:.1f} | {o['em']:.1f} | {o['f1']:.1f} |")
if rows:
    print(f"\nBM25 passage recall on {rows[0]['arcd_test_questions']} ARCD test questions: {rows[0]['retrieval_bm25']}")
