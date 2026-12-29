"""Write data/passages.jsonl: the unique ARCD paragraphs (Arabic Wikipedia, CC BY-SA) used by /ask search."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arqa.data import load_squad, passages  # noqa: E402

raw = ROOT / "data" / "raw"
rows = passages(load_squad(raw / "arcd-train.json") + load_squad(raw / "arcd-test.json"))
(ROOT / "data" / "passages.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                              encoding="utf-8")
print(len(rows), "passages")
