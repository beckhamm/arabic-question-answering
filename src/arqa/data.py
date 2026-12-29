"""Loading SQuAD-format files (ARCD, Arabic-SQuAD) into flat examples, repairing answer offsets."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

SOQAL = "https://raw.githubusercontent.com/husseinmozannar/SOQAL/master/data/"
FILES = {"arcd-train": "arcd-train.json", "arcd-test": "arcd-test.json", "arabic-squad": "Arabic-SQuAD.json"}


@dataclass
class Example:
    qid: str
    question: str
    context: str
    answers: list[str]
    starts: list[int] = field(default_factory=list)  # char offsets, -1 if the answer could not be located
    title: str = ""


def _locate(context: str, text: str, start: int) -> int:
    """Return a valid start for ``text`` in ``context``: the given one if it matches, else the nearest match."""
    if 0 <= start and context[start:start + len(text)] == text:
        return start
    hits, i = [], context.find(text)
    while i != -1:
        hits.append(i)
        i = context.find(text, i + 1)
    return min(hits, key=lambda h: abs(h - start)) if hits else -1


def load_squad(path: str | Path) -> list[Example]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    out = []
    for art in data:
        for par in art["paragraphs"]:
            ctx = par["context"]
            for qa in par["qas"]:
                texts = [a["text"].strip() for a in qa["answers"]]
                starts = [_locate(ctx, t, a["answer_start"]) for t, a in zip(texts, qa["answers"])]
                out.append(Example(str(qa["id"]), qa["question"].strip(" -\n\t"), ctx, texts, starts,
                                   art.get("title", "")))
    return out


def trainable(examples: list[Example]) -> list[Example]:
    """Keep examples whose first answer could be located in the context."""
    return [e for e in examples if e.starts and e.starts[0] >= 0 and e.answers[0]]


def passages(examples: list[Example]) -> list[dict]:
    """Unique contexts, for the open-domain retriever."""
    seen, out = {}, []
    for e in examples:
        if e.context not in seen:
            seen[e.context] = len(out)
            out.append({"id": len(out), "title": e.title, "text": e.context})
    return out
