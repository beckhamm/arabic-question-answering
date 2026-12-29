"""Train the tokenizer and the from-scratch reader, then evaluate on the ARCD test set.

Run: ``PYTHONPATH=src python -m arqa.train --data data/raw`` (see scripts/download_data.sh).
Steps: BPE tokenizer -> short masked-LM pretraining on training contexts -> extractive QA fine-tuning.
The ARCD test set is used exactly once, after the epoch is chosen on a held-out slice of ARCD-train.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import load_squad, trainable
from .features import CLS, MASK, PAD, SEP, build_tokenizer, collate, make_features
from .model import ReaderConfig, TinyReader
from .reader import TinyQA, evaluate_reader

ROOT = Path(__file__).resolve().parents[2]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def split_by_title(examples, frac, seed):
    titles = sorted({e.title for e in examples})
    random.Random(seed).shuffle(titles)
    held = set(titles[: max(1, int(len(titles) * frac))])
    return [e for e in examples if e.title not in held], [e for e in examples if e.title in held]


def batches(feats, bs, shuffle=True, seed=0):
    """Length-bucketed batches: sort within shuffled chunks so padding stays small."""
    idx = list(range(len(feats)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(idx)
    chunks = [sorted(idx[i:i + bs * 50], key=lambda j: len(feats[j].ids)) for i in range(0, len(idx), bs * 50)]
    out = [c[i:i + bs] for c in chunks for i in range(0, len(c), bs)]
    if shuffle:
        rng.shuffle(out)
    return out


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * step / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def mlm_pretrain(model, tok, contexts, steps, bs, max_len, lr, seed):
    rng = np.random.default_rng(seed)
    seqs = []
    for c in contexts:
        ids = tok.encode(c).ids
        for i in range(0, max(1, len(ids) - 32), max_len - 2):
            seqs.append(ids[i:i + max_len - 2])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for step in range(steps):
        pick = rng.integers(0, len(seqs), bs)
        L = max(len(seqs[j]) for j in pick) + 2
        ids = torch.full((bs, L), PAD, dtype=torch.long)
        for r, j in enumerate(pick):
            s = [CLS, *seqs[j], SEP]
            ids[r, : len(s)] = torch.tensor(s)
        labels = ids.clone()
        cand = (ids > SEP)
        mask = cand & (torch.rand(ids.shape) < 0.15)
        labels[~mask] = -100
        r = torch.rand(ids.shape)
        inp = ids.clone()
        inp[mask & (r < 0.8)] = MASK
        rnd = mask & (r >= 0.8) & (r < 0.9)
        inp[rnd] = torch.randint(5, model.cfg.vocab_size, (int(rnd.sum()),))
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, steps // 20)
        logits = model.mlm_logits(inp, torch.zeros_like(inp))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            log(f"mlm step {step}/{steps} loss {loss.item():.3f}")
    return len(seqs)


def main(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    raw = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    squad = trainable(load_squad(raw / "Arabic-SQuAD.json"))
    arcd_train_all = load_squad(raw / "arcd-train.json")
    arcd_test = load_squad(raw / "arcd-test.json")
    arcd_train, arcd_dev = split_by_title(arcd_train_all, 0.15, args.seed)
    train = squad[: args.limit] + trainable(arcd_train) * args.arcd_repeat
    log(f"train examples {len(train)} (Arabic-SQuAD {len(squad[: args.limit])}), arcd dev {len(arcd_dev)}, "
        f"arcd test {len(arcd_test)}")

    contexts = sorted({e.context for e in train})
    tok = build_tokenizer(contexts + [e.question for e in train], args.vocab)
    tok.save(str(out / "tokenizer.json"))
    cfg = ReaderConfig(vocab_size=tok.get_vocab_size(), d_model=args.d_model, n_layers=args.layers,
                       n_heads=args.heads, d_ff=4 * args.d_model, max_len=args.max_len)
    model = TinyReader(cfg)
    log(f"model params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, vocab {cfg.vocab_size}")

    t0 = time.time()
    n_seq = mlm_pretrain(model, tok, contexts, args.mlm_steps, args.bs, args.max_len, args.mlm_lr, args.seed)
    log(f"mlm done on {n_seq} sequences in {(time.time() - t0) / 60:.1f} min")

    feats = make_features(train, tok, max_len=args.max_len, stride=args.stride)
    log(f"features {len(feats)}; with answer in window {sum(f.start > 0 for f in feats)}")
    steps_per_epoch = math.ceil(len(feats) / args.bs)
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    history, best = [], (-1.0, None)
    step = 0
    for epoch in range(args.epochs):
        model.train()
        t0, run = time.time(), 0.0
        for bi, b in enumerate(batches(feats, args.bs, seed=args.seed + epoch)):
            ids, seg, s, e = collate([feats[i] for i in b])
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, args.lr, int(0.06 * total))
            sl, el = model(ids, seg)
            sl = sl.masked_fill(ids.eq(PAD), -1e4)
            el = el.masked_fill(ids.eq(PAD), -1e4)
            loss = (F.cross_entropy(sl, s) + F.cross_entropy(el, e)) / 2
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run = 0.98 * run + 0.02 * loss.item() if bi else loss.item()
            step += 1
            if bi % 200 == 0:
                log(f"epoch {epoch + 1} step {bi}/{steps_per_epoch} loss {run:.3f}")
        qa = TinyQA(model, tok)
        dev = evaluate_reader(qa, arcd_dev)
        history.append({"epoch": epoch + 1, "train_loss": round(run, 4), "arcd_dev_em": dev["em"],
                        "arcd_dev_f1": dev["f1"], "minutes": round((time.time() - t0) / 60, 1)})
        log(f"epoch {epoch + 1}: {history[-1]}")
        if dev["f1"] > best[0]:
            best = (dev["f1"], {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    model.eval()
    qa = TinyQA(model, tok)
    test = evaluate_reader(qa, arcd_test, keep_predictions=True)
    state = {k: v.half() if v.is_floating_point() else v
             for k, v in model.state_dict().items() if not k.startswith("mlm")}
    torch.save(state, out / "reader.pt")
    (out / "config.json").write_text(json.dumps(cfg.__dict__, indent=2))
    report = {
        "model": "TinyReader (from scratch)",
        "params_m": round(sum(v.numel() for k, v in model.state_dict().items() if not k.startswith("mlm")) / 1e6, 1),
        "args": vars(args), "train_examples": len(train), "features": len(feats), "history": history,
        "arcd_test": {k: test[k] for k in ("n", "em", "f1")},
    }
    rep = ROOT / "reports"
    rep.mkdir(exist_ok=True)
    (rep / "tiny_reader_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (rep / "tiny_reader_predictions.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in test["predictions"]), encoding="utf-8")
    log(f"ARCD test: {report['arcd_test']}")


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data" / "raw"))
    p.add_argument("--out", default=str(ROOT / "models" / "tiny-reader"))
    p.add_argument("--limit", type=int, default=None, help="cap Arabic-SQuAD examples (for quick runs)")
    p.add_argument("--arcd-repeat", type=int, default=3, help="oversample native ARCD-train examples")
    p.add_argument("--vocab", type=int, default=12000)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--stride", type=int, default=96)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--mlm-steps", type=int, default=2000)
    p.add_argument("--mlm-lr", type=float, default=7e-4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=13)
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse())
