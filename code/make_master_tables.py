"""Regenerate the master results table from the raw per-prompt files (no hand-copied numbers).

Reads every results/kaggle_exp*/**/{ood,indomain}.jsonl (exp18 onward; trial folders skipped) and writes
results/master_speedups.csv with, per (exp, model, job, phase, language, variant):
  n prompts, speedup over plain (sum of plain time / sum of method time), paired bootstrap 95% CI over prompts,
  tokens per target call (tau), share of outputs identical to plain greedy.
phase: news = XL-Sum (ood.jsonl), chat = Aya / Hinglish (indomain.jsonl).

Run:  python code/make_master_tables.py
"""
import csv
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
rng = np.random.default_rng(0)


def load(path):
    rows = []
    for ln in open(path, encoding="utf-8"):
        r = json.loads(ln)
        if "time" in r and "rounds" in r and not r.get("skipped"):
            rows.append(r)
    return rows


def main():
    out = []
    for f in sorted(glob.glob(os.path.join(RES, "kaggle_exp*", "**", "*.jsonl"), recursive=True)):
        name = os.path.basename(f)
        if name not in ("ood.jsonl", "indomain.jsonl") or "_trial" in f:
            continue
        m = re.search(r"kaggle_(exp\d+[a-z]*)(?:_(\w+))?", f.replace("\\", "/"))
        exp, model = m.group(1), (m.group(2) or "")
        job = os.path.basename(os.path.dirname(f))
        phase = "news" if name == "ood.jsonl" else "chat"
        rows = load(f)
        by = {}
        for r in rows:
            by.setdefault(r["lang"], []).append(r)
        for lang, rs in by.items():
            variants = [v for v in rs[0]["time"] if v != "plain" and all(v in r["time"] for r in rs)]
            plain = np.array([r["time"]["plain"] for r in rs])
            toks = np.array([r["tokens"] for r in rs], dtype=float)
            idx = rng.integers(0, len(rs), (1000, len(rs)))
            for v in variants:
                t = np.array([r["time"][v] for r in rs])
                nt = np.array([r["ntok"][v] for r in rs], dtype=float)
                sp = (plain.sum() / toks.sum()) / (t.sum() / nt.sum())
                boots = (plain[idx].sum(1) / toks[idx].sum(1)) / (t[idx].sum(1) / nt[idx].sum(1))
                lo, hi = np.percentile(boots, [2.5, 97.5])
                calls = sum(len(r["rounds"][v]) for r in rs if v in r["rounds"])
                tau = nt.sum() / calls if calls else float("nan")
                same = float(np.mean([r["same"].get(v, False) for r in rs]))
                out.append([exp, model, job, phase, lang, v, len(rs), round(sp, 3), round(lo, 3), round(hi, 3),
                            round(tau, 3), round(same, 3)])
    path = os.path.join(RES, "master_speedups.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["exp", "model", "job", "phase", "lang", "variant", "n", "speedup", "ci_lo", "ci_hi", "tau", "identical"])
        w.writerows(out)
    exps = sorted({(r[0], r[1]) for r in out})
    print(f"wrote {path}: {len(out)} rows; experiments: {exps}")


if __name__ == "__main__":
    main()
