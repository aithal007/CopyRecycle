"""Recompute exp4/exp5 speedups per generated token.

The run scripts reported speedup = plain time / speculative time per prompt. When the speculative output differs from the
plain output (fp16 / 4-bit numerics), the two can also differ in length, which makes that ratio unfair. Here:
  speedup = (plain seconds per token) / (speculative seconds per token), pooled over prompts, with a bootstrap 95% interval,
  also restricted to prompts whose output is identical to plain greedy (same length by construction).
Speculative token count = min(new-token cap, 1 + sum over rounds of (accepted + 1)), as in the decoding loop.

Run:  python code/recompute_speed.py <folder with *.jsonl> [new-token cap, default 128]
"""
import glob
import json
import os
import sys

import numpy as np

VARIANTS = ["base", "frozen", "routed"]
LANGS = ["English", "Hindi", "Bengali", "Tamil", "Telugu", "Marathi", "Hinglish"]


def speed(rows, v, n=1000):
    tp = np.array([r["time"]["plain"] for r in rows])
    npl = np.array([r["tokens"] for r in rows], float)
    ts = np.array([r["time"][v] for r in rows])
    ns = np.array([min(CAP, 1 + sum(a + 1 for a in r["rounds"][v])) for r in rows], float)
    f = lambda i: (tp[i].sum() / npl[i].sum()) / (ts[i].sum() / ns[i].sum())
    rng = np.random.default_rng(0)
    b = [f(rng.integers(0, len(rows), len(rows))) for _ in range(n)]
    return f(np.arange(len(rows))), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main(folder):
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.jsonl"), recursive=True)):
        rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if not r.get("skipped")]
        print(f"\n{path}  ({len(rows)} prompts)")
        print(f"  {'lang':<9}{'n':>4}" + "".join(f"{v + ' (all)':>24}" for v in VARIANTS) + f"{'routed (identical only)':>28}")
        for lang in list(dict.fromkeys(r["lang"] for r in rows)):  # languages in file order
            rs = [r for r in rows if r["lang"] == lang]
            if not rs:
                continue
            line = f"  {lang:<9}{len(rs):>4}"
            for v in VARIANTS:
                m, lo, hi = speed(rs, v)
                line += f"   {m:5.2f}x [{lo:4.2f},{hi:4.2f}]  "
            same = [r for r in rs if r["same"]["routed"]]
            if len(same) >= 5:
                m, lo, hi = speed(same, "routed")
                line += f"   {m:5.2f}x [{lo:4.2f},{hi:4.2f}] n={len(same)}"
            print(line)


if __name__ == "__main__":
    CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    main(sys.argv[1])
