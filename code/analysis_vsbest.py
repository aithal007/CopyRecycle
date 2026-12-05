"""CopyRecycle (L4cap) over the fastest baseline per group, with a 95% bootstrap CI (prompts resampled within keys,
1,000 resamples, seed 0), for an exp46-style main benchmark run.
Run: python code/analysis_vsbest.py <folders...>"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv, FOLDERS = [sys.argv[0], "analyze"], sys.argv[1:]
import exp46_final as t  # noqa: E402

BASES, GROUPS = ["pld", "goose_off", "tr"], ["NEWS-XX", "CHAT-XX", "CM", "NEWS-EN", "CHAT-EN", "TRANS-XX", "SB"]


def speed(rs, v):
    tp = sum(r["time"]["plain"] for r in rs); npl = sum(r["tokens"] for r in rs)
    tv = sum(r["time"][v] for r in rs); nv = sum(r["ntok"][v] for r in rs)
    return (tp / npl) / (tv / nv)


rows = [r for r in t.x43.load_rows(FOLDERS) if all(v in r["time"] for v in BASES + ["L4", "L4cap"])]
by = {}
for r in rows:
    by.setdefault(r["lang"], []).append(r)
gm = lambda s, ks, v: float(np.exp(np.mean([np.log(speed(s[k], v)) for k in ks])))  # noqa: E731
for g in GROUPS:
    ks = [k for k in by if t.x43.group(k) == g]
    if not ks:
        continue
    sp = {v: gm(by, ks, v) for v in BASES + ["L4", "L4cap"]}
    best = max(BASES, key=lambda v: sp[v])
    rng = np.random.default_rng(0)
    bs = [gm(s, ks, "L4cap") / gm(s, ks, best) for s in
          ({k: [by[k][i] for i in rng.integers(0, len(by[k]), len(by[k]))] for k in ks} for _ in range(1000))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{g} ({len(ks)} keys): " + ", ".join(f"{v} {sp[v]:.2f}" for v in sp) +
          f" | L4cap vs {best} {sp['L4cap'] / sp[best]:.3f} [{lo:.3f}, {hi:.3f}]")
