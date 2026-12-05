"""Combination test C (fixed in advance in the experiment log, 2026-11-26): per-request policy selection.
After K rounds of CopyRecycle, the mean accepted tokens per round decides whether to keep CopyRecycle (copy-rich) or
switch to an alternative (calibrated tree / Token Recycling). Offline simulation on exp36 logs, where every variant
decoded the same prompts. Threshold chosen leave-one-group-out.
Run: python code/analysis_selector.py
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
K = 3


def load(pattern):
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
        if "trial" in f:
            continue
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if "time" in r and not r.get("skipped"):
                rows.append(r)
    return rows


def group_bench(key):
    if key.startswith("SB|"):
        return "Spec-Bench"
    if key == "HumanEval":
        return "code"
    if key == "GSM8K":
        return "math"
    return "MGSM"


def per_token(r, v):
    return r["time"][v] / r["ntok"][v]


def sim_time(r, base, alt, switch):
    """Seconds per token for a request that runs `base` for K rounds, then `alt` if switch."""
    if not switch:
        return per_token(r, base)
    rd = r["rounds"][base]
    if len(rd) <= K:
        return per_token(r, base)
    t_round = r["time"][base] / len(rd)
    tok_first = sum(a + 1 for _, a in rd[:K])
    n = r["ntok"][base]
    t = K * t_round + (n - tok_first) * per_token(r, alt)
    return t / n


def feature(r, base):
    rd = r["rounds"][base][:K]
    return float(np.mean([a + 1 for _, a in rd])) if rd else 0.0


def speed(rows, f):
    """pooled speedup of a per-row seconds-per-token function over rows (plain per-token / method per-token)."""
    p = sum(r["time"]["plain"] for r in rows) / sum(r["tokens"] for r in rows)
    m = sum(f(r) * r["ntok"].get("_n", r["tokens"]) for r in rows) / sum(r["tokens"] for r in rows)
    return p / m


def gm(x):
    return float(np.exp(np.mean(np.log(x))))


def evaluate(rows, keyfn, groupfn, variants, base, alts, label):
    keys = sorted({keyfn(r) for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[keyfn(r)].append(r)
    groups = sorted({groupfn(k) for k in keys})
    single = {v: {k: speed(by[k], lambda r, v=v: per_token(r, v)) for k in keys} for v in variants}
    oracle = {k: speed(by[k], lambda r: min(per_token(r, v) for v in variants)) for k in keys}
    thetas = np.arange(1.0, 12.01, 0.25)
    out = {}
    for alt in alts:
        def key_speed(k, th):
            return speed(by[k], lambda r: sim_time(r, base, alt, feature(r, base) < th))
        # leave-one-group-out threshold choice
        sel = {}
        for g in groups:
            train = [k for k in keys if groupfn(k) != g]
            best = max(thetas, key=lambda th: gm([key_speed(k, th) for k in train]))
            for k in keys:
                if groupfn(k) == g:
                    sel[k] = key_speed(k, best)
        out[alt] = sel
    L = [f"== {label}: {len(rows)} prompts, {len(keys)} keys, base {base}, switch targets {alts}"]
    hdr = ["group"] + variants + [f"sel->{a}" for a in alts] + ["oracle"]
    L.append(" | ".join(f"{h:>14}" for h in hdr))
    allrow = {}
    for g in groups + ["ALL"]:
        ks = keys if g == "ALL" else [k for k in keys if groupfn(k) == g]
        vals = [gm([single[v][k] for k in ks]) for v in variants] + [gm([out[a][k] for k in ks]) for a in alts] + \
               [gm([oracle[k] for k in ks])]
        allrow[g] = dict(zip(hdr[1:], vals))
        L.append(" | ".join([f"{g:>14}"] + [f"{x:>14.3f}" for x in vals]))
    for a in alts:
        s = f"sel->{a}"
        best_single = max(variants, key=lambda v: allrow["ALL"][v])
        gain = allrow["ALL"][s] / allrow["ALL"][best_single]
        worst = min(allrow[g][s] / max(allrow[g][v] for v in variants) for g in groups)
        ok = gain >= 1.03 and worst >= 0.98
        L.append(f"RULE C ({label}, {s}): ALL {allrow['ALL'][s]:.3f} vs best single {best_single} "
                 f"{allrow['ALL'][best_single]:.3f} (x{gain:.3f}); worst group vs best single in that group x{worst:.3f} "
                 f"-> {'PASS' if ok else 'FAIL'}")
    print("\n".join(L) + "\n")


def main():
    for model, pat in (("1.7B", "kaggle_exp36_bench_qwen3_17b_a/specdec_results/*/bench.jsonl"),
                       ("4B", "kaggle_exp36_bench_qwen3_4b_[bc]/specdec_results/*/bench.jsonl")):
        rows = load(pat)
        evaluate(rows, lambda r: r["lang"], group_bench, ["goose_off_keep", "tr", "ours_g_nc", "ours_cal_nc"],
                 "ours_g_nc", ["ours_cal_nc", "tr"], f"bench {model}")
    rows = []
    for job in ("indic", "world"):
        for ph in ("news", "chat"):
            for r in load(f"kaggle_exp36_lang_4b/specdec_results/exp36_lang_{job}/{ph}.jsonl"):
                if r["lang"] != "English":
                    r["lang"] = f"{job}|{ph}|{r['lang']}"
                    rows.append(r)
    evaluate(rows, lambda r: r["lang"], lambda k: "|".join(k.split("|")[:2]),
             ["goose_off_keep", "ours_g", "ours_cal", "ours_cal_nc"], "ours_g", ["ours_cal"], "lang 4B (store)")


if __name__ == "__main__":
    main()
