"""Prompt-level contrasts for exp10: data effect vs training-time-test effect at fixed support.

The Kaggle analysis applies the fixed in advance 3-language threshold, which hides whether a gain comes from the data
(target-generated answers) or the objective (EAGLE-3 training-time test). This script reports every 2x2 contrast with a
paired prompt-level bootstrap interval, plus English tau.

Usage: python code/analyze_exp10.py [path/to/qwen3-1.7b.jsonl]
"""
import json
import os
import sys

import numpy as np

DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "kaggle_exp10",
                       "specdec_results", "exp10", "qwen3-1.7b.jsonl")
ARMS = ["tf_aya", "tf_target", "tt_aya", "tt_target"]
INDIC = ["Hindi", "Bengali", "Tamil", "Telugu", "Marathi"]
B = 2000
RNG = np.random.default_rng(0)


def load(path):
    rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if not r.get("skipped")]
    by = {}
    for r in rows:
        by.setdefault(r["lang"], []).append(r)
    for lang in by:
        by[lang].sort(key=lambda r: r["i"])
    return by


def prompt_cond(v):

    """Pooled conditional top-1 at forced-chain step 2 for one prompt."""
    f = v["forced"].get("2")
    if not f:
        return None
    den = f["support"] * f["n"]
    return (f["correct"] / den, f["correct"], den) if den else None


def prompt_tau(v):
    return float(np.mean([a + 1 for a, _ in v["rounds"]])) if v["rounds"] else None


def arrays(rows, lang):
    out = {}
    for a in ARMS + ["base", "oracle"]:
        num, den, tsum, tn = [], [], [], []
        for r in rows[lang]:
            pc = prompt_cond(r["variants"][a])
            num.append(pc[1] if pc else 0.0)
            den.append(pc[2] if pc else 0.0)
            rounds = r["variants"][a]["rounds"]
            tsum.append(float(sum(x[0] + 1 for x in rounds)))
            tn.append(len(rounds))
        out[a] = {"num": np.array(num, float), "den": np.array(den, float),
                  "tsum": np.array(tsum, float), "tn": np.array(tn, float)}
    return out


def pooled(arm, idx):
    den = arm["den"][idx].sum()
    return arm["num"][idx].sum() / den if den else np.nan


def pooled_tau(arm, idx):
    n = arm["tn"][idx].sum()
    return arm["tsum"][idx].sum() / n if n else np.nan


def contrast(rows, lang, a, b, metric="cond", idx=None):
    A = arrays(rows, lang)
    n = len(rows[lang])
    if idx is None:
        idx = np.arange(n)
    if metric == "cond":
        return pooled(A[b], idx) - pooled(A[a], idx)
    return pooled_tau(A[b], idx) - pooled_tau(A[a], idx)


def boot(rows, lang, a, b, metric="cond", B=B):
    A = arrays(rows, lang)
    n = len(rows[lang])
    ds = []
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        d = (pooled(A[b], idx) - pooled(A[a], idx)) if metric == "cond" else \
            (pooled_tau(A[b], idx) - pooled_tau(A[a], idx))
        if d == d:
            ds.append(d)
    return np.percentile(ds, [2.5, 97.5]) if ds else (np.nan, np.nan)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    rows = load(path)
    print(f"prompts per language: { {k: len(v) for k, v in rows.items()} }")
    print("Step-2 conditional top-1 (forced chain, pooled); 2x2 at fixed 480-row support.\n")
    hdr = f"{'lang':<9}{'tf_aya':>8}{'tf_tgt':>8}{'tt_aya':>8}{'tt_tgt':>8}"
    print(hdr + "   data@TF [95% CI]        obj@target [95% CI]     combined [95% CI]")
    main_effects = {k: [] for k in ("data_tf", "obj_target", "combined", "obj_aya", "data_tt")}
    for lang in rows:
        A = arrays(rows, lang)
        vals = [np.nansum(A[a]["num"]) / np.nansum(A[a]["den"]) for a in ARMS]
        line = f"{lang:<9}" + "".join(f"{v:>8.3f}" for v in vals)
        for key, (a, b) in {"data_tf": ("tf_aya", "tf_target"), "obj_target": ("tf_target", "tt_target"),
                            "combined": ("tf_aya", "tt_target"), "obj_aya": ("tf_aya", "tt_aya"),
                            "data_tt": ("tt_aya", "tt_target")}.items():
            d = contrast(rows, lang, a, b)
            lo, hi = boot(rows, lang, a, b)
            if lang in INDIC:
                main_effects[key].append(d)
            if key == "data_tf":
                line += f"   {d:+.3f} [{lo:+.3f},{hi:+.3f}]"
            elif key == "obj_target":
                line += f"   {d:+.3f} [{lo:+.3f},{hi:+.3f}]"
            elif key == "combined":
                line += f"   {d:+.3f} [{lo:+.3f},{hi:+.3f}]"
        print(line)

    print("\nIndic average (equal language weight, stratified prompt bootstrap):")
    for key, (a, b) in {"data@TF": ("tf_aya", "tf_target"), "objective@target": ("tf_target", "tt_target"),
                        "combined": ("tf_aya", "tt_target"), "objective@Aya": ("tf_aya", "tt_aya"),
                        "data@TT": ("tt_aya", "tt_target")}.items():
        ds = []
        for _ in range(B):
            per = []
            for lang in INDIC:
                per.append(contrast(rows, lang, a, b, idx=RNG.integers(0, len(rows[lang]), len(rows[lang]))))
            d = np.nanmean(per)
            if d == d:
                ds.append(d)
        point = np.mean([contrast(rows, lang, a, b) for lang in INDIC])
        lo, hi = np.percentile(ds, [2.5, 97.5]) if ds else (np.nan, np.nan)
        print(f"  {key:<18} {point:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")

    print("\nReplay tau (real chain, depth 7, pooled over rounds), and English tau change vs tf_aya:")
    for lang in rows:
        A = arrays(rows, lang)
        taus = [pooled_tau(A[a], np.arange(len(rows[lang]))) for a in ARMS]
        d = taus[3] - taus[0]
        lo, hi = boot(rows, lang, "tf_aya", "tt_target", metric="tau")
        print(f"  {lang:<9} " + " ".join(f"{t:>5.2f}" for t in taus) +
              f"   tt_target-tf_aya {d:+.3f} [{lo:+.3f},{hi:+.3f}]")

    print("\nEnglish cost vs base (pooled tau):")
    if "English" in rows:
        A = arrays(rows, "English")
        idx = np.arange(len(rows["English"]))
        for a in ["base"] + ARMS:
            if a in A:
                print(f"  {a:<9} {pooled_tau(A[a], idx):.3f}")
        base = pooled_tau(A["base"], idx)
        for a in ARMS:
            print(f"  {a:<9} vs base {100 * (pooled_tau(A[a], idx) / base - 1):+.2f}%")


if __name__ == "__main__":
    main()
