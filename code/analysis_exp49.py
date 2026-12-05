"""Exp49 Pass/fail rules (the experiment log), per model:
1 MAIN-LR (with 95% bootstrap CI vs the best baseline), 3 ROUTER, 4 QUALITY guard, 5 EXACT, 6 THEORY out of sample.
Speed of a method on a key = (plain s/token) / (method s/token) over the key's prompts; group = geomean over keys.
Bootstrap: prompts resampled within keys, 1,000 resamples.
Output: results/exp49_rules.txt
Run: python code/analysis_exp49.py
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "analyze"]
import exp46_final as t  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
MODELS = {"qwen3-4b": ["kaggle_exp49_qwen3_4b_e", "kaggle_exp49_qwen3_4b_g"],
          "qwen3-1.7b": ["kaggle_exp49_qwen3_17b_j", "kaggle_exp49_qwen3_17b_i"],
          "llama3.2-3b": ["kaggle_exp49_llama32_3b_j", "kaggle_exp49_llama32_3b_f"],
          "qwen3-8b": ["kaggle_exp49_qwen3_8b_k0", "kaggle_exp49_qwen3_8b_m1", "kaggle_exp49_qwen3_8b_k2",
                       "kaggle_exp49_qwen3_8b_k3"],
          "mistral-nemo-12b": ["kaggle_exp52_low_e", "kaggle_exp52_low_f", "kaggle_exp52_low_g", "kaggle_exp52_low_h"]}  # 8B added 2026-11-28; rule 6 not fixed in advance for it
BASE = ["pld", "goose_off", "tr"]
GROUPS = ["NEWS-EN", "NEWS-XX", "CHAT-EN", "CHAT-XX", "TRANS-XX"]


def speed(rs, v):
    tp = sum(r["time"]["plain"] for r in rs); npl = sum(r["tokens"] for r in rs)
    tv = sum(r["time"][v] for r in rs); nv = sum(r["ntok"][v] for r in rs)
    return (tp / npl) / (tv / nv)


def gmean_group(by, ks, v):
    return float(np.exp(np.mean([np.log(speed(by[k], v)) for k in ks])))


def distinct4(ids):
    g = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return len(set(g)) / len(g) if g else 1.0


def main(B=1000):
    pred = json.load(open(os.path.join(RES, "exp49_predictions.json"), encoding="utf-8"))["pred"]
    L = []
    for m, dirs in MODELS.items():
        folders = sorted(f for d in dirs for f in glob.glob(os.path.join(RES, d, "specdec_results", "exp49_*_s?of4")))
        if len(folders) < 4:
            L.append(f"== {m}: {len(folders)}/4 shards present, skipped")
            continue
        rows = [r for r in t.x43.load_rows(folders) if all(v in r["time"] for v in ["plain", "L4", "L4cap"] + BASE)]
        by = {}
        for r in rows:
            by.setdefault(r["lang"], []).append(r)
        gk = {g: [k for k in by if t.x43.group(k) == g] for g in GROUPS}
        L.append(f"== {m}: {len(rows)} prompts, {len(by)} keys; " +
                 ", ".join(f"{g} {len(ks)} keys" for g, ks in gk.items()))
        # rule 4: quality guard on plain replies
        outs = [json.loads(ln) for f in folders for ln in open(os.path.join(f, "outputs.jsonl"), encoding="utf-8")]
        d4 = {}
        for o in outs:
            d4.setdefault(o["lang"], []).append(distinct4(o["plain"]))
        low = sorted(k for k, xs in d4.items() if np.mean(xs) < 0.5)
        L.append(f"   QUALITY: keys with mean distinct-4-gram < 0.5: {low if low else 'none'}")

        # rule 1 (+ bootstrap CI vs best baseline), with and without low-quality keys
        def rule1(drop):
            ok, parts = True, []
            for g in ("NEWS-XX", "CHAT-XX"):
                ks = [k for k in gk[g] if k not in drop]
                sp = {v: gmean_group(by, ks, v) for v in BASE + ["L4cap"]}
                best = max(BASE, key=lambda v: sp[v])
                rng = np.random.default_rng(0)
                bs = []
                for _ in range(B):
                    s = {k: [by[k][i] for i in rng.integers(0, len(by[k]), len(by[k]))] for k in ks}
                    bs.append(gmean_group(s, ks, "L4cap") / gmean_group(s, ks, best))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                win = all(sp["L4cap"] >= sp[v] for v in BASE)
                ok &= win
                parts.append(f"{g}: L4cap {sp['L4cap']:.2f}x vs " + ", ".join(f"{v} {sp[v]:.2f}x" for v in BASE) +
                             f"; vs best ({best}) {sp['L4cap'] / sp[best]:.3f} [95% CI {lo:.3f}, {hi:.3f}] "
                             + ("win" if win else "LOSS"))
            return ok, parts
        ok, parts = rule1([])
        L.append(f"   RULE 1 MAIN-LR: {'PASS' if ok else 'FAIL'}")
        L += ["      " + p for p in parts]
        if low:
            ok2, parts2 = rule1(low)
            L.append(f"   RULE 1 without low-quality keys: {'PASS' if ok2 else 'FAIL'}")
            L += ["      " + p for p in parts2]
        # rule 2: TRANS-XX reported
        ks = gk["TRANS-XX"]
        L.append("   TRANS-XX (reported): " + ", ".join(f"{v} {gmean_group(by, ks, v):.2f}x" for v in BASE + ["L4", "L4cap"]))
        # rule 3: router
        rg = {g: gmean_group(by, ks, "L4cap") / gmean_group(by, ks, "L4") for g, ks in gk.items() if ks}
        gm = float(np.exp(np.mean(np.log(list(rg.values())))))
        L.append(f"   RULE 3 ROUTER: L4cap/L4 geomean over groups {gm:.3f} {'PASS' if gm >= 1 else 'FAIL'}; " +
                 ", ".join(f"{g} {x:.3f}" for g, x in rg.items()))
        # rule 5: exactness
        ds = [r["div"]["L4cap"] for r in rows if r.get("div", {}).get("L4cap") and r["div"]["L4cap"][1] is not None]
        nt = sum(bool(d[1] < 0.1 and d[2]) for d in ds)
        ident = sum(1 for o in outs if "L4cap" in o and o["L4cap"] == o["plain"])
        share = nt / len(ds) if ds else 1.0
        L.append(f"   RULE 5 EXACT: identical {ident}/{len(outs)}; differing outputs at a near-tie (<0.1) {nt}/{len(ds)} "
                 f"= {share:.2f} {'PASS' if share >= 0.9 else 'FAIL'}")
        # rule 6: theory out of sample (fixed in advance for the three smaller models only)
        if m not in pred:
            continue
        P = pred[m]
        ks = [k for k in by if k in P]
        y = np.log([speed(by[k], "L4cap") for k in ks]); yh = np.log([P[k] for k in ks])
        r2 = 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
        rho = spearmanr(y, yh).statistic
        L.append(f"   RULE 6 THEORY: {len(ks)} new cells, out-of-sample R^2 {r2:.3f}, Spearman {rho:.3f} "
                 f"{'PASS' if r2 >= 0.30 and rho >= 0.60 else 'FAIL'}; mean |log err| {np.mean(np.abs(y - yh)):.3f}")
        per = sorted(ks, key=lambda k: -speed(by[k], "L4cap"))
        L.append("      top: " + ", ".join(f"{k} {speed(by[k], 'L4cap'):.2f}x (pred {P[k]:.2f})" for k in per[:5]))
        L.append("      bottom: " + ", ".join(f"{k} {speed(by[k], 'L4cap'):.2f}x (pred {P[k]:.2f})" for k in per[-5:]))
    text = "\n".join(L)
    print(text)
    open(os.path.join(RES, "exp49_rules.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
