"""Final CPU analyses on the exp25-exp27 raw outputs (no GPU).

Part 1, pooled significance of ours vs equal-budget SSSD-style (sssd64).
  Per language, ratio = sum time(sssd64) / sum time(ours) over its prompts; pooled = geometric mean over non-English
  languages. 95% CI by stratified paired bootstrap (prompts resampled within each language, 2000 draws, seed 0).
Part 2, copy decomposition (exp26, Qwen3-4B and 1.7B; exp27 llama).
  Copy coverage C = share of PLD rounds in which the prompt matched (a draft was proposed); copy length R = mean tokens
  accepted per drafted PLD round. Regress log speedup(ours) on log F, and on log F + C, over (language, phase) cells.

Pass/fail rules (fixed 2026-11-21 before running):
  OURS BEATS SSSD (pooled)   CI lower bound > 1.00 in Indic chat and Indic news, for Qwen3-4B and Qwen3-1.7B (exp25).
  COPY EXPLAINS ROMANIZED    romanized C > native C in >= 4 of 5 languages (exp26, both sizes).
  TWO FACTORS                R^2(log F + C) >= R^2(log F) + 0.10 over all exp26 cells (news, translation, romanized).
Run: python code/analysis_final.py   (writes results/analysis_final.txt)
"""
import glob
import json
import math
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
rng = np.random.default_rng(0)


def load(path):
    rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if "time" in r and "rounds" in r]
    wp = path.replace(".jsonl", "_words.jsonl")
    if os.path.exists(wp):
        w = {(r["lang"], r["i"]): r for r in map(json.loads, open(wp, encoding="utf-8"))}
        for r in rows:
            x = w.get((r["lang"], r["i"]))
            r["words"] = x["words"] if x else None
    return rows


def by_lang(rows):
    out = {}
    for r in rows:
        out.setdefault(r["lang"], []).append(r)
    return out


def pooled(rows, a="sssd64", b="ours", B=2000):
    L = {l: rs for l, rs in by_lang(rows).items() if l != "English" and all(a in r["time"] and b in r["time"] for r in rs)}
    if not L:
        return None
    T = {l: (np.array([r["time"][a] for r in rs]), np.array([r["time"][b] for r in rs])) for l, rs in L.items()}
    per = {l: ta.sum() / tb.sum() for l, (ta, tb) in T.items()}
    point = math.exp(np.mean([math.log(v) for v in per.values()]))
    draws = []
    for _ in range(B):
        lg = []
        for ta, tb in T.values():
            idx = rng.integers(0, len(ta), len(ta))
            lg.append(math.log(ta[idx].sum() / tb[idx].sum()))
        draws.append(math.exp(np.mean(lg)))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    sig = []
    for l, (ta, tb) in T.items():
        d = [ta[i].sum() / tb[i].sum() for i in (rng.integers(0, len(ta), len(ta)) for _ in range(500))]
        if np.percentile(d, 2.5) > 1:
            sig.append(l)
    return point, lo, hi, per, sig


def cells(rows, phase):
    out = []
    for l, rs in by_lang(rows).items():
        if l == "English" or not all("ours" in r["time"] and "pld" in r["rounds"] for r in rs):
            continue
        tok = sum(r["tokens"] for r in rs)
        wd = sum(r["words"] or 0 for r in rs)
        if not wd:
            continue
        sp = sum(r["time"]["plain"] for r in rs) / sum(r["time"]["ours"] for r in rs)
        pr = [x for r in rs for x in r["rounds"]["pld"]]
        drafted = [x for x in pr if x[0] > 0]
        C = len(drafted) / len(pr)
        R = np.mean([x[1] for x in drafted]) if drafted else 0.0
        out.append(dict(lang=l, phase=phase, F=tok / wd, sp=sp, C=C, R=R))
    return out


def r2(X, y):
    X = np.column_stack([np.ones(len(y))] + X)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return 1 - res @ res / ((y - y.mean()) @ (y - y.mean())), beta


def main():
    L = ["Final CPU analyses (code/analysis_final.py)", "", "PART 1: pooled ours vs sssd64 (geomean over non-English languages, stratified bootstrap)"]
    verdict = []
    for exp, pat in [("exp25 4B", "kaggle_exp25_4b"), ("exp25 1.7B", "kaggle_exp25_17b"), ("exp26 4B", "kaggle_exp26_4b"),
                     ("exp26 1.7B", "kaggle_exp26_17b"), ("exp27 sample 4B", "kaggle_exp27_sample"), ("exp27 llama", "kaggle_exp27_llama")]:
        for f in sorted(glob.glob(os.path.join(ROOT, pat, "specdec_results", "*", "*.jsonl"))):
            if "trial" in f or f.endswith(("_extra.jsonl", "_words.jsonl")):
                continue
            job = os.path.basename(os.path.dirname(f)).split("_")[-1]
            ph = os.path.basename(f)[:-6].replace("indomain", "chat").replace("ood", "news")
            p = pooled(load(f))
            if not p:
                continue
            point, lo, hi, per, sig = p
            L.append(f"  {exp:16s} {job:6s} {ph:12s} {point:.3f} [{lo:.3f}, {hi:.3f}]  significant per language: {len(sig)}/{len(per)} {sig}")
            if exp.startswith("exp25") and job == "indic":
                verdict.append(lo > 1.0)
    L.append(f"OURS BEATS SSSD (pooled, exp25 Indic chat+news, both sizes): {sum(verdict)}/{len(verdict)} with CI > 1 -> "
             f"{'PASS' if verdict and all(verdict) else 'FAIL'}")

    L += ["", "PART 2: copy decomposition (C = PLD match coverage, R = accepted per drafted PLD round)"]
    for exp, pat in [("exp26 4B", "kaggle_exp26_4b"), ("exp26 1.7B", "kaggle_exp26_17b"), ("exp27 llama", "kaggle_exp27_llama")]:
        allc = []
        for f in sorted(glob.glob(os.path.join(ROOT, pat, "specdec_results", "*", "*.jsonl"))):
            if "trial" in f or f.endswith(("_extra.jsonl", "_words.jsonl")):
                continue
            allc += cells(load(f), os.path.basename(f)[:-6])
        if not allc:
            continue
        y = np.log([c["sp"] for c in allc])
        lf = np.log([c["F"] for c in allc])
        C = np.array([c["C"] for c in allc])
        r_f, _ = r2([lf], y)
        r_c, _ = r2([C], y)
        r_fc, b = r2([lf, C], y)
        L.append(f"  {exp}: {len(allc)} cells; R^2 logF {r_f:.2f}, C {r_c:.2f}, logF+C {r_fc:.2f} "
                 f"(coef logF {b[1]:+.2f}, C {b[2]:+.2f})")
        sp_ = [c for c in allc if c["lang"].split("|")[0] not in ("Thai", "Japanese")]
        y2 = np.log([c["sp"] for c in sp_])
        lf2 = np.log([c["F"] for c in sp_])
        C2 = np.array([c["C"] for c in sp_])
        R2_ = np.log([max(c["R"], 0.1) for c in sp_])
        a1, _ = r2([lf2], y2)
        a2, _ = r2([lf2, C2], y2)
        a3, bb3 = r2([lf2, C2, R2_], y2)
        L.append(f"    sensitivity (not fixed in advance; Thai, Japanese dropped: no spaces, F undefined): {len(sp_)} cells; "
                 f"R^2 logF {a1:.2f}, logF+C {a2:.2f}, logF+C+logR {a3:.2f} (coef logF {bb3[1]:+.2f}, C {bb3[2]:+.2f}, logR {bb3[3]:+.2f})")
        if exp.startswith("exp26"):
            L.append(f"    TWO FACTORS: {r_fc:.2f} >= {r_f:.2f} + 0.10 -> {'PASS' if r_fc >= r_f + 0.10 else 'FAIL'}")
            nat = {c["lang"]: c for c in allc if c["phase"] == "news"}
            rom = {c["lang"].split("|")[0]: c for c in allc if c["phase"] == "romanized"}
            up = []
            for l, c in rom.items():
                n = nat.get(l)
                if n:
                    L.append(f"    {l:8s} native F {n['F']:.2f} C {n['C']:.2f} R {n['R']:.2f} sp {n['sp']:.2f} | "
                             f"romanized F {c['F']:.2f} C {c['C']:.2f} R {c['R']:.2f} sp {c['sp']:.2f}")
                    up.append(c["C"] > n["C"])
            L.append(f"    COPY EXPLAINS ROMANIZED: romanized C > native C in {sum(up)}/{len(up)} -> {'PASS' if sum(up) >= 4 else 'FAIL'}")
            for ph in ("news", "translation"):
                sub = [c for c in allc if c["phase"] == ph]
                if len(sub) > 3:
                    yy = np.log([c["sp"] for c in sub])
                    a, _ = r2([np.log([c["F"] for c in sub])], yy)
                    bb, _ = r2([np.log([c["F"] for c in sub]), np.array([c["C"] for c in sub])], yy)
                    L.append(f"    {ph}: R^2 logF {a:.2f}, logF+C {bb:.2f} over {len(sub)} languages")
    text = "\n".join(L)
    print(text)
    open(os.path.join(ROOT, "analysis_final.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
