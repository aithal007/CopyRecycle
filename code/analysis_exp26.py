"""Cross-job rules for exp26 (fertility sweep) and exp27 llama mode, as fixed in advance in their docstrings.

F = output tokens per word in the news phase (from *_words.jsonl, the plain replies), space-delimited languages only.
  COPY REFUND (news)        Spearman(F, PLD speedup) >= 0.6.
  NO NEURAL REFUND (news)   Spearman(F, stock EAGLE-3 speedup) <= 0.2           (exp26 only)
  COPY-POOR CONTROL         PLD speedup on translation < on news in >= 80% of NE languages.
  REAL SCRIPT SWAP          native news speedup > romanized for PLD in >= 4 of 5 and for ours in >= 4 of 5 (exp26 only)
  OURS >= EQUAL BUDGET      news: ours >= sssd64 in all but two NE languages.
Also prints, per language, target calls per word (plain = tokens per word) for every drafter: the size of the refund.

Run:  python code/analysis_exp26.py results/kaggle_exp26_4b [--llama]
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

NOSPACE = {"Thai", "Japanese"}


def load(folder, name):
    rows, words = [], {}
    for f in glob.glob(os.path.join(folder, "**", name), recursive=True):
        if "_trial" in f:
            continue
        rows += [r for r in map(json.loads, open(f, encoding="utf-8")) if "time" in r and not r.get("skipped")]
        wf = f.replace(".jsonl", "_words.jsonl")
        if os.path.exists(wf):
            for r in map(json.loads, open(wf, encoding="utf-8")):
                words[r["lang"], r["i"]] = r
    return rows, words


def per_lang(rows, words):
    out = {}
    langs = sorted({r["lang"] for r in rows})
    for l in langs:
        rs = [r for r in rows if r["lang"] == l]
        vs = [v for v in rs[0]["time"] if v != "plain"]
        d = {}
        for v in vs:
            d[v] = (sum(r["time"]["plain"] for r in rs) / sum(r["tokens"] for r in rs)) / \
                   (sum(r["time"][v] for r in rs) / sum(r["ntok"][v] for r in rs))
        ws = [words[l, r["i"]] for r in rs if (l, r["i"]) in words]
        if ws:
            W = sum(x["words"] for x in ws)
            d["F"] = sum(x["tokens"] for x in ws) / W
            d["calls/word"] = {v: sum(len(r["rounds"][v]) for r in rs if (l, r["i"]) in words) / W for v in vs}
        out[l] = d
    return out


def main():
    folder, llama = sys.argv[1], "--llama" in sys.argv
    news = per_lang(*load(folder, "news.jsonl"))
    tr = per_lang(*load(folder, "translation.jsonl"))
    rom = per_lang(*load(folder, "romanized.jsonl")) if not llama else {}
    print(f"{folder}: news languages {len(news)}, translation {len(tr)}, romanized {len(rom)}")
    for l, d in sorted(news.items(), key=lambda kv: kv[1].get("F", 0)):
        cw = d.get("calls/word", {})
        print(f"  {l:11s} F {d.get('F', float('nan')):5.2f} | speedup " + " ".join(f"{v} {d[v]:.2f}" for v in d if v not in ("F", "calls/word"))
              + " | calls/word plain " + f"{d.get('F', float('nan')):.2f} " + " ".join(f"{v} {c:.2f}" for v, c in cw.items()))
    sp = [l for l in news if l not in NOSPACE and "F" in news[l]]
    rho = spearmanr([news[l]["F"] for l in sp], [news[l]["pld"] for l in sp])[0]
    print(f"COPY REFUND (news): Spearman(F, PLD) {rho:+.2f} over {len(sp)} -> {'PASS' if rho >= 0.6 else 'FAIL'}")
    if not llama:
        r2 = spearmanr([news[l]["F"] for l in sp], [news[l]["eagle3"] for l in sp])[0]
        print(f"NO NEURAL REFUND (news): Spearman(F, EAGLE-3) {r2:+.2f} -> {'PASS' if r2 <= 0.2 else 'FAIL'}")
    ne = [l for l in tr if l in news and l.split("|")[0] != "English"]
    tl = {l.split("|")[0]: d for l, d in tr.items()}
    ne = [l for l in news if l != "English" and l in tl]
    lower = [l for l in ne if tl[l]["pld"] < news[l]["pld"]]
    print(f"COPY-POOR CONTROL: PLD translation < news in {len(lower)} of {len(ne)} -> {'PASS' if len(lower) >= 0.8 * len(ne) else 'FAIL'}")
    if rom:
        rl = {l.split("|")[0]: d for l, d in rom.items()}
        for v in ("pld", "ours"):
            good = [l for l in rl if l in news and news[l][v] > rl[l][v]]
            print(f"REAL SCRIPT SWAP ({v}): native > romanized in {good} ({len(good)} of {len(rl)}) -> {'PASS' if len(good) >= 4 else 'FAIL'}"
                  + "  F native/romanized: " + ", ".join(f"{l} {news[l].get('F', 0):.2f}/{rl[l].get('F', 0):.2f}" for l in rl))
    nne = [l for l in news if l != "English"]
    good = [l for l in nne if news[l]["ours"] >= news[l]["sssd64"]]
    print(f"OURS >= EQUAL BUDGET (news): {len(good)} of {len(nne)} (need {len(nne) - 2}) -> {'PASS' if len(good) >= len(nne) - 2 else 'FAIL'}")
    gm = {v: float(np.exp(np.mean([np.log(news[l][v]) for l in nne]))) for v in news[nne[0]] if v not in ("F", "calls/word")}
    print("GEOMEAN news NE: " + ", ".join(f"{v} {g:.3f}x" for v, g in gm.items()))


if __name__ == "__main__":
    main()
