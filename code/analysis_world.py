"""World-language views of exp46 (computed 2026-11-28 for draft 4; descriptive, no new runs).
1. SPLIT: non-English news / chat / translation split into Indic (Hindi, Bengali, Marathi, Tamil, Telugu, Hinglish) and
   other languages (Russian, Arabic, Thai, Japanese, Korean, Vietnamese): geomean speedup per method, CopyRecycle vs the
   best baseline with a 95% bootstrap interval.
2. PERWORD: forward passes per output word on news, per language (space-delimited languages only), for plain decoding
   and every method: tokens per word of the plain output / tokens per verification round.
3. REFUND: per-language refund ratio (tokens per round / English tokens per round, same task) vs TAX, for the figure.
Writes results/world_exp46.json and prints a summary.  Run: python code/analysis_world.py
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "analyze"]          # analysis-only imports of the experiment modules
import exp46_final as t  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
MODELS = {"qwen3-4b": "kaggle_exp46_qwen3_4b_a", "qwen3-1.7b": "kaggle_exp46_qwen3_17b_a",
          "llama3.2-3b": "kaggle_exp46_llama32_3b_a_r2"}
INDIC = {"Hindi", "Bengali", "Marathi", "Tamil", "Telugu", "Hinglish"}
OTHER = {"Russian", "Arabic", "Thai", "Japanese", "Korean", "Vietnamese"}
NOSPACE = {"Thai", "Japanese"}
TAX = json.load(open(os.path.join(ROOT, "theory_v2_features.json")))["TAX"]
VARS, BASES = t.VARS, t.BASES


def gm(x):
    return float(np.exp(np.mean(np.log(x))))


def main():
    out = {}
    for m, d in MODELS.items():
        folders = sorted(glob.glob(os.path.join(ROOT, d, "specdec_results", "exp46_*_s?of2")))
        rows = t.x43.load_rows(folders)
        keys = sorted({r["lang"] for r in rows})
        t.e.LANGS = {k: None for k in keys}
        S = t.x18.speeds(rows, VARS)
        tau = {}
        for r in rows:
            for v in VARS:
                a = tau.setdefault((r["lang"], v), [0, 0])
                a[0] += r["ntok"][v]
                a[1] += len(r["rounds"][v])
        tau = {k: a / b for k, (a, b) in tau.items()}
        res = {"split": {}, "perword": {}, "refund": {}}
        print(f"== {m}")
        for task in ("NEWS", "CHAT", "TRANS"):
            for name, langs in (("Indic", INDIC), ("Other", OTHER)):
                ks = [k for k in keys if k.startswith(task + "|") and k.split("|")[1] in langs]
                if not ks:
                    continue
                g = {v: gm([S[k, v][0] for k in ks]) for v in VARS}
                best = max(BASES, key=lambda b: g[b])
                lo, hi = t.bootstrap_ratio(rows, ks, "L4cap", best)
                res["split"][f"{task}-{name}"] = {**g, "best": best, "ratio": g["L4cap"] / g[best], "ci": [lo, hi],
                                                  "n": len(ks)}
                print(f"  {task:5s} {name:5s} ({len(ks)} keys): " + ", ".join(f"{v} {g[v]:.2f}" for v in VARS) +
                      f" | vs best {best} {g['L4cap'] / g[best]:.3f} [{lo:.3f}, {hi:.3f}]")
        words = {}
        for f in folders:
            p = os.path.join(f, "text_words.jsonl")
            if os.path.exists(p):
                for line in open(p, encoding="utf-8"):
                    r = json.loads(line)
                    w = words.setdefault(r["lang"], [0, 0])
                    w[0] += r["tokens"]
                    w[1] += r["words"]
        for k, (tk, wd) in sorted(words.items()):
            lang = k.split("|")[1]
            if k.startswith("NEWS|") and lang not in NOSPACE and wd:
                F = tk / wd
                res["perword"][lang] = {"plain": F, **{v: F / tau[k, v] for v in VARS}}
        print("  passes/word (news): " + "; ".join(f"{l} plain {d['plain']:.2f} tr {d['tr']:.2f} ours {d['L4cap']:.2f}"
                                                   for l, d in res["perword"].items()))
        for task in ("NEWS", "CHAT"):
            for k in keys:
                lang = k.split("|")[1] if "|" in k else ""
                if k.startswith(task + "|") and lang in TAX and lang != "English":
                    res["refund"][k] = {"tax": TAX[lang], **{v: tau[k, v] / tau[f"{task}|English", v] for v in VARS}}
        out[m] = res
    json.dump(out, open(os.path.join(ROOT, "world_exp46.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
