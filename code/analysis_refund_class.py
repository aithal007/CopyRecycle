"""Refund by drafter class (fixed in advance 2026-11-28 in the experiment log).
Per model: acceptance length (tokens per verification round) per key and method from exp46; refund ratio
AL_L / AL_English of the same task for NEWS and CHAT; Spearman rho vs fertility (TAX). Rules R1, R2; R3 and TRANS reported.
Run: python code/analysis_refund_class.py
"""
import glob
import json
import os

from scipy.stats import spearmanr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
TAX = json.load(open(os.path.join(ROOT, "theory_v2_features.json")))["TAX"]
MODELS = {"qwen3-4b": "kaggle_exp46_qwen3_4b_a", "qwen3-1.7b": "kaggle_exp46_qwen3_17b_a",
          "llama3.2-3b": "kaggle_exp46_llama32_3b_a_r2"}
VARS = ["pld", "goose_off", "tr", "L4", "L4cap"]
COPY = ["pld", "goose_off", "L4cap"]


def al(model):
    tok, rnd = {}, {}
    for f in glob.glob(os.path.join(ROOT, MODELS[model], "specdec_results", "exp46_*_s?of2", "*.jsonl")):
        if os.path.basename(f) not in ("text.jsonl", "bench.jsonl"):
            continue
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            for v in VARS:
                if v in r.get("ntok", {}):
                    tok[r["lang"], v] = tok.get((r["lang"], v), 0) + r["ntok"][v]
                    rnd[r["lang"], v] = rnd.get((r["lang"], v), 0) + len(r["rounds"][v])
    return {k: tok[k] / rnd[k] for k in tok if rnd[k]}


def main():
    L, r1, r2 = [], {}, []
    for m in MODELS:
        A = al(m)
        L.append(f"== {m}")
        rho = {}
        for v in VARS:
            xs, ys, above, n = [], [], 0, 0
            for task in ("NEWS", "CHAT"):
                en = A.get((f"{task}|English", v))
                for (k, vv), a in A.items():
                    t, _, lang = k.partition("|")
                    if vv == v and t == task and lang in TAX and lang != "English" and en:
                        xs.append(TAX[lang]); ys.append(a / en); n += 1; above += a / en > 1
            rho[v] = spearmanr(xs, ys).statistic
            tx = [(TAX[k.partition("|")[2]], a) for (k, vv), a in A.items()
                  if vv == v and k.startswith("TRANS|") and k.partition("|")[2] in TAX]
            rt = spearmanr([x for x, _ in tx], [y for _, y in tx]).statistic if len(tx) > 2 else float("nan")
            L.append(f"{v:10s} NEWS+CHAT rho(refund ratio, TAX) {rho[v]:+.2f} (n={n}); keys above English "
                     f"{above}/{n}; TRANS rho(AL, TAX) {rt:+.2f} (n={len(tx)})")
        for v in COPY:
            r1.setdefault(v, 0)
            r1[v] += rho[v] > 0.30
        r2.append(all(rho["tr"] < rho[v] for v in COPY))
    ok1 = all(c >= 2 for c in r1.values())
    L.append(f"R1 COPY REFUND (rho > 0.30 on >= 2 of 3 models): {r1} -> {'PASS' if ok1 else 'FAIL'}")
    L.append(f"R2 CLASS GAP (tr below every copy method, all models): {r2} -> {'PASS' if all(r2) else 'FAIL'}")
    text = "\n".join(L)
    print(text)
    open(os.path.join(ROOT, "refund_class.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
