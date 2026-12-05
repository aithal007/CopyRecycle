"""Router effect with 95% bootstrap intervals on exp46: CopyRecycle (L4cap) over the same tree without the router (L4),
per task group and as the geometric mean over the seven groups (prompts resampled within keys, 1,000 resamples).
Also: per-method exactness and near-tie shares (for the appendix exactness table).
Output: results/router_ci_exp46.txt
Run: python code/analysis_router_ci.py
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "analyze"]
import exp46_final as t  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
MODELS = {"qwen3-4b": "kaggle_exp46_qwen3_4b_a", "qwen3-1.7b": "kaggle_exp46_qwen3_17b_a",
          "llama3.2-3b": "kaggle_exp46_llama32_3b_a_r2", "qwen3-8b": "kaggle_exp50_qwen3_8b_[b-e]",
          "mistral-nemo-12b": "kaggle_exp52_main_[acdi]"}
GROUPS = ["NEWS-XX", "NEWS-EN", "CHAT-XX", "CHAT-EN", "TRANS-XX", "CM", "SB"]


def speed(rs, v):
    tp = sum(r["time"]["plain"] for r in rs); npl = sum(r["tokens"] for r in rs)
    tv = sum(r["time"][v] for r in rs); nv = sum(r["ntok"][v] for r in rs)
    return (tp / npl) / (tv / nv)


def main(B=1000):
    L = []
    for m, d in MODELS.items():
        folders = sorted(glob.glob(os.path.join(RES, d, "specdec_results", "exp46_*_s?of[24]")))
        rows = [r for r in t.x43.load_rows(folders) if "L4" in r["time"] and "L4cap" in r["time"]]
        by = {}
        for r in rows:
            by.setdefault(r["lang"], []).append(r)
        gk = {g: [k for k in by if t.x43.group(k) == g] for g in GROUPS}
        gk = {g: ks for g, ks in gk.items() if ks}

        def stat(sample):
            per_g = {g: np.mean([np.log(speed(sample[k], "L4cap") / speed(sample[k], "L4")) for k in ks])
                     for g, ks in gk.items()}
            return per_g, np.mean(list(per_g.values()))
        point_g, point = stat(by)
        rng = np.random.default_rng(0)
        boots_g, boots = {g: [] for g in gk}, []
        for _ in range(B):
            s = {k: [rs[i] for i in rng.integers(0, len(rs), len(rs))] for k, rs in by.items()}
            pg, p = stat(s)
            boots.append(p)
            for g in gk:
                boots_g[g].append(pg[g])
        ci = lambda xs: (np.exp(np.percentile(xs, 2.5)), np.exp(np.percentile(xs, 97.5)))  # noqa: E731
        lo, hi = ci(boots)
        L.append(f"== {m}: router (L4cap / L4) geomean over {len(gk)} groups {np.exp(point):.3f} [95% CI {lo:.3f}, {hi:.3f}]")
        for g in gk:
            a, b = ci(boots_g[g])
            L.append(f"   {g:<9} {np.exp(point_g[g]):.3f} [{a:.3f}, {b:.3f}]")
        divs = {}
        for r in rows:
            for v, dd in r.get("div", {}).items():
                if dd[1] is not None:
                    divs.setdefault(v, []).append(dd)
        for v in t.VARS:
            ds = divs.get(v, [])
            L.append(f"   near-tie {v:<9} n={len(ds):3d} " + " ".join(
                f"t={th} {sum(x[1] < th and x[2] for x in ds) / max(1, len(ds)):.2f}" for th in (0.01, 0.05, 0.1)))
    text = "\n".join(L)
    print(text)
    open(os.path.join(RES, "router_ci_exp46.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
