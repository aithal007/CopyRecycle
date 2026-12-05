"""Experiment 40: UniSpec (Do, Le, Nguyen;) as a baseline, reimplemented from its description (the authors say the
code is public but gives no link; none found on GitHub or the dataset card, 2026-11-23). Same prompts and harness as
exp39; ours = exp39 L4 (= ours_g_nc).

UniSpec as specified (Section 3, Algorithm 1, Appendix A, F):
  store       two [V, k] matrices: top-k next tokens and their softmax probabilities, written for EVERY node of every
              verified tree (Token Recycling's one-to-one store), plus the prompt's prefill logits.
  first level S[x_t] (+) C, C = top-k of the distribution at x_(t-1), the token before the root, from the last pass
              ("next-next" cache, Alg. 1 lines 19, 46-47).
  levels      up to depth d = 10; at each level keep the top-k = 10 nodes by confidence for expansion, drop those
              below r = 0.05 (best r in their Table 12).
  confidence  a node's score = product of the store probabilities along its path (the authors' T_con accumulation is
              not spelled out; the product keeps every selected node's ancestors selected).
  draft size  g* from device calibration: draft sizes 8..160 on 5 UltraChat prompts (HuggingFaceH4/ultrachat_200k
              test_sft, first turns; 128 new tokens); f_time = B-spline regression (SplineTransformer + LinearRegression)
              of time per round, f_accept = cubic polynomial of tokens per round, g* = argmax f_accept / f_time by
              Differential Evolution (scipy). Tree = the top-g* nodes by confidence.
Variants: goose_off (official, 65 nodes), tr, L4 (ours_g_nc), unispec (calibrated g*), unispec64 (g = 64).

Pass/fail rules (fixed 2026-11-23 before any exp40 run). Groups SB, CM, INDIC, WORLD as exp39.
  OURS > UNISPEC      L4 >= unispec (calibrated) in all groups.
  OURS > UNISPEC64    L4 >= unispec64 in all groups.
  REIMPL SANITY       unispec >= tr pooled over all keys (UniSpec reports beating Token Recycling); a FAIL flags our
                      reimplementation, not UniSpec.
  CALIBRATION         g* reported with the fitted curves.
  FLOOR, EXACT, OFFICIAL EXACT as before.

SPEC_UNI=variants (exp40b, added 2026-11-23 after exp40 failed REIMPL SANITY: unispec 1.78x < tr 2.04x on 4B, tokens per
round 2.15 vs 2.69). Three choices the authors leave open are varied, all at g = 64 (no calibration):
  unispec64 literal (as exp40); us_nonn without the next-next cache; us_r01 r = 0.01; us_glob global best-first over
  path scores instead of top-k per level; us_best = no next-next + r = 0.01 + global. Plus tr and L4.
Pass/fail rules (fixed 2026-11-23 before the exp40b run):
  BEST UNISPEC          per group, the fastest UniSpec variant (an upper bound on our reading of the method).
  OURS > BEST UNISPEC   L4 >= best UniSpec in every group.
  REIMPL SANITY (best)  best UniSpec variant (pooled geomean over keys) >= tr; if FAIL, report UniSpec only as
                        "our reimplementation" with this caveat.
Run: SPEC_MODEL=qwen3-4b|qwen3-1.7b SPEC_SHARD=k/N GOOSE_PATH=... python -u code/exp40_unispec.py [trial]
Analyse: python code/exp40_unispec.py analyze <folders...>
"""
import heapq
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("GOOSE_PATH"):
    sys.path.insert(0, os.environ["GOOSE_PATH"])
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp39_ladder as x39  # noqa: E402

ANALYZE = x39.ANALYZE
if not ANALYZE:
    import exp21_tree as x21  # noqa: E402
    import exp23_fertility_tree as x23  # noqa: E402
    import exp25_war as x25  # noqa: E402
    import exp29_goose as x29  # noqa: E402
    import exp34_bench as x34  # noqa: E402
    import exp37_fair as x37  # noqa: E402
    import exp3_train_draft_head as x3  # noqa: E402
    import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
TRIAL = x39.TRIAL
MODE = os.environ.get("SPEC_UNI", "main")
USV = {"unispec64": {}, "us_nonn": {"nn": False}, "us_r01": {"r": 0.01}, "us_glob": {"mode": "global"},
       "us_best": {"nn": False, "r": 0.01, "mode": "global"}}
VARS = (["goose_off", "tr", "L4", "unispec", "unispec64"] if MODE == "main" else ["tr", "L4"] + list(USV))
K, DEPTH, R = 10, 10, 0.05
GRID = [8, 16, 24, 32, 48, 64, 96, 128, 160]
UC = "HuggingFaceH4/ultrachat_200k"


class UniSpec:
    tree, hidden = True, False

    def __init__(self, V, g=64, k=K, d=DEPTH, r=R, nn=True, mode="level"):
        """nn: next-next cache in the first level; mode "level" = Alg. 1 (top-k per level, threshold r);
        "global" = best-first over path scores (no per-level cap; nodes below r never expanded)."""
        self.k, self.d, self.r, self.g, self.nn, self.mode = k, d, r, g, nn, mode
        self.tok = np.full((V, k), -1, dtype=np.int64)
        self.con = np.zeros((V, k), dtype=np.float32)
        self.adj = self          # the harness calls dr.adj.observe(inp, logits) after every forward pass
        self.C, self.rows, self.kids = None, None, None

    # --- store
    def observe(self, inp, logits):
        p, i = torch.softmax(logits.float(), -1).topk(self.k, -1)
        p, i = p.cpu().numpy(), i.cpu().numpy()
        ids = inp.detach().cpu().numpy() if torch.is_tensor(inp) else np.asarray(inp, dtype=np.int64)
        self.tok[ids], self.con[ids] = i, p
        self.rows = (i, p)       # this pass's top-k per position, for the next-next cache

    def start(self, seq, P, feats, lang=None):
        # after the prefill observe(): the distribution at the last prompt token predicted seq[P]; the token before
        # the first root is the last prompt token
        self.C = (self.rows[0][-1], self.rows[1][-1]) if self.rows is not None else None
        self.kids = None

    # --- tree
    def propose_tree(self, seq, n, thr):
        root = seq[-1]
        first = {}
        for t, c in zip(self.tok[root], self.con[root]):
            if t >= 0:
                first[int(t)] = max(first.get(int(t), 0.0), float(c))
        if self.C is not None and self.nn:
            for t, c in zip(*self.C):
                if t >= 0:
                    first[int(t)] = max(first.get(int(t), 0.0), float(c))
        if self.mode == "global":
            return self.propose_global(first)
        nodes = [(c, (t,)) for t, c in first.items()]                 # (score, path)
        frontier = sorted(nodes, key=lambda z: -z[0])[:self.k]
        frontier = [z for z in frontier if z[0] >= self.r]
        for _ in range(1, self.d):
            level = []
            for s, path in frontier:
                u = path[-1]
                for t, c in zip(self.tok[u], self.con[u]):
                    if t >= 0:
                        level.append((s * float(c), path + (int(t),)))
            if not level:
                break
            nodes += level
            frontier = [z for z in sorted(level, key=lambda z: -z[0])[:self.k] if z[0] >= self.r]
            if not frontier:
                break
        best = {}
        for s, p in nodes:                                            # a path can arise once; keep its score
            if p not in best or s > best[p]:
                best[p] = s
        chosen = sorted(best, key=lambda p: (-best[p], len(p)))[:self.g]
        sel = set(chosen)
        chosen = [p for p in chosen if all(p[:j] in sel for j in range(1, len(p)))]   # ancestors present
        inner = {p[:-1] for p in chosen}
        chains = [list(p) for p in chosen if p not in inner]
        _, _, self.kids = x21.build_trie(chains) if chains else ([], [], None)
        return chains

    def propose_global(self, first):
        heap = [(-c, i, (t,)) for i, (t, c) in enumerate(first.items()) if c >= self.r]
        heapq.heapify(heap)
        chosen, k = [], len(heap)
        while heap and len(chosen) < self.g:
            neg, _, path = heapq.heappop(heap)
            chosen.append(path)
            if len(path) < self.d:
                for t, c in zip(self.tok[path[-1]], self.con[path[-1]]):
                    if t >= 0 and -neg * float(c) >= self.r:
                        k += 1
                        heapq.heappush(heap, (neg * float(c), k, path + (int(t),)))
        inner = {p[:-1] for p in chosen}
        chains = [list(p) for p in chosen if p not in inner]
        _, _, self.kids = x21.build_trie(chains) if chains else ([], [], None)
        return chains

    def commit_tree(self, n, feats, seq, a, path):
        """Next-next cache: top-k of the distribution at the token before the new root = the last accepted node."""
        pos, cur = 0, -1
        for t in path:
            cur = self.kids[cur][t]
            pos = cur + 1
        i, p = self.rows
        self.C = (i[pos], p[pos])


# ------------------------------------------------------------------------------------------------------------ calibration
def calib_prompts():
    if TRIAL:
        return ["Explain why the sky is blue."]
    try:
        from datasets import load_dataset
        d = load_dataset(UC, split="test_sft[:5]")
        return [r["messages"][0]["content"] for r in d]
    except Exception as ex:  # noqa: BLE001
        print("UltraChat unavailable, using Aya English:", ex, flush=True)
        return e.prompts(5)["English"]


def calibrate(model, tok, stop, V, folder):
    path = os.path.join(folder, "calibration.json")
    if os.path.exists(path):
        return json.load(open(path))["g_star"]
    from scipy.optimize import differential_evolution
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, SplineTransformer
    e.NEW_TOKENS = 32 if TRIAL else 128
    P = calib_prompts()
    grid = GRID[:3] if TRIAL else GRID
    pts = []
    for g in grid:
        tt, rr, nn = 0.0, 0, 0
        d = UniSpec(V, g)
        for text in P:
            ids = w.prompt_ids(tok, text)
            dt, resp, rounds = x13.time_one(model, d, ids, stop, 0.0, False, "English")
            tt, rr, nn = tt + dt, rr + len(rounds), nn + len(resp)
        pts.append((g, tt / max(rr, 1), nn / max(rr, 1)))
        print(f"calib g={g}: {1e3 * pts[-1][1]:.1f} ms/round, tau {pts[-1][2]:.2f}", flush=True)
    G = np.array([[p[0]] for p in pts], float)
    ft = make_pipeline(SplineTransformer(n_knots=4, degree=3), LinearRegression()).fit(G, [p[1] for p in pts])
    fa = make_pipeline(PolynomialFeatures(3), LinearRegression()).fit(G, [p[2] for p in pts])
    lo, hi = min(grid), max(grid)
    res = differential_evolution(lambda x: -fa.predict([[x[0]]])[0] / max(ft.predict([[x[0]]])[0], 1e-6),
                                 [(lo, hi)], seed=0)
    g_star = int(round(res.x[0]))
    json.dump({"points": pts, "g_star": g_star, "prompts": len(P)}, open(path, "w"))
    print(f"g* = {g_star}", flush=True)
    return g_star


# ------------------------------------------------------------------------------------------------------------ analysis
def analyze(folders):
    G, tau, S, rows, vs = x39.summary_vars(folders, VARS)
    L = [f"Exp40 UniSpec baseline: folders {folders}", ""]
    pairs = [("L4", b) for b in vs if b.startswith("us") or b.startswith("unispec")] +             ([("unispec", "tr")] if "unispec" in vs and "tr" in vs else [])
    L += x18.table(rows, vs, pairs, "unispec") + [""]
    for g, d in G.items():
        L.append(f"GEOMEAN {g}: " + ", ".join(f"{v} {x:.3f}x" for v, x in d.items()))
    L.append("TOKENS PER ROUND (pooled): " + ", ".join(f"{v} {t:.2f}" for v, t in tau.items()))
    for name, b in (("OURS > UNISPEC", "unispec"), ("OURS > UNISPEC64", "unispec64")):
        if b in vs and "L4" in vs:
            ok = [G[g]["L4"] >= G[g][b] for g in G]
            L.append(f"{name}: L4/{b} {[(g, round(G[g]['L4'] / G[g][b], 3)) for g in G]} -> "
                     f"{'PASS' if ok and all(ok) else 'FAIL'}")
    us = [v for v in vs if v.startswith("us") or v.startswith("unispec")]
    if MODE == "variants" and us and "L4" in vs:
        best = {g: max(us, key=lambda v: G[g][v]) for g in G}
        L.append("BEST UNISPEC per group: " + ", ".join(f"{g} {best[g]} {G[g][best[g]]:.3f}x" for g in G))
        ok = [G[g]["L4"] >= G[g][best[g]] for g in G]
        L.append(f"OURS > BEST UNISPEC: {[(g, round(G[g]['L4'] / G[g][best[g]], 3)) for g in G]} -> "
                 f"{'PASS' if ok and all(ok) else 'FAIL'}")
        keys = [k for k in e.LANGS if all((k, v) in S for v in us + ["tr"])]
        pooled = {v: x39.gm([S[k, v][0] for k in keys]) for v in us + ["tr"]}
        bv = max(us, key=lambda v: pooled[v])
        L.append(f"REIMPL SANITY (best): {bv} {pooled[bv]:.3f}x >= tr {pooled['tr']:.3f}x -> "
                 f"{'PASS' if pooled[bv] >= pooled['tr'] else 'FAIL'}; pooled " + ", ".join(f"{v} {x:.3f}" for v, x in pooled.items()))
    keys = [k for k in e.LANGS if all((k, v) in S for v in ("unispec", "tr"))]
    if keys:
        a, b = x39.gm([S[k, "unispec"][0] for k in keys]), x39.gm([S[k, "tr"][0] for k in keys])
        L.append(f"REIMPL SANITY: unispec {a:.3f}x >= tr {b:.3f}x over {len(keys)} keys -> {'PASS' if a >= b else 'FAIL'}")
    for f in folders:
        p = os.path.join(f, "calibration.json")
        if os.path.exists(p):
            c = json.load(open(p))
            L.append(f"CALIBRATION ({os.path.basename(f)}): g* = {c['g_star']}; points (g, ms/round, tau) "
                     + ", ".join(f"({g}, {1e3 * s:.1f}, {t:.2f})" for g, s, t in c["points"]))
    fl = [f"{k} {v}" for (k, v), sp in S.items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    for name, keep in (("OFFICIAL EXACT", lambda v: v == "goose_off"), ("EXACT (ours + reimpl)", lambda v: v != "goose_off")):
        divs = [d for r in rows for v, d in r.get("div", {}).items() if keep(v) and d[1] is not None]
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"{name}: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
                 f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    text = "\n".join(L)
    print(text)
    return text


# ------------------------------------------------------------------------------------------------------------ main
def main():
    k, nsh = x34.SHARD.split("/")
    folder = os.path.join(e.RES, f"exp40{'b' if MODE != 'main' else ''}_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = x34.load_model()
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    V = model.get_output_embeddings().weight.shape[0]
    dev = model.get_output_embeddings().weight.device
    warm = w.prompt_ids(tok, "Hello")
    e.NEW_TOKENS = 32
    w.plain(model, warm, stop)
    if MODE == "main":
        g_star = calibrate(model, tok, stop, V, folder)
        drafters = {"goose_off": x37.OfficialGooseCfg(tok, model, x39.BUDGET + 1), "tr": x29.TRDraft(x29.Adjacency(V)),
                    "L4": x39.Ladder(*x39.LADDER["L4"], V, dev), "unispec": UniSpec(V, g_star),
                    "unispec64": UniSpec(V, 64)}
    else:
        g_star = 64
        drafters = {"tr": x29.TRDraft(x29.Adjacency(V)), "L4": x39.Ladder(*x39.LADDER["L4"], V, dev),
                    **{v: UniSpec(V, 64, **kw) for v, kw in USV.items()}}
    B, N = x39.prompts(tok)
    allp = x34.shard({**B, **N})
    B = {k_: v for k_, v in allp.items() if k_ in B}
    N = {k_: v for k_, v in allp.items() if k_ in N}
    e.LANGS = {k_: None for k_ in list(B) + list(N)}
    print(f"[exp40] g* {g_star}; variants {VARS}; keys {[(k_, len(v)) for k_, v in allp.items()]} "
          f"({time.time() - t0:.0f}s)", flush=True)
    e.NEW_TOKENS = 32
    ref = w.plain(model, warm, stop)
    for v, d in drafters.items():
        resp, _ = x13.run(model, d, warm, stop, 0.0, False, "English")
        print(f"warm-up {v}: identical to plain {resp == ref}", flush=True)
    sets = lambda key: {v: (v, 0.0, False) for v in VARS}  # noqa: E731
    missing = []
    for ph, P, gen in (("bench", B, 256), ("news", N, 128)):
        if P:
            e.NEW_TOKENS = 32 if TRIAL else gen
            x18.run_phase(model, tok, stop, P, drafters, sets, os.path.join(folder, f"{ph}.jsonl"), ph, missing)
    text = analyze([folder])
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, "exp40_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if ANALYZE:
        analyze(sys.argv[2:])
    else:
        main()
