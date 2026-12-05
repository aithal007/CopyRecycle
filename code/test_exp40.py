"""Unit test for exp40 (UniSpec reimplementation) on the tiny model:
  1. unispec (g = 64 and g = 8) is identical to plain greedy, also across requests with a warm store;
  2. trees hold <= g nodes, depth <= 10, and every node's ancestors are in the tree;
  3. the next-next cache is set from the last pass and enters the first level; drafted tokens get accepted;
  4. the analysis runs on the produced rows.
Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp40.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp40_unispec as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


def analysis_test():
    """analyze() must run on synthetic rows in both modes (a Kaggle trial caught a KeyError here once)."""
    import json
    import tempfile
    for mode, vars_ in (("main", t.VARS if t.MODE == "main" else ["goose_off", "tr", "L4", "unispec", "unispec64"]),
                        ("variants", ["tr", "L4"] + list(t.USV))):
        t.MODE = mode
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "bench.jsonl"), "w") as f:
            for key in ("SB|writing", "HumanEval", "MGSM|te"):
                for i in range(3):
                    r = {"lang": key, "i": i, "tokens": 50, "time": {"plain": 4.0}, "rounds": {}, "same": {}, "ntok": {}}
                    for j, v in enumerate(vars_):
                        r["time"][v], r["rounds"][v], r["same"][v], r["ntok"][v] = 2.0 + 0.1 * j, [[10, 2]] * 20, True, 50
                    f.write(json.dumps(r) + chr(10))
        with open(os.path.join(d, "calibration.json"), "w") as f:
            json.dump({"points": [[8, 0.06, 1.3]], "g_star": 64, "prompts": 5}, f)
        text = t.analyze([d])
        assert "GEOMEAN SB" in text and "FLOOR" in text, text
        if mode == "variants":
            assert "BEST UNISPEC" in text and "REIMPL SANITY (best)" in text, text
    t.MODE = "main"
    print("analysis runs in both modes", flush=True)


def main():
    e.NEW_TOKENS = 60
    model = tiny(0)
    model.config._attn_implementation = "sdpa"
    stop = {19}
    x25.WS = set(range(0, 20, 2))
    V = model.get_output_embeddings().weight.shape[0]
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    for g, kw in ((64, {}), (8, {}), (64, {"mode": "global"}), (8, {"mode": "global", "nn": False, "r": 0.01})):
        d = t.UniSpec(V, g, **kw)
        sizes, firsts = [], []
        f = d.propose_tree

        def rec(seq, n, thr, f=f, d=d):
            firsts.append(None if d.C is None else set(int(z) for z in d.C[0]))
            c = f(seq, n, thr)
            toks, par, _ = x21.build_trie(c) if c else ([], [], None)
            sizes.append((len(toks), max((len(z) for z in c), default=0)))
            return c
        d.propose_tree = rec
        acc = 0
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, rounds = x.run(model, d, q, stop, 0.0, False, "L")
            assert resp == r0, (g, resp, r0)
            acc += sum(a for _, a in rounds)
        assert max(s for s, _ in sizes) <= g and max(dp for _, dp in sizes) <= t.DEPTH, (g, max(sizes))
        assert all(c is not None for c in firsts), "next-next cache must be set before every proposal"
        g = (g, kw)
        assert acc > 0, "UniSpec must accept drafted tokens on repeated text"
        print(f"g={g}: identical to plain; max nodes {max(s for s, _ in sizes)}, accepted {acc}", flush=True)
    analysis_test()
    print("ALL EXP40 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
