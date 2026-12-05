"""Unit tests for exp32: separate / shared TR matrices (TeeAdj), greedy exactness of every fair-mode variant, and
speculative sampling with logit observation (Obs proxy) keeps the plain sampling distribution.

Run:  python -u code/test_exp32.py
"""
import os
import sys
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp32_confirm as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE
x27 = t.x27


def tv(a, b):
    na, nb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in set(a) | set(b))


def main():
    e.NEW_TOKENS = 60
    model = tiny(0)
    stop = {19}
    x25.WS = set(range(0, 20, 2))
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    rows = [{"lang": "L", "answer_ids": ref0 + ref0}]

    # fair mode: every variant identical to plain greedy; own matrices differ, shared matrix gets every write
    t.MODE = "fair"
    dr = t.drafters_for(model, rows)
    sh = dr["goose_sh"].adj
    own = {v: (d.adj.own if isinstance(d.adj, t.TeeAdj) else d.adj) for v, d in dr.items() if hasattr(d, "adj")}
    assert len({id(a) for a in own.values()}) == len(own), "matrices must be separate objects"
    assert dr["ours_g"].adj.extra is sh and dr["ours_g_nc"].adj.extra is sh
    for v, d in dr.items():
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, _ = x.run(model, d, q, stop, 0.0, False, "L")
            assert resp == r0, (v, resp, r0)
    filled = lambda a: int((a.M[:, 0] >= 0).sum())  # noqa: E731
    assert filled(own["goose"]) > 0 and filled(own["ours_g"]) > 0 and filled(sh) >= filled(own["ours_g"])
    print("fair variants identical to plain greedy; matrices separate; shared matrix filled", flush=True)

    # sampling: Obs fills the matrix and the output distribution matches plain sampling
    t.MODE = "sample"
    e.NEW_TOKENS = 4
    N = int(os.environ.get("SPEC_TEST_N", 600))
    K = 4
    plain, plain2, tree = ([Counter() for _ in range(K)] for _ in range(3))
    d = t.drafters_for(model, rows)["ours_g"]
    for s in range(N):
        a = x27.plain_s(model, ids0, stop, x27.gen_for(s))
        a2 = x27.plain_s(model, ids0, stop, x27.gen_for(2 * 10 ** 6 + s))
        b, _ = x27.run_tree_s(model, d, ids0, stop, x27.gen_for(10 ** 6 + s))
        for k in range(K):
            for seq, C in ((a, plain), (a2, plain2), (b, tree)):
                if k < len(seq):
                    C[k][seq[k]] += 1
    assert filled(d.adj) > 0, "Obs must write logits into the matrix"
    dd = [tv(plain[k], tree[k]) for k in range(K)]
    noise = [tv(plain[k], plain2[k]) for k in range(K)]
    print("TV plain vs ours_g sampling", [round(v, 3) for v in dd], "noise", [round(v, 3) for v in noise], flush=True)
    assert max(dd) <= max(noise) + 0.08, (dd, noise)
    print("ALL EXP32 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
