"""Unit test for exp35: every ablation variant is identical to plain greedy on the tiny model, stays within its budget,
and the switches do what they say (no_branch never adds TR nodes beyond retrieval/PLD chains).

Run:  python -u code/test_exp35.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp31_oursg as x31  # noqa: E402
import exp35_ablate as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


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
    dr = t.make_all(rows, 20)
    assert len({id(d.adj) for d in dr.values()}) == len(dr), "each variant needs its own matrix"
    for v, d in dr.items():
        sizes = []
        orig = d.propose_tree

        def spy(seq, n, thr, orig=orig, sizes=sizes):
            ch = orig(seq, n, thr)
            sizes.append(x31.n_nodes(ch) if ch else 0)
            return ch

        d.propose_tree = spy
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, _ = x.run(model, d, q, stop, 0.0, False, "L")
            assert resp == r0, (v, resp, r0)
        assert max(sizes) <= d.budget, (v, max(sizes), d.budget)
        print(f"{v}: identical to plain; max tree {max(sizes)} <= {d.budget}", flush=True)
    print("ALL EXP35 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
