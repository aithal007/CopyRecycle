"""Unit tests for exp22's UniSpec-style n-gram tree: budget, first-level width, and token-for-token identity with plain
greedy decoding (tiny random Qwen3 target in fp32).

Run:  python -u code/test_exp22.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp22_compare as p  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


def main():
    seq = [1, 2, 3, 1, 2, 4, 1, 2, 3, 1, 2, 5, 1, 2]
    for g in p.GS:
        nt = p.NgramTree(g)
        nt.start(seq, 4, None)
        chains = nt.propose_tree(seq, len(seq) - 1, 0.0)
        toks, par, _ = p.x21.build_trie(chains)
        assert 0 < len(toks) <= g, (g, chains)
        assert all(len(c) <= p.KMAX for c in chains)
    nt = p.NgramTree(16)
    nt.start(seq, 4, None)
    first = {c[0] for c in nt.propose_tree(seq, len(seq) - 1, 0.0)}
    assert first == {3, 4, 5}, first          # contexts (1,2) -> 3, 4, 5: first level keeps the top 3
    print("n-gram tree budget / width ok", flush=True)

    e.NEW_TOKENS = 60
    model = tiny(0)
    stop = {19}
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:30]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    for g in p.GS:
        for q, r0 in ((ids, ref), (ids0, ref0)):
            resp, rounds = x.run(model, p.NgramTree(g), q, stop, 0.0, False, "L")
            assert resp == r0, (g, resp, r0)
        _, rounds = x.run(model, p.NgramTree(g), ids, stop, 0.0, False, "L")
        assert sum(a for _, a in rounds) > 0, (g, rounds)
    print("n-gram tree: identical to plain for every budget", flush=True)
    print("ALL EXP22 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
