"""Unit test for exp31: ours_g stays within its node budget, uses TR branches, and is identical to plain greedy.

Run:  python -u code/test_exp31.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp31_oursg as t  # noqa: E402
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
    a = x29.Adjacency(model.get_output_embeddings().weight.shape[0])
    rows = [{"lang": "L", "answer_ids": ref0 + ref0}]
    vocab = x25.Vocab()
    g, nc = t.make(rows, vocab, a), t.make([], vocab, a)
    sizes = []
    orig = g.propose_tree

    def spy(seq, n, thr):
        ch = orig(seq, n, thr)
        sizes.append(t.n_nodes(ch) if ch else 0)
        return ch

    g.propose_tree = spy
    for dr in (g, nc):
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, rounds = x.run(model, dr, q, stop, 0.0, False, "L")
            assert resp == r0, (resp, r0)
        assert sum(acc for _, acc in rounds) > 0
    assert sizes and max(sizes) <= t.BUDGET, max(sizes)   # 20 + 20 retrieval + 24 spine, branches only fill the rest
    print("ours_g identical to plain greedy; tree size max", max(sizes), flush=True)
    print("ALL EXP31 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
