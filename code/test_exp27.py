"""Unit tests for exp27: sampling filter, and a statistical exactness test of tree speculative SAMPLING with point-mass
drafts (the output distribution must match plain ancestral sampling; greedy decoding is the negative control).

Run:  python -u code/test_exp27.py
"""
import os
import sys
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp27_sample_family as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


class GreedyOracle:
    """Drafts the next 3 greedy tokens (often equal to the sampled ones) plus a junk chain: exercises acceptance."""
    hidden = False
    tree = True

    def __init__(self, model, stop):
        self.m, self.stop = model, stop

    def start(self, seq, P, feats, lang=None):
        pass

    def propose_tree(self, seq, n, thr):
        """Top-8 next tokens as first-level branches, each followed by its 2-token greedy continuation, plus junk."""
        with torch.no_grad():
            top = self.m(torch.tensor([seq], device=D)).logits[0, -1].topk(8).indices.tolist()
        old = e.NEW_TOKENS
        e.NEW_TOKENS = 2
        chains = [[t1] + w.plain(self.m, torch.tensor([seq + [t1]], device=D), self.stop) for t1 in top]
        e.NEW_TOKENS = old
        return chains + [[(seq[-1] + 1) % 20, 3]]

    def commit_tree(self, n, feats, seq, a, path):
        pass


def tv(a, b):
    na, nb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in set(a) | set(b))


def main():
    p = t.probs_of(torch.tensor([[3.0, 2.8, 1.0, 0.0, -3.0]]))
    assert abs(float(p.sum()) - 1) < 1e-5 and float(p[0, 2]) == 0.0 and float(p[0, 0]) > float(p[0, 1]) > 0, p
    print("sampling filter ok", flush=True)

    model = tiny(0)
    stop = {19}
    ids = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    e.NEW_TOKENS = 4
    N = int(os.environ.get("SPEC_TEST_N", 2000))
    K = 4      # positions; statistics = marginal of the token at each position (few categories, low noise)
    plain, plain2, tree, greedy = ([Counter() for _ in range(K)] for _ in range(4))
    dr = GreedyOracle(model, stop)
    acc = 0
    g0 = w.plain(model, ids, stop)
    for s in range(N):
        a = t.plain_s(model, ids, stop, t.gen_for(s))
        a2 = t.plain_s(model, ids, stop, t.gen_for(2 * 10 ** 6 + s))   # independent plain run = sampling-noise baseline
        b, rounds = t.run_tree_s(model, dr, ids, stop, t.gen_for(10 ** 6 + s))
        acc += sum(x_ for _, x_ in rounds)
        for k in range(K):
            for seq, C in ((a, plain), (a2, plain2), (b, tree), (g0, greedy)):
                if k < len(seq):
                    C[k][seq[k]] += 1
    d = [tv(plain[k], tree[k]) for k in range(K)]
    noise = [tv(plain[k], plain2[k]) for k in range(K)]
    dg = [tv(plain[k], greedy[k]) for k in range(K)]
    print(f"TV per position: plain vs tree {[round(v, 3) for v in d]}; plain vs plain (noise) "
          f"{[round(v, 3) for v in noise]}; plain vs greedy (negative control) {[round(v, 3) for v in dg]}; "
          f"accepted drafts {acc}", flush=True)
    assert acc > N // 2, "drafts were almost never accepted: the test would not exercise the tree path"
    assert all(d[k] <= 2 * noise[k] + 0.02 for k in range(K)), (d, noise)   # within sampling noise
    assert min(dg) > 0.2, dg                                                 # the test detects a wrong distribution
    print("tree speculative sampling matches plain sampling in distribution", flush=True)
    print("ALL EXP27 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
