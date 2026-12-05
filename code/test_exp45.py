"""Unit test for exp45 on the tiny model:
  1. every variant (tr, L4cap, L4cap2, L4cap128), wrapped in Timed, is identical to plain greedy;
  2. budgets respected (64, 64, 64, 128) and the Timed wrapper counts rounds and time;
  3. L4cap2 proposes exactly the L4 trees in rounds whose match length is 3 or 0, and exactly the L4cap trees
     in 1-gram rounds; in 2-gram rounds it holds the 8-token spine.
Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp45.py
"""
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp45_trheavy as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE
x44, x39 = t.x44, t.x39


class Tok:
    eos_token_id = 19


def main():
    e.NEW_TOKENS = 60
    model = tiny(0)
    model.config._attn_implementation = "sdpa"
    model.config.vocab_size = model.get_output_embeddings().weight.shape[0]
    stop = {19}
    x25.WS = set(range(0, 20, 2))
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    raw = t.drafters_for(Tok(), model, t.ALL_VARS)
    dr = {v: t.Timed(d) for v, d in raw.items()}
    assert list(dr) == t.ALL_VARS
    sizes = {v: [] for v in dr}
    for v, d in dr.items():
        f = d._d.propose_tree

        def rec(seq, n, thr, f=f, v=v):
            c = f(seq, n, thr)
            sizes[v].append(len(x21.build_trie(c)[0]) if c else 0)
            return c
        d._d.propose_tree = rec
    for v, dd in dr.items():
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, _ = x.run(model, dd, q, stop, 0.0, False, "L")
            assert resp == r0, (v, resp, r0)
    print("1. all variants identical to plain greedy", flush=True)
    lim = {"tr": 64, "L4cap": 64, "L4cap2": 64, "L4cap128": 128}
    for v in dr:
        assert sizes[v] and max(sizes[v]) <= lim[v], (v, max(sizes[v]))
        assert dr[v].rounds > 0 and dr[v].t_prop > 0, v
    print("2. budgets " + ", ".join(f"{v} {max(sizes[v])}" for v in dr) + "; timing rounds " +
          ", ".join(f"{v} {dr[v].rounds}" for v in dr), flush=True)

    V = model.get_output_embeddings().weight.shape[0]
    a = x39.Ladder("pld", "tr", "ours", True, V, D)
    c1 = x44.CapLadder(V, D)
    c2 = t.CapLadderN(V, D, nmax=2)
    s = ids[0].tolist() + ref[:40]
    for dd in (a, c1, c2):
        dd.start(s, ids.shape[1], None, "L")
        dd.adj = raw["L4cap"].adj
    rng = random.Random(0)
    seqs = [s[:n + 1] for n in range(ids.shape[1] + 2, len(s))] + \
           [[rng.randrange(min(V, 12)) for _ in range(60)] for _ in range(400)]
    cnt = {0: 0, 1: 0, 2: 0, 3: 0}
    for q in seqs:
        n = len(q) - 1
        ch, nm = x44.pld_match_n(q, 24)
        p2 = c2.propose_tree(q, n, 0.0)
        cnt[nm] += 1
        if nm in (0, 3):
            assert p2 == a.propose_tree(q, n, 0.0), (nm, q)
        elif nm == 1:
            assert p2 == c1.propose_tree(q, n, 0.0), q
        else:
            assert ch[:x44.CAP] in p2 and len(x21.build_trie(p2)[0]) <= 64, p2
    assert cnt[2] > 20 and cnt[1] > 5 and cnt[3] > 5, cnt
    print(f"3. L4cap2 == L4 on 0/3-gram rounds, == L4cap on 1-gram rounds, 8-token spine on 2-gram rounds {cnt}",
          flush=True)
    print("ALL EXP45 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
