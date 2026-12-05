"""Unit test for exp39 (Goose -> ours ladder) on the tiny model:
  1. every variant (official goose_off, tr, L0-L4, leave-one-out) is identical to plain greedy;
  2. L4 proposes exactly the trees of exp31's ours_g_nc (x31.make([], ...)) on the same sequences;
  3. the official parts are really in use: L0 drafts with the official table (bigram tier filled) and the official
     builder (tree spine recorded), and drafted tokens are accepted on a repeated prompt;
  4. the tree budget is respected (<= 64 drafted nodes).
Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp39.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp31_oursg as x31  # noqa: E402
import exp39_ladder as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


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
    dr = t.drafters_for(Tok(), model)
    assert list(dr) == t.VARS, (list(dr), t.VARS)

    # 4. budget, via a wrapper that records the size of each proposed tree
    sizes = {}
    for v, d in dr.items():
        if hasattr(d, "propose_tree") and isinstance(d, t.Ladder):
            f = d.propose_tree

            def rec(seq, n, thr, f=f, v=v):
                c = f(seq, n, thr)
                sizes.setdefault(v, []).append(len(x21.build_trie(c)[0]) if c else 0)
                return c
            d.propose_tree = rec
    for v, d in dr.items():
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, rounds = x.run(model, d, q, stop, 0.0, False, "L")
            assert resp == r0, (v, resp, r0)
    print("1. all variants identical to plain greedy", flush=True)
    # the official builder may add one node on a saturated spine (documented in goose.config); ours never exceeds
    assert all(max(s) <= t.BUDGET + (t.LADDER[v][2] == "goose") for v, s in sizes.items()), \
        {v: max(s) for v, s in sizes.items()}
    print("4. budget respected:", {v: max(s) for v, s in sizes.items()}, flush=True)

    # 2. L4 == exp31 ours_g_nc, proposal by proposal (fresh drafters, identical histories)
    V = model.get_output_embeddings().weight.shape[0]
    a = t.Ladder("pld", "tr", "ours", True, V, D)
    b = x31.make([], x25.Vocab(), x29.Adjacency(V))
    trees = {}
    for name, d in (("L4", a), ("ours_g_nc", b)):
        got = []
        f = d.propose_tree

        def rec(seq, n, thr, f=f, got=got):
            c = f(seq, n, thr)
            got.append([list(z) for z in c])
            return c
        d.propose_tree = rec
        for q in (ids, ids0, ids):
            x.run(model, d, q, stop, 0.0, False, "L")
        trees[name] = got
    assert trees["L4"] == trees["ours_g_nc"], "L4 must reproduce ours_g_nc"
    print(f"2. L4 reproduces ours_g_nc ({len(trees['L4'])} rounds)", flush=True)

    # 3. official parts in use
    l0 = dr["L0"]
    assert isinstance(l0.adj, t.GooseTable) and l0.adj.T.n_bigram_entries > 0, "official bigram tier unused"
    acc = sum(k for _, k in x.run(model, l0, ids, stop, 0.0, False, "L")[1])
    assert acc > 0, "L0 must accept drafted tokens on a repeated prompt"
    got = []
    f0 = l0.propose_tree

    def rec0(seq, n, thr):
        c = f0(seq, n, thr)
        got.append(list(l0.spine_drafted))
        return c
    l0.propose_tree = rec0
    x.run(model, l0, ids, stop, 0.0, False, "L")
    assert any(got), "official builder never laid out a spine"
    print(f"3. L0 uses the official table ({l0.adj.T.n_bigram_entries} bigram entries) and builder; accepted {acc}",
          flush=True)
    print("ALL EXP39 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
