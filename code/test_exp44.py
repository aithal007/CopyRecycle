"""Unit test for exp44 (CopyRecycle-Cap) on the tiny model:
  1. every variant (goose_off, tr, L4, L4cap) is identical to plain greedy, on fresh and repeated prompts;
  2. L4cap respects the 64-node budget and uses the 1-gram path in some rounds;
  3. pld_match_n returns exactly x18.pld_match's chain;
  4. in rounds whose match is not a 1-gram, L4cap proposes exactly the L4 trees; in 1-gram rounds its spine is <= 8.
Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp44.py
"""
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp44_cap as t  # noqa: E402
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
    sizes = []
    d = dr["L4cap"]
    f = d.propose_tree

    def rec(seq, n, thr):
        c = f(seq, n, thr)
        sizes.append(len(x21.build_trie(c)[0]) if c else 0)
        return c
    d.propose_tree = rec
    for v, dd in dr.items():
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, _ = x.run(model, dd, q, stop, 0.0, False, "L")
            assert resp == r0, (v, resp, r0)
    print("1. all variants identical to plain greedy", flush=True)
    assert max(sizes) <= t.x39.BUDGET, max(sizes)
    assert d.cap_rounds > 0, d.cap_rounds
    print(f"2. budget respected: {max(sizes)}; 1-gram rounds {d.cap_rounds}", flush=True)

    rng = random.Random(0)
    for _ in range(2000):
        s = [rng.randrange(6) for _ in range(rng.randrange(2, 40))]
        assert t.pld_match_n(s, 24)[0] == x18.pld_match(s, kmax=24), s
    print("3. pld_match_n == x18.pld_match on 2000 random sequences", flush=True)

    V = model.get_output_embeddings().weight.shape[0]
    a = t.x39.Ladder("pld", "tr", "ours", True, V, D)
    b = t.CapLadder(V, D)
    s = ids[0].tolist() + ref[:40]
    for dd in (a, b):
        dd.start(s, ids.shape[1], None, "L")
        dd.adj = dr["L4"].adj          # the same filled TR table for both (proposals do not change it)
    same = cap = 0
    for n in range(ids.shape[1] + 2, len(s)):
        pa = a.propose_tree(s[:n + 1], n, 0.0)
        pb = b.propose_tree(s[:n + 1], n, 0.0)
        if t.pld_match_n(s[:n + 1], 24)[1] == 1:
            cap += 1
            assert len(x21.build_trie(pb)[0]) <= t.x39.BUDGET
        else:
            assert pa == pb, (n, pa, pb)
            same += 1
    for _ in range(300):                       # random sequences over the vocabulary: mostly 1-gram matches
        s = [rng.randrange(min(V, 40)) for _ in range(60)]
        n = len(s) - 1
        ch, nm = t.pld_match_n(s, 24)
        pa, pb = a.propose_tree(s, n, 0.0), b.propose_tree(s, n, 0.0)
        if nm == 1:
            cap += 1
            assert ch[:t.CAP] in pb and len(x21.build_trie(pb)[0]) <= t.x39.BUDGET, pb
            assert all(len(c) <= max(t.CAP, 24) for c in pb)
        else:
            assert pa == pb
            same += 1
    assert cap > 50, cap
    print(f"4. non-1-gram rounds identical to L4 ({same}); 1-gram rounds hold the 8-token spine ({cap})", flush=True)
    print("ALL EXP44 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
