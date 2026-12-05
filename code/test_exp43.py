"""Unit test for exp43 (CCR A/B) on the tiny model:
  1. every variant (goose_off, tr, L4, L4ccr) is identical to plain greedy, on fresh and repeated prompts;
  2. L4ccr respects the 64-node budget;
  3. CCR keys line up with the verified contexts: after decoding, for every position i of the final sequence whose
     3-token context was seen, the stored row's top-1 equals the greedy next token seq[i+1] (the row was produced by
     the target at exactly that context, so its argmax is the greedy choice);
  4. with an empty CCR store L4ccr proposes exactly the L4 trees (same code path otherwise).
Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp43.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp43_ccr as t  # noqa: E402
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

    sizes, chk = [], [0, 0]
    d = dr["L4ccr"]
    f, g = d.propose_tree, d.commit_tree

    def rec(seq, n, thr):
        c = f(seq, n, thr)
        sizes.append(len(x21.build_trie(c)[0]) if c else 0)
        return c

    def com(n, feats, seq, a, path):
        out = g(n, feats, seq, a, path)
        # right after this round's verify pass and commit: the rows stored for the contexts ending at seq[n..n+a-1] were
        # produced by the target at exactly those contexts, so their top-1 is the greedy next token (a key that repeats
        # inside the accepted path keeps its latest row, so repeated keys are skipped)
        ks = [d.adj.key(seq[i - t.CTX + 1:i + 1]) for i in range(n, n + a + 1) if i >= t.CTX - 1]
        for i in range(n, n + a + 1):
            k = d.adj.key(seq[i - t.CTX + 1:i + 1]) if i >= t.CTX - 1 else None
            if i + 1 < len(seq) and k is not None and ks.count(k) == 1:
                r = d.adj.C.get(k)
                chk[0] += 1
                chk[1] += r is None or int(r[0]) != seq[i + 1]
        return out
    d.propose_tree, d.commit_tree = rec, com
    for v, dd in dr.items():
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, _ = x.run(model, dd, q, stop, 0.0, False, "L")
            assert resp == r0, (v, resp, r0)
    print("1. all variants identical to plain greedy", flush=True)
    assert max(sizes) <= t.x39.BUDGET, max(sizes)
    print("2. budget respected:", max(sizes), flush=True)
    assert chk[0] > 20 and chk[1] == 0, chk
    print(f"3. CCR rows aligned: {chk[0]} verified contexts checked, 0 wrong", flush=True)

    V = model.get_output_embeddings().weight.shape[0]
    a = t.x39.Ladder("pld", "tr", "ours", True, V, D)
    b = t.CCRLadder(V, D)
    s = ids[0].tolist() + ref[:30]
    for dd in (a, b):
        dd.start(s, ids.shape[1], None, "L")
    for n in range(ids.shape[1] + 2, len(s)):
        pa = a.propose_tree(s[:n + 1], n, 0.0)
        pb = b.propose_tree(s[:n + 1], n, 0.0)
        assert pa == pb, (n, pa, pb)
    print("4. empty store: L4ccr trees == L4 trees", flush=True)
    print("ALL EXP43 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
