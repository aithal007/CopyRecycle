"""Unit test for exp48 on the tiny model:
  1. run_tagged with the Tagged drafter reproduces plain greedy decoding;
  2. every round records a match length in 0..3 and one source letter (C/R/M) per accepted draft token;
  3. the credit rule: spine first, then retrieval, then recycled.
Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp48.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp48_sources as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


def main():
    assert t.credit([5, 6, 7], [5, 6, 9], [[5, 6, 7, 8]]) == "CCR"
    assert t.credit([5, 6], [4], [[1]]) == "MM"
    assert t.credit([], [1], []) == ""
    print("3. credit rule ok", flush=True)
    e.NEW_TOKENS = 60
    model = tiny(0)
    model.config._attn_implementation = "sdpa"
    model.config.vocab_size = model.get_output_embeddings().weight.shape[0]
    stop = {19}
    x25.WS = set(range(0, 20, 2))
    V = model.get_output_embeddings().weight.shape[0]
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    dr = t.Tagged(V, D)
    n_src = 0
    for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
        reply, rounds = t.run_tagged(model, dr, q, stop)
        assert reply == list(r0), (reply, r0)
        for nm, src in rounds:
            assert nm in (0, 1, 2, 3) and set(src) <= set("CRM"), (nm, src)
            n_src += len(src)
        assert sum(len(s) + 1 for _, s in rounds) >= len(reply), (rounds, len(reply))
    assert n_src > 0
    print(f"1-2. tagged decode identical to plain greedy; {n_src} accepted draft tokens credited", flush=True)
    print("ALL EXP48 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
