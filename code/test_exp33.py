"""Unit test for exp33: the official goose.decode, called through our harness (x13.run), gives the same output as plain
greedy on the tiny model, with fresh and with kept adjacency tables; ours_g likewise.

Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp33.py   (or with goose pip-installed)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp33_official_goose as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


class Tok:
    """goose.decode only reads the tokenizer for eos when eos_token_id is not given."""
    eos_token_id = 19


def main():
    e.NEW_TOKENS = 60
    model = tiny(0)
    model.config._attn_implementation = "sdpa"
    stop = {19}
    x25.WS = set(range(0, 20, 2))
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    rows = [{"lang": "L", "answer_ids": ref0 + ref0}]
    t.MODE = "qwen"
    dr = t.drafters_for(Tok(), model, rows)
    for v, d in dr.items():
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, rounds = x.run(model, d, q, stop, 0.0, False, "L")
            assert resp == r0, (v, resp, r0)
            assert rounds and all(len(r) == 2 for r in rounds), v
    assert dr["goose_off_keep"].table.n_unigram_entries > 0, "kept table must fill"
    assert dr["goose_off"].table is None
    print("official goose (fresh, kept) and ours identical to plain greedy through x13.run", flush=True)
    print("ALL EXP33 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
