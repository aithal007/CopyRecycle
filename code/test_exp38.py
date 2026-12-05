"""Unit test for exp38: ours_h (lang and bench variants) and the official-SSSD wrapper (stand-in module, as test_exp37)
are identical to plain greedy, ours_h stays within 64 nodes and keeps every retrieved chain whole when they fit.

Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp38.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_exp37  # noqa: E402,F401  (installs the stand-in sssd_speculator module)
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp31_oursg as x31  # noqa: E402
import exp38_hybrid as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


class Tok:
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
    for mode in ("lang", "bench"):
        t.MODE = mode
        t.VARS = {"lang": ["ours_g", "ours_h", "ours_h_nc", "sssd_off"], "bench": ["tr", "ours_g_nc", "ours_cal_nc", "ours_h_nc"]}[mode]
        dr = t.drafters_for(Tok(), model, rows)
        assert set(dr) == set(t.VARS), (set(dr), t.VARS)
        for v, d in dr.items():
            for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
                resp, _ = x.run(model, d, q, stop, 0.0, False, "L")
                assert resp == r0, (mode, v, resp, r0)
        print(f"{mode}: all variants identical to plain greedy", flush=True)
    h = t.make_h(rows, x25.Vocab(), x29.Adjacency(20))
    seen = []
    orig = h.propose_tree

    def spy(seq, n, thr):
        ch = orig(seq, n, thr)
        spine = x18.pld_match(seq, kmax=h.spine)
        if spine and len(spine) < h.budget:
            paths = {tuple(c[:i]) for c in ch for i in range(1, len(c) + 1)}
            assert tuple(spine) in paths, "the PLD spine must be kept whole"
        seen.append(x31.n_nodes(ch) if ch else 0)
        return ch

    h.propose_tree = spy
    for q in (ids, ids0, ids):
        x.run(model, h, q, stop, 0.0, False, "L")
    assert seen and max(seen) <= 64, max(seen)
    print("ours_h keeps the spine whole; max tree", max(seen), flush=True)
    print("ALL EXP38 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
