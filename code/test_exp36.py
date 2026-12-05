"""Unit test for exp36: ours_cal is identical to plain greedy on the tiny model, stays within its budget, learns
per-language acceptance estimates from verification, and the calibration streams are kept apart per language.

Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp36.py   (or with goose pip-installed)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp31_oursg as x31  # noqa: E402
import exp36_calib as t  # noqa: E402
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
    rows = [{"lang": "L", "answer_ids": ref0 + ref0}]
    for corpus in (rows, []):
        d = t.make_cal(corpus, x25.Vocab(), x29.Adjacency(20))
        sizes, orig = [], d.propose_tree

        def spy(seq, n, thr, orig=orig, sizes=sizes):
            ch = orig(seq, n, thr)
            sizes.append(x31.n_nodes(ch) if ch else 0)
            return ch

        d.propose_tree = spy
        for lang in ("L", "M"):
            for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
                resp, rounds = x.run(model, d, q, stop, 0.0, False, lang)
                assert resp == r0, (lang, resp, r0)
        assert max(sizes) <= d.budget, max(sizes)
        keys = list(d.cal.c)
        assert any(k[0] == "L" for k in keys) and any(k[0] == "M" for k in keys), keys
        assert any(k[1] == "tr" for k in keys) and any(k[1] == "pld" for k in keys), keys
        pld1 = d.cal.p(("L", "pld", 1), t.CHAIN_PRIOR)
        print(f"corpus={bool(corpus)}: identical to plain; max tree {max(sizes)}; {len(keys)} calibration keys; "
              f"P(pld depth 1 accepted | L) = {pld1:.2f}", flush=True)
    assert t.group("SB|writing") == t.group("HumanEval") == t.group("MGSM|en") == "English" and t.group("MGSM|te") == "te"
    print("ALL EXP36 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
