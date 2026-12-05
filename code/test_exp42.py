"""Unit test for exp42 on the tiny model: the trace loop is plain greedy decoding (same output as w.plain), and the
saved top-8 rows line up: out_top[i][0] == out_ids[i], prompt_top[j][0] is the prefill argmax after prompt token j.
Run: python -u code/test_exp42.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp42_trace as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402


def main():
    e.NEW_TOKENS = 40
    model = tiny(0)
    stop = {19}
    ids = torch.tensor([[1, 5, 7, 3, 9, 2, 4, 6]], device=x.DEVICE)
    ref = w.plain(model, ids, stop)
    out, ptop, otop, gap = t.trace(model, ids, stop, 40)
    assert out == ref, (out, ref)
    assert len(otop) == len(out) and all(otop[i][0] == out[i] for i in range(len(out)))
    assert len(ptop) == ids.shape[1] - 1 and all(len(r) == t.TOPK for r in ptop)
    lg = model(ids).logits[0]
    assert all(int(lg[j].argmax()) == ptop[j][0] for j in range(len(ptop)))
    assert all(g >= 0 for g in gap)
    print("ALL EXP42 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
