"""Unit test for exp30: the device-aware keep_positions keeps every tree drafter identical to plain greedy.

Run:  python -u code/test_exp30.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp30_scale as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


def main():
    import exp21_tree as x21
    assert x21.keep_positions is t.keep_positions
    e.NEW_TOKENS = 60
    model = tiny(0)
    stop = {19}
    x25.WS = set(range(0, 20, 2))
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    a = x29.Adjacency(model.get_output_embeddings().weight.shape[0])
    vocab = x25.Vocab()
    for name, dr in {"goose": x29.GooseDraft(a), "ours8": t.ours(8, vocab), "ours128": t.ours(128, vocab)}.items():
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, rounds = x.run(model, dr, q, stop, 0.0, False, "L")
            assert resp == r0, (name, resp, r0)
    print("ALL EXP30 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
