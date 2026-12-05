"""Unit tests for exp15 (tiny random Qwen3 models, fp32): LoRA wrap + merge is exact, the KD loss is 0 for identical
logits and falls under training, and a merged fine-tuned draft model in the exp13 loop reproduces plain greedy decoding.

Run:  python -u code/test_exp15.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x13  # noqa: E402
import exp15_finetuned_draft_model as x15  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x13.DEVICE


def main():
    e.NEW_TOKENS = 60
    target, dm = tiny(0), tiny(1)
    for p in list(target.parameters()) + list(dm.parameters()):
        p.requires_grad_(False)
    seq = torch.tensor([[1, 5, 7, 3, 9, 2, 4, 4, 8, 11, 6, 2]], device=D)
    z = target(seq).logits[0]
    assert float(x15.kd_loss(z, z)) < 1e-6
    params = x15.add_lora(dm, 4)
    assert len(params) == 2 * 7 * len(dm.model.layers), len(params)
    opt = torch.optim.Adam(params, lr=1e-2)
    first = None
    for _ in range(60):
        loss = x15.kd_loss(dm(seq).logits[0], target(seq).logits[0])
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    last = float(x15.kd_loss(dm(seq).logits[0], target(seq).logits[0]))
    assert last < 0.5 * first, (first, last)
    with torch.no_grad():
        before = dm(seq).logits
        x15.merge(dm)
        after = dm(seq).logits
    assert not any(isinstance(mod, x15.m.LoraLinear) for mod in dm.modules())
    assert float((before - after).abs().max()) < 1e-4, float((before - after).abs().max())
    print(f"LoRA: KD {first:.4f} -> {last:.4f}; merge exact", flush=True)

    ids = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    stop = {19}
    ref = w.plain(target, ids, stop)
    dr = x13.LMDraft(dm.eval())
    for thr in (0.0, 0.5):
        for fb in (False, True):
            resp, rounds = x13.run(target, dr, ids, stop, thr, fb, "L")
            assert resp == ref, (thr, fb)
    _, rounds = x13.run(target, dr, ids, stop, 0.0, False, "L")
    print(f"test_exp15: merged draft model identical to plain greedy; mean accepted {sum(a for _, a in rounds) / len(rounds):.2f} "
          f"per round -> OK")


if __name__ == "__main__":
    main()
