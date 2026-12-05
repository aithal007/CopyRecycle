"""CPU unit test for exp11 (toy EAGLE-3 head): LoRA starts as the identity, trains, leaves published rows and body weights alone."""
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp11_lora_margin as m  # noqa: E402
import exp10_train_time_test as x  # noqa: E402
from test_exp10_tt import toy_head  # noqa: E402


def setup():
    head, cfg = toy_head()
    n, P = 14, 5
    full = torch.randint(0, cfg["vocab_size"], (n,), device=x.DEVICE)
    feats = torch.randn(1, n, cfg["target_hidden_size"] * 3, device=x.DEVICE)
    tlog = torch.randn(n - P, cfg["vocab_size"], device=x.DEVICE)
    return head, cfg, full, feats, tlog, n, P


def test_lora_identity_and_training():
    head, cfg, full, feats, tlog, n, P = setup()
    twin = copy.deepcopy(head)
    twin.__dict__["embed"] = head.__dict__["embed"]
    ids = torch.arange(16)
    v = m.V11(head, ids, "lora", lora=True, margin=True, lora_head=twin)
    base_out, _ = m.head_part(head, feats, full)
    lora_out, cache = m.head_part(v.head, feats, full)
    assert torch.allclose(base_out, lora_out, atol=1e-5), "LoRA must start as the identity (B = 0)"
    assert len(v.lora_params) == 2 * 7  # q,k,v,o + gate,up,down
    before = {k: p.detach().clone() for k, p in v.head.named_parameters() if not (k.endswith(".A") or k.endswith(".B"))}
    W0 = v.W.detach().clone()
    starts = x.choose_starts(P, n)
    for _ in range(3):
        m.train_doc(v, None, feats, tlog, full, P, n, starts)
    assert all(torch.isfinite(torch.tensor(r)) for r in v.run)
    assert any(float(p.detach().abs().sum()) > 0 for p in v.lora_params[1::2]), "LoRA B must have moved"
    for k, p in v.head.named_parameters():
        if k in before:
            assert torch.equal(before[k], p.detach()), f"base weight {k} changed"
    assert torch.equal(v.W.detach()[v.frozen], W0[v.frozen]), "published rows changed"
    lora_out2, _ = m.head_part(v.head, feats, full)
    assert not torch.allclose(base_out, lora_out2, atol=1e-6), "LoRA training changed nothing"


def test_margin_and_shared_path():
    head, cfg, full, feats, tlog, n, P = setup()
    v = m.V11(head, torch.arange(16), "tt_m", margin=True)
    lg = torch.zeros(16, device=x.DEVICE)
    t = torch.zeros(cfg["vocab_size"], device=x.DEVICE)
    t[5] = 3.0
    lg[5], lg[2] = 0.2, 0.9
    assert abs(float(v.margin_one(lg, t)) - (m.MARGIN - (0.2 - 0.9))) < 1e-6
    lg[5] = 5.0
    assert float(v.margin_one(lg, t)) == 0.0
    shared = m.head_part(head, feats, full)
    m.train_doc(v, shared, feats, tlog, full, P, n, x.choose_starts(P, n))
    assert len(v.run) == 1 and torch.isfinite(torch.tensor(v.run[0]))


if __name__ == "__main__":
    test_lora_identity_and_training()
    test_margin_and_shared_path()
    print("exp11 unit test: PASS")
