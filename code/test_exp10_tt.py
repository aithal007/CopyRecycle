"""CPU unit test for exp10's training-time-test unroll and diagnostics (toy EAGLE-3 head, no target model).

Run: python -m pytest -q code/test_exp10_tt.py   (or python code/test_exp10_tt.py)
"""
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp10_train_time_test as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402

torch.manual_seed(0)


def toy_head():
    cfg = {"hidden_size": 16, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
           "intermediate_size": 32, "target_hidden_size": 16, "draft_vocab_size": 12, "vocab_size": 20,
           "rms_norm_eps": 1e-6, "rope_theta": 10000.0}
    embed = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"]).to(x.DEVICE)
    head = e.Eagle3Head(cfg, embed).to(x.DEVICE).eval()
    with torch.no_grad():
        head.d2t.zero_()  # delta array: published target id = draft index + d2t[index]
        head.t2d.zero_()
        head.t2d[: cfg["draft_vocab_size"]] = True
    return head, cfg


def test_tt_indices():
    head, cfg = toy_head()
    n, P = 12, 5
    full = torch.randint(0, cfg["vocab_size"], (n,), device=x.DEVICE)
    feats = torch.randn(1, n, cfg["target_hidden_size"] * 3, device=x.DEVICE)
    out_tf, cache = head.step(feats[:, : n - 1], full[None, 1:], torch.arange(n - 1, device=x.DEVICE))
    tlog = torch.randn(n - P, cfg["vocab_size"], device=x.DEVICE)

    # out_tf[j] predicts token j+2; the last valid state is therefore n-3.
    starts = x.choose_starts(P, n)
    assert int(starts[0]) == P - 1, starts
    assert int(starts[-1]) == n - 3, starts
    assert int(x.diag_one_step(x.Variant(head, torch.arange(16), "d"), out_tf, tlog, full, P, n)["n"]) == n - P - 1

    v = x.Variant(head, torch.arange(16), "spy")
    targets = []
    orig = v.ce_one
    v.ce_one = lambda logits, target_logits: (targets.append(int(target_logits.argmax())), orig(logits, target_logits))[1]
    x.train_doc(v, out_tf, cache, tlog, full, P, n, starts, "tt")

    expected = []
    for j in starts.tolist():
        for k in range(1, x.TT_DEPTH + 1):
            if j + k + 1 >= n:
                break
            expected.append(int(tlog[j + k - P].argmax()))  # step k's target is the target distribution at position j+k
    assert targets == expected, (targets, expected)
    assert torch.isfinite(torch.tensor(v.run[0]))


def test_diagnostics_and_frozen_rows():
    head, cfg = toy_head()
    n, P = 16, 6
    full = torch.randint(0, cfg["vocab_size"], (n,), device=x.DEVICE)
    feats = torch.randn(1, n, cfg["target_hidden_size"] * 3, device=x.DEVICE)
    out_tf, cache = head.step(feats[:, : n - 1], full[None, 1:], torch.arange(n - 1, device=x.DEVICE))
    tlog = torch.randn(n - P, cfg["vocab_size"], device=x.DEVICE)

    ids = torch.arange(16)  # 12 published + 4 new rows
    v = x.Variant(head, ids, "tt")
    W0 = v.W.detach().clone()
    starts = x.choose_starts(P, n)
    x.train_doc(v, out_tf, cache, tlog, full, P, n, starts, "tt")

    # Published rows must not move; new rows must.
    assert float((v.W.detach()[v.frozen] - W0[v.frozen]).abs().max()) < 1e-7
    assert float((v.W.detach()[~v.frozen] - W0[~v.frozen]).abs().max()) > 0

    forced = x.forced_chain(v, out_tf, cache, tlog, full, P, n)
    assert forced[1]["n"] == len(starts)
    assert forced[1]["support"] >= 0 and forced[1]["acc"] >= 0
    # k=3 is countable whenever a start j has j+3+1 < n.
    assert forced[3]["n"] > 0
    diag = x.diag_one_step(v, out_tf, tlog, full, P, n)
    assert 0 <= diag["support"] <= 1 and 0 <= diag["acc"] <= 1 and 0 <= diag["cond"] <= 1

    rounds, steps = x.replay(v, full, P, n, out_tf, cache, tlog)
    assert len(rounds) > 0
    # Every replay step is a real position: no acceptance past the sequence end.
    assert all(s["k"] <= e.DEPTH for s in steps)
    assert sum(a + 1 for a, _ in rounds) <= n - P


if __name__ == "__main__":
    test_tt_indices()
    test_diagnostics_and_frozen_rows()
    print("exp10 TT unit test: PASS")
