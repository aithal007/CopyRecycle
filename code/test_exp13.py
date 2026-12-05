"""Unit tests for exp13's decoding loop: in fp32, every drafter / threshold / fallback setting must reproduce plain greedy
decoding token for token. Uses a tiny random Qwen3 target (real DynamicCache), a toy EAGLE-3 head, a bigram drafter and a
draft model (the target itself = always accepted, and a different random model = mostly rejected, so the fallback fires).

Run:  python -u code/test_exp13.py
"""
import os
import sys

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp10_tt import toy_head  # noqa: E402

D = x.DEVICE


def tiny(seed):
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=20, hidden_size=16, intermediate_size=32, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=4, max_position_embeddings=512, tie_word_embeddings=False)
    return Qwen3ForCausalLM(cfg).to(D).float().eval()


def main():
    e.NEW_TOKENS = 60
    model, other = tiny(0), tiny(1)
    head, cfg = toy_head()
    head.__dict__["embed"] = model.get_input_embeddings()
    head = head.float()
    ids = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    stop = {19}
    ref = w.plain(model, ids, stop)
    assert len(ref) > 10, ref
    table = {"L": {}}
    for a, b in zip(ref[:-1], ref[1:]):  # a bigram table built from the reference makes many drafts correct
        table["L"].setdefault(a, {})[b] = table["L"].get(a, {}).get(b, 0) + 1
    drafters = {"head": x.HeadDraft(head, head.lm_head.weight.detach(), torch.arange(cfg["draft_vocab_size"], device=D)),
                "ngram": x.NgramDraft(table), "self": x.LMDraft(model), "other": x.LMDraft(other)}
    n = 0
    for name, dr in drafters.items():
        for thr in (0.0, 0.3, 0.9):
            for fb in (False, True):
                resp, rounds = x.run(model, dr, ids, stop, thr, fb, "L")
                assert resp == ref, (name, thr, fb, resp, ref)
                assert sum(a + 1 for _, a in rounds) >= len(resp) - 1, (name, rounds)
                if thr == 0.0 and not fb:
                    assert any(k > 0 for k, _ in rounds), (name, "no drafts at thr 0")
                n += 1
        print(f"{name}: identical to plain in all settings; last rounds {rounds[:8]}", flush=True)
    # the target as its own draft model accepts every draft at thr 0
    _, rounds = x.run(model, drafters["self"], ids, stop, 0.0, False, "L")
    assert all(a == k for k, a in rounds[:-1]), rounds
    # a bad drafter with fallback must spend rounds in plain mode (k == 0)
    _, rounds = x.run(model, drafters["other"], ids, stop, 0.0, True, "L")
    assert any(k == 0 for k, _ in rounds), rounds
    # divergence helper
    assert x.divergence([1, 2, 3], [1, 2, 4], [0.5, 0.5, 0.05], [9, 9, 3]) == [2, 0.05, True]
    print(f"test_exp13: {n} loop settings identical to plain greedy, fallback and full-accept paths exercised -> OK")


if __name__ == "__main__":
    main()
