"""Unit tests for exp14: the head + bigram hybrid drafter must reproduce plain greedy decoding token for token (fp32, tiny
random Qwen3 target), the bigram must actually draft when the head declines, and the answer-reuse / ratio helpers work.

Run:  python -u code/test_exp14.py
"""
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp10_tt import toy_head  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x13.DEVICE


def main():
    e.NEW_TOKENS = 60
    model = tiny(0)
    head, cfg = toy_head()
    head.__dict__["embed"] = model.get_input_embeddings()
    head = head.float()
    ids = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    stop = {19}
    ref = w.plain(model, ids, stop)
    assert len(ref) > 10, ref
    table = {"L": {}}
    for a, b in zip(ref[:-1], ref[1:]):
        table["L"].setdefault(a, {})[b] = table["L"].get(a, {}).get(b, 0) + 1
    hd = x13.HeadDraft(head, head.lm_head.weight.detach(), torch.arange(cfg["draft_vocab_size"], device=D))
    hy = x14.HybridDraft(hd, x13.NgramDraft(table), nthr=0.0)
    n = 0
    for thr in (0.0, 0.3, 0.9, 1.01):
        for fb in (False, True):
            resp, rounds = x13.run(model, hy, ids, stop, thr, fb, "L")
            assert resp == ref, (thr, fb, resp, ref)
            n += 1
    # thr > 1: the head never drafts, so every draft comes from the bigram table (built from ref -> mostly accepted)
    _, rounds = x13.run(model, hy, ids, stop, 1.01, False, "L")
    assert any(k > 0 for k, _ in rounds) and sum(a for _, a in rounds) > 0, rounds
    # thr 0: the head always drafts, so the hybrid equals the head drafter exactly
    assert x13.run(model, hy, ids, stop, 0.0, False, "L")[1] == x13.run(model, hd, ids, stop, 0.0, False, "L")[1]
    print(f"hybrid: identical to plain in {n} settings; bigram drafts when the head declines", flush=True)

    with tempfile.TemporaryDirectory() as d:
        old = os.path.join(d, "old.jsonl")
        with open(old, "w", encoding="utf-8") as f:
            for r in ({"lang": "Hindi", "i": 7, "user": "u1", "prompt_ids": [1], "answer_ids": [2]},
                      {"lang": "Tamil", "i": 3, "user": "u2", "prompt_ids": [3], "answer_ids": [4]}):
                f.write(json.dumps(r) + "\n")
        dst = os.path.join(d, "new.jsonl")
        flat = [("Hindi", 0, "u1", None), ("Hindi", 1, "zz", None), ("Tamil", 0, "u1", None), ("Tamil", 5, "u2", None)]
        assert x14.seed_answers(dst, flat, old) == 2
        got = {(r["lang"], r["i"]): r["user"] for r in map(json.loads, open(dst, encoding="utf-8"))}
        assert got == {("Hindi", 0): "u1", ("Tamil", 5): "u2"}, got
        assert x14.seed_answers(dst, flat, old) == 0  # never overwrites an existing answers file
    print("seed_answers: re-indexes matching (language, prompt) pairs only", flush=True)

    rs = [{"time": {"a": 1.0, "b": 2.0}, "ntok": {"a": 10, "b": 10}} for _ in range(5)]
    r, lo, hi = x14.ratio_ci(rs, "a", "b", B=50)
    assert abs(r - 2.0) < 1e-9 and abs(lo - 2.0) < 1e-9 and abs(hi - 2.0) < 1e-9, (r, lo, hi)
    print("test_exp14: hybrid exactness, bigram path, answer reuse, ratio -> OK")


if __name__ == "__main__":
    main()
