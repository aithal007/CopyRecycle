"""Unit tests for exp23: copy cap from fertility, PPM n-gram tree, cost gating, calibration, and token-for-token identity
with plain greedy decoding for tree3 / L / LW / LWS (tiny random Qwen3 target in fp32, toy EAGLE-3 head).

Run:  python -u code/test_exp23.py
"""
import json
import os
import random
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp21_tree as t21  # noqa: E402
import exp23_fertility_tree as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp10_tt import toy_head  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


def main():
    ws = {1, 2}
    assert t.copy_cap([1, 5, 6, 2, 7, 8], ws) == 7            # 3 tokens per word -> 6, clipped up to 7
    assert t.copy_cap([1, 5, 6, 7, 8, 9, 10], ws) == 14       # 7 tokens per word -> 14
    assert t.copy_cap([5, 6, 7], ws) == 24                    # no word starts (Japanese/Thai-like) -> max
    assert t.copy_cap([1] + [5] * 40, ws) == 24               # clipped at 24
    print("copy cap ok", flush=True)

    d = tempfile.mkdtemp()
    p = os.path.join(d, "a.jsonl")
    with open(p, "w") as f:
        f.write(json.dumps({"lang": "L", "answer_ids": [1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3, 4]}) + "\n")
    corpus = t.load_corpus(p)
    assert corpus["L"][(1, 2)] == (3, 1, ((3, 3),)), corpus["L"][(1, 2)]
    ng = t.PPMTree(corpus, 8)
    ng.start("L", [9, 9])
    pr = ng.probs([9, 1, 2])
    assert abs(sum(pr.values()) - 1) < 0.5 and max(pr, key=pr.get) == 3, pr
    pr = ng.probs([2, 3])                                     # (2,3) -> 4 x2, 5 x1: 4 most likely, 5 kept
    assert pr[4] > pr[5] > 0, pr
    ch = ng.chains([7, 1, 2], 7)
    assert ch and all(len(c) <= 7 for c in ch) and ch[0][0] == 3, ch
    assert sum(len(c) for c in ch) <= 8 * 2, ch               # budget g = 8 nodes (leaf paths share prefixes)
    ng.start("other", [4, 6, 4, 6, 4])
    assert ng.chains([4, 6, 4], 7)[0][:2] == [6, 4]           # online counts from the prompt work without a corpus
    print("PPM tree ok", flush=True)

    e.NEW_TOKENS = 60
    model = tiny(0)
    stop = {19}
    step, lam, ts = t.calibrate(model, past_len=20, qs=(1, 8), reps=2)
    assert step > 0 and lam >= 0, (step, lam, ts)
    print(f"calibration ok (t_step {step * 1e3:.2f} ms, lambda {lam:.3f})", flush=True)

    head, cfg = toy_head()
    head.__dict__["embed"] = model.get_input_embeddings()
    head = head.float()
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)   # copying the earlier reply is right
    ref = w.plain(model, ids, stop)
    hd = x.HeadDraft(head, head.lm_head.weight.detach(), torch.arange(cfg["draft_vocab_size"], device=D))
    with open(p, "w") as f:
        f.write(json.dumps({"lang": "L", "answer_ids": ref0 + ref0}) + "\n")
    corpus = t.load_corpus(p)
    ng3 = t21.CorpusNgram(p)
    many = set(range(0, 20, 7))                               # few word starts -> long copy cap
    variants = {"tree3": (False, False, False), "L": (True, False, False), "LW": (True, True, False),
                "LWS": (True, True, True)}
    long_seen = False
    for name, (lc, wide, gate) in variants.items():
        for fb in (True, False):
            for lam_ in ((0.0, 50.0) if gate else (0.0,)):
                dr = t.FertTree(hd, corpus, many, lc, wide, gate, fb, step, lam_, ng3=ng3)
                for thr in (0.0, 0.5):
                    for q, r0 in ((ids, ref), (ids0, ref0)):
                        resp, rounds = x.run(model, dr, q, stop, thr, False, "L")
                        assert resp == r0, (name, fb, lam_, thr, resp, r0)
                        long_seen |= lc and any(a > 7 for _, a in rounds)
                if gate and lam_ == 50.0:
                    assert sum(dr.gated.values()) > 0, dr.gated   # expensive tree tokens: sources get gated out
    assert long_seen, "the long copy cap never produced more than 7 accepted tokens in a round"
    for fb in (True, False):                                  # exp23 tree3 == exp21 TreeDraft, round for round
        a = x.run(model, t.FertTree(hd, corpus, many, False, False, False, fb, ng3=ng3), ids, stop, 0.0, False, "L")
        b = x.run(model, t21.TreeDraft(hd, ng3, fb), ids, stop, 0.0, False, "L")
        assert a == b, (a[1], b[1])
    print("tree3 / L / LW / LWS identical to plain for every setting; long copies accepted; gating active", flush=True)
    print("ALL EXP23 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
