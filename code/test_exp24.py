"""Unit tests for exp24: suffix matching, SSSD- / SuffixDecoding-style drafters, UniSpec + corpus, frequency-scored tree,
no-head and fixed-gate variants; every drafter must give output identical to plain greedy (tiny random Qwen3 target).

Run:  python -u code/test_exp24.py
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp23_fertility_tree as t23  # noqa: E402
import exp24_fair as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp10_tt import toy_head  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


def main():
    arr = np.array([5, 1, 2, 3, 9, 1, 2, 3, 4, -1, 7, 2, 3])
    p, s = t.suffix_match(arr, np.array([8, 1, 2, 3]), 16, len(arr))
    assert p == 3 and sorted(s.tolist()) == [4, 8], (p, s)       # "1 2 3" twice; continuations start at 4 and 8
    p, s = t.suffix_match(arr, np.array([2, 3]), 16, len(arr))
    assert p == 2 and sorted(s.tolist()) == [4, 8, 13], (p, s)
    p, s = t.suffix_match(arr, np.array([42]), 16, len(arr))
    assert p == 0 and len(s) == 0
    print("suffix match ok", flush=True)

    rows = [{"lang": "L", "answer_ids": [1, 2, 3, 4, 5, 1, 2, 3, 4, 6]}]
    suf = t.SuffixStyle(rows)
    suf.start([9, 1, 2, 3], 2, None, "L")
    ch = suf.propose_tree([9, 1, 2, 3], 3, 0.0)
    assert ch and all(c[0] == 4 for c in ch) and max(len(c) for c in ch) <= 3, ch   # depth = alpha x match (3)
    ss = t.SSSDStyle(rows)
    ss.start([9, 1, 2, 3], 2, None, "L")
    ch = ss.propose_tree([9, 1, 2, 3], 3, 0.0)
    assert ch and ch[0][0] == 4 and sum(len(c) for c in ch) <= 2 * t.SSSD_BUDGET, ch
    ss.commit_tree(0, None, [9, 1, 2, 3, 77, 78], 0, [])
    ss.start([5, 5], 1, None, "L")                                  # previous reply accumulated into the store
    assert 77 in ss.ds.tolist() and 78 in ss.ds.tolist()
    uc = t.UniSpecCorpus(4, t.full_counts(rows))
    uc.start([9, 1, 2], 2, None, "L")
    assert uc.propose_tree([9, 1, 2], 2, 0.0)[0][0] == 3
    print("SSSD / Suffix / UniSpec+corpus drafters ok", flush=True)

    e.NEW_TOKENS = 60
    model = tiny(0)
    stop = {19}
    head, cfg = toy_head()
    head.__dict__["embed"] = model.get_input_embeddings()
    head = head.float()
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    hd = x.HeadDraft(head, head.lm_head.weight.detach(), torch.arange(cfg["draft_vocab_size"], device=D))
    rows = [{"lang": "L", "answer_ids": ref0 + ref0}]
    path = t.write_jsonl(rows)
    corpus = t23.load_corpus(path)
    ws = set(range(0, 20, 7))
    fr = t23.FertTree(hd, corpus, ws, True, True, False, True)
    fr.ng = t.FreqTree(corpus, 8)
    drafters = {"suffix": t.SuffixStyle(rows), "sssd": t.SSSDStyle(rows), "unispec_c": t.UniSpecCorpus(8, t.full_counts(rows)),
                "LW_freq": fr, "LW_nohead": t.NoHead(hd, corpus, ws, True, True, False, False),
                "LWS2": t.Gate2(hd, corpus, ws, True, True, True, True, 1.0, 50.0),
                "LW_nocorpus": t23.FertTree(hd, {}, ws, True, True, False, True)}
    for name, dr in drafters.items():
        for thr in (0.0, 0.5):
            for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):     # repeat: accumulating stores must stay exact
                resp, rounds = x.run(model, dr, q, stop, thr, False, "L")
                assert resp == r0, (name, thr, resp, r0)
        assert sum(a for _, a in rounds) > 0, (name, rounds)
    assert drafters["LW_nohead"].hidden is False
    print("all exp24 drafters identical to plain greedy; drafts accepted", flush=True)
    print("ALL EXP24 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
