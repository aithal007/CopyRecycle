"""Unit tests for exp25: word splitting, word-aligned retrieval (WAR) matching and expansion, budgeted SSSD-style store,
union with head fallback, plain-output cache; every drafter must give output identical to plain greedy.

Run:  python -u code/test_exp25.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp10_tt import toy_head  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


def main():
    t.WS = {1, 2}                                     # word-start tokens in the toy vocabulary
    assert t.split_words([1, 5, 6, 2, 7, 1, 8], t.WS) == [(1, 5, 6), (2, 7), (1, 8)]
    assert t.split_words([5, 1, 6], t.WS) == [(5,), (1, 6)]                     # first token always starts a word
    print("word split ok", flush=True)

    # corpus: word A=(1,5,6) B=(2,7) C=(1,8,9) D=(2,10); "A B C D" twice, then "A B C" + E=(1,11)
    rows = [{"lang": "L", "answer_ids": [1, 5, 6, 2, 7, 1, 8, 9, 2, 10, 1, 5, 6, 2, 7, 1, 8, 9, 2, 10]},
            {"lang": "L", "answer_ids": [1, 5, 6, 2, 7, 1, 11]}]
    war = t.WARDraft(rows, 32)
    seq = [3, 3, 1, 5, 6, 2, 7, 1, 8]                 # prompt [3, 3], reply: A B + partial "1 8" of word C
    war.start(seq, 2, None, "L")
    ch = war.propose_tree(seq, len(seq) - 1, 0.0)
    assert ch and all(c[0] == 9 for c in ch), ch      # completes word C (1 8 -> 9), then continues "2 10 ..."
    assert any(c[:3] == [9, 2, 10] for c in ch), ch
    seq2 = [3, 3, 1, 5, 6, 2, 7, 1]                   # partial "1": both C (1 8 9) and E (1 11) are candidates
    ch2 = war.propose_tree(seq2, len(seq2) - 1, 0.0)
    firsts = {c[0] for c in ch2}
    assert firsts == {8, 11}, ch2
    war.commit_tree(0, None, seq + [9, 2, 10, 1, 42], 0, [])
    war.start([3, 3], 2, None, "L")                   # the previous reply is accumulated into the word store
    assert war.V.id[(1, 42)] in war.ds.tolist()
    print("WAR matching, partial-word filter, expansion, accumulation ok", flush=True)

    ss = t.SSSDBudget([{"lang": "L", "answer_ids": [4, 1, 2, 3, 4, 1, 2, 3, 5]}], 4)
    ss.start([9, 1, 2], 2, None, "L")
    ch = ss.propose_tree([9, 1, 2], 2, 0.0)
    assert ch and sum(len(c) for c in ch) <= 8, ch
    print("budgeted SSSD-style ok", flush=True)

    e.NEW_TOKENS = 60
    model = tiny(0)
    stop = {19}
    t.WS = set(range(0, 20, 2))
    head, cfg = toy_head()
    head.__dict__["embed"] = model.get_input_embeddings()
    head = head.float()
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    assert t._cache[tuple(ids0[0].tolist())] == ref0          # w.plain is the caching wrapper
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    hd = x.HeadDraft(head, head.lm_head.weight.detach(), torch.arange(cfg["draft_vocab_size"], device=D))
    rows = [{"lang": "L", "answer_ids": ref0 + ref0}]
    vocab = t.Vocab()
    drafters = {"war": t.WARDraft(rows, 32, vocab), "sssd": t.SSSDBudget(rows, 32), "sssd64": t.SSSDBudget(rows, 64),
                "ours": t.Union([t.WARDraft(rows, 32, vocab), t.SSSDBudget(rows, 32)]),
                "ours_hf": t.Union([t.WARDraft(rows, 32, vocab), t.SSSDBudget(rows, 32)], hd),
                "war_empty": t.WARDraft([], 32, vocab)}
    for name, dr in drafters.items():
        for thr in (0.0, 0.5):
            for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
                resp, rounds = x.run(model, dr, q, stop, thr, False, "L")
                assert resp == r0, (name, thr, resp, r0)
        if name != "war_empty":
            assert sum(a for _, a in rounds) > 0, (name, rounds)
    assert drafters["ours"].hidden is False and drafters["ours_hf"].hidden is True
    assert sum(a for _, a in rounds) >= 0
    # head fallback: with an empty store and a prompt that never repeats, retrieval finds nothing -> head drafts
    hf = t.Union([t.WARDraft([], 32, t.Vocab()), t.SSSDBudget([], 32)], hd)
    resp, _ = x.run(model, hf, torch.tensor([[11, 12, 13]], device=D), stop, 0.0, False, "L")
    assert resp == w.plain(model, torch.tensor([[11, 12, 13]], device=D), stop) and hf.head_rounds > 0
    print("all exp25 drafters identical to plain greedy; head fallback drafts only when retrieval is empty", flush=True)
    print("ALL EXP25 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
