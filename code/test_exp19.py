"""Unit tests for exp19's combined drafter: match length, head-only fallback, and token-for-token identity with plain
greedy decoding (tiny random Qwen3 target in fp32, toy EAGLE-3 head).

Run:  python -u code/test_exp19.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp18_ood_pld as p18  # noqa: E402
import exp19_mix as p  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp10_tt import toy_head  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


class StubHead:
    """Always proposes [0]; records how often it was asked."""

    def __init__(self):
        self.asked = 0

    def start(self, seq, P, feats, lang=None):
        pass

    def commit(self, n, feats, seq, a):
        pass

    def propose(self, seq, n, thr):
        self.asked += 1
        return [0]


def main():
    for s in ([1, 2, 3, 9, 8, 1, 2, 3], [5, 2, 3, 9, 4, 2, 3], [7, 3, 6, 3, 1, 3], [1, 2, 3, 4], [4, 4]):
        d, m = p.pld_match_len(s)
        assert d == p18.pld_match(s), s
        assert (m == 0) == (not d), s
    assert p.pld_match_len([1, 2, 3, 9, 8, 1, 2, 3])[1] == 3
    assert p.pld_match_len([5, 2, 3, 9, 4, 2, 3])[1] == 2
    assert p.pld_match_len([7, 3, 6, 3, 1, 3])[1] == 1
    print("pld_match_len ok", flush=True)

    # M gate: a 1-token match is used at M=1, not at M=2 (head instead)
    st = StubHead()
    mx = p.MixDraft(st, 2, True)
    mx.start([7, 3, 6, 3, 1, 3], 6, None)
    assert mx.propose([7, 3, 6, 3, 1, 3], 5, 0.0) == [0] and st.asked == 1
    mx = p.MixDraft(st, 1, True)
    mx.start([7, 3, 6, 3, 1, 3], 6, None)
    assert mx.propose([7, 3, 6, 3, 1, 3], 5, 0.0) == [6, 3, 1, 3]
    # head-only fallback: two failed head rounds pause the head, but PLD drafts still go out during the pause
    st = StubHead()
    mx = p.MixDraft(st, 1, True)
    nomatch = [1, 2, 3, 4]
    mx.start(nomatch, 4, None)
    for _ in range(2):
        assert mx.propose(nomatch, 3, 0.0) == [0]
        mx.commit(3, None, nomatch, 0)
    assert mx.cool == x.BACK0, mx.cool
    asked = st.asked
    assert mx.propose(nomatch, 3, 0.0) == [] and st.asked == asked   # paused head: plain step
    assert mx.propose([4, 9, 4], 2, 0.0) == [9, 4]                   # PLD still drafts while paused
    # PLD failures never pause anything
    mx = p.MixDraft(StubHead(), 1, True)
    mx.start([4, 9, 4], 3, None)
    for _ in range(5):
        mx.propose([4, 9, 4], 2, 0.0)
        mx.commit(2, None, [4, 9, 4], 0)
    assert mx.cool == 0 and mx.fails == 0
    # no fallback: the head is never paused
    mx = p.MixDraft(StubHead(), 1, False)
    mx.start(nomatch, 4, None)
    for _ in range(5):
        mx.propose(nomatch, 3, 0.0)
        mx.commit(3, None, nomatch, 0)
    assert mx.cool == 0
    print("MixDraft gating and fallback ok", flush=True)

    e.NEW_TOKENS = 60
    model = tiny(0)
    head, cfg = toy_head()
    head.__dict__["embed"] = model.get_input_embeddings()
    head = head.float()
    stop = {19}
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:30]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    hd = x.HeadDraft(head, head.lm_head.weight.detach(), torch.arange(cfg["draft_vocab_size"], device=D))
    for M in p.MS:
        for fb in (False, True):
            dr = p.MixDraft(hd, M, fb)
            for thr in (0.0, 0.3, 0.9):
                for q, r0 in ((ids, ref), (ids0, ref0)):
                    resp, rounds = x.run(model, dr, q, stop, thr, False, "L")
                    assert resp == r0, (M, fb, thr, resp, r0)
                    assert sum(a + 1 for _, a in rounds) >= len(resp) - 1
            _, rounds = x.run(model, dr, ids, stop, 0.0, False, "L")
            assert sum(a for _, a in rounds) > 0, (M, fb, rounds)
    print("mix: identical to plain for every M / fallback / threshold", flush=True)
    print("ALL EXP19 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
