"""Unit tests for exp29: Token Recycling matrix and tree, Goose-style spine + branches, ours_tr fallback; every drafter must
give output identical to plain greedy; the TR matrix must learn the target's own next tokens.

Run:  python -u code/test_exp29.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


def main():
    adj = t.Adjacency(20)
    logits = torch.zeros(2, 20)
    logits[0, 5], logits[0, 6] = 3.0, 2.0          # after token 1: 5 then 6
    logits[1, 7] = 3.0                             # after token 5: 7
    adj.observe([1, 5], logits)
    assert adj.row(1)[:2] == [5, 6] and adj.row(5)[0] == 7 and adj.row(3) == []
    tree = adj.tree(1, 6)
    nodes = {tuple(c[:k]) for c in tree for k in range(1, len(c) + 1)}
    assert len(nodes) <= 6 and (5,) in nodes and (5, 7) in nodes, tree
    assert adj.tree(3, 6) == []
    print("TR matrix and best-first tree ok", flush=True)

    g = t.GooseDraft(adj, 64)
    seq = [1, 5, 7, 9, 1, 5]                        # PLD: "1 5" seen before -> spine starts with 7
    ch = g.propose_tree(seq, len(seq) - 1, 0.0)
    assert ch[0][0] == 7, ch
    assert sum(len(c) for c in ch) <= 64 + len(ch[0]) * len(ch)
    print("Goose-style spine + branches ok", flush=True)

    e.NEW_TOKENS = 60
    model = tiny(0)
    stop = {19}
    x25.WS = set(range(0, 20, 2))
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    V = model.get_output_embeddings().weight.shape[0]
    a = t.Adjacency(V)
    rows = [{"lang": "L", "answer_ids": ref0 + ref0}]
    vocab = x25.Vocab()
    drafters = {"tr": t.TRDraft(a), "goose": t.GooseDraft(a),
                "ours_tr": t.UnionTR([x25.WARDraft(rows, 32, vocab), x25.SSSDBudget(rows, 32)], a),
                "tr8": t.TRDraft(t.Adjacency(V), 8)}
    for name, dr in drafters.items():
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, rounds = x.run(model, dr, q, stop, 0.0, False, "L")
            assert resp == r0, (name, resp, r0)
        assert sum(acc for _, acc in rounds) > 0, (name, rounds)
    # after decoding, M[token] must hold the target's greedy next token for tokens it has seen
    seen = ref[:-1]
    agree = sum(a.row(p)[:1] == [n] for p, n in zip(seen, ref[1:])) / len(seen)
    assert agree > 0.5, agree
    # ours_tr: empty stores and a non-repeating prompt -> TR fallback drafts
    u = t.UnionTR([x25.WARDraft([], 32, x25.Vocab()), x25.SSSDBudget([], 32)], a)
    q = torch.tensor([[11, 12, 13]], device=D)
    resp, _ = x.run(model, u, q, stop, 0.0, False, "L")
    assert resp == w.plain(model, q, stop) and u.tr_rounds > 0
    print("all exp29 drafters identical to plain greedy; TR matrix learns the target's next tokens; fallback ok", flush=True)
    print("ALL EXP29 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
