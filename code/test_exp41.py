"""Unit test for exp41 on the tiny model:
  1. all variants (cr, cr_stem, cr_lex, cr_all) are identical to plain greedy, also across requests;
  2. cr proposes exactly the trees of exp31 ours_g_nc, and CopyRecycleM without extra sources equals it too;
  3. every proposed tree has <= 64 nodes;
  4. STEM fires (mid-word and after-word chains) on text where a stem recurs with a different ending,
     and LEX fires from a lexicon;
  5. analyze() runs on the produced rows.
Run:  python -u code/test_exp41.py
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp31_oursg as x31  # noqa: E402
import exp41_morph as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


def main():
    e.NEW_TOKENS = 60
    model = tiny(0)
    model.config._attn_implementation = "sdpa"
    stop = {19}
    ws = set(range(0, 20, 2))
    x25.WS = ws
    V = model.get_output_embeddings().weight.shape[0]

    # 4. sources fire on hand-made sequences (word starts = even ids)
    sd = t.StemDraft(ws)
    seq = [2, 5, 7, 9, 4, 11, 6, 13, 2, 5, 7, 3]          # word [2,5,7,9] earlier; current word [2,5,7,3]
    sd.start(seq, len(seq), None)
    ch = sd.chains(seq)
    assert [4, 11, 6, 13, 2, 5, 7, 3] in ch, ch          # after-word: text after the other inflection
    seq2 = [2, 5, 7, 9, 4, 11, 2, 5]                       # current word [2,5]: mid-word continuation [7, 9, ...]
    sd.start(seq2, len(seq2), None)
    assert any(c[:2] == [7, 9] for c in sd.chains(seq2)), sd.chains(seq2)
    lex = t.build_lexicon([[2, 5, 7, 9, 4, 11, 2, 5, 7, 9]], ws)
    ld = t.LexDraft({"L": lex}, ws)
    ld.start([1], 1, None, "L")
    assert ld.chains([1, 3, 2, 5]) == [[7, 9]], ld.chains([1, 3, 2, 5])
    print("4. STEM (mid-word, after-word) and LEX fire", flush=True)

    # 1 + 3. exactness and budget for every variant
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    lexicons = {"L": t.build_lexicon([ref0 + ref], ws)}
    dr = t.drafters_for(model, lexicons, ws)
    sizes = {}
    for v, d in dr.items():
        f = d.propose_tree

        def rec(seq, n, thr, f=f, v=v):
            c = f(seq, n, thr)
            sizes.setdefault(v, []).append(len(x21.build_trie(c)[0]) if c else 0)
            return c
        d.propose_tree = rec
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, _ = x.run(model, t._Wrap(d, "L"), q, stop, 0.0, False, "CHAT|L")
            assert resp == r0, (v, resp, r0)
    assert all(max(s) <= t.BUDGET for s in sizes.values()), {v: max(s) for v, s in sizes.items()}
    print("1. all variants identical to plain greedy; 3. max nodes", {v: max(s) for v, s in sizes.items()}, flush=True)

    # 2. cr == ours_g_nc, and CopyRecycleM without extras == ours_g_nc
    def trees(d):
        got = []
        f = d.propose_tree

        def rec(seq, n, thr):
            c = f(seq, n, thr)
            got.append(sorted(map(tuple, c)))
            return c
        d.propose_tree = rec
        for q in (ids, ids0, ids):
            x.run(model, d, q, stop, 0.0, False, "L")
        return got
    a = trees(x31.make([], x25.Vocab(), x29.Adjacency(V)))
    vocab = x25.Vocab()
    b = trees(t.CopyRecycleM([x25.WARDraft([], 20, vocab), x25.SSSDBudget([], 20)], [], x29.Adjacency(V)))
    assert a == b, "CopyRecycleM without extra sources must reproduce ours_g_nc"
    print(f"2. CopyRecycleM(no extras) reproduces ours_g_nc ({len(a)} rounds)", flush=True)

    # 5. analysis on synthetic rows
    import json
    d = tempfile.mkdtemp(prefix="exp41_qwen3-4b_indic_")
    with open(os.path.join(d, "news.jsonl"), "w") as fh:
        for lang in ("NEWS|Hindi", "NEWS|Telugu", "NEWS|English"):
            for i in range(3):
                r = {"lang": lang, "i": i, "tokens": 50, "time": {"plain": 4.0}, "rounds": {}, "same": {}, "ntok": {}}
                for j, v in enumerate(t.VARS):
                    r["time"][v], r["rounds"][v], r["same"][v], r["ntok"][v] = 2.0 - 0.1 * j, [[10, 2]] * 20, True, 50
                fh.write(json.dumps(r) + chr(10))
    text = t.analyze([d])
    assert "ALL HELPS INDIC" in text and "NO HARM" in text, text
    print("5. analysis runs", flush=True)
    print("ALL EXP41 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
