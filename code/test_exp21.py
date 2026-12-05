"""Unit tests for exp21: trie building, tree masks, cache pruning, corpus n-grams, and token-for-token identity of tree
decoding with plain greedy decoding (tiny random Qwen3 target in fp32, toy EAGLE-3 head).

Run:  python -u code/test_exp21.py
"""
import json
import os
import random
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp21_tree as t  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp10_tt import toy_head  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


class OracleTree:
    """Chains: [garbage, the true continuation (from a reference reply), a partly-true chain]. The true chain is not the
    first one, so the accepted path is non-contiguous in the query and cache pruning is exercised."""
    hidden = False
    tree = True

    def __init__(self, ref, P, rng):
        self.ref, self.P, self.rng = ref, P, rng

    def start(self, seq, P, feats, lang=None):
        pass

    def propose_tree(self, seq, n, thr):
        g = len(seq) - self.P            # tokens of the reply already produced
        true = self.ref[g: g + self.rng.randint(0, 6)]
        junk = [self.rng.randrange(20) for _ in range(self.rng.randint(0, 4))]
        part = true[:2] + [self.rng.randrange(20) for _ in range(2)]
        return [junk, true, part] if self.rng.random() < 0.7 else [part, junk]

    def commit_tree(self, n, feats, seq, a, path):
        pass


def main():
    toks, par, kids = t.build_trie([[1, 2, 3], [1, 2, 4], [5], [1, 6]])
    assert toks == [1, 2, 3, 4, 5, 6] and par == [-1, 0, 1, 1, -1, 0], (toks, par)
    mask, pos = t.tree_inputs(toks, par, 3, torch.float32)
    ok = mask[0, 0] == 0
    assert ok.shape == (7, 10) and ok[:, :3].all()
    assert ok[4, 3 + 0] and ok[4, 3 + 1] and ok[4, 3 + 2] and ok[4, 3 + 4] and not ok[4, 3 + 3] and not ok[4, 3 + 5]
    assert pos.tolist() == [[3, 4, 5, 6, 6, 4, 5]], pos
    print("trie and tree mask ok", flush=True)

    d = tempfile.mkdtemp()
    p = os.path.join(d, "a.jsonl")
    with open(p, "w") as f:
        f.write(json.dumps({"lang": "L", "answer_ids": [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 5]}) + "\n")
    ng = t.CorpusNgram(p)
    ng.start("L", [9, 1, 2], 2)
    assert ng.chain([9, 1, 2]) == [3, 4, 1, 2, 3, 4, 1], ng.chain([9, 1, 2])
    ng.start("other", [9, 1, 2], 2)
    assert ng.chain([9, 1, 2]) == []
    ng.update([9, 1, 2, 7, 1, 2, 7, 1, 2, 7, 1, 2])
    assert ng.chain([1, 2]) == [7, 1, 2, 7, 1, 2, 7], ng.chain([1, 2])
    print("corpus n-gram ok", flush=True)

    e.NEW_TOKENS = 60
    model = tiny(0)
    stop = {19}
    rng = random.Random(0)
    for ids0 in ([[1, 5, 7, 3, 9, 2]], [[4, 4, 8, 1]], [[2, 9, 9, 9, 3, 1, 7]]):
        ids = torch.tensor(ids0, device=D)
        ref = w.plain(model, ids, stop)
        for _ in range(5):
            resp, rounds = t.run_tree(model, OracleTree(ref, ids.shape[1], rng), ids, stop, 0.0)
            assert resp == ref, (resp, ref)
        assert sum(a for _, a in rounds) > 0
    print("oracle tree (non-contiguous paths): identical to plain", flush=True)

    head, cfg = toy_head()
    head.__dict__["embed"] = model.get_input_embeddings()
    head = head.float()
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:30]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    hd = x.HeadDraft(head, head.lm_head.weight.detach(), torch.arange(cfg["draft_vocab_size"], device=D))
    with open(p, "w") as f:
        f.write(json.dumps({"lang": "L", "answer_ids": ref0 + ref0}) + "\n")
    ng = t.CorpusNgram(p)
    for name, dr in (("tree2", t.TreeDraft(hd, None, True)), ("tree3", t.TreeDraft(hd, ng, True)),
                     ("tree3 no fallback", t.TreeDraft(hd, ng, False))):
        for thr in (0.0, 0.3, 0.9):
            for q, r0 in ((ids, ref), (ids0, ref0)):
                resp, rounds = x13_run(model, dr, q, stop, thr)
                assert resp == r0, (name, thr, resp, r0)
        _, rounds = x13_run(model, dr, ids, stop, 0.0)
        assert sum(a for _, a in rounds) > 0, (name, rounds)
    print("tree2 / tree3 with the toy head: identical to plain for every threshold", flush=True)
    # chain drafters still go through the original loop
    resp, _ = x13_run(model, hd, ids0, stop, 0.0)
    assert resp == ref0
    print("ALL EXP21 TESTS PASSED", flush=True)


def x13_run(model, dr, q, stop, thr):
    return x.run(model, dr, q, stop, thr, False, "L")


if __name__ == "__main__":
    main()
