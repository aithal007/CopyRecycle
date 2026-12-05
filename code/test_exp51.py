"""Unit test for exp51 on the tiny model:
  1. with top-k = 1 (sampling = greedy) every method's sampled output equals plain sampling and plain greedy;
  2. with the real setting (T=0.7, top-p 0.8, top-k 20) every method runs, stops within the budget, and the
     evaluate loop writes one row per prompt with every method timed.
Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp51.py
"""
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp51_sample as t  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402
from test_exp46 import Tok  # noqa: E402

x27 = t.x27


def main():
    e.NEW_TOKENS = 60
    model = tiny(0)
    model.config._attn_implementation = "sdpa"
    model.config.vocab_size = model.get_output_embeddings().weight.shape[0]
    stop = {19}
    x25.WS = set(range(0, 20, 2))
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=x27.DEVICE)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=x27.DEVICE), ids0], 1)
    dr = t.drafters_for(Tok(), model)
    assert list(dr) == t.VARS

    old = x27.TOP_K
    x27.TOP_K = 1
    try:
        for q in (ids, ids0, ids):
            g = w.plain(model, q, stop)
            ps = x27.plain_s(model, q, stop, x27.gen_for(3))
            assert ps == g, (ps, g)
            for v, d in dr.items():
                resp, rounds = x27.run_tree_s(model, d, q, stop, x27.gen_for(3), "L")
                assert resp == g, (v, resp, g)
        print("1. top-k 1: every method = plain sampling = plain greedy", flush=True)
    finally:
        x27.TOP_K = old

    old_pi = w.prompt_ids
    w.prompt_ids = lambda tok, text: ids
    try:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "text.jsonl")
            x27.evaluate_s(model, Tok(), stop, {"NEWS|Hindi": ["a", "b"], "CHAT|English": ["c"]}, dr, p, "text")
            rows = [json.loads(ln) for ln in open(p, encoding="utf-8")]
            assert len(rows) == 3, rows
            for r in rows:
                if r.get("skipped"):
                    continue
                assert set(r["time"]) == {"plain"} | set(t.VARS), r["time"].keys()
                assert all(0 < r["ntok"][v] <= e.NEW_TOKENS for v in t.VARS), r["ntok"]
            t.analyze([d])
    finally:
        w.prompt_ids = old_pi
    print("2. sampled evaluate loop: rows complete, analysis runs", flush=True)
    print("ALL EXP51 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
