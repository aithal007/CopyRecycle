"""Unit test for exp46 on the tiny model:
  1. every method (pld, goose_off, tr, L4, L4cap) is identical to plain greedy;
  2. the Recorder captures the plain reply and every method's reply through exp13.evaluate, and they match.
Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp46.py
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp46_final as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


class Tok:
    eos_token_id = 19

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


def main():
    e.NEW_TOKENS = 60
    model = tiny(0)
    model.config._attn_implementation = "sdpa"
    model.config.vocab_size = model.get_output_embeddings().weight.shape[0]
    stop = {19}
    x25.WS = set(range(0, 20, 2))
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    dr = t.drafters_for(Tok(), model)
    assert list(dr) == t.VARS
    for v, dd in dr.items():
        for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
            resp, _ = x.run(model, dd, q, stop, 0.0, False, "L")
            assert resp == r0, (v, resp, r0)
    print("1. all methods identical to plain greedy", flush=True)

    rec = t.Recorder(x, w)
    rec.drafters = dr
    old = w.prompt_ids
    w.prompt_ids = lambda tok, text: ids     # the evaluate loop tokenizes its text prompts; use the fixed ids
    try:
        with tempfile.TemporaryDirectory() as d:
            x.evaluate(model, Tok(), stop, {"K": ["p"]}, dr, {v: (v, 0.0, False) for v in t.VARS},
                       os.path.join(d, "b.jsonl"), "b", gaps=True)
    finally:
        w.prompt_ids = old
    o = rec.out[tuple(ids[0].tolist())]
    assert set(o) == {"plain"} | set(t.VARS), set(o)
    assert all(o[v] == o["plain"] == ref for v in t.VARS), o
    print(f"2. recorder captured plain + {len(t.VARS)} methods, all equal", flush=True)
    print("ALL EXP46 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
