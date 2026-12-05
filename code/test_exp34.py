"""Unit test for exp34: every variant (official Goose fresh / kept, PLD, TR, ours_g_nc) is identical to plain greedy on the
tiny model through the harness; run_phase + analyze work end to end on two benchmark keys.

Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp34.py   (or with goose pip-installed)
"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp34_bench as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


class Tok:
    eos_token_id = 19

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


def main():
    e.NEW_TOKENS = 40
    model = tiny(0)
    model.config._attn_implementation = "sdpa"
    stop = {19}
    x25.WS = set(range(0, 20, 2))
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:30]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    dr = t.drafters_for(Tok(), model)
    assert set(dr) == set(t.VARS), (set(dr), t.VARS)
    for v, d in dr.items():
        for q, r0 in ((ids, ref), (ids0, ref0)):
            resp, _ = x.run(model, d, q, stop, 0.0, False, "L")
            assert resp == r0, (v, resp, r0)
    print("all exp34 variants identical to plain greedy", flush=True)

    # end to end: run_phase on two keys with a stub tokenizer, then analyze
    w_prompt = w.prompt_ids
    table = {"a": ids, "b": ids0}
    w.prompt_ids = lambda tok, text: table[text]
    try:
        P = {"SB|writing": ["a", "b"], "HumanEval": ["a"]}
        e.LANGS = {k: None for k in P}
        folder = tempfile.mkdtemp()
        sets = lambda key: {v: (v, 0.0, False) for v in t.VARS}  # noqa: E731
        x18.run_phase(model, Tok(), stop, P, dr, sets, os.path.join(folder, "bench.jsonl"), "bench", [])
        text = t.analyze([folder], "tiny")
    finally:
        w.prompt_ids = w_prompt
    assert "SPEC-BENCH (1 categories)" in text and "CODE (HumanEval)" in text and "EXACT" in text, text
    print("ALL EXP34 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
