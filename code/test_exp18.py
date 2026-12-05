"""Unit tests for exp18: prompt lookup matching, script share, and that the PLD and PLD+head hybrid drafters reproduce
plain greedy decoding token for token (tiny random Qwen3 target in fp32, toy EAGLE-3 head).

Run:  python -u code/test_exp18.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp13_adaptive_baselines as x  # noqa: E402
import exp18_ood_pld as p  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp10_tt import toy_head  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


def main():
    # prompt lookup: earliest earlier match of the last 3, else 2, else 1 tokens; never the trailing n-gram itself
    assert p.pld_match([1, 2, 3, 9, 8, 1, 2, 3]) == [9, 8, 1, 2, 3]
    assert p.pld_match([1, 2, 3, 9, 8, 1, 2, 3], kmax=2) == [9, 8]
    assert p.pld_match([5, 2, 3, 9, 4, 2, 3]) == [9, 4, 2, 3]          # 3-gram (4,2,3) absent -> 2-gram (2,3)
    assert p.pld_match([7, 3, 6, 3, 1, 3]) == [6, 3, 1, 3]             # earliest 1-gram match
    assert p.pld_match([1, 2, 3, 4]) == []
    assert p.pld_match([4]) == []
    assert p.pld_match([4, 4]) == [4]
    print("pld_match ok", flush=True)
    assert p.script_share("नमस्ते दुनिया", "Hindi") == 1.0
    assert p.script_share("hello नमस्ते", "Hindi") < 1.0
    assert p.script_share("Привет мир", "Russian") == 1.0
    assert p.script_share("123 !!", "Thai") is None
    print("script_share ok", flush=True)

    e.NEW_TOKENS = 60
    model = tiny(0)
    head, cfg = toy_head()
    head.__dict__["embed"] = model.get_input_embeddings()
    head = head.float()
    stop = {19}
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:30]], device=D), ids0], 1)  # the answer appears in the prompt: PLD hits
    ref = w.plain(model, ids, stop)
    assert len(ref) > 10, ref
    hd = x.HeadDraft(head, head.lm_head.weight.detach(), torch.arange(cfg["draft_vocab_size"], device=D))
    drafters = {"pld": p.PLDDraft(), "hyb": p.HybridDraft(hd)}
    for name, dr in drafters.items():
        for thr in (0.0, 0.3, 0.9):
            for fb in (False, True):
                for q, r0 in ((ids, ref), (ids0, ref0)):
                    resp, rounds = x.run(model, dr, q, stop, thr, fb, "L")
                    assert resp == r0, (name, thr, fb, resp, r0)
                    assert sum(a + 1 for _, a in rounds) >= len(resp) - 1, (name, rounds)
        _, rounds = x.run(model, dr, ids, stop, 0.0, False, "L")
        acc = sum(a for _, a in rounds)
        assert acc > 0, (name, "no accepted drafts on a copy-heavy prompt", rounds)
        print(f"{name}: identical to plain in all settings; accepted {acc} drafts on the copy prompt", flush=True)
    print("ALL EXP18 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
