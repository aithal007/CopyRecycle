"""Unit test for exp37: official Goose at three budgets, Token Recycling, ours_cal_nc (bench) and the official-SSSD
wrapper, ours_cal, ours_cal_nc (lang) are identical to plain greedy on the tiny model. The SSSD extension needs
Python <= 3.12 and a C++ build, so here a stand-in module with the same API and output layout (root first, depths,
lower-triangular ancestor mask) checks the wrapper; the real extension is checked by the Kaggle trial and the
OFFICIAL EXACT rule.

Run:  GOOSE_PATH=<clone of GOOSE_Speculative_Decoding> python -u code/test_exp37.py
"""
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def fake_sssd():
    """Minimal sssd_speculator: suffix match over stored entries + prompt/self-output, one chain, real layout."""
    m = types.ModuleType("sssd_speculator")

    class Writer:
        store = {}

        def __init__(self, index_file_path, vocab_size, max_chunk_size=0):
            self.p = index_file_path
            Writer.store[self.p] = []

        def add_entry(self, t):
            Writer.store[self.p].append(list(t))

        def finalize(self):
            pass

    class Reader:
        def __init__(self, index_file_path="", vocab_size=0, **kw):
            self.ds, self.seqs = Writer.store.get(index_file_path, []), {}

        def sync_put(self, input, seq_id):
            self.seqs[seq_id] = list(input)

        def stream_put(self, new_tokens, seq_id):
            self.seqs.setdefault(seq_id, []).extend(new_tokens)

        def sync_finish_sequence(self, seq_id):
            self.seqs.pop(seq_id, None)

        def get_candidates(self, prefixes, decoding_lengths, branch_lengths, seq_ids):
            pre, L = prefixes[0], branch_lengths[0]
            chain = []
            for src in self.ds + [self.seqs.get(seq_ids[0], [])[:-1]]:
                for i in range(len(src) - len(pre)):
                    if src[i:i + len(pre)] == pre:
                        chain = src[i + len(pre):i + len(pre) + L]
                        break
                if chain:
                    break
            ids = [pre[-1]] + chain
            k = len(chain)
            mask = np.tril(np.ones((k, k), dtype=bool))
            return [ids], [list(range(k + 1))], [mask]

    m.Writer, m.Reader = Writer, Reader
    return m


sys.modules["sssd_speculator"] = fake_sssd()
import exp13_adaptive_baselines as x  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp37_fair as t  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
from test_exp13 import tiny  # noqa: E402

D = x.DEVICE


class Tok:
    eos_token_id = 19


def main():
    e.NEW_TOKENS = 60
    model = tiny(0)
    model.config._attn_implementation = "sdpa"
    stop = {19}
    x25.WS = set(range(0, 20, 2))
    ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=D)
    ref0 = w.plain(model, ids0, stop)
    ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=D), ids0], 1)
    ref = w.plain(model, ids, stop)
    rows = [{"lang": "L", "answer_ids": ref0 + ref0}]
    for mode in ("bench", "lang"):
        t.MODE = mode
        t.VARS = {"bench": t.GOOSES + ["tr", "ours_cal_nc"], "lang": ["goose64_keep", "sssd_off", "ours_cal", "ours_cal_nc"]}[mode]
        dr = t.drafters_for(Tok(), model, rows)
        assert set(dr) == set(t.VARS), (set(dr), t.VARS)
        for v, d in dr.items():
            for q, r0 in ((ids, ref), (ids0, ref0), (ids, ref)):
                resp, rounds = x.run(model, d, q, stop, 0.0, False, "L")
                assert resp == r0, (mode, v, resp, r0)
        if mode == "bench":
            assert dr["goose64_keep"].cfg.node_budget == 64 and dr["goose64_keep"].cfg.budget_extension == 0
            assert dr["goose32_keep"].cfg.node_budget == 32 and dr["goose_keep"].cfg.node_budget == 60
        else:
            s = dr["sssd_off"]
            assert s.bad == 0 and "L" in s.readers, (s.bad, s.readers)
            acc = sum(a for _, a in x.run(model, s, ids, stop, 0.0, False, "L")[1])
            assert acc > 0, "SSSD wrapper must accept drafted tokens on a repeated prompt"
        print(f"{mode}: all variants identical to plain greedy", flush=True)
    print("ALL EXP37 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
