"""Unit test for exp47 on the tiny model: shapes stay within 64 nodes; keep_gather leaves exactly the cache that
keep_positions leaves; the timing loop runs end to end. Run: python -u code/test_exp47.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp21_tree as x21  # noqa: E402
import exp47_verify_cost as t  # noqa: E402
from test_exp13 import tiny  # noqa: E402

model = tiny(0)
model.config._attn_implementation = "sdpa"
V = model.get_output_embeddings().weight.shape[0]
sh = t.shapes(np.random.default_rng(0), V)
n = {k: len(x21.build_trie(c)[0]) for k, c in sh.items()}
assert all(1 < v <= 64 for v in n.values()), n
print("1. shapes", n)
assert t.check_gather(model, V, np.random.default_rng(0))
print("2. keep_gather exact")
t.REPS, t.LENS = 2, [32]
r = t.bench(model, V, np.random.default_rng(0))
assert len(r) == 4, r
print("3. timing loop ran")
import torch  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp44_cap as x44  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
e.NEW_TOKENS = 60
x25.WS = set(range(0, 20, 2))
ids0 = torch.tensor([[1, 5, 7, 3, 9, 2]], device=t.DEVICE)
ref0 = w.plain(model, ids0, {19})
ids = torch.cat([ids0, torch.tensor([ref0[:40]], device=t.DEVICE), ids0], 1)
for dr in (x29.TRDraft(x29.Adjacency(V)), x44.CapLadder(V, t.DEVICE)):
    T = {}
    t.run_timed(model, dr, ids, {19}, T)
    assert T["rounds"] > 0 and all(k in T for k in t.SEGS), T
print("4. instrumented loop ran for tr and L4cap")
print("ALL EXP47 TESTS PASSED")
