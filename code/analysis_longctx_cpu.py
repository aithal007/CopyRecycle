"""Drafting cost vs context length (fixed in advance 2026-11-28 in the experiment log).
Replays exp42 traces (Qwen3-4B) with the real L4cap and TR drafters on CPU; exact greedy acceptance from the trace
output; context grown to 512 / 2048 / 8192 tokens with earlier traces of the same key. Times propose_tree + build_trie.
Run: GOOSE_PATH=<goose clone> python code/analysis_longctx_cpu.py
"""
import gzip
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp21_tree as x21  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp44_cap as x44  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
TR = os.path.join(ROOT, "kaggle_exp42_qwen3_4b_b", "specdec_results")
KEYS = ["NEWS|English", "NEWS|Hindi", "NEWS|Telugu"]
LENS = [512, 2048, 8192]
V = 151936


def load():
    by = {}
    for s in ("s0of2", "s1of2"):
        with gzip.open(os.path.join(TR, f"exp42_qwen3-4b_{s}", "traces.jsonl.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["key"] in KEYS:
                    by.setdefault(r["key"], []).append(r)
    return by


def replay(dr, adj, ctx_recs, rec, L):
    """One decode: context (ctx_recs prompt+output, cut to fit L) + rec's prompt, then rec's output."""
    ctx = []
    for r in ctx_recs:
        for toks, tops in ((r["prompt_ids"], r["prompt_top"]), (r["out_ids"], r["out_top"][1:])):
            for t, top in zip(toks, tops):
                adj.M[t] = top
            ctx += toks
    P = rec["prompt_ids"]
    ctx = ctx[-max(0, L - len(P)):] if L > len(P) else []
    for t, top in zip(P, rec["prompt_top"]):
        adj.M[t] = top
    out, otop = rec["out_ids"], rec["out_top"]
    adj.M[P[-1]] = otop[0]
    seq = ctx + P + out[:1]
    Plen = len(ctx) + len(P)
    dr.start(seq, Plen, None, "L")
    n, t_d, rounds, tok = 1, 0.0, 0, 0
    while n < len(out):
        s = len(seq) - 1
        t0 = time.perf_counter()
        chains = [c for c in dr.propose_tree(seq, s, 0.0) if c]
        x21.build_trie(chains)
        t_d += time.perf_counter() - t0
        a, path = 0, []
        for c in chains:
            m = 0
            while m < len(c) and n + m < len(out) and c[m] == out[n + m]:
                m += 1
            if m > a:
                a, path = m, c[:m]
        new = out[n:n + a + 1]
        for i, t in enumerate(new):
            if n + i + 1 < len(otop):
                adj.M[t] = otop[n + i + 1]
        seq += new
        dr.commit_tree(s, None, seq, a, path)
        n += len(new)
        rounds += 1
        tok += len(new)
    return t_d, rounds, tok


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    x25.WS = x23.word_starts(tok)
    by = load()
    L_ = []
    res = {}
    for key in KEYS:
        recs = by[key]
        for Lc in LENS:
            for v in ("tr", "L4cap"):
                T = R = K = 0
                for i in range(len(recs) - 1, max(-1, len(recs) - 5), -1):     # last 4 traces as targets
                    if v == "tr":
                        adj = x29.Adjacency(V)
                        dr = x29.TRDraft(adj)
                    else:
                        dr = x44.CapLadder(V, "cpu")
                        adj = dr.adj.M
                    t, r, k = replay(dr, adj, recs[:i], recs[i], Lc)
                    T, R, K = T + t, R + r, K + k
                res[key, Lc, v] = (1e3 * T / R, K / R)
                L_.append(f"{key:14s} ctx {Lc:5d} {v:6s} drafting {1e3 * T / R:6.2f} ms/round  tau {K / R:.2f}")
                print(L_[-1], flush=True)
    worst = max(res[k, 8192, "L4cap"][0] for k in KEYS)
    growth = max(res[k, 8192, "L4cap"][0] / res[k, 512, "L4cap"][0] for k in KEYS)
    L_.append(f"RULE L4cap drafting at 8192 <= 4.6 ms/round: worst {worst:.2f} ms -> {'PASS' if worst <= 4.6 else 'FAIL'}; "
              f"max growth 8192 vs 512 x{growth:.2f}")
    print(L_[-1])
    open(os.path.join(ROOT, "longctx_cpu.txt"), "w", encoding="utf-8").write("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
