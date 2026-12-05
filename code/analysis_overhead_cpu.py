"""CPU timing of CopyRecycle's per-round drafting work on real sequences (exp29 plain outputs, Qwen3-4B, Indic chat
and news). Replays each output round by round with exact greedy acceptance of the CopyRecycle tree's best path is not
possible without logits, so the replay advances by the PLD-accepted length (a realistic round boundary) and times:
  propose  = ours_g_nc.propose_tree (WAR + n-gram + PLD spine + TR branches; TR matrix filled with random top-8 rows)
  trie     = x21.build_trie
  mask     = x21.tree_inputs (4D tree mask + positions, torch on CPU)
Reports mean ms per round. Laptop CPU, so only the order of magnitude transfers to Kaggle.
Run: GOOSE_PATH=... python code/analysis_overhead_cpu.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp18_ood_pld as x18  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp31_oursg as x31  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "kaggle_exp29_4b", "specdec_results")


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    x25.WS = x23.word_starts(tok)
    V = len(tok)
    rng = np.random.default_rng(0)
    for phase in ("chat", "news"):
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "exp29_indic", f"{phase}_out.jsonl"), encoding="utf-8")]
        rows = [r for r in rows if r["lang"] != "English"][:40]
        adj = x29.Adjacency(V)
        adj.M[:] = rng.integers(0, V, size=adj.M.shape)
        d = x31.make([], x25.Vocab(), adj)
        T = {"propose": [], "trie": [], "mask": []}
        nodes = []
        for r in rows:
            prompt, out = r["prompt_ids"], r["out_ids"]
            seq = prompt + out[:1]
            d.start(seq, len(prompt), None, r["lang"])
            n = 1
            while n < len(out):
                seq = prompt + out[:n]
                t0 = time.perf_counter()
                chains = [c for c in d.propose_tree(seq, len(seq) - 1, 0.0) if c]
                t1 = time.perf_counter()
                toks, par, kids = x21.build_trie(chains)
                t2 = time.perf_counter()
                if toks:
                    x21.tree_inputs(toks, par, len(seq) - 1, torch.float16)
                t3 = time.perf_counter()
                T["propose"].append(t1 - t0); T["trie"].append(t2 - t1); T["mask"].append(t3 - t2)
                nodes.append(len(toks))
                a = len(x18.pld_match(seq)) and 0
                spine = x18.pld_match(seq, kmax=24)
                k = 0
                while k < len(spine) and n + k < len(out) and spine[k] == out[n + k]:
                    k += 1
                d.commit_tree(len(seq) - 1, None, seq + out[n:n + k + 1], k, out[n:n + k])
                n += k + 1
        print(f"{phase}: {len(T['propose'])} rounds, mean nodes {np.mean(nodes):.1f} | ms per round: "
              + ", ".join(f"{k} {1e3 * np.mean(v):.2f} (p90 {1e3 * np.percentile(v, 90):.2f})" for k, v in T.items())
              + f" | total {1e3 * sum(np.mean(v) for v in T.values()):.2f}")


if __name__ == "__main__":
    main()
