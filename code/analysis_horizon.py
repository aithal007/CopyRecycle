"""CPU check D (fixed in advance in the experiment log, 2026-11-26): is the fixed 24-token copy spine a
fertility-specific bottleneck? Replays exp29 plain greedy outputs with exact greedy acceptance of the PLD spine under
token caps 24/48/96/128 and an adaptive rule (double the cap after a fully accepted round, reset to 24 after a
rejection inside the spine, max 128). Predicted speed per prompt-set = tau / (t_q / t_1), t_q from the measured T4
verify cost (exp39) at q = spine + 40 other tree nodes. Also reports copy-source choice headroom: earliest occurrence
(PLD) vs most recent vs the best of all candidate occurrences (oracle).
Run: python code/analysis_horizon.py
"""
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
RUNS = {"4B": "kaggle_exp29_4b", "1.7B": "kaggle_exp29_17b"}
# measured T4 verify cost t_q / t_1 at 400 cached tokens (exp39 verify_cost.json)
VC = {"4B": {1: 1.00, 16: 0.97, 24: 1.03, 32: 1.06, 48: 1.12, 64: 1.15, 96: 1.27, 128: 1.36, 192: 2.00, 256: 2.36},
      "1.7B": {1: 1.00, 16: 0.99, 24: 0.98, 32: 0.97, 48: 0.97, 64: 0.99, 96: 1.01, 128: 0.99, 192: 1.12, 256: 1.34}}
OTHER = 40


def cost(model, q):
    xs = sorted(VC[model])
    return float(np.interp(q, xs, [VC[model][x] for x in xs]))


def candidates(seq, ngram_max=3):
    """All start positions of continuations after an earlier occurrence of the longest matching suffix (3/2/1)."""
    a = np.asarray(seq)
    L = len(a)
    for n in range(min(ngram_max, L - 1), 0, -1):
        win = np.lib.stride_tricks.sliding_window_view(a[:L - 1], n)
        hits = np.flatnonzero((win == a[L - n:]).all(1))
        if len(hits):
            return [int(h) + n for h in hits]
    return []


def accept(seq, start, k, out, n):
    m = 0
    while m < k and n + m < len(out) and start + m < len(seq) and seq[start + m] == out[n + m]:
        m += 1
    return m


def replay(prompt, out, policy, model, choose="earliest"):
    n = rounds = 0
    t = 0.0
    cap = 24
    while n < len(out):
        seq = prompt + out[:n]
        c = candidates(seq)
        k = cap if policy == "adaptive" else policy
        if c:
            if choose == "earliest":
                m = accept(seq, c[0], k, out, n)
            elif choose == "recent":
                m = accept(seq, c[-1], k, out, n)
            else:
                m = max(accept(seq, s, k, out, n) for s in c[:200])
            spine = min(k, len(seq) - (c[0] if choose == "earliest" else c[-1]))
        else:
            m, spine = 0, 0
        if policy == "adaptive":
            cap = min(128, cap * 2) if (c and m >= k) else 24
        t += cost(model, spine + OTHER)
        n += m + 1
        rounds += 1
    return len(out), rounds, t


def main():
    pol = [24, 48, 96, 128, "adaptive"]
    res = {}
    for model, run in RUNS.items():
        for job in ("indic", "world"):
            for ph in ("news", "chat"):
                p = os.path.join(ROOT, run, "specdec_results", f"exp29_{job}", f"{ph}_out.jsonl")
                rows = [json.loads(l) for l in open(p, encoding="utf-8")]
                by = defaultdict(list)
                for r in rows:
                    if r["lang"] != "English":
                        by[r["lang"]].append(r)
                for lang, rs in by.items():
                    for choose in ("earliest", "recent", "best"):
                        for pl in (pol if choose == "earliest" else [24]):
                            T = R = 0
                            tt = 0.0
                            for r in rs[:20]:
                                prompt = [x for x in r["prompt_ids"] if x < 151643]
                                a, b, c = replay(prompt, r["out_ids"], pl, model, choose)
                                T += a; R += b; tt += c
                            res[model, job, ph, lang, choose, str(pl)] = (T / R, T / tt)
    for model in RUNS:
        for job in ("indic", "world"):
            for ph in ("news", "chat"):
                ks = sorted({k[3] for k in res if k[:3] == (model, job, ph)})
                line = []
                base = None
                for choose, pl in [("earliest", str(p)) for p in pol] + [("recent", "24"), ("best", "24")]:
                    tau = np.exp(np.mean([np.log(res[model, job, ph, l, choose, pl][0]) for l in ks]))
                    spd = np.exp(np.mean([np.log(res[model, job, ph, l, choose, pl][1]) for l in ks]))
                    if base is None:
                        base = spd
                    line.append(f"{choose[:4]}{pl}: tau {tau:.2f} spd x{spd / base:.3f}")
                print(f"{model:<4} {job:<5} {ph:<4} | " + " | ".join(line))


if __name__ == "__main__":
    main()
