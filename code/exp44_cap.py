"""Experiment 44: GPU test of CopyRecycle-Cap (the exp42 simulator's best variant, cap1r) on the non-English benchmark.

CopyRecycle-Cap changes CopyRecycle only in rounds where the prompt-lookup match is a single token (a weak copy signal):
the spine is cut from 24 to 8 tokens, the retrieval chains (WAR + SSSD-style) are kept, and the 2-alternatives-of-3
branches are replaced by the Token Recycling best-first tree from the root, which fills the rest of the 64-node budget.
Rounds with a 2- or 3-token match, and rounds without any chain, are unchanged. Exactness is unaffected.

Variants (exp39 harness): goose_off (official Goose), tr (Token Recycling), L4 (CopyRecycle), L4cap (CopyRecycle-Cap).
Data: as exp43 (NEWS, CHAT, TRANS 12 per language at 128 tokens; Spec-Bench 10 per category, HumanEval 30, GSM8K 30,
MGSM bn/ja/ru/te/zh 10 at 256 tokens).

Pass/fail rules (fixed 2026-11-26 before any exp44 run). Groups as exp43; geomean speed per group.
  CAP ADOPT   L4cap / L4 >= 0.99 in every group AND geomean over groups >= 1.02, on both models -> CopyRecycle-Cap
              becomes the method.
  CAP vs TR   L4cap >= tr in TRANS-XX, SB, CHAT-EN (reported per model; the groups where TR led in exp43).
  BENCH       L4cap >= goose_off and >= tr in every non-English group (NEWS-XX, CHAT-XX, TRANS-XX, CM).
  FLOOR, EXACT as exp39.
Run:     SPEC_MODEL=qwen3-4b|qwen3-1.7b SPEC_SHARD=k/N GOOSE_PATH=... python -u code/exp44_cap.py [trial]
Analyse: python code/exp44_cap.py analyze <folders...>
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp43_ccr as x43  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402

x39 = x43.x39
ANALYZE = x43.ANALYZE
TRIAL = x43.TRIAL
VARS = ["goose_off", "tr", "L4", "L4cap"]
GROUPS = x43.GROUPS
NONEN = x43.NONEN
CAP = 8


def pld_match_n(seq, kmax, ngram_max=3):
    """x18.pld_match plus the length n of the matched n-gram (0 = no match)."""
    a = x18.seq_array(seq)
    L = len(a)
    for n in range(min(ngram_max, L - 1), 0, -1):
        if L - n < 1:
            continue
        win = np.lib.stride_tricks.sliding_window_view(a[:L - 1], n)
        hits = np.flatnonzero((win == a[L - n:]).all(1))
        if len(hits):
            s = int(hits[0]) + n
            return a[s: s + kmax].tolist(), n
    return [], 0


if not ANALYZE:
    class CapLadder(x39.Ladder):
        """CopyRecycle (pld spine, TR table, ours builder, retrieval) with the 1-gram-round change above."""

        def __init__(self, V, device, budget=x39.BUDGET):
            super().__init__("pld", "tr", "ours", True, V, device, budget)
            self.cap_rounds = 0

        def propose_tree(self, seq, n, thr):
            chain, nm = pld_match_n(seq, x39.x29.SPINE)
            if nm != 1:
                return super().propose_tree(seq, n, thr)
            self.cap_rounds += 1
            chains = [c for c in self.retr.propose_tree(seq, n, thr) if c] + [chain[:CAP]]
            room = self.budget - x39.x31.n_nodes(chains)
            if room > 0:
                chains += self.adj.tree(seq[-1], room)
            while x39.x31.n_nodes(chains) > self.budget:     # merged trie can only be smaller; guard anyway
                chains.pop()
            self.spine_drafted = []
            return [c for c in chains if c]

    def drafters_for(tok, model):
        V = model.get_output_embeddings().weight.shape[0]
        dev = model.get_output_embeddings().weight.device
        d = x39.drafters_for(tok, model)
        return {"goose_off": d["goose_off"], "tr": d["tr"], "L4": d["L4"], "L4cap": CapLadder(V, dev)}


def analyze(folders):
    rows = x43.load_rows(folders)
    keys = []
    for r in rows:
        if r["lang"] not in keys:
            keys.append(r["lang"])
    e.LANGS = {k: None for k in keys}
    vs = [v for v in VARS if any(v in r["time"] for r in rows)]
    S = x18.speeds(rows, vs)
    G = {}
    for g in GROUPS:
        ks = [k for k in keys if x43.group(k) == g and all((k, v) in S for v in vs)]
        if ks:
            G[g] = {v: x39.gm([S[k, v][0] for k in ks]) for v in vs}
            G[g]["_tau"] = {v: sum(r["ntok"][v] for r in rows if r["lang"] in ks and v in r["ntok"]) /
                            max(1, sum(len(r["rounds"][v]) for r in rows if r["lang"] in ks and v in r["rounds"]))
                            for v in vs}
    L = [f"Exp44 CopyRecycle-Cap: folders {folders}", ""]
    L += x18.table(rows, vs, [("L4cap", "L4"), ("L4cap", "tr"), ("L4cap", "goose_off")], "exp44") + [""]
    for g, d in G.items():
        L.append(f"GROUP {g}: speed " + ", ".join(f"{v} {d[v]:.3f}x" for v in vs) +
                 " | tau " + ", ".join(f"{v} {d['_tau'][v]:.2f}" for v in vs))
    if "L4cap" in vs and "L4" in vs:
        rs = {g: G[g]["L4cap"] / G[g]["L4"] for g in G}
        ok = min(rs.values()) >= 0.99 and x39.gm(list(rs.values())) >= 1.02
        L.append(f"CAP ADOPT: L4cap/L4 {[(g, round(x, 3)) for g, x in rs.items()]}, geomean "
                 f"{x39.gm(list(rs.values())):.3f} -> {'PASS' if ok else 'FAIL'}")
    if "tr" in vs and "L4cap" in vs:
        L.append("CAP vs TR: " + ", ".join(f"{g} {G[g]['L4cap'] / G[g]['tr']:.3f}" for g in ("TRANS-XX", "SB", "CHAT-EN")
                                           if g in G))
    if all(v in vs for v in ("L4cap", "goose_off", "tr")):
        bad = [(g, round(G[g]["L4cap"] / G[g]["goose_off"], 3), round(G[g]["L4cap"] / G[g]["tr"], 3))
               for g in NONEN if g in G]
        ok = all(a >= 1 and b >= 1 for _, a, b in bad)
        L.append(f"BENCH: (group, L4cap/goose_off, L4cap/tr) {bad} -> {'PASS' if ok else 'FAIL'}")
    fl = [f"{k} {v}" for (k, v), sp in S.items() if sp[0] < 0.97 and v in ("L4", "L4cap")]
    L.append(f"FLOOR (L4, L4cap): below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in rows for v, d in r.get("div", {}).items() if v != "goose_off" and d[1] is not None]
    tie = [d for d in divs if d[1] < 0.1 and d[2]]
    L.append(f"EXACT (ours): {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    L.append(f"keys {len(keys)}, rows {len(rows)}")
    text = "\n".join(L)
    print(text)
    return text


def main():
    x34, x3, x25, x23, w, x13 = x39.x34, x39.x3, x39.x25, x39.x23, x39.w, x39.x13
    k, nsh = x34.SHARD.split("/")
    folder = os.path.join(e.RES, f"exp44_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = x34.load_model()
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    drafters = drafters_for(tok, model)
    B, T = x43.prompts(tok)
    allp = x34.shard({**B, **T})
    B = {k_: v for k_, v in allp.items() if k_ in B}
    T = {k_: v for k_, v in allp.items() if k_ in T}
    e.LANGS = {k_: None for k_ in list(B) + list(T)}
    print(f"[exp44] variants {VARS}; keys {[(k_, len(v)) for k_, v in allp.items()]} ({time.time() - t0:.0f}s)",
          flush=True)
    e.NEW_TOKENS = 32
    warm = w.prompt_ids(tok, "Hello")
    ref = w.plain(model, warm, stop)
    for v, d in drafters.items():
        resp, _ = x13.run(model, d, warm, stop, 0.0, False, "English")
        print(f"warm-up {v}: identical to plain {resp == ref}", flush=True)
    sets = lambda key: {v: (v, 0.0, False) for v in VARS}  # noqa: E731
    missing = []
    for ph, P, gen in (("text", T, 128), ("bench", B, 256)):
        if P:
            e.NEW_TOKENS = 32 if TRIAL else gen
            x18.run_phase(model, tok, stop, P, drafters, sets, os.path.join(folder, f"{ph}.jsonl"), ph, missing)
    print(f"[exp44] L4cap 1-gram rounds: {drafters['L4cap'].cap_rounds}", flush=True)
    text = analyze([folder])
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, "exp44_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if ANALYZE:
        analyze(sys.argv[2:])
    else:
        main()
