"""Offline replay simulator for draft-tree ideas on exp42 target traces (fixed in advance in the experiment log).

A trace holds prompt ids, greedy output ids, the target's top-8 after every prompt token (prompt_top[j] predicts
prompt[j+1]) and before every output token (out_top[i] predicts out[i]). Greedy speculative decoding emits exactly the
plain output, so a round accepts the longest tree path equal to the next output tokens, plus one bonus token.

Baseline tree ("cr"): PLD spine (3/2/1-gram, earliest, <= 24) + up to 4 retrieval continuations of the longest
matching suffix (most frequent first, <= 40 nodes) + 2 Token Recycling alternatives of length 3 per spine position,
<= 64 nodes; no chain -> best-first TR tree. TR row of a token = top-8 from the latest verified position where it was
the input (prompt prefill, committed output except the newest token; rows persist across prompts of a key).
Ideas (extra chains in the same budget, or pruning): see IDEAS. Run: python code/sim_tree.py <trace.jsonl.gz> [...]
"""
import gzip
import heapq
import json
import sys
from collections import Counter, defaultdict

import numpy as np

BUDGET, SPINE, RET_NODES = 64, 24, 40
RANKW = list(np.log([0.5, 0.2, 0.1, 0.07, 0.05, 0.04, 0.02, 0.02]))
DIGITS = None  # token ids that contain a digit (filled by load_digits)
WS = None      # word-start token ids (filled by load_ws; screen round 5)


# ------------------------------------------------------------------------------------------------ helpers
def n_nodes(chains):
    seen = set()
    for c in chains:
        for k in range(1, len(c) + 1):
            seen.add(tuple(c[:k]))
    return len(seen)


def accept(chains, target):
    best = 0
    for c in chains:
        m = 0
        while m < len(c) and m < len(target) and c[m] == target[m]:
            m += 1
        best = max(best, m)
    return best


def occurrences(seq, ngram_max=3, with_n=False):
    a = np.asarray(seq)
    L = len(a)
    for n in range(min(ngram_max, L - 1), 0, -1):
        win = np.lib.stride_tricks.sliding_window_view(a[:L - 1], n)
        hits = np.flatnonzero((win == a[L - n:]).all(1))
        if len(hits):
            out = [int(h) + n for h in hits]
            return (out, n) if with_n else out
    return ([], 0) if with_n else []


class TR:
    def __init__(self):
        self.M = {}

    def row(self, t):
        return self.M.get(t, [])

    def tree(self, root, budget):
        heap = [(-RANKW[r], r, [t]) for r, t in enumerate(self.row(root))]
        heapq.heapify(heap)
        nodes, k = [], len(heap)
        while heap and len(nodes) < budget:
            neg, _, path = heapq.heappop(heap)
            nodes.append(path)
            for r, t in enumerate(self.row(path[-1])):
                k += 1
                heapq.heappush(heap, (neg - RANKW[r], k, path + [t]))
        inner = {tuple(p[:-1]) for p in nodes}
        return [p for p in nodes if tuple(p) not in inner]


def fill_branches(chains, seq, rowfn, budget, prune=None):
    used = n_nodes(chains)
    if not chains or used >= budget:
        return chains
    spine = max(chains, key=len)
    prev = [seq[-1]] + spine
    out = list(chains)
    for j in range(len(spine)):
        for t in [x for x in rowfn(prev[j], seq + spine[:j]) if x != spine[j]][:2]:
            if prune and prune(seq + spine[:j], t):
                continue
            br = [t]
            while len(br) < 3:
                r = rowfn(br[-1], seq + spine[:j] + br)
                if not r:
                    break
                br.append(r[0])
            if used + len(br) > budget:
                return out
            out.append(spine[:j] + br)
            used += len(br)
    return out


# ------------------------------------------------------------------------------------------------ simulator
class Sim:
    def __init__(self, ideas):
        self.ideas = set(ideas)
        self.tr = TR()
        self.ccr = {}
        self.hebb = defaultdict(Counter)
        self.bank = {}
        self.bad = set()
        self.conf = {}
        self.lex = defaultdict(Counter)   # word-completion memory: word prefix -> Counter of completions
        self.wfrom = 0

    # word-completion memory (screen round 5) ------------------------------------------------------
    def learn_words(self, toks, final=False):
        """Add the complete words in toks (a word = word-start token + following non-start tokens)."""
        starts = [i for i, t in enumerate(toks) if t in WS]
        ends = starts[1:] + ([len(toks)] if final else [])
        for a, b in zip(starts, ends):
            w = tuple(toks[a:min(b, a + 12)])
            for k in range(1, len(w)):
                self.lex[w[:k]][w[k:]] += 1

    def wcm_chains(self, seq, k):
        i = len(seq) - 1
        while i >= 0 and seq[i] not in WS and len(seq) - i < 12:
            i -= 1
        if i < 0 or seq[i] not in WS:
            return []
        out = []
        for c, _ in self.lex.get(tuple(seq[i:]), Counter()).most_common(k):
            ch = list(c)
            while len(ch) < len(c) + 2:
                r = self.tr.row(ch[-1])
                if not r:
                    break
                ch.append(r[0])
            out.append(ch)
        return out

    # learning from verified positions --------------------------------------------------------------
    def observe(self, ctx, tok_in, top):
        self.tr.M[tok_in] = top
        if "ccr" in self.ideas and len(ctx) >= 3:
            self.ccr[tuple(ctx[-3:])] = top

    def rowfn(self, tok, ctx):
        if "ccr" in self.ideas and len(ctx) >= 3:
            r = self.ccr.get(tuple(ctx[-3:]))
            if r:
                base = self.tr.row(tok)
                return list(dict.fromkeys(r + base))[:8]
        if "hebb" in self.ideas and self.hebb.get(tok):
            h = [t for t, _ in self.hebb[tok].most_common(2)]
            return list(dict.fromkeys(h + self.tr.row(tok)))[:8]
        return self.tr.row(tok)

    # tree ------------------------------------------------------------------------------------------
    def propose(self, seq, state):
        wk = 2 if "wcm2" in self.ideas else 1 if ("wcm" in self.ideas or "wcmtr" in self.ideas) else 0
        if not wk:
            return self.propose0(seq, state)
        if "wcmtr" in self.ideas and occurrences(seq, with_n=True)[1] >= 1:
            return self.propose0(seq, state)
        extra = self.wcm_chains(seq, wk)
        if not extra:
            return self.propose0(seq, state)
        out = []
        for c in extra + self.propose0(seq, state):
            if n_nodes(out + [c]) <= BUDGET:
                out.append(c)
        return out

    def propose0(self, seq, state):
        if "tronly" in self.ideas:
            return self.tr.tree(seq[-1], BUDGET)
        occ, nmatch = occurrences(seq, with_n=True)
        gate = 3 if "gate3" in self.ideas else 2 if "gate2" in self.ideas else 1
        if nmatch < gate:
            return self.tr.tree(seq[-1], BUDGET)
        if "cap16" in self.ideas and nmatch == 1:
            sp = seq[occ[0]:occ[0] + 16]
            return [sp] + [c for c in self.tr.tree(seq[-1], BUDGET - len(sp)) if c[:len(sp)] != sp[:len(c)]]
        S = None
        for v, sp in LADDERS.items():
            if v in self.ideas and nmatch in sp:
                S = sp[nmatch]
        jrs = next((v for v in JRS_VARS if v in self.ideas), None)
        state["jrs"] = None
        if jrs and nmatch >= 1 and (jrs == "jrsall" or nmatch >= 2):
            key = tuple(seq[-nmatch:]) if jrs == "jrs2h" else (nmatch, tuple(seq[-nmatch:]))
            init = 1 if nmatch == 1 else 2
            low = self.conf.get(key, init) <= 1
            S = 8 if low else None
            state["jrs"] = (key, init, seq[occ[0]:occ[0] + (8 if low else SPINE)])
        if S is not None:
            ch = [seq[occ[0]:occ[0] + S]]
            conts = Counter(tuple(seq[o:o + 12]) for o in occ if seq[o:o + 12])
            for c, _ in conts.most_common(4):
                if n_nodes(ch + [list(c)]) <= RET_NODES + len(ch[0]):
                    ch.append(list(c))
            ch = [c for c in ch if c]
            room = BUDGET - n_nodes(ch)
            if room > 0:
                ch += self.tr.tree(seq[-1], room)
            trimmed = []
            for c in ch:
                if n_nodes(trimmed + [c]) <= BUDGET:
                    trimmed.append(c)
            return trimmed
        if "cap1" in self.ideas and nmatch == 1:
            sp = seq[occ[0]:occ[0] + 8]
            return [sp] + [c for c in self.tr.tree(seq[-1], BUDGET - len(sp)) if c[:len(sp)] != sp[:len(c)]]
        chains = []
        if occ:
            spine_len = 48 if "longspine" in self.ideas else SPINE
            chains.append(seq[occ[0]:occ[0] + spine_len])
            conts = Counter(tuple(seq[o:o + 12]) for o in occ if seq[o:o + 12])
            for c, _ in conts.most_common(4):
                if n_nodes(chains + [list(c)]) <= RET_NODES + len(chains[0]):
                    chains.append(list(c))
            if "deadbeat" in self.ideas and state.get("spine_fail") and len(occ) > 1:
                chains.append(seq[occ[1]:occ[1] + SPINE])
        if "skolem" in self.ideas:
            chains += self.skolem(seq)
        if "rebound" in self.ideas and chains:
            sp = chains[0]
            for j in range(len(sp)):
                key = (tuple((seq + sp[:j])[-4:]), sp[j])
                if key in self.bank:
                    chains.append(sp[:j] + [self.bank[key]])
        if "splice" in self.ideas and len(chains) > 1:
            chains += self.splice(seq, chains)
        chains = [c for c in chains if c]
        trimmed = []
        for c in chains:
            if n_nodes(trimmed + [c]) <= BUDGET:
                trimmed.append(c)
        chains = trimmed
        if not chains:
            return self.tr.tree(seq[-1], BUDGET)
        prune = (lambda ctx, t: (tuple(ctx[-2:]), t) in self.bad) if "cdcl" in self.ideas else None
        return fill_branches(chains, seq, self.rowfn, BUDGET, prune)

    def skolem(self, seq, k=4):
        if DIGITS is None:
            return []
        m = [(-1 if t in DIGITS else t) for t in seq]
        if all(x != -1 for x in m[-k:]):
            return []
        key = tuple(m[-k:])
        for i in range(len(m) - k - 1, -1, -1):
            if tuple(m[i:i + k]) == key:
                return [seq[i + k:i + k + 16]]
        return []

    def splice(self, seq, chains):
        text = set(zip(seq, seq[1:]))
        out = []
        a = chains[0]
        for b in chains[1:]:
            for i in range(1, min(len(a), 8)):
                for j in range(1, min(len(b), 8)):
                    if (a[i - 1], b[j]) in text:
                        out.append(a[:i] + b[j:j + 8])
                        break
                if len(out) >= 4:
                    return out
        return out

    # replay ------------------------------------------------------------------------------------------
    def run(self, rec):
        P, out = rec["prompt_ids"], rec["out_ids"]
        ptop, otop = rec["prompt_top"], rec["out_top"]
        for j in range(len(P) - 1):
            self.observe(P[:j + 1], P[j], ptop[j])
        self.observe(P, P[-1], otop[0])
        if WS is not None:
            self.learn_words(P, final=True)
        n, rounds, state = 0, 0, {}
        self.wfrom = 0
        while n < len(out):
            seq = P + out[:n]
            chains = self.propose(seq, state)
            a = accept(chains, out[n:])
            if state.get("jrs"):
                key, init, sp = state["jrs"]
                sa = 0
                while sa < len(sp) and n + sa < len(out) and sp[sa] == out[n + sa]:
                    sa += 1
                ok = sa >= min(2, len(sp), len(out) - n)
                self.conf[key] = min(3, max(0, self.conf.get(key, init) + (1 if ok else -1)))
            # learning from this round (only what a real system would know after verification)
            if "rebound" in self.ideas and chains and n + a < len(out):
                sp = max(chains, key=len)
                if a < len(sp) and sp[:a] == out[n:n + a]:
                    self.bank[(tuple((seq + sp[:a])[-4:]), sp[a])] = out[n + a]
            if "cdcl" in self.ideas and n + a < len(out):
                for c in chains:
                    if len(c) > a and c[:a] == out[n:n + a] and c[a] != out[n + a]:
                        self.bad.add((tuple((seq + c[:a])[-2:]), c[a]))
            state["spine_fail"] = bool(chains) and a < min(len(chains[0]), len(out) - n)
            new = out[n:n + a + 1]
            for i, t in enumerate(new):
                pos = n + i
                if pos + 1 < len(otop) and i < len(new) - 1:
                    self.observe(P + out[:pos + 1], t, otop[pos + 1])
            if n > 0 and n < len(otop):
                self.observe(P + out[:n], out[n - 1], otop[n])
            if "hebb" in self.ideas:
                for x, y in zip(([seq[-1]] + new)[:-1], new):
                    self.hebb[x][y] += 1
            n += a + 1
            rounds += 1
            if WS is not None:      # words of the committed output that are now complete
                st = [i for i in range(self.wfrom, min(n, len(out))) if out[i] in WS]
                if len(st) >= 2:
                    self.learn_words(out[st[0]:st[-1]])
                    self.wfrom = st[-1]
        if WS is not None:
            self.learn_words(out[self.wfrom:], final=True)
        return len(out), rounds


IDEAS = ["rebound", "ccr", "hebb", "cdcl", "deadbeat", "skolem", "splice", "longspine"]


def group(key):
    k = key.split("|")[0]
    if k in ("NEWS", "CHAT", "TRANS"):
        lang = key.split("|")[1]
        return f"{k}-{'EN' if lang == 'English' else 'XX'}"
    return {"SB": "SB", "HumanEval": "CODE", "GSM8K": "MATH", "MGSM": "MATH"}.get(k, k)


def load(paths):
    recs = []
    for p in paths:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            recs += [json.loads(l) for l in f]
    return recs


def evaluate(recs, variants):
    by = defaultdict(list)
    for r in recs:
        by[r["key"]].append(r)
    res = defaultdict(dict)
    for v, ideas in variants.items():
        for key, rs in by.items():
            sim = Sim(ideas)
            T = R = 0
            for r in rs:
                t, k = sim.run(r)
                T += t
                R += k
            res[group(key)].setdefault(v, []).append(T / R)
    return {g: {v: float(np.exp(np.mean(np.log(x)))) for v, x in d.items()} for g, d in res.items()}


def load_digits():
    global DIGITS
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    DIGITS = {i for i, s in enumerate(tok.convert_ids_to_tokens(list(range(len(tok))))) if s and any(ch.isdigit() for ch in s)}


def load_ws():
    global WS
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    WS = {i for i, s in enumerate(tok.convert_ids_to_tokens(list(range(len(tok))))) if s and s[0] in "ĠĊ"}


WCM_VARS = ["wcm", "wcm2", "wcmtr"]


GATES = ["cap1", "cap16", "cap1r"]
# match length n -> spine S, with retrieval chains and Token Recycling fill (screen round 3, 2026-11-27)
LADDERS = {"cap1r": {1: 8}, "c2r": {1: 8, 2: 8}, "c2r16": {1: 8, 2: 16}, "ladder": {1: 8, 2: 16, 3: 24},
           "ladder48": {1: 8, 2: 16, 3: 48}, "c1r4": {1: 4}}
LADDER_VARS = ["c2r", "c2r16", "ladder", "ladder48", "c1r4"]
JRS_VARS = ["jrs2", "jrsall", "jrs2h"]


def main_ladder(paths, names=None):
    names = names or LADDER_VARS
    recs = load(paths)
    variants = {"cr": [], "cap1r": ["cap1r"]}
    # jrs2 / jrs2h keep cap1r for n = 1 rounds; jrsall decides every round itself
    variants.update({g: ([g, "cap1r"] if g in ("jrs2", "jrs2h") + tuple(WCM_VARS) else [g]) for g in names})
    G = evaluate(recs, variants)
    print("tau per group (geomean over keys); ratio vs cap1r")
    rs = defaultdict(list)
    for g in sorted(G):
        print(f"{g:<9} cr {G[g]['cr']:.3f} cap1r {G[g]['cap1r']:.3f} | " +
              " ".join(f"{v} x{G[g][v] / G[g]['cap1r']:.3f}" for v in names))
        for v in names:
            rs[v].append(G[g][v] / G[g]["cap1r"])
    for v in names:
        gm = float(np.exp(np.mean(np.log(rs[v]))))
        print(f"{v}: min x{min(rs[v]):.3f} geomean x{gm:.3f} -> {'ADVANCE' if min(rs[v]) >= 1 and gm >= 1.015 else 'no'}")


def main_gate(paths):
    """Per-round gate on the prompt-lookup match length (fixed in advance 2026-11-26, the experiment log)."""
    recs = load(paths)
    variants = {"cr": []}
    variants.update({g: [g] for g in GATES})
    G = evaluate(recs, variants)
    print("tau per group (geomean over keys); ratio vs cr")
    for g in sorted(G):
        print(f"{g:<9} cr {G[g]['cr']:.3f} | " + " ".join(f"{v} {G[g][v]:.3f} (x{G[g][v] / G[g]['cr']:.3f})"
                                                            for v in GATES))


def main(paths):
    load_digits()
    recs = load(paths)
    variants = {"cr": []}
    variants.update({i: [i] for i in IDEAS})
    G = evaluate(recs, variants)
    print("tau per group (geomean over keys); ratio vs cr")
    for g in sorted(G):
        print(f"{g:<9} cr {G[g]['cr']:.3f} | " + " ".join(f"{i} x{G[g][i] / G[g]['cr']:.3f}" for i in IDEAS))
    passing = []
    for i in IDEAS:
        r = [G[g][i] / G[g]["cr"] for g in G]
        ok = max(r) >= 1.03 and min(r) >= 0.99
        print(f"RULE {i}: max x{max(r):.3f}, min x{min(r):.3f} -> {'PASS' if ok else 'FAIL'}")
        if ok:
            passing.append(i)
    if passing:
        Gf = evaluate(recs, {"cr": [], "final": passing})
        print("FINAL CANDIDATE", passing)
        for g in sorted(Gf):
            print(f"  {g:<9} cr {Gf[g]['cr']:.3f} final {Gf[g]['final']:.3f} x{Gf[g]['final'] / Gf[g]['cr']:.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "ladder":
        main_ladder(sys.argv[2:])
    elif sys.argv[1] == "wcm":
        load_ws()
        main_ladder(sys.argv[2:], WCM_VARS)
    elif sys.argv[1] == "jrs":
        main_ladder(sys.argv[2:], JRS_VARS)
    elif sys.argv[1] == "gate":
        main_gate(sys.argv[2:])
    else:
        main(sys.argv[1:])
