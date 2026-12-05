"""Experiment 43: GPU A/B of the one idea that passed the exp42 offline tournament (CCR), on the non-English benchmark.

CCR (context-keyed recycling): Token Recycling keeps, for every token, the target's top-8 from the latest logit row that
followed it. CCR also keeps the same top-8 under the key of the last 3 tokens (the context ending at that token). When
CopyRecycle grows its 2 alternatives of length 3 per spine position, it first asks for the 3-token-context row and
fills up with the plain token row (deduplicated, 8 entries). The spine, retrieval chains, no-chain fallback (plain TR
tree) and the 64-node budget are unchanged. Exactness is unaffected (greedy tree verification).

Variants (all in the exp39 harness, same verify, same timing):
  goose_off  official Goose @ c5c8bb3 (budget 65)
  tr         Token Recycling alone
  L4         CopyRecycle (= exp39 L4 = ours_g_nc)
  L4ccr      CopyRecycle + CCR
Data (non-English benchmark; 11 languages + English):
  NEWS   XL-Sum, English + hi bn ta te mr ru ar th ja ko vi, 12 per language, 128 new tokens
  CHAT   Aya prompts, the indic + world language sets, 12 per language, 128 new tokens
  TRANS  FLORES-200 devtest English -> X (3 sentences per paragraph), 11 languages, 12 each, 128 new tokens
  SB     Spec-Bench, 10 per category (13); CM: HumanEval 30, GSM8K 30, MGSM bn/ja/ru/te/zh 10 each; 256 new tokens
SPEC_SCALE scales every count.

Pass/fail rules (fixed 2026-11-26 before any exp43 run). Groups: SB, CM, NEWS-EN, NEWS-XX, CHAT-EN, CHAT-XX,
TRANS-XX (groups with keys only); geomean speedup over the keys of a group.
  CCR ADOPT    L4ccr / L4 speed >= 1.03 in at least one group and >= 0.99 in every group -> CCR joins the method;
               otherwise CCR is reported as tested and not adopted.
  BENCH        L4 >= goose_off and L4 >= tr in every non-English group (NEWS-XX, CHAT-XX, TRANS-XX, CM).
  SIM CHECK    tau per group of L4 here vs the exp42 simulator's cr tau (same model): reported, not pass/fail.
  FLOOR, EXACT as exp39.
Run:     SPEC_MODEL=qwen3-4b|qwen3-1.7b SPEC_SHARD=k/N GOOSE_PATH=... python -u code/exp43_ccr.py [trial]
Analyse: python code/exp43_ccr.py analyze <folders...>
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp39_ladder as x39  # noqa: E402  (sets up goose, x18, x25, x29, x31, x34, ... unless analyze)
import exp1_eagle3_languages as e  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402

ANALYZE = x39.ANALYZE
TRIAL = x39.TRIAL
VARS = ["goose_off", "tr", "L4", "L4ccr"]
GROUPS = ["SB", "CM", "NEWS-EN", "NEWS-XX", "CHAT-EN", "CHAT-XX", "TRANS-XX"]
NONEN = ["NEWS-XX", "CHAT-XX", "TRANS-XX", "CM"]
CTX = 3

if not ANALYZE:
    import torch

    import exp21_tree as x21  # noqa: E402

    x29 = x39.x29

    class CCRTable(x39.TRTable):
        """TR matrix plus rows keyed by the last CTX tokens of the context ending at the input token.
        observe() gets the keys of the verified positions from `pending` (set by the drafter when it proposes), or
        builds them from the input itself (prefill: the input is the prompt)."""

        def __init__(self, V):
            super().__init__(V)
            self.V = V
            self.C = {}
            self.keys = None

        def key(self, ctx):
            k = 0
            for t in ctx[-CTX:]:
                k = k * self.V + int(t)
            return k if len(ctx) >= CTX else None

        def observe(self, inp, logits):
            top = logits.topk(x29.TOPK, -1).indices.cpu().numpy()
            ids = inp.tolist() if torch.is_tensor(inp) else [int(t) for t in inp]
            self.M.M[np.asarray(ids, dtype=np.int64)] = top
            keys = self.keys if self.keys is not None and len(self.keys) == len(ids) else \
                [self.key(ids[max(0, j - CTX + 1):j + 1]) for j in range(len(ids))]
            self.keys = None
            self.last = (keys, top)
            for k, r in zip(keys, top):
                if k is not None:
                    self.C[k] = r

        def rewrite(self, idx):
            """Write the rows of the verified positions (indices into the last input) again, so that a rejected node
            with the same CTX-token key never overrides a verified context."""
            keys, top = self.last
            for i in idx:
                if keys[i] is not None:
                    self.C[keys[i]] = top[i]

        def row_ctx(self, ctx):
            base = self.M.row(ctx[-1])
            r = self.C.get(self.key(ctx))
            if r is None:
                return base
            return list(dict.fromkeys([int(x) for x in r] + base))[:len(x39.PRIOR)]

    class CCRLadder(x39.Ladder):
        """CopyRecycle (pld spine, TR table, ours builder, retrieval) with CCR rows in the branch growth."""

        def __init__(self, V, device, budget=x39.BUDGET):
            super().__init__("pld", "tr", "ours", True, V, device, budget)
            self.adj = CCRTable(V)

        def build_ours(self, seq, chains):
            if not chains:
                return self.adj.tree(seq[-1], self.budget)
            used = x39.x31.n_nodes(chains)
            if used >= self.budget:
                return chains
            spine = max(chains, key=len)
            tail = list(seq[-CTX:])
            for j in range(len(spine)):
                ctx = tail + spine[:j]
                for t in [x for x in self.adj.row_ctx(ctx) if x != spine[j]][:2]:
                    br = [t]
                    while len(br) < 3:
                        r = self.adj.row_ctx(ctx + br)
                        if not r:
                            break
                        br.append(r[0])
                    if used + len(br) > self.budget:
                        return chains
                    chains.append(spine[:j] + br)
                    used += len(br)
            return chains

        def propose_tree(self, seq, n, thr):
            chains = super().propose_tree(seq, n, thr)
            toks, par, kids = x21.build_trie(chains)
            root = list(seq[max(0, n - CTX + 1):n + 1])
            ctxs = [root]
            for p, t in zip(par, toks):
                ctxs.append((ctxs[p + 1] + [t])[-CTX:])
            self.adj.keys = [self.adj.key(c) for c in ctxs]
            self.kids = kids if toks else None
            return chains

        def commit_tree(self, n, feats, seq, a, path):
            idx, cur = [0], -1
            if self.kids is not None:
                for tkn in path:
                    cur = self.kids[cur].get(tkn)
                    if cur is None:
                        break
                    idx.append(cur + 1)
            self.adj.rewrite(idx)
            return super().commit_tree(n, feats, seq, a, path)

    def drafters_for(tok, model):
        V = model.get_output_embeddings().weight.shape[0]
        dev = model.get_output_embeddings().weight.device
        d = x39.drafters_for(tok, model)
        return {"goose_off": d["goose_off"], "tr": d["tr"], "L4": d["L4"], "L4ccr": CCRLadder(V, dev)}


# ------------------------------------------------------------------------------------------------------------ data
def prompts(tok):
    """bench keys (256 new tokens) and text keys (128 new tokens)."""
    import exp42_trace as x42
    B, _ = x39.prompts(tok)
    n = x39.n_of(12)
    T = {}
    langs = ["English"] + list(x42.FLORES) if not TRIAL else ["Telugu"]
    for l, v in x18.ood_prompts(tok, langs, n).items():
        T[f"NEWS|{l}"] = v
    e.LANGS = {**e.LANGSETS["indic"], **e.LANGSETS["world"]}
    for l, v in e.prompts(n).items():
        if not TRIAL or l == "Telugu":
            T[f"CHAT|{l}"] = v[:n]
    try:
        T.update({k: v[:n] for k, v in x42.flores_prompts(n).items() if not TRIAL or k == "TRANS|Telugu"})
    except Exception as ex:  # noqa: BLE001
        print("FLORES unavailable:", ex, flush=True)
    return B, T


def group(k):
    head = k.split("|")[0]
    if head in ("NEWS", "CHAT", "TRANS"):
        return f"{head}-{'EN' if k.split('|')[1] == 'English' else 'XX'}"
    if head == "SB":
        return "SB"
    return "CM"


# ------------------------------------------------------------------------------------------------------------ analysis
def load_rows(folders):
    rows = []
    for f in folders:
        for name in ("bench.jsonl", "text.jsonl"):
            p = os.path.join(f, name)
            if os.path.exists(p):
                rows += [r for r in x18.load_merged(p) if "time" in r]
    return rows


def analyze(folders):
    rows = load_rows(folders)
    keys = []
    for r in rows:
        if r["lang"] not in keys:
            keys.append(r["lang"])
    e.LANGS = {k: None for k in keys}
    vs = [v for v in VARS if any(v in r["time"] for r in rows)]
    S = x18.speeds(rows, vs)
    G = {}
    for g in GROUPS:
        ks = [k for k in keys if group(k) == g and all((k, v) in S for v in vs)]
        if ks:
            G[g] = {v: x39.gm([S[k, v][0] for k in ks]) for v in vs}
            G[g]["_tau"] = {v: sum(r["ntok"][v] for r in rows if r["lang"] in ks and v in r["ntok"]) /
                            max(1, sum(len(r["rounds"][v]) for r in rows if r["lang"] in ks and v in r["rounds"]))
                            for v in vs}
    L = [f"Exp43 CCR A/B: folders {folders}", ""]
    L += x18.table(rows, vs, [("L4ccr", "L4"), ("L4", "goose_off"), ("L4", "tr")], "exp43") + [""]
    for g, d in G.items():
        L.append(f"GROUP {g}: speed " + ", ".join(f"{v} {d[v]:.3f}x" for v in vs) +
                 " | tau " + ", ".join(f"{v} {d['_tau'][v]:.2f}" for v in vs))
    if "L4ccr" in vs and "L4" in vs:
        rs = {g: G[g]["L4ccr"] / G[g]["L4"] for g in G}
        ok = max(rs.values()) >= 1.03 and min(rs.values()) >= 0.99
        L.append(f"CCR ADOPT: L4ccr/L4 {[(g, round(x, 3)) for g, x in rs.items()]} -> {'PASS' if ok else 'FAIL'}")
    if all(v in vs for v in ("L4", "goose_off", "tr")):
        bad = [(g, round(G[g]["L4"] / G[g]["goose_off"], 3), round(G[g]["L4"] / G[g]["tr"], 3))
               for g in NONEN if g in G]
        ok = all(a >= 1 and b >= 1 for _, a, b in bad)
        L.append(f"BENCH: (group, L4/goose_off, L4/tr) {bad} -> {'PASS' if ok else 'FAIL'}")
    fl = [f"{k} {v}" for (k, v), sp in S.items() if sp[0] < 0.97 and v in ("L4", "L4ccr")]
    L.append(f"FLOOR (L4, L4ccr): below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in rows for v, d in r.get("div", {}).items() if v != "goose_off" and d[1] is not None]
    tie = [d for d in divs if d[1] < 0.1 and d[2]]
    L.append(f"EXACT (ours): {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    L.append(f"keys {len(keys)}, rows {len(rows)}")
    text = "\n".join(L)
    print(text)
    return text


# ------------------------------------------------------------------------------------------------------------ main
def main():
    x34, x3, x25, x23, w, x13 = x39.x34, x39.x3, x39.x25, x39.x23, x39.w, x39.x13
    k, nsh = x34.SHARD.split("/")
    folder = os.path.join(e.RES, f"exp43_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = x34.load_model()
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    drafters = drafters_for(tok, model)
    B, T = prompts(tok)
    allp = x34.shard({**B, **T})
    B = {k_: v for k_, v in allp.items() if k_ in B}
    T = {k_: v for k_, v in allp.items() if k_ in T}
    e.LANGS = {k_: None for k_ in list(B) + list(T)}
    print(f"[exp43] variants {VARS}; keys {[(k_, len(v)) for k_, v in allp.items()]} ({time.time() - t0:.0f}s)",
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
    text = analyze([folder])
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, "exp43_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if ANALYZE:
        analyze(sys.argv[2:])
    else:
        main()
