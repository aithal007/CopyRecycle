"""Experiment 39: the Goose -> ours ladder. Which design change makes ours_g_nc faster than official Goose?

Why: exp33/34/37 show ours_g_nc beats the official Goose code by +7-38% with no corpus. The gain is algorithmic: on
Qwen3-4B Spec-Bench/HumanEval/GSM8K/MGSM, tokens per round are 2.83-3.10 (ours) vs 2.37 (official), while ours spends
more time per round. Our tree differs from official Goose in four parts; we need to know which one matters.

  spine   cm  = official ContextMatcher (5/4/3-gram, first occurrence, <= 20 tokens) with the official confidence
                schedule and chain extension;
          pld = ours: prompt lookup over 3/2/1-gram contexts, earliest occurrence, <= 24 tokens.
  table   goose = official AdjacencyTable (top-10, bigram tier, softmax scores, prefill harvest);
          tr    = ours: Token Recycling matrix (top-8 of the last logit row after the token), rank-prior scores
                  [0.5, 0.2, 0.1, 0.07, 0.05, 0.04, 0.02, 0.02] where a builder needs scores.
  builder goose = official build_spine_tree (spine share from the spine-acceptance EMA, root alternatives, harmonic
                  split along the spine, score-driven breadth-first growth, min_score 0.01, depth <= 6);
          ours  = exp31: 2 table alternatives at every spine position, each grown greedily to 3 tokens; no chain ->
                  best-first table tree.
  retr    + = word-aligned retrieval (20 nodes) + SSSD-style retrieval (20 nodes) over the prompt and the output so far
              (no corpus; exp31's ours_g_nc parts).
All in our harness (same verify, same cache handling, same timing), 64 drafted nodes, each variant its own table.

Variants:
  goose_off  official goose.decode, node_budget = max_extended_chain = 65 (64 drafted nodes; reference)
  tr         Token Recycling alone (reference)
  L0  cm  + goose + goose        (official Goose rebuilt in our harness)
  L1  pld + goose + goose        (swap the spine source)
  L2  pld + tr    + goose        (swap the table)
  L3  pld + tr    + ours         (swap the builder: = our Goose-style reimplementation)
  L4  pld + tr    + ours + retr  (add retrieval chains: = ours_g_nc)
  o_cm, o_gtab, o_gbld           L4 with one part put back to the official one (leave-one-out).
Data: Spec-Bench (10 per category, 13), HumanEval 30, GSM8K 30, MGSM bn/ja/ru/te/zh 10 each (256 new tokens);
XL-Sum news (12 per language; Indic: Hindi Bengali Tamil Telugu Marathi; world: Russian Arabic Thai Japanese Korean
Vietnamese; 128 new tokens). SPEC_SCALE scales every count (P100 run: 0.5). Shard 0 also measures the verify cost.

Pass/fail rules (fixed 2026-11-23 before any exp39 run). Groups: SB (13 categories), CM (HumanEval, GSM8K, 5 MGSM),
INDIC (5 news), WORLD (6 news); geomean speedup over the keys of a group.
  HARNESS        tokens per round of L0 within 0.95-1.05 x goose_off, pooled over all keys (the rebuilt official
                 tree behaves like the released code).
  OURS > GOOSE   L4 >= goose_off in all 4 groups (repeat of the main claim on a fresh session).
  STEP k         ratio L_k / L_(k-1), k = 1..4, per group. MATTERS if >= 1.03 in >= 2 groups; HURTS if <= 0.97 in
                 >= 2 groups; else SMALL. Same labels for L4 / o_x (leave-one-out: the part is NEEDED if MATTERS).
  MAIN CAUSE     the step with the largest geomean (over groups) speed ratio; reported, not pass/fail.
  REPEAT (two 4B runs, analyze-repeat)  L4 / goose_off per group differs by <= 5% between the runs.
  P100 (P100 run)  L4 >= goose_off in all groups present.
  FLOOR, EXACT, OFFICIAL EXACT as before.
Run:     SPEC_MODEL=qwen3-4b|qwen3-1.7b SPEC_SHARD=k/N GOOSE_PATH=... python -u code/exp39_ladder.py [trial]
Analyse: python code/exp39_ladder.py analyze <folders...> | analyze-repeat <run A folders> -- <run B folders>
"""
import dataclasses
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("GOOSE_PATH"):
    sys.path.insert(0, os.environ["GOOSE_PATH"])
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402

ANALYZE = len(sys.argv) > 1 and sys.argv[1].startswith("analyze")
if not ANALYZE:
    import heapq  # noqa: E402

    import goose  # noqa: E402
    from goose.adjacency import AdjacencyTable  # noqa: E402
    from goose.context_match import ContextMatcher, match_confidence  # noqa: E402
    from goose.decoding import CHAIN_EXTENSION_CONFIDENCE  # noqa: E402
    from goose.tree import build_spine_tree  # noqa: E402

    import exp21_tree as x21  # noqa: E402
    import exp23_fertility_tree as x23  # noqa: E402
    import exp25_war as x25  # noqa: E402
    import exp29_goose as x29  # noqa: E402
    import exp30_scale as x30  # noqa: E402
    import exp31_oursg as x31  # noqa: E402
    import exp33_official_goose as x33  # noqa: E402
    import exp34_bench as x34  # noqa: E402
    import exp37_fair as x37  # noqa: E402
    import exp3_train_draft_head as x3  # noqa: E402
    import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
TRIAL = "trial" in sys.argv[1:]
SCALE = float(os.environ.get("SPEC_SCALE", 1.0))
BUDGET = 64
LADDER = {"L0": ("cm", "goose", "goose", False), "L1": ("pld", "goose", "goose", False),
          "L2": ("pld", "tr", "goose", False), "L3": ("pld", "tr", "ours", False),
          "L4": ("pld", "tr", "ours", True), "o_cm": ("cm", "tr", "ours", True),
          "o_gtab": ("pld", "goose", "ours", True), "o_gbld": ("pld", "tr", "goose", True)}
VARS = ["goose_off", "tr"] + list(LADDER)
STEPS = [("L1", "L0", "spine cm -> pld"), ("L2", "L1", "table goose -> tr"), ("L3", "L2", "builder goose -> ours"),
         ("L4", "L3", "+ retrieval chains")]
LOO = [("L4", "o_cm", "spine (pld vs cm)"), ("L4", "o_gtab", "table (tr vs goose)"),
       ("L4", "o_gbld", "builder (ours vs goose)")]
INDIC = ["Hindi", "Bengali", "Tamil", "Telugu", "Marathi"]
WORLD = ["Russian", "Arabic", "Thai", "Japanese", "Korean", "Vietnamese"]
MGSM = ["bn", "ja", "ru", "te", "zh"]
PRIOR = [0.5, 0.2, 0.1, 0.07, 0.05, 0.04, 0.02, 0.02]


def n_of(k):
    return 1 if TRIAL else max(1, int(round(k * SCALE)))


# ------------------------------------------------------------------------------------------------------------ tables
if not ANALYZE:
    def best_first(row, root, prev, budget):
        """x29.Adjacency.tree over any row(t, prev) function (bigram context used for the first level only)."""
        heap = [(-x29.RANKW[r], r, [t]) for r, t in enumerate(row(root, prev)[:len(x29.RANKW)])]
        heapq.heapify(heap)
        nodes, k = [], len(heap)
        while heap and len(nodes) < budget:
            neg, _, path = heapq.heappop(heap)
            nodes.append(path)
            for r, t in enumerate(row(path[-1], None)[:len(x29.RANKW)]):
                k += 1
                heapq.heappush(heap, (neg - x29.RANKW[r], k, path + [t]))
        inner = {tuple(p[:-1]) for p in nodes}
        return [p for p in nodes if tuple(p) not in inner]

    class TRTable:
        """Our Token Recycling matrix behind both interfaces (ours: row/tree/observe; official: successors)."""

        def __init__(self, V):
            self.M = x29.Adjacency(V)
            self.pending = None

        def observe(self, inp, logits):
            self.pending = None
            self.M.observe(inp, logits)

        def row(self, t, prev=None):
            return self.M.row(t)

        def tree(self, root, budget, prev=None):
            return self.M.tree(root, budget)

        def successors(self, t, prev_token=None, limit=None):
            return list(zip(self.M.row(t), PRIOR))[:limit or len(PRIOR)]

        def has_successors(self, t, prev_token=None):
            return bool(self.M.row(t))

    class GooseTable:
        """The official AdjacencyTable behind both interfaces. observe() takes the parents of the verified tree from
        `pending` (set by the drafter when it proposes), so the bigram tier sees (parent, node) pairs as in goose."""

        def __init__(self, V, device):
            self.T = AdjacencyTable(V, 10, device)
            self.pending = None

        def observe(self, inp, logits):
            ids = inp.tolist() if torch.is_tensor(inp) else [int(t) for t in inp]
            prev = self.pending if self.pending is not None and len(self.pending) == len(ids) else [None] + ids[:-1]
            self.pending = None
            self.T.observe(ids, logits, prev)

        def row(self, t, prev=None):
            return [i for i, _ in self.T.successors(t, prev_token=prev, limit=len(PRIOR))]

        def tree(self, root, budget, prev=None):
            return best_first(self.row, root, prev, budget)

        def successors(self, t, prev_token=None, limit=None):
            return self.T.successors(t, prev_token=prev_token, limit=limit)

        def has_successors(self, t, prev_token=None):
            return self.T.has_successors(t, prev_token=prev_token)

    def leaf_paths(T):
        out = []
        for i in range(1, T.n_nodes):
            if not T.children[i]:
                p, k = [], i
                while k > 0:
                    p.append(T.tokens[k])
                    k = T.parents[k]
                out.append(p[::-1])
        return out

    class Ladder:
        """One configurable tree drafter: spine source x table x builder x retrieval (see the module docstring)."""
        tree, hidden = True, False

        def __init__(self, spine, table, builder, retr, V, device, budget=BUDGET):
            self.spine_kind, self.builder, self.budget = spine, builder, budget
            self.adj = GooseTable(V, device) if table == "goose" else TRTable(V)
            self.retr = x25.Union([x25.WARDraft([], 20, x25.Vocab()), x25.SSSDBudget([], 20)]) if retr else None
            self.cfg = goose.GooseConfig(node_budget=budget + 1, max_extended_chain=budget + 1)
            self.ema, self.spine_drafted = 0.5, []

        # --- spine sources
        def start(self, seq, P, feats, lang=None):
            if self.retr:
                self.retr.start(seq, P, None, lang)
            self.cm = ContextMatcher(self.cfg.ngram_lengths, self.cfg.max_chain, self.cfg.long_match)
            self.cm_pos, self.ema = 0, 0.5

        def spine(self, seq):
            """(chain, confidence) as the official session computes them (cm), or our PLD chain (pld)."""
            if self.spine_kind == "pld":
                ch = x18.pld_match(seq, kmax=x29.SPINE)
                return ch, match_confidence(len(ch), False, self.cfg.long_match)
            self.cm.extend(seq[self.cm_pos:])
            self.cm_pos = len(seq)
            ch = list(self.cm.propose(seq))
            if not ch:
                return [], 0.0
            conf = self.cm.confidence(seq, ch)
            if conf > CHAIN_EXTENSION_CONFIDENCE and self.builder == "goose":   # official _extend_chain
                limit, ext, drafted, sat = int(self.cfg.max_extended_chain * conf), list(ch), list(seq) + ch, conf >= 1
                while len(ext) < limit:
                    f = self.cm.propose(drafted)
                    if not f:
                        break
                    still = not sat or self.cm.confidence(drafted, f) >= 1.0
                    ext += f
                    drafted += f
                    if not still:
                        break
                ch = ext
            return ch, conf

        # --- builders
        def build_ours(self, seq, chains):
            if not chains:
                return self.adj.tree(seq[-1], self.budget, seq[-2] if len(seq) > 1 else None)
            used = x31.n_nodes(chains)
            if used >= self.budget:
                return chains
            spine = max(chains, key=len)
            prev = [seq[-1]] + spine
            pp = [seq[-2] if len(seq) > 1 else None] + prev
            for j in range(len(spine)):
                for t in [x for x in self.adj.row(prev[j], pp[j]) if x != spine[j]][:2]:
                    br, before = [t], prev[j]
                    while len(br) < 3:
                        r = self.adj.row(br[-1], before)
                        if not r:
                            break
                        before = br[-1]
                        br.append(r[0])
                    if used + len(br) > self.budget:
                        return chains
                    chains.append(spine[:j] + br)
                    used += len(br)
            return chains

        def build_goose(self, seq, extras, chain, conf):
            """Official build_spine_tree with the room left after the retrieval chains; official routing: no table
            entry for the anchor -> verify the chain alone (or nothing)."""
            room = self.budget - (x31.n_nodes(extras) if extras else 0)
            if not chain and extras:
                chain = max(extras, key=len)
                conf = match_confidence(len(chain), False, self.cfg.long_match)
            prev = seq[-2] if len(seq) > 1 else None
            if room < 1 or not self.adj.has_successors(seq[-1], prev):
                return extras + ([chain[:max(room, 0)]] if chain and room > 0 else []), []
            cfg = dataclasses.replace(self.cfg, node_budget=room + 1, max_extended_chain=room + 1,
                                      max_chain=min(self.cfg.max_chain, room + 1))
            T = build_spine_tree(self.adj, seq[-1], prev, chain, cfg, confidence=conf, spine_accept_rate=self.ema)
            return extras + leaf_paths(T), T.tokens[1:T.spine_end]

        def propose_tree(self, seq, n, thr):
            extras = [c for c in self.retr.propose_tree(seq, n, thr) if c] if self.retr else []
            chain, conf = self.spine(seq)
            if self.builder == "ours":
                chains = extras + ([chain[:x29.SPINE]] if chain else [])
                chains, self.spine_drafted = self.build_ours(seq, chains), []
            else:
                chains, self.spine_drafted = self.build_goose(seq, extras, chain, conf)
            chains = [c for c in chains if c]
            if isinstance(self.adj, GooseTable):            # parents of every verified position, for the bigram tier
                toks, par, _ = x21.build_trie(chains)
                anchor = seq[n]
                self.adj.pending = [seq[n - 1] if n > 0 else None] + [anchor if p < 0 else toks[p] for p in par]
            return chains

        def commit_tree(self, n, feats, seq, a, path):
            if self.retr:
                self.retr.commit_tree(n, feats, seq, a, path)
            if self.spine_drafted:                          # official spine-acceptance EMA
                k = 0
                while k < min(len(path), len(self.spine_drafted)) and path[k] == self.spine_drafted[k]:
                    k += 1
                al = self.cfg.ema_alpha
                self.ema = al * k / len(self.spine_drafted) + (1 - al) * self.ema

    def drafters_for(tok, model):
        V = model.get_output_embeddings().weight.shape[0]
        dev = model.get_output_embeddings().weight.device
        d = {"goose_off": x37.OfficialGooseCfg(tok, model, BUDGET + 1), "tr": x29.TRDraft(x29.Adjacency(V))}
        for name, (s, t, b, r) in LADDER.items():
            d[name] = Ladder(s, t, b, r, V, dev)
        return d


# ------------------------------------------------------------------------------------------------------------ data
def prompts(tok):
    """bench keys (256 new tokens) and news keys (128 new tokens)."""
    full = x34.prompts()
    B = {}
    for k, v in full.items():
        if k.startswith("SB|"):
            B[k] = v[:n_of(10)]
        elif k in ("HumanEval", "GSM8K"):
            B[k] = v[:n_of(30)]
        elif k.startswith("MGSM|") and k.split("|")[1] in MGSM:
            B[k] = v[:n_of(10)]
    langs = INDIC + WORLD if not TRIAL else ["Telugu"]
    N = {f"NEWS|{l}": v for l, v in x18.ood_prompts(tok, langs, n_of(12)).items()}
    return B, N


def group(k):
    if k.startswith("SB|"):
        return "SB"
    if k in ("HumanEval", "GSM8K") or k.startswith("MGSM|"):
        return "CM"
    return "INDIC" if k.split("|")[-1] in INDIC else "WORLD"


# ------------------------------------------------------------------------------------------------------------ analysis
def gm(xs):
    return float(np.exp(np.mean(np.log(xs)))) if len(xs) else float("nan")


def load_rows(folders):
    rows = []
    for f in folders:
        for name in ("bench.jsonl", "news.jsonl"):
            p = os.path.join(f, name)
            if os.path.exists(p):
                rows += [r for r in x18.load_merged(p) if "time" in r]
    return rows


def summary(folders):
    return summary_vars(folders, VARS)


def summary_vars(folders, vars_):
    """{group: {variant: geomean speed}}, pooled tau per variant, S, rows, variants present."""
    rows = load_rows(folders)
    keys = []
    for r in rows:
        if r["lang"] not in keys:
            keys.append(r["lang"])
    e.LANGS = {k: None for k in keys}
    vs = [v for v in vars_ if any(v in r["time"] for r in rows)]
    S = x18.speeds(rows, vs)
    G = {}
    for g in ("SB", "CM", "INDIC", "WORLD"):
        ks = [k for k in keys if group(k) == g and all((k, v) in S for v in vs)]
        if ks:
            G[g] = {v: gm([S[k, v][0] for k in ks]) for v in vs}
    tau = {v: sum(r["ntok"][v] for r in rows if v in r["ntok"]) / max(1, sum(len(r["rounds"][v]) for r in rows
                                                                             if v in r["rounds"])) for v in vs}
    return G, tau, S, rows, vs


def label(rs):
    if sum(x >= 1.03 for x in rs) >= 2:
        return "MATTERS"
    if sum(x <= 0.97 for x in rs) >= 2:
        return "HURTS"
    return "SMALL"


def analyze(folders, p100=False):
    G, tau, S, rows, vs = summary(folders)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU (analysis)"
    L = [f"Exp39 ladder: folders {folders}; analysed on {gpu}", ""]
    keys = list(e.LANGS)
    L += x18.table(rows, vs, [("L4", "goose_off"), ("L0", "goose_off")], "ladder") + [""]
    for g, d in G.items():
        L.append(f"GEOMEAN {g}: " + ", ".join(f"{v} {x:.3f}x" for v, x in d.items()))
    L.append("TOKENS PER ROUND (pooled): " + ", ".join(f"{v} {t:.2f}" for v, t in tau.items()))
    if "L0" in tau and "goose_off" in tau:
        r = tau["L0"] / tau["goose_off"]
        L.append(f"HARNESS: tau L0 / goose_off = {r:.3f} (need 0.95-1.05) -> {'PASS' if 0.95 <= r <= 1.05 else 'FAIL'}")
    if "L4" in vs:
        ok = [G[g]["L4"] >= G[g]["goose_off"] for g in G]
        name = "P100: L4 >= goose_off" if p100 else "OURS > GOOSE: L4 >= goose_off"
        L.append(f"{name} in all groups {[(g, round(G[g]['L4'] / G[g]['goose_off'], 3)) for g in G]} -> "
                 f"{'PASS' if ok and all(ok) else 'FAIL'}")
    best = None
    for a, b, what in STEPS + LOO:
        if a in vs and b in vs:
            rs = [G[g][a] / G[g][b] for g in G]
            tr_ = tau[a] / tau[b]
            kind = "STEP" if (a, b, what) in STEPS else "LOO"
            L.append(f"{kind} {a}/{b} ({what}): speed ratio per group "
                     f"{[(g, round(x, 3)) for g, x in zip(G, rs)]}, tau ratio {tr_:.3f} -> {label(rs)}"
                     + (" (part NEEDED)" if kind == "LOO" and label(rs) == "MATTERS" else ""))
            if kind == "STEP" and (best is None or gm(rs) > best[0]):
                best = (gm(rs), what)
    if best:
        L.append(f"MAIN CAUSE: {best[1]} (geomean speed ratio {best[0]:.3f})")
    fl = [f"{k} {v}" for (k, v), sp in S.items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    for name, keep in (("OFFICIAL EXACT", lambda v: v == "goose_off"), ("EXACT (ours)", lambda v: v != "goose_off")):
        divs = [d for r in rows for v, d in r.get("div", {}).items() if keep(v) and d[1] is not None]
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"{name}: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
                 f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    vc = [os.path.join(f, "verify_cost.json") for f in folders if os.path.exists(os.path.join(f, "verify_cost.json"))]
    for p in vc:
        c = json.load(open(p))
        base = c["1"]
        L.append("VERIFY COST (ms at 400 cached tokens; x q=1): " + ", ".join(f"q={q} {t:.1f} ({t / base:.2f})"
                                                                           for q, t in c.items()))
    L.append(f"keys {len(keys)}, rows {len(rows)}")
    text = "\n".join(L)
    print(text)
    return text


def analyze_repeat(a, b):
    Ga, _, _, _, _ = summary(a)
    Gb, _, _, _, _ = summary(b)
    out = []
    for g in Ga:
        if g in Gb:
            ra, rb = Ga[g]["L4"] / Ga[g]["goose_off"], Gb[g]["L4"] / Gb[g]["goose_off"]
            d = abs(np.log(ra / rb))
            out.append(f"REPEAT {g}: L4/goose_off run A {ra:.3f}, run B {rb:.3f} -> "
                       f"{'PASS' if d <= np.log(1.05) else 'FAIL'}")
            out.append(f"   speeds A: " + ", ".join(f"{v} {x:.3f}" for v, x in Ga[g].items()))
            out.append(f"   speeds B: " + ", ".join(f"{v} {x:.3f}" for v, x in Gb[g].items()))
    print("\n".join(out))


# ------------------------------------------------------------------------------------------------------------ main
def main():
    k, nsh = x34.SHARD.split("/")
    folder = os.path.join(e.RES, f"exp39_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = x34.load_model()
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    if k == "0" and not os.path.exists(os.path.join(folder, "verify_cost.json")):
        x30.TRIAL = TRIAL
        c = x30.verify_cost(model, 400)
        json.dump({str(q): t for q, t in c.items()}, open(os.path.join(folder, "verify_cost.json"), "w"))
        print("verify cost", c, flush=True)
    drafters = drafters_for(tok, model)
    B, N = prompts(tok)
    allp = x34.shard({**B, **N})
    B = {k_: v for k_, v in allp.items() if k_ in B}
    N = {k_: v for k_, v in allp.items() if k_ in N}
    e.LANGS = {k_: None for k_ in list(B) + list(N)}
    print(f"[exp39] variants {VARS}; keys {[(k_, len(v)) for k_, v in allp.items()]} ({time.time() - t0:.0f}s)",
          flush=True)
    e.NEW_TOKENS = 32
    warm = w.prompt_ids(tok, "Hello")
    ref = w.plain(model, warm, stop)
    for v, d in drafters.items():
        resp, _ = x13.run(model, d, warm, stop, 0.0, False, "English")
        print(f"warm-up {v}: identical to plain {resp == ref}", flush=True)
    sets = lambda key: {v: (v, 0.0, False) for v in VARS}  # noqa: E731
    missing = []
    for ph, P, gen in (("bench", B, 256), ("news", N, 128)):
        if P:
            e.NEW_TOKENS = 32 if TRIAL else gen
            x18.run_phase(model, tok, stop, P, drafters, sets, os.path.join(folder, f"{ph}.jsonl"), ph, missing)
    text = analyze([folder], p100="P100" in torch.cuda.get_device_name(0))
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, "exp39_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if ANALYZE and sys.argv[1] == "analyze-repeat":
        i = sys.argv.index("--")
        analyze_repeat(sys.argv[2:i], sys.argv[i + 1:])
    elif ANALYZE:
        analyze(sys.argv[2:], p100="p100" in " ".join(sys.argv[2:]).lower())
    else:
        main()
