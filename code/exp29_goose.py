"""Experiment 29: training-free multi-source baselines (Token Recycling, Goose-style tree) vs ours; outputs saved.

Why: Goose is the closest related method to our `ours` union tree: a training-free tree whose spine is a
context n-gram (PLD) match and whose branches are Token Recycling alternatives. It is an important baseline.
Variants (all greedy, exact; tree verification with one 4D-masked forward per round):
  pld      prompt lookup, chain of up to 7 (transformers semantics)
  sssd64   SSSD-style token retrieval (prompt + corpus + previous replies), 64-node tree
  tr       Token Recycling-style: adjacency matrix M[token] = top-8 next tokens from every verified logit row (kept across
           requests, as in the original); best-first tree of 64 nodes from M, rank weights 0.5, 0.2, 0.1, ...
  goose    Goose-style (our reimplementation from its published description): spine = PLD match up to 24 tokens; at every
           spine node, 2 TR alternatives (each extended greedily by M to 3 tokens) as branches; 64 nodes; no spine -> tr
  ours     exp25 ours (word-aligned + SSSD-style retrieval, one tree, 32 + 32)
  ours_tr  ours, and the tr tree when every retrieval source is empty
Phases: news (XL-Sum, 40), chat (Aya, 40; corpus = exp17 target answers); indic job also romanized news (5 languages,
30) and Spec-Bench English (first turn, 10 per category). Plain outputs of every prompt are saved (`*_out.jsonl`:
prompt ids, output ids, text) for text-level copy-rate analysis.

Pass/fail rules (fixed 2026-11-21 before the run):
  OURS >= GOOSE (chat)    ours >= goose in >= n-1 of the non-English chat languages (the corpus is our advantage: say so).
  OURS >= GOOSE (news)    ours >= 0.98 x goose in >= n-1 of the non-English news languages.
  TR FALLBACK HELPS       ours_tr >= 1.02 x ours on English chat; ours_tr >= 0.98 x ours in >= n-1 NE chat languages.
  SPEC-BENCH              reported only (English; no rule).
  FLOOR, EXACT            as before.
Run: SPEC_JOB=indic SPEC_LANGSET=indic SPEC_CONFIG=qwen3-4b SPEC_PREV=<exp17_indic> python -u code/exp29_goose.py [trial]
"""
import heapq
import json
import os
import sys
import time
import urllib.request
from collections import Counter

import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402
import exp24_fair as x24  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp26_sweep as x26  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
PREV = x18.PREV
VARS = ["pld", "sssd64", "tr", "goose", "ours", "ours_tr"]
TOPK = 8
RANKW = [float(v) for v in np.log([0.5, 0.2, 0.1, 0.07, 0.05, 0.04, 0.02, 0.02])]
BUDGET = int(os.environ.get("SPEC_BUDGET", 64))
SPINE = 24
SB_URL = "https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl"


# ------------------------------------------------------------------------------------------------ Token Recycling matrix
class Adjacency:
    """M[token] = the target's top-8 next tokens after `token`, from the most recent logit row that followed it."""

    def __init__(self, vocab):
        self.M = np.full((vocab, TOPK), -1, dtype=np.int64)

    def observe(self, inp, logits):
        top = logits.topk(TOPK, -1).indices.cpu().numpy()
        if torch.is_tensor(inp):
            inp = inp.detach().cpu().numpy()
        self.M[np.asarray(inp, dtype=np.int64)] = top

    def row(self, t):
        r = self.M[t]
        return [int(x) for x in r if x >= 0]

    def tree(self, root, budget):
        """Best-first tree below `root`: node score = sum of log rank weights on its path; <= budget nodes. Chains."""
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


class TRDraft:
    tree, hidden = True, False

    def __init__(self, adj, budget=BUDGET):
        self.adj, self.budget = adj, budget

    def start(self, seq, P, feats, lang=None):
        pass

    def propose_tree(self, seq, n, thr):
        return self.adj.tree(seq[-1], self.budget)

    def commit_tree(self, n, feats, seq, a, path):
        pass


class GooseDraft:
    """Spine = PLD match (up to 24); at each spine position, the 2 best TR alternatives that differ from the spine token,
    each extended greedily by M to 3 tokens; total <= budget nodes. No PLD match -> the TR tree."""
    tree, hidden = True, False

    def __init__(self, adj, budget=BUDGET):
        self.adj, self.budget = adj, budget

    def start(self, seq, P, feats, lang=None):
        pass

    def propose_tree(self, seq, n, thr):
        spine = x18.pld_match(seq, kmax=SPINE)
        if not spine:
            return self.adj.tree(seq[-1], self.budget)
        chains, used = [spine], len(spine)
        prev = [seq[-1]] + spine
        for j in range(len(spine)):
            for t in [x for x in self.adj.row(prev[j]) if x != spine[j]][:2]:
                br = [t]
                while len(br) < 3:
                    r = self.adj.row(br[-1])
                    if not r:
                        break
                    br.append(r[0])
                if used + len(br) > self.budget:
                    return chains
                chains.append(spine[:j] + br)
                used += len(br)
        return chains

    def commit_tree(self, n, feats, seq, a, path):
        pass


class UnionTR(x25.Union):
    """exp25 Union; the TR tree only when every retrieval source is empty."""

    def __init__(self, parts, adj):
        super().__init__(parts)
        self.adj, self.tr_rounds = adj, 0

    def propose_tree(self, seq, n, thr):
        chains = super().propose_tree(seq, n, thr)
        if not chains:
            chains = self.adj.tree(seq[-1], BUDGET)
            self.tr_rounds += bool(chains)
        return chains


# ------------------------------------------------------------------- run_tree with logit observation (TR needs logits)
_tree = x21.run_tree


@torch.no_grad()
def run_tree_obs(model, dr, ids, stop, thr, fallback=False, lang=None):
    adj = getattr(dr, "adj", None)
    if adj is None:
        return _tree(model, dr, ids, stop, thr, fallback, lang)
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True)
    adj.observe(ids[0], out.logits[0])
    P = ids.shape[1]
    seq = ids[0].tolist() + [int(out.logits[0, -1].argmax())]
    dr.start(seq, P, None, lang)
    rounds, dtype = [], next(model.parameters()).dtype
    while len(seq) - P < e.NEW_TOKENS and seq[-1] not in stop:
        n = len(seq) - 1
        chains = [c for c in dr.propose_tree(seq, n, thr) if c]
        toks, par, kids = x21.build_trie(chains)
        past = cache.get_seq_length()
        inp = [seq[n]] + toks
        if toks:
            mask, pos = x21.tree_inputs(toks, par, past, dtype)
            out = model(torch.tensor([inp], device=DEVICE), past_key_values=cache, use_cache=True,
                        attention_mask=mask, position_ids=pos)
        else:
            out = model(torch.tensor([inp], device=DEVICE), past_key_values=cache, use_cache=True)
        adj.observe(inp, out.logits[0])
        g = out.logits[0].argmax(-1).tolist()
        cur, rows, new = -1, [0], []
        while True:
            t = g[cur + 1]
            nxt = kids[cur].get(t) if toks else None
            new.append(t)
            if nxt is None:
                break
            cur = nxt
            rows.append(cur + 1)
        a = len(new) - 1
        x21.keep_positions(cache, past, rows)
        seq += new
        dr.commit_tree(n, None, seq, a, [toks[r - 1] for r in rows[1:]])
        hit = next((j for j, t in enumerate(new) if t in stop), None)
        if hit is not None:
            del seq[len(seq) - len(new) + hit + 1:]
            rounds.append((len(toks), hit))
            break
        rounds.append((len(toks), a))
    return seq[P:][: e.NEW_TOKENS], rounds


x21.run_tree = run_tree_obs     # x21.run_any (installed as x13.run) looks run_tree up at call time


# ------------------------------------------------------------------------------------------------------------ data
def specbench(n_per=10):
    raw = urllib.request.urlopen(SB_URL, timeout=60).read().decode("utf-8")
    out = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        k = f"SB|{r['category']}"
        if len(out.setdefault(k, [])) < n_per:
            out[k].append(r["turns"][0])
    return out


def save_outputs(tok, P, path):
    """Plain outputs (cached by exp25's cached_plain wrapper) of every prompt: ids and text, for copy-rate analysis."""
    opath = path.replace(".jsonl", "_out.jsonl")
    seen = set()
    if os.path.exists(opath):
        seen = {(r["lang"], r["i"]) for r in map(json.loads, open(opath, encoding="utf-8"))}
    with open(opath, "a", encoding="utf-8") as f:
        for lang, ts in P.items():
            for i, text in enumerate(ts):
                if (lang, i) in seen:
                    continue
                ids = w.prompt_ids(tok, text)[0].tolist()
                out = x25._cache.get(tuple(ids))
                if out is None:
                    continue
                f.write(json.dumps({"lang": lang, "i": i, "prompt_ids": ids, "out_ids": [int(t) for t in out],
                                    "out_text": tok.decode(out, skip_special_tokens=True)}, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------------------------------------ analysis
def analyze(paths, head_lines, missing):
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp29 ({JOB}): {CONFIG} fp16 on {gpu}; training-free multi-source baselines (TR, Goose-style) vs ours; greedy.",
         *head_lines, ""]
    S, R = {}, {}
    pairs = [("ours", "goose"), ("ours", "sssd64"), ("ours_tr", "ours"), ("goose", "tr")]
    for ph, p in paths.items():
        R[ph] = x18.load_merged(p)
        L += [f"PHASE {ph}"] + x18.table(R[ph], VARS, pairs, ph) + [""]
        S[ph] = x18.speeds(R[ph], VARS)

    def s(ph, l, v):
        return S[ph][l, v][0]

    def langs(ph):
        return [l for l in e.LANGS if (l, "ours") in S.get(ph, {})]

    def rule(name, ls, ok, need):
        good = [l for l in ls if ok(l)]
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(ls)}, need {need}) -> "
                 f"{'PASS' if ls and len(good) >= need else 'FAIL'}")

    if missing:
        L.append(f"PARTIAL: not run {missing}")
    if "chat" in S:
        ne = [l for l in langs("chat") if l != "English"]
        rule("OURS >= GOOSE (chat)", ne, lambda l: s("chat", l, "ours") >= s("chat", l, "goose"), len(ne) - 1)
        if ("English", "ours") in S["chat"]:
            a, b = s("chat", "English", "ours_tr"), s("chat", "English", "ours")
            L.append(f"TR FALLBACK HELPS ENGLISH (ours_tr {a:.2f}x >= 1.02 x ours {b:.2f}x) -> "
                     f"{'PASS' if a >= 1.02 * b else 'FAIL'}")
        rule("TR FALLBACK NO HARM (chat, ours_tr >= 0.98 x ours)", ne,
             lambda l: s("chat", l, "ours_tr") >= 0.98 * s("chat", l, "ours"), len(ne) - 1)
    if "news" in S:
        ne = [l for l in langs("news") if l != "English"]
        rule("OURS >= GOOSE (news, ours >= 0.98 x goose)", ne,
             lambda l: s("news", l, "ours") >= 0.98 * s("news", l, "goose"), len(ne) - 1)
    fl = [f"{ph} {l} {v}" for ph in S for (l, v), sp in S[ph].items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for rs in R.values() for r in rs for d in r.get("div", {}).values() if d[1] is not None]
    tie = [d for d in divs if d[1] < 0.1 and d[2]]
    L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    for ph in S:
        ne = [l for l in langs(ph) if l != "English" and not l.startswith("SB|")]
        ls = ne or langs(ph)
        gm = {v: float(np.exp(np.mean([np.log(S[ph][l, v][0]) for l in ls if (l, v) in S[ph]]))) for v in VARS}
        L.append(f"GEOMEAN {ph} over {'NE languages' if ne else 'all'}: " + ", ".join(f"{v} {g:.3f}x" for v, g in gm.items()))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(next(iter(paths.values()))), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp29_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    rows = x24.answers(os.path.join(PREV, "target_answers.jsonl"))
    vocab = x25.Vocab()
    adj = Adjacency(model.get_output_embeddings().weight.shape[0])
    drafters = {"pld": x18.PLDDraft(), "sssd64": x25.SSSDBudget(rows, 64), "tr": TRDraft(adj), "goose": GooseDraft(adj),
                "ours": x25.Union([x25.WARDraft(rows, 32, vocab), x25.SSSDBudget(rows, 32)]),
                "ours_tr": UnionTR([x25.WARDraft(rows, 32, vocab), x25.SSSDBudget(rows, 32)], adj)}
    head_lines = [f"[{JOB}] target {c['target']}; no neural head; corpus answers per language: "
                  f"{dict(Counter(r['lang'] for r in rows))} (used by sssd64, ours, ours_tr only); one TR matrix shared "
                  f"by tr, goose and ours_tr, kept across requests; budget {BUDGET}"]
    print("\n".join(head_lines), flush=True)
    langs = list(e.LANGS)
    if TRIAL:
        langs = ["English", x18.NON_EN[0]]
    test = {l: q[:1 if TRIAL else x14.N_TEST] for l, q in e.prompts(40).items() if l in langs}
    news = x18.ood_prompts(tok, langs, x18.N_OOD)
    rom = x26.roman_prompts(tok, ["Hindi"] if TRIAL else x26.ROMAN, 1 if TRIAL else 30) if JOB == "indic" else {}
    sb = {}
    if JOB == "indic":
        try:
            sb = specbench(1 if TRIAL else 10)
        except Exception as ex:  # noqa: BLE001
            print("Spec-Bench download failed:", ex, flush=True)
    e.LANGS = {k: None for k in list(news) + list(test) + list(rom) + list(sb)}
    print(f"[{JOB}] news {list(news)}, chat {list(test)}, romanized {list(rom)}, spec-bench {list(sb)} "
          f"({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")
    for d in drafters.values():
        for part in getattr(d, "parts", [d]):
            if hasattr(part, "last"):
                part.last = None

    def sets(lang):
        return {v: (v, 0.0, False) for v in VARS}

    phases = [("news", news), ("chat", test), ("romanized", rom), ("specbench", sb)]
    paths, missing = {}, []
    for ph, P in phases:
        if not P:
            continue
        paths[ph] = os.path.join(folder, f"{ph}.jsonl")
        x18.run_phase(model, tok, stop, P, drafters, sets, paths[ph], ph, missing)
        save_outputs(tok, P, paths[ph])
    head_lines.append(f"rounds in which ours_tr used the TR tree: {drafters['ours_tr'].tr_rounds}")
    analyze({k: p for k, p in paths.items() if os.path.exists(p)}, head_lines, missing)


if __name__ == "__main__":
    main()
