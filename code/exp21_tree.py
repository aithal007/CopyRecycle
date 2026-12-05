"""Experiment 21: verify several drafts in ONE target pass (draft tree) instead of choosing one (account kaggle-user).

exp19's `mix` picks one draft per round: prompt lookup (PLD) if its suffix match is >= 1 token, else the repaired head.
That choice costs English ~5% in domain (PLD's short matches displace better head drafts), and exp20 showed that tuning
the choice per language does not transfer out of domain. Following RASD () and Graft,
which merge retrieval drafts and EAGLE drafts into one verification tree, here every round's candidate chains are merged
into a token trie and verified in a single forward pass with a tree attention mask; the longest path the target agrees
with is kept (greedy, so the output is unchanged). Chains:
  - PLD continuation (if the prompt-or-reply suffix matches; up to 7 tokens),
  - the repaired head's chain (its per-language gate setting; the plain fallback pauses only the head chain),
  - (tree3 only) a corpus n-gram chain: the most frequent continuation of the last 3 (else 2) tokens in the target's own
    answers to the training prompts of this language plus the reply so far (SuffixDecoding / DictSpec / Paudel et al.
    style; built from data the head was trained on, disjoint from the test prompts).
No retraining and no tuning: heads, rows and gate settings are exp17's (4B) / exp16-saved exp14-recipe (1.7B), M = 1.

Phases as exp19: A = 40 XL-Sum test articles per language (no Hinglish), B = the 40 Aya test prompts.
Variants: pld, big_pl (head alone), mix (exp19, M=1), tree2 (PLD + head), tree3 (PLD + head + corpus n-gram).

Pass/fail rules (fixed before the run). L = all languages in the phase incl. English; NE = L minus English;
"all but one" = len - 1.
  TREE GAIN (IN)      B: tree2 >= 1.02 x mix in all but one NE language.
  TREE KEEP (OOD)     A: tree2 >= 0.98 x mix in all but one NE language.
  ENGLISH FIX         B: tree2 English >= 0.98 x big_pl English.
  NGRAM GAIN (IN)     B: tree3 >= 1.02 x tree2 in all but one NE language.
  NGRAM NO HARM (OOD) A: tree3 >= 0.97 x tree2 in every language.
  BEST (IN), (OOD)    max(tree2, tree3) >= 0.97 x max(pld, big_pl, mix) in all but one language of L.
  FLOOR               tree2 and tree3 >= 0.97x plain in every language of both phases.
  EXACT               >= 90% of differing outputs first differ at a near-tie.
Descriptive: tree2/mix, tree3/tree2 with paired 95% CI; mean tree size and accepted tokens per round.

Run:  SPEC_JOB=indic|world SPEC_LANGSET=... SPEC_CONFIG=qwen3-4b|qwen3-1.7b SPEC_PREV=<heads folder> python -u code/exp21_tree.py [trial]
"""
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp19_mix as x19  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
PREV = x18.PREV
KMAX = x13.KMAX
VARS = ["pld", "big_pl", "mix", "tree2", "tree3"]
NG_MIN = 2          # corpus n-gram: a continuation needs at least this many occurrences
late = x18.late


# ------------------------------------------------------------------------------------------------------------ the tree
def build_trie(chains):
    """Merge chains into a trie. Returns tokens, parent index (-1 = root) per node, children map {node: {tok: child}}."""
    toks, par, kids = [], [], defaultdict(dict)
    for ch in chains:
        cur = -1
        for t in ch:
            nxt = kids[cur].get(t)
            if nxt is None:
                nxt = len(toks)
                toks.append(t)
                par.append(cur)
                kids[cur][t] = nxt
            cur = nxt
    return toks, par, kids


def tree_inputs(toks, par, past, dtype):
    """Query = [root] + nodes. Each query position attends to all cached positions, its ancestors and itself."""
    q = len(toks) + 1
    depth = [0] * q
    allow = torch.zeros(q, q, dtype=torch.bool)
    allow[0, 0] = True
    for i, p in enumerate(par):
        j = i + 1
        pj = p + 1
        depth[j] = depth[pj] + 1
        allow[j] = allow[pj]
        allow[j, j] = True
    full = torch.cat([torch.ones(q, past, dtype=torch.bool), allow], 1)
    mask = torch.zeros(1, 1, q, past + q, dtype=dtype)
    mask.masked_fill_(~full, torch.finfo(dtype).min)
    pos = torch.tensor([[past + d for d in depth]])
    return mask.to(DEVICE), pos.to(DEVICE)


def keep_positions(cache, past, rows):
    """After a tree pass the cache holds past + q entries; keep past + the query rows `rows` (root first, in order)."""
    idx = torch.tensor(list(range(past)) + [past + r for r in rows], device=DEVICE)
    contiguous = rows == list(range(len(rows)))
    if contiguous:
        x13.crop_to(cache, past + len(rows))
        return
    for layer in cache.layers:
        layer.keys = layer.keys.index_select(2, idx)
        layer.values = layer.values.index_select(2, idx)


@torch.no_grad()
def run_tree(model, dr, ids, stop, thr, fallback=False, lang=None):
    """Greedy speculative decoding where dr.propose_tree returns a list of chains, verified together as a trie."""
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True, output_hidden_states=dr.hidden)
    P = ids.shape[1]
    seq = ids[0].tolist() + [int(out.logits[0, -1].argmax())]
    dr.start(seq, P, w.feats_of(out.hidden_states) if dr.hidden else None, lang)
    rounds, dtype = [], next(model.parameters()).dtype
    while len(seq) - P < e.NEW_TOKENS and seq[-1] not in stop:
        n = len(seq) - 1
        chains = [c for c in dr.propose_tree(seq, n, thr) if c]
        toks, par, kids = build_trie(chains)
        past = cache.get_seq_length()
        if toks:
            mask, pos = tree_inputs(toks, par, past, dtype)
            out = model(torch.tensor([[seq[n]] + toks], device=DEVICE), past_key_values=cache, use_cache=True,
                        attention_mask=mask, position_ids=pos, output_hidden_states=dr.hidden)
        else:
            out = model(torch.tensor([[seq[n]]], device=DEVICE), past_key_values=cache, use_cache=True,
                        output_hidden_states=dr.hidden)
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
        keep_positions(cache, past, rows)
        seq += new
        feats = w.feats_of(out.hidden_states)[:, rows] if dr.hidden else None
        dr.commit_tree(n, feats, seq, a, [toks[r - 1] for r in rows[1:]])
        hit = next((j for j, t in enumerate(new) if t in stop), None)
        if hit is not None:
            del seq[len(seq) - len(new) + hit + 1:]
            rounds.append((len(toks), hit))
            break
        rounds.append((len(toks), a))
    return seq[P:][: e.NEW_TOKENS], rounds


_chain_run = x13.run


def run_any(model, dr, ids, stop, thr, fallback=True, lang=None):
    if getattr(dr, "tree", False):
        return run_tree(model, dr, ids, stop, thr, fallback, lang)
    return _chain_run(model, dr, ids, stop, thr, fallback, lang)


x13.run = run_any   # x13.time_one / x13.evaluate call x13.run: tree drafters are routed to run_tree


# ------------------------------------------------------------------------------------------------------------ drafters
class CorpusNgram:
    """Most frequent continuation of the last 3 (else 2) tokens in a per-language token corpus + the reply so far."""

    def __init__(self, answers_path):
        self.tab = defaultdict(lambda: defaultdict(Counter))
        if answers_path and os.path.exists(answers_path):
            for r in map(json.loads, open(answers_path, encoding="utf-8")):
                self.add(self.tab[r["lang"]], r["answer_ids"])
        self.tab = {l: dict(d) for l, d in self.tab.items()}

    @staticmethod
    def add(t, a, lo=0):
        for n in (3, 2):
            for j in range(max(n, lo), len(a)):
                t[tuple(a[j - n:j])][a[j]] += 1

    def start(self, lang, seq, P):
        self.static, self.loc, self.P, self.seen = self.tab.get(lang, {}), defaultdict(Counter), P, P

    def update(self, seq):
        gen = seq[self.P:]
        self.add(self.loc, gen, lo=self.seen - self.P)
        self.seen = len(seq)

    def next(self, ctx):
        for n in (3, 2):
            k = tuple(ctx[-n:])
            c = Counter(self.static.get(k, {}))
            c.update(self.loc.get(k, {}))
            if c:
                d, cnt = c.most_common(1)[0]
                if cnt >= NG_MIN:
                    return d
        return None

    def chain(self, seq):
        ctx, out = list(seq[-3:]), []
        for _ in range(KMAX):
            d = self.next(ctx)
            if d is None:
                break
            out.append(d)
            ctx = ctx[1:] + [d]
        return out


class TreeDraft:
    """Chains per round: PLD (any match), the head (gated; fallback pauses only the head), optionally corpus n-grams."""
    hidden = True
    tree = True

    def __init__(self, head_draft, ngram=None, fallback=True):
        self.h, self.ng, self.fb = head_draft, ngram, fallback

    def start(self, seq, P, feats, lang=None):
        self.h.start(seq, P, feats, lang)
        if self.ng:
            self.ng.start(lang, seq, P)
        self.cool, self.fails, self.back, self.hchain = 0, 0, x13.BACK0, []

    def propose_tree(self, seq, n, thr):
        d, _ = x19.pld_match_len(seq)
        chains = [d]
        self.hchain = []
        if self.cool > 0:
            self.cool -= 1
        else:
            self.hchain = self.h.propose(seq, n, thr)
            chains.append(self.hchain)
        if self.ng:
            self.ng.update(seq)
            chains.append(self.ng.chain(seq))
        return chains

    def commit_tree(self, n, feats, seq, a, path):
        self.h.commit(n, feats, seq, a)
        if self.fb and self.hchain:
            if path[:1] != self.hchain[:1]:       # the head's first draft was not on the accepted path
                self.fails += 1
                if self.fails >= x13.FAILS:
                    self.cool, self.back, self.fails = self.back, min(2 * self.back, x13.BACK_MAX), 0
            else:
                self.fails, self.back = 0, x13.BACK0


# ------------------------------------------------------------------------------------------------------------ analysis
def analyze(pa, pb, pl, head_lines, missing):
    ra, rb = x18.load_merged(pa), x18.load_merged(pb)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp21 ({JOB}): {CONFIG} fp16 on {gpu}, draft trees (PLD + head [+ corpus n-gram]) verified in one pass, "
         f"max chain {KMAX}, greedy, {e.NEW_TOKENS} new tokens.", *head_lines, f"head settings: {pl}", "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round (tree size) | "
         "plain-step share | identical", "", "PHASE A: out of domain (XL-Sum news summarisation)"]
    pairs = [("tree2", "mix"), ("tree3", "tree2"), ("tree2", "big_pl"), ("tree3", "pld")]
    L += x18.table(ra, VARS, pairs, "XL-Sum")
    L += ["", "PHASE B: in domain (Aya test prompts)"]
    L += x18.table(rb, VARS, pairs, "Aya")
    L.append("")
    if missing:
        L.append(f"PARTIAL: stopped at the time limit; not run: {missing}. Rules use finished languages only.")
    A, B = x18.speeds(ra, VARS), x18.speeds(rb, VARS)
    la = [l for l in e.LANGS if (l, "tree3") in A]
    lb = [l for l in e.LANGS if (l, "tree3") in B]
    na, nb = [l for l in la if l != "English"], [l for l in lb if l != "English"]

    def rule(name, langs, ok, need):
        good = [l for l in langs if ok(l)]
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(langs)}, need {need}) -> "
                 f"{'PASS' if langs and len(good) >= need else 'FAIL'}")

    rule("TREE GAIN (IN) (tree2 >= 1.02 x mix)", nb, lambda l: B[l, "tree2"][0] >= 1.02 * B[l, "mix"][0], len(nb) - 1)
    rule("TREE KEEP (OOD) (tree2 >= 0.98 x mix)", na, lambda l: A[l, "tree2"][0] >= 0.98 * A[l, "mix"][0], len(na) - 1)
    if ("English", "tree2") in B:
        f, h = B["English", "tree2"][0], B["English", "big_pl"][0]
        L.append(f"ENGLISH FIX (tree2 {f:.2f}x >= 0.98 x big_pl {h:.2f}x) -> {'PASS' if f >= 0.98 * h else 'FAIL'}")
    else:
        L.append("ENGLISH FIX: English not run -> FAIL")
    rule("NGRAM GAIN (IN) (tree3 >= 1.02 x tree2)", nb, lambda l: B[l, "tree3"][0] >= 1.02 * B[l, "tree2"][0], len(nb) - 1)
    nh = [l for l in la if A[l, "tree3"][0] < 0.97 * A[l, "tree2"][0]]
    L.append(f"NGRAM NO HARM (OOD): tree3 < 0.97 x tree2 in {nh or 'none'} -> {'PASS' if not nh else 'FAIL'}")
    for t, S, ls in (("IN", B, lb), ("OOD", A, la)):
        rule(f"BEST ({t}) (max(tree2, tree3) >= 0.97 x max(pld, big_pl, mix))", ls,
             lambda l: max(S[l, "tree2"][0], S[l, "tree3"][0]) >= 0.97 * max(S[l, v][0] for v in ("pld", "big_pl", "mix")),
             len(ls) - 1)
    fl = [f"{l} {t} {v}" for t, S, ls in (("A", A, la), ("B", B, lb)) for l in ls for v in ("tree2", "tree3")
          if S[l, v][0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in ra + rb for d in r.get("div", {}).values() if d[1] is not None]
    if divs:
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie; median gap "
                 f"{np.median([d[1] for d in divs]):.3f} -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    else:
        L.append("EXACT: every output identical to plain greedy -> PASS")
    for t, rows, S, ls in (("A", ra, A, la), ("B", rb, B, lb)):
        g = []
        for l in ls:
            rl = [r for r in rows if r["lang"] == l]
            q, m = x14.ratio_ci(rl, "tree2", "mix"), x14.ratio_ci(rl, "tree3", "tree2")
            g.append(f"{l} tree2/mix {q[0]:.2f} [{q[1]:.2f}, {q[2]:.2f}], tree3/tree2 {m[0]:.2f} [{m[1]:.2f}, {m[2]:.2f}]")
        L.append(f"GAINS {t} (descriptive): " + "; ".join(g))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(pa), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp21_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    stop = set(x3.end_ids(tok))
    v = x18.load_heads(tok, model, c, head, base_ids)
    pl = x19.perlang(json.load(open(os.path.join(PREV, "choices.json"))))
    hd = x13.HeadDraft(v.head, v.W.detach(), v.ids)
    ng = CorpusNgram(os.path.join(PREV, "target_answers.jsonl"))
    print(f"[{JOB}] corpus n-gram tables: { {l: len(t) for l, t in ng.tab.items()} }", flush=True)
    drafters = {"pld": x18.PLDDraft(), "big": hd, "mix1_True": x19.MixDraft(hd, 1, True),
                "mix1_False": x19.MixDraft(hd, 1, False),
                "tree2_True": TreeDraft(hd, None, True), "tree2_False": TreeDraft(hd, None, False),
                "tree3_True": TreeDraft(hd, ng, True), "tree3_False": TreeDraft(hd, ng, False)}
    head_lines = [f"[{JOB}] target {c['target']}, head {c['head']}, repaired head from {PREV}"]

    langs = list(e.LANGS)
    if TRIAL:
        langs = ["English", x18.NON_EN[0]]
    test = {l: q[:x14.N_TEST] for l, q in e.prompts(40).items() if l in langs}
    ood = x18.ood_prompts(tok, langs, x18.N_OOD)
    print(f"[{JOB}] OOD languages {list(ood)} ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")

    def sets(lang):
        thr, fb = x19.head_setting(pl, lang)
        return {"pld": ("pld", 0.0, False), "big_pl": ("big", thr, fb), "mix": (f"mix1_{fb}", thr, False),
                "tree2": (f"tree2_{fb}", thr, False), "tree3": (f"tree3_{fb}", thr, False)}

    pa, pb, missing = os.path.join(folder, "ood.jsonl"), os.path.join(folder, "indomain.jsonl"), []
    x18.run_phase(model, tok, stop, ood, drafters, sets, pa, "ood", missing, script=True)
    x18.run_phase(model, tok, stop, test, drafters, sets, pb, "in", missing)
    if missing:
        print(f"[{JOB}] time limit reached: not run {missing}", flush=True)
    analyze(pa, pb, pl, head_lines, missing)


if __name__ == "__main__":
    main()
