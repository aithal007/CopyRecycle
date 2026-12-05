"""Experiment 25: System v2 - word-aligned retrieval drafting (WAR), Qwen3-4B and Qwen3-1.7B.

Motivation. exp24 showed that, with the same corpus, an SSSD-style token-keyed retrieval drafter (suffix match on up to
8 tokens of context, budget-32 continuation tree) is the strongest training-free drafter, and that our repaired head
only slows things down outside English. Every published retrieval drafter (REST, SSSD, SuffixDecoding, SAM, DictSpec,
UniSpec) keys its matching on token ids. Under high tokenizer fertility (Qwen3: Telugu ~11.5 tokens per word) an
8-token context is less than one word. WAR keys the store on WORDS instead: words are runs of target-tokenizer ids
from one word-start token to the next (no new tokenizer, no training), the context is the last 1-4 complete words plus
the partial current word, and drafts are whole-word continuations expanded back to target tokens; with no matching
context word it backs off to completing the partial word from any occurrence (word completion). Verification is the
usual one-pass tree, so greedy output is unchanged.
Pre-run CPU replay check (25 XL-Sum reference summaries, Qwen3 tokenizer, tokens per call): war alone is below sssd
(Telugu 1.81 vs 2.92) but war + sssd beats equal-budget sssd64 (Hindi 2.42 vs 2.32, Tamil 2.90 vs 2.71, Telugu 3.13 vs
3.09, English 1.31 vs 1.31). The rules below were fixed before this check and are kept unchanged.

Variants (all retrieval sources use the same corpus = the target's own answers to training prompts, plus the current
prompt/reply, plus previous replies of the language, as in SSSD):
  pld      prompt lookup, cap 7 (reference)
  sssd     SSSD-style token store (exp24), budget 32 tokens
  sssd64   the same with budget 64 (equal-budget control for `ours`)
  war      word-aligned retrieval, budget 32
  ours     war + sssd merged into one tree (32 + 32)
  ours_hf  ours + the repaired head, which drafts ONLY in rounds where both retrieval sources find nothing
Per-word metrics: target calls per word (TFPW) and latency per word, words = word-start tokens in the plain output.

Pass/fail rules (fixed 2026-11-21 before any exp25 run). NE = non-English languages of the phase; IND = Indic NE
languages (indic job); "all but one" = len - 1.
  WORD > TOKEN (IN, Indic)     B: war >= 1.02 x sssd in all but one IND language.
  OURS > EQUAL BUDGET (IN)     B: ours > sssd64 in all but one NE language (both jobs).
  OURS KEEPS NEWS (OOD)        A: ours >= 0.98 x sssd64 in all but one NE language.
  FALLBACK KEEPS ENGLISH (IN)  B: ours_hf English >= 1.02 x ours English.
  FALLBACK NO HARM             ours_hf >= 0.98 x ours in all but one NE language, each phase.
  FERTILITY TREND (post hoc across both jobs, analysis script): Spearman over the 10 space-delimited languages between
                               Qwen3 tokens per word and war/sssd (chat) >= 0.5.
  FLOOR, EXACT                 as before.
Descriptive: TFPW and latency per word per variant; paired 95% CIs for war/sssd, ours/sssd64, ours_hf/ours.

Run:  SPEC_JOB=indic|world SPEC_LANGSET=... SPEC_CONFIG=... SPEC_PREV=<heads folder> python -u code/exp25_war.py [trial]
"""
import heapq
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp19_mix as x19  # noqa: E402
import exp21_tree as x21  # noqa: E402  (routes tree drafters through run_tree)
import exp23_fertility_tree as x23  # noqa: E402
import exp24_fair as x24  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
PREV = x18.PREV
VARS = ["pld", "sssd", "sssd64", "war", "ours", "ours_hf"]
IND = ["Hindi", "Bengali", "Tamil", "Telugu", "Marathi", "Hinglish"]
MAXW = 4          # words of context
ZERO_CTX = True   # back off to completing the partial word with no context words
BUDGET = 32       # tree nodes per retrieval source
CHAIN_TOKENS = 32  # longest continuation taken from one occurrence
WS = set()        # word-start token ids (set in main / tests)
late = x18.late


# ------------------------------------------------------------------------------------------------------------- words
def split_words(tokens, ws):
    """Token list -> list of word tuples; a word runs from a word-start token to the next one (first token starts one)."""
    out, cur = [], []
    for t in tokens:
        if cur and t in ws:
            out.append(tuple(cur))
            cur = []
        cur.append(t)
    if cur:
        out.append(tuple(cur))
    return out


class Vocab:
    def __init__(self):
        self.id, self.tok = {}, []

    def __call__(self, word):
        i = self.id.get(word)
        if i is None:
            i = self.id[word] = len(self.tok)
            self.tok.append(word)
        return i


def best_first(cands, budget):
    """cands: list of token lists (one per occurrence). Frequency trie, best-first expansion to `budget` nodes; returns
    the leaf paths (SSSD-style ranking)."""
    root = {}
    for seq in cands:
        node = root
        for t in seq:
            c = node.setdefault(t, [0, {}])
            c[0] += 1
            node = c[1]
    heap, tick, leaves, used = [], 0, {}, 0
    tot = sum(c[0] for c in root.values()) or 1
    for t, c in root.items():
        heapq.heappush(heap, (-c[0] / tot, tick, [t], c))
        tick += 1
    while heap and used < budget:
        negp, _, path, c = heapq.heappop(heap)
        used += 1
        leaves[tuple(path)] = True
        leaves.pop(tuple(path[:-1]), None)
        sub = sum(k[0] for k in c[1].values())
        for t, k in c[1].items():
            heapq.heappush(heap, (negp * k[0] / sub, tick, path + [t], k))
            tick += 1
    return [list(k) for k in leaves]


# --------------------------------------------------------------------------------------------------------- drafters
class WARDraft:
    """Word-aligned retrieval: word-id store per language (corpus answers + previous replies, separator -1) and the
    current input in word space; longest match on up to MAXW complete words, filtered by the partial current word."""
    hidden = False
    tree = True

    def __init__(self, rows, budget=BUDGET, vocab=None):
        self.V = vocab or Vocab()
        self.budget = budget
        base = defaultdict(list)
        for r in rows:
            base[r["lang"]] += [self.V(x) for x in split_words(r["answer_ids"], WS)] + [-1]
        self.store = {l: np.asarray(v, dtype=np.int64) for l, v in base.items()}
        self.last = None

    def start(self, seq, P, feats, lang=None):
        if self.last is not None:
            l0, rep = self.last
            add = [self.V(x) for x in split_words(rep, WS)] + [-1]
            self.store[l0] = np.concatenate([self.store.get(l0, np.empty(0, dtype=np.int64)), np.asarray(add, dtype=np.int64)])
        self.lang, self.P, self.last = lang, P, None
        self.ds = self.store.get(lang, np.empty(0, dtype=np.int64))
        self.pw = [self.V(x) for x in split_words(seq[:P], WS)]   # prompt words (prompt ends at a word boundary or not;
        self.pcut = P                                             # the reply is split separately and appended)
        self.pw_arr = np.asarray(self.pw, dtype=np.int64)         # converted once per prompt (long-context cost)

    def query(self, seq):
        """(complete words of the input as ids, partial current word tokens)."""
        rw = split_words(seq[self.pcut:], WS)
        if rw:
            words = np.concatenate([self.pw_arr, np.asarray([self.V(x) for x in rw[:-1]], dtype=np.int64)])
        else:
            words = self.pw_arr[:-1]
        partial = rw[-1] if rw else self.V.tok[self.pw[-1]]
        return words, tuple(partial)

    def prefix_ids(self, partial):
        """Word ids whose token tuple starts with `partial` (vocabulary prefix index, updated incrementally)."""
        idx = getattr(self.V, "pre", None)
        if idx is None:
            self.V.pre, self.V.done = {}, 0
            idx = self.V.pre
        for i in range(self.V.done, len(self.V.tok)):
            wtok = self.V.tok[i]
            for k in range(1, len(wtok) + 1):
                idx.setdefault(wtok[:k], []).append(i)
        self.V.done = len(self.V.tok)
        return idx.get(partial, [])

    def zero_ctx(self, arr, partial, end):
        """m = 0 backoff: occurrences of any word that starts with the partial current word (word completion)."""
        ids = self.prefix_ids(partial)
        if not ids or end <= 0:
            return []
        hit = np.flatnonzero(np.isin(arr[:end], np.asarray(ids, dtype=np.int64)))
        return [int(s) for s in hit[-x24.MAX_OCC:]]

    def conts(self, arr, ctx, partial, end):
        """Longest word context (<= MAXW) whose continuation word starts with the partial current word; backs off to
        zero context words (completion of the partial word from any occurrence) when ZERO_CTX is on."""
        m = min(MAXW, len(ctx))
        while m > 0:
            p, starts = x24.suffix_match(arr, ctx, m, end)
            if p == 0:
                break
            ok = [int(s) for s in starts if s < len(arr) and arr[s] >= 0 and self.V.tok[arr[s]][:len(partial)] == partial]
            if ok:
                return p, ok[-x24.MAX_OCC:]
            m = p - 1   # retry with a shorter context than the one that matched but failed the partial-word filter
        if ZERO_CTX:
            z = self.zero_ctx(arr, partial, end + 1 if end < len(arr) else end)
            if z:
                return 0.5, z
        return 0, []

    def expand(self, arr, s, partial):
        toks = list(self.V.tok[arr[s]][len(partial):])
        j = s + 1
        while len(toks) < CHAIN_TOKENS and j < len(arr) and arr[j] >= 0:
            toks += self.V.tok[arr[j]]
            j += 1
        return toks[:CHAIN_TOKENS]

    def propose_tree(self, seq, n, thr):
        words, partial = self.query(seq)
        if len(words) == 0:
            return []
        p1, s1 = self.conts(words, words, partial, len(words) - 1)
        p2, s2 = self.conts(self.ds, words, partial, len(self.ds))
        p = max(p1, p2)
        if p == 0:
            return []
        cands = []
        if p1 == p:
            cands += [self.expand(words, s, partial) for s in s1]
        if p2 == p:
            cands += [self.expand(self.ds, s, partial) for s in s2]
        cands = [c for c in cands if c]
        return best_first(cands, self.budget) if cands else []

    def commit_tree(self, n, feats, seq, a, path):
        self.last = (self.lang, list(seq[self.P:]))


class SSSDBudget(x24.SSSDStyle):
    """exp24's SSSD-style drafter with a configurable node budget."""

    def __init__(self, rows, budget):
        super().__init__(rows)
        self.budget = budget

    def propose_tree(self, seq, n, thr):
        _, conts = self.continuations(seq, x24.SSSD_MAXN)
        if not conts:
            return []
        cands = [[int(t) for t in arr[s: s + CHAIN_TOKENS]] for arr, s in conts]
        cands = [c[: next((i for i, t in enumerate(c) if t < 0), len(c))] for c in cands]
        cands = [c for c in cands if c]
        return best_first(cands, self.budget) if cands else []


class Union:
    """Several tree drafters merged into one tree; optional head that drafts only when every retrieval source is empty."""
    tree = True

    def __init__(self, parts, head=None):
        self.parts, self.h = parts, head
        self.hidden = head is not None
        self.head_rounds = 0

    def start(self, seq, P, feats, lang=None):
        for d in self.parts:
            d.start(seq, P, None, lang)
        if self.h:
            self.h.start(seq, P, feats, lang)

    def propose_tree(self, seq, n, thr):
        chains = [c for d in self.parts for c in d.propose_tree(seq, n, thr) if c]
        if not chains and self.h:
            hc = self.h.propose(seq, n, thr)
            if hc:
                self.head_rounds += 1
                chains = [hc]
        return chains

    def commit_tree(self, n, feats, seq, a, path):
        for d in self.parts:
            d.commit_tree(n, None, seq, a, path)
        if self.h:
            self.h.commit(n, feats, seq, a)


# ------------------------------------------------------------------------------------------------- evaluation (+ words)
_plain = w.plain
_cache = {}


def cached_plain(model, ids, stop):
    out = _plain(model, ids, stop)
    _cache[tuple(ids[0].tolist())] = out
    return out


w.plain = cached_plain    # x13.evaluate times w.plain; the cache costs microseconds and lets us count words for free
_orig_eval = x13.evaluate
TOK = None                # tokenizer, set in main / tests


def evaluate(model, tok, stop, P, drafters, settings, path, tag, gaps=False):
    """exp13.evaluate, plus the number of whitespace words of each plain reply (per-word metrics) in a side file."""
    _orig_eval(model, tok, stop, P, drafters, settings, path, tag, gaps)
    wpath = path.replace(".jsonl", "_words.jsonl")
    seen = set()
    if os.path.exists(wpath):
        seen = {(r["lang"], r["i"]) for r in map(json.loads, open(wpath, encoding="utf-8"))}
    for lang, ts in P.items():
        for i, text in enumerate(ts):
            if (lang, i) in seen:
                continue
            ids = w.prompt_ids(tok, text)
            ref = _cache.get(tuple(ids[0].tolist()))
            if ref is None:
                ref = _plain(model, ids, stop)
            words = len(tok.decode(ref, skip_special_tokens=True).split())
            with open(wpath, "a", encoding="utf-8") as f:
                f.write(json.dumps({"lang": lang, "i": i, "words": words, "tokens": len(ref)}) + "\n")


x13.evaluate = evaluate   # x18.run_phase calls x13.evaluate


def per_word(rows, wpath):
    W = {(r["lang"], r["i"]): r["words"] for r in map(json.loads, open(wpath, encoding="utf-8"))} if os.path.exists(wpath) else {}
    out = {}
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang and (lang, r["i"]) in W]
        if not rs:
            continue
        words = sum(W[lang, r["i"]] for r in rs)
        for v in ["plain"] + VARS:
            if v == "plain":
                calls = sum(r["tokens"] for r in rs)
                t = sum(r["time"]["plain"] for r in rs)
            else:
                calls = sum(len(r["rounds"][v]) for r in rs)
                t = sum(r["time"][v] for r in rs)
            out[lang, v] = (calls / words, 1000 * t / words)
    return out


# ------------------------------------------------------------------------------------------------------------ analysis
def analyze(pa, pb, head_lines, missing):
    ra, rb = x18.load_merged(pa), x18.load_merged(pb)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp25 ({JOB}): {CONFIG} fp16 on {gpu}; word-aligned retrieval (WAR) vs SSSD-style token retrieval; "
         f"greedy, {e.NEW_TOKENS} new tokens.", *head_lines, "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical",
         "", "PHASE A: out of domain (XL-Sum news summarisation)"]
    pairs = [("war", "sssd"), ("ours", "sssd64"), ("ours_hf", "ours"), ("ours", "sssd")]
    L += x18.table(ra, VARS, pairs, "XL-Sum")
    L += ["", "PHASE B: in domain (Aya test prompts)"]
    L += x18.table(rb, VARS, pairs, "Aya")
    L.append("")
    if missing:
        L.append(f"PARTIAL: stopped at the time limit; not run: {missing}. Rules use finished languages only.")
    A, B = x18.speeds(ra, VARS), x18.speeds(rb, VARS)
    la = [l for l in e.LANGS if (l, "ours") in A]
    lb = [l for l in e.LANGS if (l, "ours") in B]
    na, nb = [l for l in la if l != "English"], [l for l in lb if l != "English"]

    def rule(name, langs, ok):
        good = [l for l in langs if ok(l)]
        need = len(langs) - 1
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(langs)}, need {need}) -> "
                 f"{'PASS' if langs and len(good) >= need else 'FAIL'}")

    s = lambda S, l, v: S[l, v][0]  # noqa: E731
    ind = [l for l in nb if l in IND]
    if ind:
        rule("WORD > TOKEN (IN, Indic) (war >= 1.02 x sssd)", ind, lambda l: s(B, l, "war") >= 1.02 * s(B, l, "sssd"))
    rule("OURS > EQUAL BUDGET (IN) (ours > sssd64)", nb, lambda l: s(B, l, "ours") > s(B, l, "sssd64"))
    rule("OURS KEEPS NEWS (OOD) (ours >= 0.98 x sssd64)", na, lambda l: s(A, l, "ours") >= 0.98 * s(A, l, "sssd64"))
    if ("English", "ours") in B:
        f, h = s(B, "English", "ours_hf"), s(B, "English", "ours")
        L.append(f"FALLBACK KEEPS ENGLISH (ours_hf {f:.2f}x >= 1.02 x ours {h:.2f}x) -> {'PASS' if f >= 1.02 * h else 'FAIL'}")
    for t, S, ls in (("OOD", A, na), ("IN", B, nb)):
        rule(f"FALLBACK NO HARM ({t}) (ours_hf >= 0.98 x ours)", ls, lambda l, S=S: s(S, l, "ours_hf") >= 0.98 * s(S, l, "ours"))
    fl = [f"{l} {t} {v}" for t, S, ls in (("A", A, la), ("B", B, lb)) for l in ls for v in VARS
          if (l, v) in S and S[l, v][0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in ra + rb for d in r.get("div", {}).values() if d[1] is not None]
    if divs:
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie; median gap "
                 f"{np.median([d[1] for d in divs]):.3f} -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    else:
        L.append("EXACT: every output identical to plain greedy -> PASS")
    for t, rows, path, S, ls in (("A", ra, pa, A, la), ("B", rb, pb, B, lb)):
        pw = per_word(rows, path.replace(".jsonl", "_words.jsonl"))
        L.append(f"PER WORD {t} (target calls per word | ms per word): " + "; ".join(
            f"{l} " + " ".join(f"{v} {pw[l, v][0]:.2f}|{pw[l, v][1]:.0f}" for v in ["plain"] + VARS if (l, v) in pw)
            for l in ls))
        gm = {v: float(np.exp(np.mean([np.log(S[l, v][0]) for l in ls if l != "English" and (l, v) in S]))) for v in VARS}
        L.append(f"GEOMEAN {t} over NE languages: " + ", ".join(f"{v} {g:.3f}x" for v, g in gm.items()))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(pa), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    global WS
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp25_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    stop = set(x3.end_ids(tok))
    WS = x23.word_starts(tok)
    v = x18.load_heads(tok, model, c, head, base_ids)
    pl = x19.perlang(json.load(open(os.path.join(PREV, "choices.json"))))
    hd = x13.HeadDraft(v.head, v.W.detach(), v.ids)
    rows = x24.answers(os.path.join(PREV, "target_answers.jsonl"))
    vocab = Vocab()
    drafters = {"pld": x18.PLDDraft(), "sssd": SSSDBudget(rows, 32), "sssd64": SSSDBudget(rows, 64),
                "war": WARDraft(rows, 32, vocab),
                "ours": Union([WARDraft(rows, 32, vocab), SSSDBudget(rows, 32)]),
                "ours_hf": Union([WARDraft(rows, 32, vocab), SSSDBudget(rows, 32)], hd)}
    head_lines = [f"[{JOB}] target {c['target']}, head {c['head']} (repaired, from {PREV}) used only by ours_hf",
                  f"[{JOB}] corpus answers per language: {dict(Counter(r['lang'] for r in rows))}; word vocabulary {len(vocab.tok)}"]
    print("\n".join(head_lines), flush=True)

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
    for d in drafters.values():               # forget the warm-up reply in the accumulating stores
        for part in getattr(d, "parts", [d]):
            if hasattr(part, "last"):
                part.last = None

    def sets(lang):
        thr, _ = x19.head_setting(pl, lang)
        return {"pld": ("pld", 0.0, False), "sssd": ("sssd", 0.0, False), "sssd64": ("sssd64", 0.0, False),
                "war": ("war", 0.0, False), "ours": ("ours", 0.0, False), "ours_hf": ("ours_hf", thr, False)}

    pa, pb, missing = os.path.join(folder, "ood.jsonl"), os.path.join(folder, "indomain.jsonl"), []
    x18.run_phase(model, tok, stop, ood, drafters, sets, pa, "ood", missing, script=True)
    x18.run_phase(model, tok, stop, test, drafters, sets, pb, "in", missing)
    if missing:
        print(f"[{JOB}] time limit reached: not run {missing}", flush=True)
    head_lines.append(f"rounds in which the head drafted (ours_hf): {drafters['ours_hf'].head_rounds}")
    analyze(pa, pb, head_lines, missing)


if __name__ == "__main__":
    main()
