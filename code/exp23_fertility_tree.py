"""Experiment 23: a draft tree designed around tokenizer fertility (account kaggle-user, Qwen3-4B and Qwen3-1.7B).

Motivation (analysis A1, code/analysis_fertility.py, no GPU): across 10 space-delimited languages the speedup of every
drafter that knows the language rises with Qwen3 tokens per word (PLD rho +0.99 / +0.95 on XL-Sum, 4B / 1.7B), while
the stock EAGLE-3 head does not (rho -0.08). In exp22, on Indic news 28-46% of PLD rounds had all 7 drafted tokens
accepted and those rounds wrote 53-67% of the output (world languages 4-13%): a 7-token cap is under one Telugu word.

Three changes, each added on top of the previous one (ablation chain), all training-free, output unchanged (greedy):
  L    fertility-aware copy length. The PLD chain may be up to clip(round(COPY_WORDS x f), 7, 24) tokens, where f is the
       prompt's own tokens per word (tokens over word-start tokens, from the tokenizer; no language table, no tuning).
       English / Russian / Korean stay at 7; Hindi ~9, Bengali ~14, Tamil ~19, Telugu ~23.
  W    wide n-gram branch. The single corpus n-gram chain of tree3 becomes a best-first tree over PPM-style backoff
       probabilities (orders 3/2/1, escape = distinct / (total + distinct)) from the corpus counts plus online counts of
       the prompt and reply; first level top-3, then top-2; node budget G (exp22's device choice: indic 16, world 8).
  S    cost-gated sources. Every chain is verified in one pass, so after each round the exact accepted length each source
       would have given alone is known for free. Per language (persisting across prompts) we keep an EWMA of each
       source's unique gain (accepted tokens lost without it) and of its drafting time; a source is left out of the
       round when gain < draft time / t_step + LAMBDA x its tree tokens, with t_step and LAMBDA (verify cost per extra
       tree token, in steps) measured on this GPU at start-up. A left-out source is re-probed every PROBE rounds.
Variants: pld, unispec (exp22 reimplementation, same G), tree3 (exp21 = ours so far), L, LW, LWS.

Phases as exp21/22: A = 40 XL-Sum articles per language (no Hinglish), B = 40 Aya test prompts.

Pass/fail rules (fixed 2026-11-17, before any exp23 run). NE = non-English languages of the phase;
IND = Indic NE languages (indic job only); "all but one" = len - 1.
  LONG GAIN (OOD, indic)  A: L >= 1.03 x tree3 in all but one IND language.
  LONG NO HARM            L >= 0.98 x tree3 in all but one language of each phase (both jobs).
  WIDE GAIN (OOD)         A: LW >= 1.02 x L in all but one NE language.
  GATE NO HARM            LWS >= 0.98 x LW in all but one language of each phase.
  NEWS FIX (OOD)          A: LWS >= 0.98 x max(pld, unispec) in all but one NE language.
  CHAT KEEP (IN)          B: LWS >= 0.98 x tree3 in all but one NE language.
  VS UNISPEC (IN)         B: LWS > unispec in all but one NE language.
  FLOOR                   L, LW, LWS >= 0.97x plain in every language of both phases.
  EXACT                   >= 90% of differing outputs first differ at a near-tie.
Descriptive: paired 95% CIs for L/tree3, LW/L, LWS/LW, LWS/unispec; copy cap per language; share of rounds each source
was gated out; measured t_step and LAMBDA.

Run:  SPEC_JOB=indic|world SPEC_LANGSET=... SPEC_CONFIG=qwen3-4b|qwen3-1.7b SPEC_PREV=<heads folder> python -u code/exp23_fertility_tree.py [trial]
"""
import heapq
import json
import math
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
import exp21_tree as x21  # noqa: E402  (routes tree drafters through run_tree)
import exp22_compare as x22  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
PREV = x18.PREV
KMAX = x13.KMAX
COPY_WORDS, COPY_MAX = 2, 24
G = {"indic": 16, "world": 8}.get(JOB, 8)
EWMA, PROBE = 0.3, 8
TOPK = 8             # continuations kept per static context (totals N, u stay exact)
VARS = ["pld", "unispec", "tree3", "L", "LW", "LWS"]
IND = ["Hindi", "Bengali", "Tamil", "Telugu", "Marathi", "Hinglish"]
late = x18.late


# ------------------------------------------------------------------------------------------------------- copy length
def copy_cap(prompt_ids, word_start):
    """clip(round(COPY_WORDS x tokens per word), KMAX, COPY_MAX); tokens per word = tokens / word-start tokens."""
    n = len(prompt_ids)
    starts = sum(1 for t in prompt_ids if t in word_start)
    if starts == 0:
        return COPY_MAX
    return int(min(COPY_MAX, max(KMAX, round(COPY_WORDS * n / starts))))


def word_starts(tok):
    """Token ids that begin a new word in Qwen's byte-level BPE (leading space / newline marker)."""
    toks = tok.convert_ids_to_tokens(list(range(len(tok))))
    return {i for i, s in enumerate(toks) if s and s[0] in ("Ġ", "Ċ")}


# ---------------------------------------------------------------------------------------------- PPM n-gram tree
class PPMTree:
    """Corpus + online counts (orders 3/2/1), PPM-C style backoff, best-first tree with budget g."""

    def __init__(self, corpus, g, width0=3, width=2):
        self.corpus, self.g, self.w0, self.w = corpus, g, width0, width

    def start(self, lang, seq):
        self.static = self.corpus.get(lang, {})
        self.loc, self.seen = defaultdict(Counter), 0
        self.update(seq)

    def update(self, seq):
        for j in range(max(1, self.seen), len(seq)):
            for n in (1, 2, 3):
                if j - n >= 0:
                    self.loc[tuple(seq[j - n:j])][seq[j]] += 1
        self.seen = len(seq)

    def counts(self, k):
        """Merged (N, u, {token: count}) for context k: static totals + top-TOPK static continuations + online counts."""
        N, u, top = self.static.get(k, (0, 0, ()))
        c = dict(top)
        loc = self.loc.get(k)
        if loc:
            for t, n in loc.items():
                if t not in c:
                    u += 1
                c[t] = c.get(t, 0) + n
            N += sum(loc.values())
        return N, u, c

    def probs(self, ctx):
        """PPM-C: P(t) = c(t) / (N + u) + escape x P_lower(t), escape = u / (N + u); order 3 -> 2 -> 1."""
        out, mass = defaultdict(float), 1.0
        for n in (3, 2, 1):
            if len(ctx) < n:
                continue
            N, u, c = self.counts(tuple(ctx[-n:]))
            if not N:
                continue
            for t, cnt in c.items():
                out[t] += mass * cnt / (N + u)
            mass *= u / (N + u)
        return out

    def chains(self, seq, depth):
        heap, tick, leaves, used = [], 0, {}, 0
        for t, p in sorted(self.probs(seq[-3:]).items(), key=lambda x: -x[1])[: self.w0]:
            heapq.heappush(heap, (-p, tick, [t]))
            tick += 1
        while heap and used < self.g:
            negp, _, path = heapq.heappop(heap)
            used += 1
            leaves[tuple(path)] = True
            leaves.pop(tuple(path[:-1]), None)
            if len(path) < depth:
                for t, p in sorted(self.probs((seq + path)[-3:]).items(), key=lambda x: -x[1])[: self.w]:
                    heapq.heappush(heap, (negp * p, tick, path + [t]))
                    tick += 1
        return [list(k) for k in leaves]


def load_corpus(path):
    tab = defaultdict(lambda: defaultdict(Counter))
    if path and os.path.exists(path):
        for r in map(json.loads, open(path, encoding="utf-8")):
            a = r["answer_ids"]
            for n in (1, 2, 3):
                for j in range(n, len(a)):
                    tab[r["lang"]][tuple(a[j - n:j])][a[j]] += 1
    return {l: {k: (sum(c.values()), len(c), tuple(c.most_common(TOPK))) for k, c in d.items()} for l, d in tab.items()}


# -------------------------------------------------------------------------------------------------- cost model
@torch.no_grad()
def calibrate(model, past_len=400, qs=(1, 8, 32), reps=5):
    """t_step (one-token forward at a ~past_len cache) and LAMBDA = extra verify cost per tree token, in steps."""
    V = min(1000, model.config.vocab_size)
    ids = torch.randint(0, V, (1, past_len), device=DEVICE)
    ts = {}
    for q in qs:
        best = float("inf")
        for _ in range(reps):
            cache = DynamicCache()
            model(ids, past_key_values=cache, use_cache=True)
            w.sync()
            t = time.perf_counter()
            model(torch.randint(0, V, (1, q), device=DEVICE), past_key_values=cache, use_cache=True)
            w.sync()
            best = min(best, time.perf_counter() - t)
        ts[q] = best
    step = ts[1]
    lam = max(0.0, (ts[qs[-1]] - step) / ((qs[-1] - 1) * step))
    return step, lam, ts


# ------------------------------------------------------------------------------------------------------ drafter
def prefix(a, b):
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k


class FertTree:
    """tree3 + optional L (long copy), W (PPM tree instead of one corpus chain), S (cost-gated sources)."""
    hidden = True
    tree = True

    def __init__(self, head_draft, corpus, word_start, long_copy, wide, gate, fallback, step=1.0, lam=0.0, ng3=None):
        """corpus: load_corpus() tables (for W); ng3: exp21's CorpusNgram (exact tree3 n-gram chain, used without W)."""
        self.h, self.ws, self.long, self.gate, self.fb = head_draft, word_start, long_copy, gate, fallback
        self.ng = PPMTree(corpus, G) if wide else ng3
        self.wide, self.step, self.lam = wide, step, lam
        self.stats = {}       # lang -> source -> [gain EWMA, draft-time EWMA (steps), tokens EWMA, rounds since used]
        self.gated = Counter()

    def start(self, seq, P, feats, lang=None):
        self.h.start(seq, P, feats, lang)
        self.lang = lang
        self.cap = copy_cap(seq[:P], self.ws) if self.long else KMAX
        if self.wide:
            self.ng.start(lang, seq)
        else:
            self.ng.start(lang, seq, P)
        self.cool, self.fails, self.back, self.hchain, self.src = 0, 0, x13.BACK0, [], {}
        self.st = self.stats.setdefault(lang, {s: [1.0, 0.0, 0.0, 0] for s in ("pld", "head", "ngram")})

    def use(self, s):
        if not self.gate:
            return True
        g, dt, k, since = self.st[s]
        if since >= PROBE or g >= dt + self.lam * k:
            return True
        self.st[s][3] += 1
        self.gated[s] += 1
        return False

    def propose_tree(self, seq, n, thr):
        self.src, self.hchain = {}, []
        if self.use("pld"):
            t = time.perf_counter()
            d, _ = x19.pld_match_len(seq, kmax=self.cap)
            self.src["pld"] = ([d], (time.perf_counter() - t) / self.step)
        if self.cool > 0:
            self.cool -= 1
        elif self.use("head"):
            t = time.perf_counter()
            self.hchain = self.h.propose(seq, n, thr)
            self.src["head"] = ([self.hchain], (time.perf_counter() - t) / self.step)
        if self.use("ngram"):
            t = time.perf_counter()
            self.ng.update(seq)
            ch = self.ng.chains(seq, KMAX) if self.wide else [self.ng.chain(seq)]
            self.src["ngram"] = (ch, (time.perf_counter() - t) / self.step)
        return [c for chains, _ in self.src.values() for c in chains]

    def commit_tree(self, n, feats, seq, a, path):
        self.h.commit(n, feats, seq, a)
        new = seq[-(a + 1):]
        acc = {s: max([prefix(c, new) for c in chains] + [0]) for s, (chains, _) in self.src.items()}
        for s, (chains, dt) in self.src.items():
            other = max([v for q, v in acc.items() if q != s] + [0])
            gain = max(0, acc[s] - other)
            ntok = sum(len(c) for c in chains)
            st = self.st[s]
            st[0] = (1 - EWMA) * st[0] + EWMA * gain
            st[1] = (1 - EWMA) * st[1] + EWMA * dt
            st[2] = (1 - EWMA) * st[2] + EWMA * ntok
            st[3] = 0
        if self.fb and self.hchain:
            if path[:1] != self.hchain[:1]:
                self.fails += 1
                if self.fails >= x13.FAILS:
                    self.cool, self.back, self.fails = self.back, min(2 * self.back, x13.BACK_MAX), 0
            else:
                self.fails, self.back = 0, x13.BACK0


# ------------------------------------------------------------------------------------------------------ analysis
def analyze(pa, pb, pl, head_lines, missing):
    ra, rb = x18.load_merged(pa), x18.load_merged(pb)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp23 ({JOB}): {CONFIG} fp16 on {gpu}; fertility-aware draft tree (L long copy, W PPM n-gram tree G={G}, "
         f"S cost-gated sources); greedy, {e.NEW_TOKENS} new tokens.", *head_lines, f"head settings: {pl}", "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical",
         "", "PHASE A: out of domain (XL-Sum news summarisation)"]
    pairs = [("L", "tree3"), ("LW", "L"), ("LWS", "LW"), ("LWS", "unispec"), ("LWS", "pld")]
    L += x18.table(ra, VARS, pairs, "XL-Sum")
    L += ["", "PHASE B: in domain (Aya test prompts)"]
    L += x18.table(rb, VARS, pairs, "Aya")
    L.append("")
    if missing:
        L.append(f"PARTIAL: stopped at the time limit; not run: {missing}. Rules use finished languages only.")
    A, B = x18.speeds(ra, VARS), x18.speeds(rb, VARS)
    la = [l for l in e.LANGS if (l, "LWS") in A]
    lb = [l for l in e.LANGS if (l, "LWS") in B]
    na, nb = [l for l in la if l != "English"], [l for l in lb if l != "English"]

    def rule(name, langs, ok):
        good = [l for l in langs if ok(l)]
        need = len(langs) - 1
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(langs)}, need {need}) -> "
                 f"{'PASS' if langs and len(good) >= need else 'FAIL'}")

    ind = [l for l in na if l in IND]
    if ind:
        rule("LONG GAIN (OOD, Indic) (L >= 1.03 x tree3)", ind, lambda l: A[l, "L"][0] >= 1.03 * A[l, "tree3"][0])
    for t, S, ls in (("OOD", A, la), ("IN", B, lb)):
        rule(f"LONG NO HARM ({t}) (L >= 0.98 x tree3)", ls, lambda l: S[l, "L"][0] >= 0.98 * S[l, "tree3"][0])
    rule("WIDE GAIN (OOD) (LW >= 1.02 x L)", na, lambda l: A[l, "LW"][0] >= 1.02 * A[l, "L"][0])
    for t, S, ls in (("OOD", A, la), ("IN", B, lb)):
        rule(f"GATE NO HARM ({t}) (LWS >= 0.98 x LW)", ls, lambda l: S[l, "LWS"][0] >= 0.98 * S[l, "LW"][0])
    rule("NEWS FIX (OOD) (LWS >= 0.98 x max(pld, unispec))", na,
         lambda l: A[l, "LWS"][0] >= 0.98 * max(A[l, "pld"][0], A[l, "unispec"][0]))
    rule("CHAT KEEP (IN) (LWS >= 0.98 x tree3)", nb, lambda l: B[l, "LWS"][0] >= 0.98 * B[l, "tree3"][0])
    rule("VS UNISPEC (IN) (LWS > unispec)", nb, lambda l: B[l, "LWS"][0] > B[l, "unispec"][0])
    fl = [f"{l} {t} {v}" for t, S, ls in (("A", A, la), ("B", B, lb)) for l in ls for v in ("L", "LW", "LWS")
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
            cis = [(p, x14.ratio_ci(rl, *p)) for p in (("L", "tree3"), ("LW", "L"), ("LWS", "LW"), ("LWS", "unispec"))]
            g.append(f"{l} " + ", ".join(f"{p[0]}/{p[1]} {c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]" for p, c in cis))
        L.append(f"GAINS {t} (descriptive): " + "; ".join(g))
        gm = {v: float(np.exp(np.mean([np.log(S[l, v][0]) for l in ls if l != "English"]))) for v in VARS}
        L.append(f"GEOMEAN {t} over NE languages: " + ", ".join(f"{v} {s:.3f}x" for v, s in gm.items()))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(pa), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp23_{JOB}" + ("_trial" if TRIAL else ""))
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
    corpus = load_corpus(os.path.join(PREV, "target_answers.jsonl"))
    ws = word_starts(tok)
    step, lam, ts = calibrate(model)
    cal = (f"[{JOB}] calibration: t_step {step * 1e3:.1f} ms, forward times "
           + ", ".join(f"q={q}: {t * 1e3:.1f} ms" for q, t in ts.items()) + f", LAMBDA {lam:.4f} steps per tree token")
    print(cal, flush=True)
    drafters = {"pld": x18.PLDDraft(), f"g{G}": x22.NgramTree(G)}
    ng3 = x21.CorpusNgram(os.path.join(PREV, "target_answers.jsonl"))   # exactly exp21's tree3 n-gram chain
    for fb in (True, False):
        drafters[f"tree3_{fb}"] = FertTree(hd, corpus, ws, False, False, False, fb, ng3=ng3)
        drafters[f"L_{fb}"] = FertTree(hd, corpus, ws, True, False, False, fb, ng3=ng3)
        drafters[f"LW_{fb}"] = FertTree(hd, corpus, ws, True, True, False, fb)
        drafters[f"LWS_{fb}"] = FertTree(hd, corpus, ws, True, True, True, fb, step, lam)
    head_lines = [f"[{JOB}] target {c['target']}, head {c['head']}, repaired head from {PREV}", cal]

    langs = list(e.LANGS)
    if TRIAL:
        langs = ["English", x18.NON_EN[0]]
    test = {l: q[:x14.N_TEST] for l, q in e.prompts(40).items() if l in langs}
    ood = x18.ood_prompts(tok, langs, x18.N_OOD)
    caps = {l: copy_cap(w.prompt_ids(tok, q[0])[0].tolist(), ws) for l, q in {**test, **ood}.items()}
    print(f"[{JOB}] OOD languages {list(ood)}; copy cap (first prompt) {caps} ({time.time() - t0:.0f}s)", flush=True)
    head_lines.append(f"copy cap per language (first prompt): {caps}")
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")

    def sets(lang):
        thr, fb = x19.head_setting(pl, lang)
        return {"pld": ("pld", 0.0, False), "unispec": (f"g{G}", 0.0, False), "tree3": (f"tree3_{fb}", thr, False),
                "L": (f"L_{fb}", thr, False), "LW": (f"LW_{fb}", thr, False), "LWS": (f"LWS_{fb}", thr, False)}

    pa, pb, missing = os.path.join(folder, "ood.jsonl"), os.path.join(folder, "indomain.jsonl"), []
    x18.run_phase(model, tok, stop, ood, drafters, sets, pa, "ood", missing, script=True)
    x18.run_phase(model, tok, stop, test, drafters, sets, pb, "in", missing)
    if missing:
        print(f"[{JOB}] time limit reached: not run {missing}", flush=True)
    gated = {k: dict(d.gated) for k, d in drafters.items() if isinstance(d, FertTree) and d.gate}
    head_lines.append(f"rounds with a source gated out: {gated}")
    analyze(pa, pb, pl, head_lines, missing)


if __name__ == "__main__":
    main()
