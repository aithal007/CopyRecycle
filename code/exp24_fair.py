"""Experiment 24: fair comparison under the SAME corpus, and ablations of our system (Qwen3-4B and Qwen3-1.7B).

Our system LW (exp23: fertility-aware copy length L + PPM n-gram tree W + the repaired head, verified as one tree) used a
corpus of the target's own answers to training prompts, which the exp22/23 baselines did not get. Here every n-gram
baseline gets the same corpus, and each part of LW is removed in turn. Two parts (SPEC_PART), each its own session:

PART base (fairness). Variants:
  pld        prompt lookup (cap 7), no corpus (reference).
  unispec    exp22's UniSpec-style tree, online store only (reference).
  unispec_c  the same tree with the corpus counts added to its store.
  sssd       SSSD-style (Marzollo et al.): n-gram matching over the input (prompt + reply) and a datastore
             (corpus + this language's previous replies, accumulated across prompts), continuations ranked by frequency,
             speculation budget 32 tokens (their roofline choice for batch 1).
  suffix     SuffixDecoding-style (Oliaro et al., NeurIPS 2025): longest suffix match (<= 16 tokens) over the same
             sources, continuation tree by empirical probability (nodes >= 0.1), depth <= alpha x match length (alpha 1,
             cap 24).
  LW         ours (exp23).
  sssd / suffix accumulate previous replies (their published behaviour); LW and unispec_c do not.
  All are our reimplementations in the same harness (same GPU, model, prompts, verification), not the authors' code.

PART abl (ablations of LW). Variants:
  LW, LW_freq (W scores by plain frequency of the longest context instead of PPM backoff), LW_nohead (no head chain,
  no hidden states: fully training-free), LW_nocorpus (online counts only), LW_c100 (first 100 corpus answers per
  language), LW_human (corpus = Aya human answers to the same training prompts; Hinglish has none -> empty),
  LWS2 (cost gate, fixed: a source is left out only after 3 consecutive losing checks and never while its gain EWMA is
  >= 0.5 tokens; exp23's gate hurt English and non-Indic news).

Phases as exp21-23: A = 40 XL-Sum articles per language (no Hinglish), B = 40 Aya test prompts.

Pass/fail rules (fixed 2026-11-18, before any exp24 run). NE = non-English languages of the phase; "all but
one" = len - 1.
 base:
  FAIR VS UNISPEC (IN)  B: LW > unispec_c in all but one NE language.
  FAIR VS SSSD (IN)     B: LW > sssd in all but one NE language.
  FAIR VS SUFFIX (IN)   B: LW > suffix in all but one NE language.
  FAIR (OOD)            A: LW >= 0.98 x max(unispec_c, sssd, suffix) in all but one NE language.
  FLOOR, EXACT          as before (LW and every new baseline >= 0.97x plain; >= 90% of differences at near-ties).
 abl:
  PPM > FREQ (IN)       B: LW >= 1.02 x LW_freq in all but one NE language.
  PPM NO HARM (OOD)     A: LW >= 0.98 x LW_freq in all but one NE language.
  CORPUS HELPS (IN)     B: LW >= 1.05 x LW_nocorpus in all but one NE language.
  MORE DATA (IN)        B: LW_nocorpus <= LW_c100 <= LW in all but one NE language.
  MODEL > HUMAN (IN)    B: LW >= LW_human in all but one NE language that has human answers.
  HEAD HELPS ENGLISH    B: LW English >= 1.02 x LW_nohead English.
  GATE FIX              LWS2 >= 0.98 x LW in all but one language of each phase.
  FLOOR, EXACT.
Descriptive: paired 95% CIs for every rule pair; geomean over NE languages per variant; LW / LW_nohead per language.

Run:  SPEC_PART=base|abl SPEC_JOB=indic|world SPEC_LANGSET=... SPEC_CONFIG=... SPEC_PREV=<heads folder> python -u code/exp24_fair.py [trial]
"""
import heapq
import json
import os
import sys
import tempfile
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
import exp22_compare as x22  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
PREV = x18.PREV
PART = os.environ.get("SPEC_PART", "base")
G = x23.G
VARS = {"base": ["pld", "unispec", "unispec_c", "sssd", "suffix", "LW"],
        "abl": ["LW", "LW_freq", "LW_nohead", "LW_nocorpus", "LW_c100", "LW_human", "LWS2"]}[PART]
SSSD_BUDGET, SSSD_MAXN = 32, 8
SUF_MAXN, SUF_ALPHA, SUF_CAP, SUF_MINP = 16, 1.0, 24, 0.1
MAX_OCC = 64
late = x18.late


# ------------------------------------------------------------------------------------------------------------ corpora
def write_jsonl(rows):
    path = os.path.join(tempfile.mkdtemp(), "a.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def answers(path, per_lang=None):
    rows = [json.loads(ln) for ln in open(path, encoding="utf-8")] if path and os.path.exists(path) else []
    if per_lang:
        cnt, out = Counter(), []
        for r in rows:
            if cnt[r["lang"]] < per_lang:
                out.append(r)
                cnt[r["lang"]] += 1
        rows = out
    return rows


def human_answers(tok):
    """Aya human targets for the same training prompts the target answered (TRAIN_OFFSET .. + N_TRAIN)."""
    from datasets import load_dataset
    aya = load_dataset("CohereForAI/aya_dataset", split="train")
    allp = e.prompts(x14.TRAIN_OFFSET + x14.N_TRAIN)
    rows = []
    for lang, code in e.LANGS.items():
        if code is None:
            continue
        tgt = {r["inputs"]: r["targets"] for r in aya if r["language_code"] == code}
        for p in allp.get(lang, [])[x14.TRAIN_OFFSET: x14.TRAIN_OFFSET + x14.N_TRAIN]:
            if p in tgt:
                rows.append({"lang": lang, "answer_ids": tok(tgt[p], add_special_tokens=False).input_ids})
    return rows


def full_counts(rows):
    """lang -> context (orders 1-3) -> Counter of next tokens (for the UniSpec-style tree with corpus)."""
    tab = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        a = r["answer_ids"]
        for n in (1, 2, 3):
            for j in range(n, len(a)):
                tab[r["lang"]][tuple(a[j - n:j])][a[j]] += 1
    return {l: dict(d) for l, d in tab.items()}


# ----------------------------------------------------------------------------------------------------------- baselines
class UniSpecCorpus(x22.NgramTree):
    """exp22's UniSpec-style tree; its n-gram store also holds the corpus counts."""

    def __init__(self, g, counts):
        super().__init__(g)
        self.counts = counts

    def start(self, seq, P, feats, lang=None):
        self.static = self.counts.get(lang, {})
        super().start(seq, P, feats, lang)

    def cands(self, ctx, k):
        for n in (3, 2, 1):
            key = tuple(ctx[-n:])
            c = Counter(self.static.get(key, {}))
            c.update(self.tab.get(key, {}))
            if c:
                tot = sum(c.values())
                return [(t, cnt / tot) for t, cnt in c.most_common(k)]
        return []


def suffix_match(arr, ctx, maxn, end):
    """Positions where the longest suffix of ctx (<= maxn tokens) ends in arr[:end]; returns (match length, starts of
    the continuations). Backward extension of the last-token matches (vectorised)."""
    if len(ctx) == 0 or end <= 0:
        return 0, np.empty(0, dtype=np.int64)
    pos = np.flatnonzero(arr[:end] == ctx[-1])
    if len(pos) == 0:
        return 0, pos
    p = 1
    while p < maxn and p < len(ctx):
        prev = pos - p
        ok = prev >= 0
        ok[ok] &= arr[prev[ok]] == ctx[-1 - p]
        if not ok.any():
            break
        pos = pos[ok]
        p += 1
    return p, pos + 1


class Retrieval:
    """Shared core of the SSSD- and SuffixDecoding-style drafters: a per-language datastore (corpus answers + previous
    replies, separator -1) and the current input (prompt + reply)."""
    hidden = False
    tree = True

    def __init__(self, rows):
        self.base = defaultdict(list)
        for r in rows:
            self.base[r["lang"]] += list(r["answer_ids"]) + [-1]
        self.store = {l: np.asarray(v, dtype=np.int64) for l, v in self.base.items()}
        self.last = None

    def start(self, seq, P, feats, lang=None):
        if self.last is not None:                       # accumulate the previous reply of that language
            l0, rep = self.last
            self.store[l0] = np.concatenate([self.store.get(l0, np.empty(0, dtype=np.int64)),
                                             np.asarray(rep + [-1], dtype=np.int64)])
        self.lang, self.P, self.last = lang, P, None
        self.ds = self.store.get(lang, np.empty(0, dtype=np.int64))

    def continuations(self, seq, maxn):
        cur = x18.seq_array(seq)
        p1, s1 = suffix_match(cur, cur, maxn, len(cur) - 1)
        p2, s2 = suffix_match(self.ds, cur, maxn, len(self.ds))
        p = max(p1, p2)
        out = []
        if p1 == p and p1 > 0:
            out += [(cur, int(s)) for s in s1[-MAX_OCC:]]
        if p2 == p and p2 > 0:
            out += [(self.ds, int(s)) for s in s2[-MAX_OCC:]]
        return p, out

    def trie(self, conts, depth):
        root = {}
        for arr, s in conts:
            node = root
            for t in arr[s: s + depth]:
                t = int(t)
                if t < 0:
                    break
                c = node.setdefault(t, [0, {}])
                c[0] += 1
                node = c[1]
        return root

    def commit_tree(self, n, feats, seq, a, path):
        self.last = (self.lang, list(seq[self.P:]))


class SuffixStyle(Retrieval):
    def propose_tree(self, seq, n, thr):
        p, conts = self.continuations(seq, SUF_MAXN)
        if not conts:
            return []
        depth = int(min(SUF_CAP, max(1, SUF_ALPHA * p)))
        root, chains = self.trie(conts, depth), []

        def walk(node, path, prob):
            kids = [(t, c) for t, c in node.items()]
            tot = sum(c[0] for _, c in kids)
            good = [(t, c) for t, c in kids if c[0] / tot >= SUF_MINP]
            if not good:
                chains.append(path)
                return
            for t, c in good:
                walk(c[1], path + [t], prob * c[0] / tot)

        walk(root, [], 1.0)
        return [c for c in chains if c]


class SSSDStyle(Retrieval):
    def propose_tree(self, seq, n, thr):
        _, conts = self.continuations(seq, SSSD_MAXN)
        if not conts:
            return []
        root = self.trie(conts, SSSD_BUDGET)
        heap, tick, leaves, used = [], 0, {}, 0
        tot = sum(c[0] for c in root.values())
        for t, c in root.items():
            heapq.heappush(heap, (-c[0] / tot, tick, [t], c))
            tick += 1
        while heap and used < SSSD_BUDGET:
            negp, _, path, c = heapq.heappop(heap)
            used += 1
            leaves[tuple(path)] = True
            leaves.pop(tuple(path[:-1]), None)
            sub = sum(k[0] for k in c[1].values())
            for t, k in c[1].items():
                heapq.heappush(heap, (negp * k[0] / sub, tick, path + [t], k))
                tick += 1
        return [list(k) for k in leaves]


# ----------------------------------------------------------------------------------------------------------- ablations
class FreqTree(x23.PPMTree):
    """W with plain frequency of the longest available context (UniSpec-style scoring) instead of PPM backoff."""

    def probs(self, ctx):
        for n in (3, 2, 1):
            if len(ctx) < n:
                continue
            N, u, c = self.counts(tuple(ctx[-n:]))
            if N:
                return {t: cnt / N for t, cnt in c.items()}
        return {}


class NoHead(x23.FertTree):
    """LW without the head: PLD (long copy) + PPM tree only; no hidden states requested (fully training-free)."""
    hidden = False

    def start(self, seq, P, feats, lang=None):
        self.lang = lang
        self.cap = x23.copy_cap(seq[:P], self.ws) if self.long else x23.KMAX
        self.ng.start(lang, seq)
        self.cool, self.fails, self.back, self.hchain, self.src = 10 ** 9, 0, x13.BACK0, [], {}
        self.st = self.stats.setdefault(lang, {s: [1.0, 0.0, 0.0, 0] for s in ("pld", "head", "ngram")})

    def commit_tree(self, n, feats, seq, a, path):
        pass                                   # no head to update, no gate statistics needed


class Gate2(x23.FertTree):
    """Fixed cost gate: leave a source out only after 3 consecutive losing checks, never while its gain EWMA >= 0.5."""
    BAD, FLOOR = 3, 0.5

    def start(self, seq, P, feats, lang=None):
        super().start(seq, P, feats, lang)
        self.bad = Counter()

    def use(self, s):
        g, dt, k, since = self.st[s]
        if g >= self.FLOOR or g >= dt + self.lam * k:
            self.bad[s] = 0
            return True
        self.bad[s] += 1
        if self.bad[s] < self.BAD or since >= x23.PROBE:
            return True
        self.st[s][3] += 1
        self.gated[s] += 1
        return False


# ------------------------------------------------------------------------------------------------------------ analysis
def analyze(pa, pb, head_lines, missing):
    ra, rb = x18.load_merged(pa), x18.load_merged(pb)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp24 {PART} ({JOB}): {CONFIG} fp16 on {gpu}; variants {VARS}; greedy, {e.NEW_TOKENS} new tokens.", *head_lines,
         "", "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical",
         "", "PHASE A: out of domain (XL-Sum news summarisation)"]
    pairs = ([("LW", "unispec_c"), ("LW", "sssd"), ("LW", "suffix"), ("unispec_c", "unispec")] if PART == "base" else
             [("LW", "LW_freq"), ("LW", "LW_nocorpus"), ("LW", "LW_c100"), ("LW", "LW_human"), ("LW", "LW_nohead"),
              ("LWS2", "LW")])
    L += x18.table(ra, VARS, pairs, "XL-Sum")
    L += ["", "PHASE B: in domain (Aya test prompts)"]
    L += x18.table(rb, VARS, pairs, "Aya")
    L.append("")
    if missing:
        L.append(f"PARTIAL: stopped at the time limit; not run: {missing}. Rules use finished languages only.")
    A, B = x18.speeds(ra, VARS), x18.speeds(rb, VARS)
    la = [l for l in e.LANGS if (l, "LW") in A]
    lb = [l for l in e.LANGS if (l, "LW") in B]
    na, nb = [l for l in la if l != "English"], [l for l in lb if l != "English"]

    def rule(name, langs, ok):
        good = [l for l in langs if ok(l)]
        need = len(langs) - 1
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(langs)}, need {need}) -> "
                 f"{'PASS' if langs and len(good) >= need else 'FAIL'}")

    s = lambda S, l, v: S[l, v][0]  # noqa: E731
    if PART == "base":
        for b in ("unispec_c", "sssd", "suffix"):
            rule(f"FAIR VS {b.upper()} (IN) (LW > {b})", nb, lambda l, b=b: s(B, l, "LW") > s(B, l, b))
        rule("FAIR (OOD) (LW >= 0.98 x max(unispec_c, sssd, suffix))", na,
             lambda l: s(A, l, "LW") >= 0.98 * max(s(A, l, b) for b in ("unispec_c", "sssd", "suffix")))
        checked = ["LW", "unispec_c", "sssd", "suffix"]
    else:
        rule("PPM > FREQ (IN) (LW >= 1.02 x LW_freq)", nb, lambda l: s(B, l, "LW") >= 1.02 * s(B, l, "LW_freq"))
        rule("PPM NO HARM (OOD) (LW >= 0.98 x LW_freq)", na, lambda l: s(A, l, "LW") >= 0.98 * s(A, l, "LW_freq"))
        rule("CORPUS HELPS (IN) (LW >= 1.05 x LW_nocorpus)", nb, lambda l: s(B, l, "LW") >= 1.05 * s(B, l, "LW_nocorpus"))
        rule("MORE DATA (IN) (nocorpus <= c100 <= LW)", nb,
             lambda l: s(B, l, "LW_nocorpus") <= s(B, l, "LW_c100") <= s(B, l, "LW"))
        hum = [l for l in nb if l != "Hinglish"]
        rule("MODEL > HUMAN (IN) (LW >= LW_human)", hum, lambda l: s(B, l, "LW") >= s(B, l, "LW_human"))
        if ("English", "LW") in B:
            f, h = s(B, "English", "LW"), s(B, "English", "LW_nohead")
            L.append(f"HEAD HELPS ENGLISH (LW {f:.2f}x >= 1.02 x LW_nohead {h:.2f}x) -> {'PASS' if f >= 1.02 * h else 'FAIL'}")
        for t, S, ls in (("OOD", A, la), ("IN", B, lb)):
            rule(f"GATE FIX ({t}) (LWS2 >= 0.98 x LW)", ls, lambda l, S=S: s(S, l, "LWS2") >= 0.98 * s(S, l, "LW"))
        checked = VARS
    fl = [f"{l} {t} {v}" for t, S, ls in (("A", A, la), ("B", B, lb)) for l in ls for v in checked
          if (l, v) in S and S[l, v][0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in ra + rb for d in r.get("div", {}).values() if d[1] is not None]
    if divs:
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie; median gap "
                 f"{np.median([d[1] for d in divs]):.3f} -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    else:
        L.append("EXACT: every output identical to plain greedy -> PASS")
    for t, S, ls in (("A", A, la), ("B", B, lb)):
        gm = {v: float(np.exp(np.mean([np.log(S[l, v][0]) for l in ls if l != "English" and (l, v) in S]))) for v in VARS}
        L.append(f"GEOMEAN {t} over NE languages: " + ", ".join(f"{v} {g:.3f}x" for v, g in gm.items()))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(pa), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp24_{PART}_{JOB}" + ("_trial" if TRIAL else ""))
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
    apath = os.path.join(PREV, "target_answers.jsonl")
    rows = answers(apath)
    corpus = x23.load_corpus(apath)
    ws = x23.word_starts(tok)
    step, lam, ts = x23.calibrate(model)
    head_lines = [f"[{JOB}] target {c['target']}, head {c['head']}, repaired head from {PREV}",
                  f"[{JOB}] calibration: t_step {step * 1e3:.1f} ms, LAMBDA {lam:.4f}",
                  f"[{JOB}] corpus answers per language: {dict(Counter(r['lang'] for r in rows))}"]
    drafters = {}
    for fb in (True, False):
        drafters[f"LW_{fb}"] = x23.FertTree(hd, corpus, ws, True, True, False, fb)
    if PART == "base":
        drafters.update({"pld": x18.PLDDraft(), f"g{G}": x22.NgramTree(G), "unispec_c": UniSpecCorpus(G, full_counts(rows)),
                         "sssd": SSSDStyle(rows), "suffix": SuffixStyle(rows)})
    else:
        c100 = x23.load_corpus(write_jsonl(answers(apath, 100)))
        try:
            hum_rows = human_answers(tok)
        except Exception as ex:  # noqa: BLE001
            print(f"[{JOB}] human answers unavailable: {type(ex).__name__} {str(ex)[:120]}", flush=True)
            hum_rows = []
        human = x23.load_corpus(write_jsonl(hum_rows)) if hum_rows else {}
        head_lines.append(f"[{JOB}] human answers per language: {dict(Counter(r['lang'] for r in hum_rows))}")
        for fb in (True, False):
            drafters[f"LWf_{fb}"] = x23.FertTree(hd, corpus, ws, True, True, False, fb)
            drafters[f"LWf_{fb}"].ng = FreqTree(corpus, G)
            drafters[f"LWnc_{fb}"] = x23.FertTree(hd, {}, ws, True, True, False, fb)
            drafters[f"LW100_{fb}"] = x23.FertTree(hd, c100, ws, True, True, False, fb)
            drafters[f"LWh_{fb}"] = x23.FertTree(hd, human, ws, True, True, False, fb)
            drafters[f"LWS2_{fb}"] = Gate2(hd, corpus, ws, True, True, True, fb, step, lam)
        drafters["LWnh"] = NoHead(hd, corpus, ws, True, True, False, False)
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
        if isinstance(d, Retrieval):
            d.last = None

    def sets(lang):
        thr, fb = x19.head_setting(pl, lang)
        if PART == "base":
            return {"pld": ("pld", 0.0, False), "unispec": (f"g{G}", 0.0, False), "unispec_c": ("unispec_c", 0.0, False),
                    "sssd": ("sssd", 0.0, False), "suffix": ("suffix", 0.0, False), "LW": (f"LW_{fb}", thr, False)}
        return {"LW": (f"LW_{fb}", thr, False), "LW_freq": (f"LWf_{fb}", thr, False), "LW_nohead": ("LWnh", 0.0, False),
                "LW_nocorpus": (f"LWnc_{fb}", thr, False), "LW_c100": (f"LW100_{fb}", thr, False),
                "LW_human": (f"LWh_{fb}", thr, False), "LWS2": (f"LWS2_{fb}", thr, False)}

    pa, pb, missing = os.path.join(folder, "ood.jsonl"), os.path.join(folder, "indomain.jsonl"), []
    x18.run_phase(model, tok, stop, ood, drafters, sets, pa, "ood", missing, script=True)
    x18.run_phase(model, tok, stop, test, drafters, sets, pb, "in", missing)
    if missing:
        print(f"[{JOB}] time limit reached: not run {missing}", flush=True)
    analyze(pa, pb, head_lines, missing)


if __name__ == "__main__":
    main()
