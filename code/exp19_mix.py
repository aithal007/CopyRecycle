"""Experiment 19: can prompt lookup and the repaired head be combined so the result beats both? (1.7B and 4B)

exp18 found that prompt lookup decoding (PLD) beats our repaired head out of domain (summaries copy the article) and
ties or beats it on 4 of 6 languages in domain. The naive hybrid (PLD if any match, else head) lost to PLD because the
head's plain fallback also switched PLD off. Here, following SAM-Decoding (Hu et al. 2024: choose the retrieval draft
by suffix-match length, else EAGLE) and SuffixDecoding's hybrid (Oliaro et al. 2024: suffix draft if its score clears a
threshold, else EAGLE-3), the combined drafter `mix` is:
  - if PLD finds a match of at least M tokens (M in {1, 2, 3}), draft PLD's continuation (chain cap 7);
  - else draft from the repaired head with its per-language setting (fixed chain, or gate threshold + plain fallback);
  - the plain fallback counts only the head's failed rounds and only pauses the head: PLD is always tried.
M is chosen once per job on the Aya dev prompts (geometric mean over languages); nothing is tuned out of domain.
Heads, rows and gate settings are reused, not retrained: 4B = exp17's (SPEC_PREV = exp17_<job> output), 1.7B = the
exp14 recipe heads saved by exp16 (SPEC_PREV = exp16_<job> output; choices.json key "ours").

Phase A, out of domain: 40 XL-Sum test articles per language (exp18's prompts; no Hinglish). Phase B, in domain: the
40 Aya test prompts (exp12-18). Variants in both: pld, big_pl, mix. Plain greedy decoding is the timing baseline.

Pass/fail rules (fixed before the run). NE = the job's non-English languages present in the phase; "all but one"
= len(NE) - 1. best(l) = max(pld, big_pl) speedup in that language.
  BEST OF BOTH (IN)   B: mix >= 0.97 x best in all but one NE language.
  BEST OF BOTH (OOD)  A: mix >= 0.97 x best in all but one NE language.
  VS PLD (IN)         B: mix > pld in all but one NE language.
  VS HEAD (OOD)       A: mix >= 1.10 x big_pl in all but one NE language.
  HEAD OOD ABOVE 1    A: big_pl 95% lower bound > 1.0x in all but one NE language (new for 1.7B; replication for 4B).
  HEAD OOD RETAIN     big_pl on A >= 0.80 x big_pl on B in all but one NE language.
  FLOOR               mix >= 0.97x in every language of both phases.
  EXACT               >= 90% of differing outputs first differ at a near-tie.
Descriptive: STRICT GAIN (mix / best with paired 95% CI, per language), PLD vs HEAD per language (replicates exp18).

Run:  SPEC_JOB=indic|world SPEC_LANGSET=... SPEC_CONFIG=qwen3-4b|qwen3-1.7b SPEC_PREV=<folder> python -u code/exp19_mix.py [trial]
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp12_wallclock_ablate as x12  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
PREV = x18.PREV
KMAX = x13.KMAX
MS = [1, 2, 3]
N_DEV = 1 if TRIAL else int(os.environ.get("SPEC_N_DEV", 16))
VARS = ["pld", "big_pl", "mix"]
NON_EN = x18.NON_EN
late = x18.late


def pld_match_len(seq, kmax=KMAX, ngram_max=3):
    """x18.pld_match plus the matched n-gram length (0 if none)."""
    a = np.asarray(seq)
    L = len(a)
    for n in range(min(ngram_max, L - 1), 0, -1):
        win = np.lib.stride_tricks.sliding_window_view(a[:L - 1], n)
        hits = np.flatnonzero((win == a[L - n:]).all(1))
        if len(hits):
            s = int(hits[0]) + n
            return a[s: s + kmax].tolist(), n
    return [], 0


class MixDraft:
    """PLD draft when its match is >= M tokens, else the head's draft. Fallback (if on) counts and pauses the head only."""
    hidden = True

    def __init__(self, head_draft, M, fallback):
        self.h, self.M, self.fb = head_draft, M, fallback

    def start(self, seq, P, feats, lang=None):
        self.h.start(seq, P, feats, lang)
        self.src, self.cool, self.fails, self.back = None, 0, 0, x13.BACK0

    def commit(self, n, feats, seq, a):
        self.h.commit(n, feats, seq, a)
        if self.src == "head" and self.fb:
            if a == 0:
                self.fails += 1
                if self.fails >= x13.FAILS:
                    self.cool, self.back, self.fails = self.back, min(2 * self.back, x13.BACK_MAX), 0
            else:
                self.fails, self.back = 0, x13.BACK0
        self.src = None

    def propose(self, seq, n, thr):
        d, m = pld_match_len(seq)
        if d and m >= self.M:
            self.src = "pld"
            return d
        if self.cool > 0:
            self.cool -= 1
            return []
        out = self.h.propose(seq, n, thr)
        self.src = "head" if out else None
        return out


def perlang(ch):
    return ch.get("perlang") or ch["ours"]


def head_setting(pl, lang):
    s = pl.get(lang, "fx")
    return (0.0, False) if s == "fx" else (float(s), True)


def choose_m(dev_path):
    rows = x13.load_rows(dev_path)
    langs = [l for l in e.LANGS if any(r["lang"] == l for r in rows)]
    g = {M: float(np.mean([np.log(x12.speed([r for r in rows if r["lang"] == l], f"mix@{M}", B=1)[0]) for l in langs]))
         for M in MS}
    L = ["DEV choice of M (geometric mean speedup over languages, Aya dev prompts):",
         "   " + "  ".join(f"M={M}: {np.exp(s):.3f}x" for M, s in g.items()) + f"  -> {max(g, key=g.get)}"]
    for l in langs:
        rs = [r for r in rows if r["lang"] == l]
        L.append(f"   {l:<10} " + " ".join(f"M={M}:{x12.speed(rs, f'mix@{M}', B=1)[0]:.2f}" for M in MS))
    return max(g, key=g.get), L


def analyze(pa, pb, M, pl, head_lines, missing):
    ra, rb = x18.load_merged(pa), x18.load_merged(pb)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp19 ({JOB}): {CONFIG} fp16 on {gpu}, mix M={M}, max chain {KMAX}, greedy, {e.NEW_TOKENS} new tokens.",
         *head_lines, f"head settings: {pl}", "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical",
         "", "PHASE A: out of domain (XL-Sum news summarisation)"]
    pairs = [("mix", "pld"), ("mix", "big_pl"), ("big_pl", "pld")]
    L += x18.table(ra, VARS, pairs, "XL-Sum")
    L += ["", "PHASE B: in domain (Aya test prompts)"]
    L += x18.table(rb, VARS, pairs, "Aya")
    L.append("")
    if missing:
        L.append(f"PARTIAL: stopped at the time limit; not run: {missing}. Rules use finished languages only.")
    A, B = x18.speeds(ra, VARS), x18.speeds(rb, VARS)
    na = [l for l in NON_EN if (l, "mix") in A]
    nb = [l for l in NON_EN if (l, "mix") in B]

    def best(S, l):
        return max(S[l, "pld"][0], S[l, "big_pl"][0])

    def rule(name, langs, ok, need):
        good = [l for l in langs if ok(l)]
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(langs)}, need {need}) -> "
                 f"{'PASS' if langs and len(good) >= need else 'FAIL'}")

    rule("BEST OF BOTH (IN) (mix >= 0.97 x max(pld, big_pl))", nb, lambda l: B[l, "mix"][0] >= 0.97 * best(B, l), len(nb) - 1)
    rule("BEST OF BOTH (OOD) (mix >= 0.97 x max(pld, big_pl))", na, lambda l: A[l, "mix"][0] >= 0.97 * best(A, l), len(na) - 1)
    rule("VS PLD (IN) (mix > pld)", nb, lambda l: B[l, "mix"][0] > B[l, "pld"][0], len(nb) - 1)
    rule("VS HEAD (OOD) (mix >= 1.10 x big_pl)", na, lambda l: A[l, "mix"][0] >= 1.10 * A[l, "big_pl"][0], len(na) - 1)
    rule("HEAD OOD ABOVE 1 (big_pl lower bound > 1.0x)", na, lambda l: A[l, "big_pl"][1] > 1.0, len(na) - 1)
    both = [l for l in na if l in nb]
    rule("HEAD OOD RETAIN (big_pl OOD >= 0.80 x in-domain)", both,
         lambda l: A[l, "big_pl"][0] >= 0.80 * B[l, "big_pl"][0], len(both) - 1)
    fl = [f"{l} {t}" for t, S in (("A", A), ("B", B)) for l in e.LANGS if (l, "mix") in S and S[l, "mix"][0] < 0.97]
    L.append(f"FLOOR: mix < 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in ra + rb for d in r.get("div", {}).values() if d[1] is not None]
    if divs:
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie; median gap "
                 f"{np.median([d[1] for d in divs]):.3f} -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    else:
        L.append("EXACT: every output identical to plain greedy -> PASS")
    for t, rows, S in (("A", ra, A), ("B", rb, B)):
        g = []
        for l in e.LANGS:
            if (l, "mix") not in S:
                continue
            b = "pld" if S[l, "pld"][0] >= S[l, "big_pl"][0] else "big_pl"
            q = x14.ratio_ci([r for r in rows if r["lang"] == l], "mix", b)
            g.append(f"{l} {q[0]:.2f} [{q[1]:.2f}, {q[2]:.2f}] vs {b}")
        L.append(f"STRICT GAIN {t} (descriptive, mix / better of pld and big_pl): " + "; ".join(g))
        L.append(f"PLD vs HEAD {t} (descriptive, pld / big_pl): " + ", ".join(
            f"{l} {S[l, 'pld'][0] / S[l, 'big_pl'][0]:.2f}" for l in e.LANGS if (l, "pld") in S))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(pa), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp19_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    stop = set(x3.end_ids(tok))
    v = x18.load_heads(tok, model, c, head, base_ids)
    pl = perlang(json.load(open(os.path.join(PREV, "choices.json"))))
    hd = x13.HeadDraft(v.head, v.W.detach(), v.ids)
    drafters = {"pld": x18.PLDDraft(), "big": hd,
                **{f"mix{M}_{fb}": MixDraft(hd, M, fb) for M in MS for fb in (False, True)}}
    head_lines = [f"[{JOB}] target {c['target']}, head {c['head']}, repaired head from {PREV}"]

    langs = list(e.LANGS)
    if TRIAL:
        langs = ["English", NON_EN[0]]
    allp = e.prompts(x14.DEV_OFFSET + 16)
    test = {l: q[:x14.N_TEST] for l, q in allp.items() if l in langs}
    dev = {l: q[x14.DEV_OFFSET: x14.DEV_OFFSET + N_DEV] for l, q in allp.items() if l in langs}
    ood = x18.ood_prompts(tok, langs, x18.N_OOD)
    print(f"[{JOB}] OOD languages {list(ood)}, dev {N_DEV} per language ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")

    def mix_of(M, lang):
        thr, fb = head_setting(pl, lang)
        return (f"mix{M}_{fb}", thr, False)

    def big_of(lang):
        thr, fb = head_setting(pl, lang)
        return ("big", thr, fb)

    dev_path, missing = os.path.join(folder, "dev.jsonl"), []
    for lang in dev:
        if late():
            print(f"[{JOB}] time limit during dev at {lang}", flush=True)
            break
        x13.evaluate(model, tok, stop, {lang: dev[lang]}, drafters, {f"mix@{M}": mix_of(M, lang) for M in MS}, dev_path, "dev")
    if not os.path.exists(dev_path):
        print(f"[{JOB}] no dev results before the time limit", flush=True)
        return
    M, m_lines = choose_m(dev_path)
    print("\n".join(m_lines), flush=True)
    with open(os.path.join(folder, "choice_M.json"), "w") as f:
        json.dump({"M": M}, f)
    head_lines += m_lines

    def sets(lang):
        return {"pld": ("pld", 0.0, False), "big_pl": big_of(lang), "mix": mix_of(M, lang)}

    pa, pb = os.path.join(folder, "ood.jsonl"), os.path.join(folder, "indomain.jsonl")
    x18.run_phase(model, tok, stop, ood, drafters, sets, pa, "ood", missing, script=True)
    x18.run_phase(model, tok, stop, test, drafters, sets, pb, "in", missing)
    if missing:
        print(f"[{JOB}] time limit reached: not run {missing}", flush=True)
    analyze(pa, pb, M, pl, head_lines, missing)


if __name__ == "__main__":
    main()
