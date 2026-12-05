"""Experiment 22: head-to-head with the published methods closest to ours, same GPU / model / prompts (Qwen3-4B, T4).
Account kaggle-user.

All methods run in one session through the same harness (greedy, 128 new tokens, plain greedy as the timing baseline,
same lossless check), so the comparison is not confounded by hardware or prompts:
  eagle3   the published EAGLE-3 head (AngelSlim/Qwen3-4B_eagle3), its own 32k draft vocabulary, fixed chain (depth 7)
           -- the stock drafter every EAGLE-3 user gets.
  pld      prompt lookup decoding (Saxena 2023; transformers' prompt_lookup semantics, n = 3, 2, 1, up to 7 tokens).
  sam      retrieval-or-model either/or (SAM-Decoding, SuffixDecoding hybrid style) = our exp19 `mix` (M=1) with the
           repaired head.
  unispec  training-free n-gram draft TREE in the style of UniSpec (Do et al.; also Lookahead / ANPD): an
           online n-gram store (1-3 token contexts -> next-token counts) built from the prompt and the reply so far, a
           best-first tree whose node score is the product of normalised n-gram frequencies (confidence scoring), wider
           first level (top-3 children) and a node budget g chosen on dev prompts for this device from {4, 8, 16}
           (device-aware calibration). Our reimplementation of the idea, not their code.
  ours     the exp21 draft tree tree3 (PLD + repaired head + corpus n-gram, verified in one pass).
Trained per-language drafters (AdaSpec, AAAI 2026; Yi et al., EMNLP 2024) are compared in exp16 (retrained /
fully fine-tuned EAGLE-3 heads vs our repair on the same data), not here.

Phases as exp19-21: A = 40 XL-Sum articles per language (no Hinglish), B = 40 Aya test prompts.

Pass/fail rules (fixed before the run). NE = non-English languages in the phase; "all but one" = len(NE) - 1.
  VS EAGLE-3 (IN)        B: ours >= 1.10 x eagle3 in all but one NE language.
  VS EAGLE-3 (OOD)       A: ours >= 1.10 x eagle3 in all but one NE language.
  VS UNISPEC (IN), (OOD) ours > unispec in all but one NE language, each phase.
  VS PLD (IN)            B: ours > pld in all but one NE language.
  VS PLD (OOD)           A: ours >= 0.97 x pld in all but one NE language.
  VS SAM (IN)            B: ours >= sam in all but one NE language.
  ENGLISH                B: ours English >= 0.97 x eagle3 English (repair does not cost English).
  FLOOR                  ours >= 0.97x plain in every language of both phases.
  EXACT                  >= 90% of differing outputs first differ at a near-tie.
Descriptive: per-method speedup table with 95% CI, ours / each baseline with paired CI.

Run:  SPEC_JOB=indic|world SPEC_LANGSET=... SPEC_CONFIG=qwen3-4b SPEC_PREV=<heads folder> python -u code/exp22_compare.py [trial]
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
import exp12_wallclock_ablate as x12  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp19_mix as x19  # noqa: E402
import exp21_tree as x21  # noqa: E402  (also routes tree drafters through run_tree)
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
PREV = x18.PREV
KMAX = x13.KMAX
N_DEV = 1 if TRIAL else int(os.environ.get("SPEC_N_DEV_G", 6))
GS = [4, 8, 16]
VARS = ["eagle3", "pld", "sam", "unispec", "ours"]
BASELINES = ["eagle3", "pld", "sam", "unispec"]
late = x18.late


class NgramTree:
    """UniSpec-style training-free n-gram tree (see module docstring). Budget g nodes, depth <= KMAX, first level top-3."""
    hidden = False
    tree = True

    def __init__(self, g, width0=3, width=2):
        self.g, self.w0, self.w = g, width0, width

    def start(self, seq, P, feats, lang=None):
        self.tab, self.seen = defaultdict(Counter), 0
        self.update(seq)

    def update(self, seq):
        for j in range(max(1, self.seen), len(seq)):
            for n in (1, 2, 3):
                if j - n >= 0:
                    self.tab[tuple(seq[j - n:j])][seq[j]] += 1
        self.seen = len(seq)

    def cands(self, ctx, k):
        for n in (3, 2, 1):
            c = self.tab.get(tuple(ctx[-n:]))
            if c:
                tot = sum(c.values())
                return [(t, cnt / tot) for t, cnt in c.most_common(k)]
        return []

    def propose_tree(self, seq, n, thr):
        self.update(seq)
        heap, chains, used, tick = [], [], 0, 0
        for t, p in self.cands(seq[-3:], self.w0):
            heapq.heappush(heap, (-p, tick, [t]))
            tick += 1
        leaves = {}
        while heap and used < self.g:
            negp, _, path = heapq.heappop(heap)
            used += 1
            leaves[tuple(path)] = True
            leaves.pop(tuple(path[:-1]), None)
            if len(path) < KMAX:
                for t, p in self.cands((seq + path)[-3:], self.w):
                    heapq.heappush(heap, (negp * p, tick, path + [t]))
                    tick += 1
        return [list(k) for k in leaves]

    def commit_tree(self, n, feats, seq, a, path):
        pass


def choose_g(dev_path):
    rows = x13.load_rows(dev_path)
    s = {g: x12.speed(rows, f"g{g}", B=1)[0] for g in GS}
    best = max(s, key=s.get)
    return best, ["DEV choice of the n-gram tree budget g (pooled dev prompts, this GPU): "
                  + "  ".join(f"g={g}: {v:.3f}x" for g, v in s.items()) + f"  -> {best}"]


def analyze(pa, pb, g, pl, head_lines, missing):
    ra, rb = x18.load_merged(pa), x18.load_merged(pb)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp22 ({JOB}): {CONFIG} fp16 on {gpu}; methods eagle3 / pld / sam / unispec (g={g}) / ours (tree3); greedy, "
         f"{e.NEW_TOKENS} new tokens.", *head_lines, f"head settings (ours, sam): {pl}", "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical",
         "", "PHASE A: out of domain (XL-Sum news summarisation)"]
    pairs = [("ours", b) for b in BASELINES]
    L += x18.table(ra, VARS, pairs, "XL-Sum")
    L += ["", "PHASE B: in domain (Aya test prompts)"]
    L += x18.table(rb, VARS, pairs, "Aya")
    L.append("")
    if missing:
        L.append(f"PARTIAL: stopped at the time limit; not run: {missing}. Rules use finished languages only.")
    A, B = x18.speeds(ra, VARS), x18.speeds(rb, VARS)
    na = [l for l in x18.NON_EN if (l, "ours") in A]
    nb = [l for l in x18.NON_EN if (l, "ours") in B]

    def rule(name, langs, ok):
        good = [l for l in langs if ok(l)]
        need = len(langs) - 1
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(langs)}, need {need}) -> "
                 f"{'PASS' if langs and len(good) >= need else 'FAIL'}")

    rule("VS EAGLE-3 (IN) (ours >= 1.10 x eagle3)", nb, lambda l: B[l, "ours"][0] >= 1.10 * B[l, "eagle3"][0])
    rule("VS EAGLE-3 (OOD) (ours >= 1.10 x eagle3)", na, lambda l: A[l, "ours"][0] >= 1.10 * A[l, "eagle3"][0])
    rule("VS UNISPEC (IN) (ours > unispec)", nb, lambda l: B[l, "ours"][0] > B[l, "unispec"][0])
    rule("VS UNISPEC (OOD) (ours > unispec)", na, lambda l: A[l, "ours"][0] > A[l, "unispec"][0])
    rule("VS PLD (IN) (ours > pld)", nb, lambda l: B[l, "ours"][0] > B[l, "pld"][0])
    rule("VS PLD (OOD) (ours >= 0.97 x pld)", na, lambda l: A[l, "ours"][0] >= 0.97 * A[l, "pld"][0])
    rule("VS SAM (IN) (ours >= sam)", nb, lambda l: B[l, "ours"][0] >= B[l, "sam"][0])
    if ("English", "ours") in B:
        f, h = B["English", "ours"][0], B["English", "eagle3"][0]
        L.append(f"ENGLISH (ours {f:.2f}x >= 0.97 x eagle3 {h:.2f}x) -> {'PASS' if f >= 0.97 * h else 'FAIL'}")
    else:
        L.append("ENGLISH: not run -> FAIL")
    fl = [f"{l} {t}" for t, S in (("A", A), ("B", B)) for l in e.LANGS if (l, "ours") in S and S[l, "ours"][0] < 0.97]
    L.append(f"FLOOR: ours < 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in ra + rb for d in r.get("div", {}).values() if d[1] is not None]
    if divs:
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie; median gap "
                 f"{np.median([d[1] for d in divs]):.3f} -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    else:
        L.append("EXACT: every output identical to plain greedy -> PASS")
    for t, rows, S in (("A", ra, A), ("B", rb, B)):
        L.append(f"SUMMARY {t} (speedup over plain): " + "; ".join(
            f"{l} " + " ".join(f"{v} {S[l, v][0]:.2f}" for v in VARS) for l in e.LANGS if (l, "ours") in S))
        gm = {v: float(np.exp(np.mean([np.log(S[l, v][0]) for l in e.LANGS if (l, v) in S]))) for v in VARS}
        L.append(f"GEOMEAN {t} over languages: " + ", ".join(f"{v} {s:.3f}x" for v, s in gm.items()))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(pa), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp22_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    stop = set(x3.end_ids(tok))
    stock = x13.HeadDraft(head, head.lm_head.weight.detach(), base_ids)   # published head, untouched
    v = x18.load_heads(tok, model, c, head, base_ids)                      # our repaired head (merged copy)
    assert v.head is not head, "the repaired head must not overwrite the stock head"
    pl = x19.perlang(json.load(open(os.path.join(PREV, "choices.json"))))
    hd = x13.HeadDraft(v.head, v.W.detach(), v.ids)
    ng = x21.CorpusNgram(os.path.join(PREV, "target_answers.jsonl"))
    drafters = {"eagle3": stock, "pld": x18.PLDDraft(), "sam1_True": x19.MixDraft(hd, 1, True),
                "sam1_False": x19.MixDraft(hd, 1, False), "ours_True": x21.TreeDraft(hd, ng, True),
                "ours_False": x21.TreeDraft(hd, ng, False), **{f"g{g}": NgramTree(g) for g in GS}}
    head_lines = [f"[{JOB}] target {c['target']}, stock head {c['head']}, repaired head from {PREV}"]

    langs = list(e.LANGS)
    if TRIAL:
        langs = ["English", x18.NON_EN[0]]
    allp = e.prompts(x14.DEV_OFFSET + 16)
    test = {l: q[:x14.N_TEST] for l, q in allp.items() if l in langs}
    dev = {l: q[x14.DEV_OFFSET: x14.DEV_OFFSET + N_DEV] for l, q in allp.items() if l in langs}
    ood = x18.ood_prompts(tok, langs, x18.N_OOD)
    print(f"[{JOB}] OOD languages {list(ood)} ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")

    dev_path = os.path.join(folder, "dev_g.jsonl")
    x13.evaluate(model, tok, stop, dev, drafters, {f"g{g}": (f"g{g}", 0.0, False) for g in GS}, dev_path, "dev")
    g, g_lines = choose_g(dev_path)
    print("\n".join(g_lines), flush=True)
    with open(os.path.join(folder, "choice_g.json"), "w") as f:
        json.dump({"g": g}, f)
    head_lines += g_lines

    def sets(lang):
        thr, fb = x19.head_setting(pl, lang)
        return {"eagle3": ("eagle3", 0.0, False), "pld": ("pld", 0.0, False), "sam": (f"sam1_{fb}", thr, False),
                "unispec": (f"g{g}", 0.0, False), "ours": (f"ours_{fb}", thr, False)}

    pa, pb, missing = os.path.join(folder, "ood.jsonl"), os.path.join(folder, "indomain.jsonl"), []
    x18.run_phase(model, tok, stop, ood, drafters, sets, pa, "ood", missing, script=True)
    x18.run_phase(model, tok, stop, test, drafters, sets, pb, "in", missing)
    if missing:
        print(f"[{JOB}] time limit reached: not run {missing}", flush=True)
    analyze(pa, pb, g, pl, head_lines, missing)


if __name__ == "__main__":
    main()
