"""Experiment 32: confirm ours_g (exp31) against Goose-style with separate TR matrices, and extend it to Qwen3-8B,
Llama-3.2-3B and temperature sampling.

Why: in exp31 goose, ours_g and ours_g_nc shared one Token Recycling matrix, and goose scored lower than in exp29
(1.7B Spec-Bench 1.97 vs 2.33, world chat 2.17 vs 2.52) while sssd64 (no matrix) was stable. A shared matrix is
overwritten by the logits of every variant's tree, including rows from rejected branches of other drafters, so
the exp31 margin over goose may be partly an artefact. exp32 gives every variant its own matrix.

MODE=fair    Qwen3-4B / Qwen3-1.7B, indic and world jobs (corpus = exp17/exp16 target answers), greedy.
             Variants: sssd64 (no matrix: anchor across runs), goose (own matrix), goose_sh (matrix shared with
             ours_g and ours_g_nc, the exp31 condition), ours_g (own matrix), ours_g_nc (own matrix). ours_g and
             ours_g_nc read only their own matrix but also write into the shared one.
             Phases: news (XL-Sum 40), chat (Aya 40), indic job also Spec-Bench English (10 per category).
MODE=8b      Qwen3-8B across two T4s, greedy, no corpus. Variants sssd64, goose, ours_g_nc (own matrices).
             Phases: news (20, English + 10 NE as exp30) and Spec-Bench English (10 per category).
MODE=llama   Llama-3.2-3B-Instruct, greedy, no corpus. Variants sssd64, goose, ours_g_nc (own matrices).
             Phases: news (30; indic job English + 10 Indic, world job 10 world languages as exp27), indic job also
             Spec-Bench English.
MODE=sample  Qwen3-4B, temperature 0.7 / top-p 0.8 / top-k 20, exact speculative sampling for point-mass trees (exp27).
             Variants sssd64, ours, goose, ours_g (own matrices). Phases news (30), chat (30); indic and world jobs.

Pass/fail rules (fixed 2026-11-22 before any exp32 run). NE = non-English languages, n = their number.
 fair:
  OURS_G >= GOOSE (news)     ours_g_nc >= 0.98 x goose in >= n-1 NE news languages.
  OURS_G >= GOOSE (chat)     ours_g >= goose in >= n-1 NE chat languages.
  SPEC-BENCH                 geomean ours_g_nc >= goose (strict: a win, not 0.95 as in exp31).
  SHARED MATRIX HURTS GOOSE  diagnostic: geomean goose_sh < 0.97 x goose on Spec-Bench (indic) / news (world).
 8b:
  OURS_G >= GOOSE (news)     ours_g_nc >= 0.98 x goose in >= n-1 of the 10 NE languages.
  SPEC-BENCH                 geomean ours_g_nc >= 0.95 x goose.
 llama:
  OURS_G >= GOOSE (news)     ours_g_nc >= 0.98 x goose in >= n-2 NE languages.
  SPEC-BENCH                 geomean ours_g_nc >= 0.95 x goose (indic job).
 sample:
  OURS_G >= GOOSE (chat)     ours_g >= goose in >= n-1 NE chat languages.
  OURS_G >= GOOSE (news)     ours_g >= 0.98 x goose in >= n-1 NE news languages.
  OURS_G >= OURS (chat)      ours_g >= 0.98 x ours in >= n-1 NE chat languages.
 all:  FLOOR (every variant >= 0.97x plain everywhere); EXACT (greedy modes: >= 90% of differing outputs first
       differ at an fp16 near-tie).
Run: SPEC_MODE=fair|8b|llama|sample SPEC_JOB=indic|world SPEC_LANGSET=... SPEC_CONFIG=qwen3-4b|qwen3-1.7b
     [SPEC_PREV=<exp17 folder>] python -u code/exp32_confirm.py [trial]
"""
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp24_fair as x24  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp26_sweep as x26  # noqa: E402
import exp27_sample_family as x27  # noqa: E402
import exp29_goose as x29  # noqa: E402  (installs run_tree with logit observation)
import exp30_scale as x30  # noqa: E402  (installs the device-aware keep_positions)
import exp31_oursg as x31  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
MODE = os.environ.get("SPEC_MODE", "fair")
CONFIG = {"8b": "qwen3-8b", "llama": "llama3.2-3b", "sample": "qwen3-4b"}.get(MODE, x18.CONFIG)
VARS = {"fair": ["sssd64", "goose", "goose_sh", "ours_g", "ours_g_nc"], "8b": ["sssd64", "goose", "ours_g_nc"],
        "llama": ["sssd64", "goose", "ours_g_nc"], "sample": ["sssd64", "ours", "goose", "ours_g"]}[MODE]


class TeeAdj:
    """Reads (row, tree) from its own matrix; every observation is also written into a second, shared matrix."""

    def __init__(self, own, extra):
        self.own, self.extra = own, extra

    def observe(self, inp, logits):
        self.own.observe(inp, logits)
        self.extra.observe(inp, logits)

    def row(self, t):
        return self.own.row(t)

    def tree(self, root, budget):
        return self.own.tree(root, budget)


class Obs:
    """Model proxy for the sampling loop: every forward's logits are written into the drafter's TR matrix
    (the prompt and every verify pass, as exp29's greedy run_tree_obs)."""

    def __init__(self, model, adj):
        self.model, self.adj = model, adj

    def parameters(self):
        return self.model.parameters()

    def __call__(self, ids, **kw):
        out = self.model(ids, **kw)
        self.adj.observe(ids[0], out.logits[0])
        return out


_rts = x27.run_tree_s


def run_tree_s_obs(model, dr, ids, stop, gen, lang=None):
    adj = getattr(dr, "adj", None)
    return _rts(Obs(model, adj) if adj is not None else model, dr, ids, stop, gen, lang)


x27.run_tree_s = run_tree_s_obs     # x27.evaluate_s looks run_tree_s up at call time


def drafters_for(model, rows):
    vocab, V = x25.Vocab(), model.get_output_embeddings().weight.shape[0]
    A = lambda: x29.Adjacency(V)  # noqa: E731
    if MODE == "fair":
        sh = A()
        return {"sssd64": x25.SSSDBudget(rows, 64), "goose": x29.GooseDraft(A()), "goose_sh": x29.GooseDraft(sh),
                "ours_g": x31.make(rows, vocab, TeeAdj(A(), sh)), "ours_g_nc": x31.make([], vocab, TeeAdj(A(), sh))}
    if MODE == "sample":
        return {"sssd64": x25.SSSDBudget(rows, 64), "ours": x25.Union([x25.WARDraft(rows, 32, vocab), x25.SSSDBudget(rows, 32)]),
                "goose": x29.GooseDraft(A()), "ours_g": x31.make(rows, vocab, A())}
    return {"sssd64": x25.SSSDBudget([], 64), "goose": x29.GooseDraft(A()), "ours_g_nc": x31.make([], vocab, A())}


# ------------------------------------------------------------------------------------------------------------ analysis
def analyze(paths, head_lines, missing):
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    ng = torch.cuda.device_count() if DEVICE == "cuda" else 0
    L = [f"Exp32 {MODE} ({JOB}): {CONFIG} fp16 on {gpu} x {ng}; separate TR matrix per variant; "
         + ("sampling T=0.7 top-p 0.8 top-k 20" if MODE == "sample" else "greedy") + ".", *head_lines, ""]
    S, R = {}, {}
    pairs = [("ours_g", "goose"), ("ours_g_nc", "goose"), ("goose_sh", "goose"), ("ours_g", "ours")]
    pairs = [p for p in pairs if p[0] in VARS and p[1] in VARS]
    for ph, p in paths.items():
        R[ph] = x18.load_merged(p)
        L += [f"PHASE {ph}"] + x18.table(R[ph], VARS, pairs, ph) + [""]
        S[ph] = x18.speeds(R[ph], VARS)

    def s(ph, l, v):
        return S[ph][l, v][0]

    def ne(ph):
        return [l for l in e.LANGS if (l, VARS[-1]) in S.get(ph, {}) and l != "English" and not l.startswith("SB|")]

    def gm(ph, v, ls):
        return float(np.exp(np.mean([np.log(s(ph, l, v)) for l in ls]))) if ls else float("nan")

    def rule(name, ls, ok, slack):
        good = [l for l in ls if ok(l)]
        need = len(ls) - slack
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(ls)}, need {need}) -> "
                 f"{'PASS' if ls and len(good) >= need else 'FAIL'}")

    if missing:
        L.append(f"PARTIAL: not run {missing}")
    g_news = "ours_g" if MODE == "sample" else "ours_g_nc"
    slack = 2 if MODE == "llama" else 1
    if "news" in S:
        thr = 0.98
        rule(f"OURS_G >= GOOSE (news, {g_news} >= {thr} x goose)", ne("news"),
             lambda l: s("news", l, g_news) >= thr * s("news", l, "goose"), slack)
    if "chat" in S:
        rule("OURS_G >= GOOSE (chat)", ne("chat"), lambda l: s("chat", l, "ours_g") >= s("chat", l, "goose"), 1)
        if MODE == "sample":
            rule("OURS_G >= OURS (chat, ours_g >= 0.98 x ours)", ne("chat"),
                 lambda l: s("chat", l, "ours_g") >= 0.98 * s("chat", l, "ours"), 1)
    if "specbench" in S:
        sb = [l for l in e.LANGS if (l, "goose") in S["specbench"]]
        a, b = gm("specbench", "ours_g_nc", sb), gm("specbench", "goose", sb)
        f = 1.0 if MODE == "fair" else 0.95
        L.append(f"SPEC-BENCH: ours_g_nc {a:.3f}x >= {f} x goose {b:.3f}x -> {'PASS' if a >= f * b else 'FAIL'}")
    if MODE == "fair":
        ph = "specbench" if "specbench" in S else "news"
        ls = [l for l in e.LANGS if (l, "goose") in S.get(ph, {})] if ph == "specbench" else ne(ph)
        if ls:
            a, b = gm(ph, "goose_sh", ls), gm(ph, "goose", ls)
            L.append(f"SHARED MATRIX HURTS GOOSE ({ph}, diagnostic): goose_sh {a:.3f}x < 0.97 x goose {b:.3f}x -> "
                     f"{'YES' if a < 0.97 * b else 'NO'}")
    fl = [f"{ph} {l} {v}" for ph in S for (l, v), sp in S[ph].items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    if MODE != "sample":
        divs = [d for rs in R.values() for r in rs for d in r.get("div", {}).values() if d[1] is not None]
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
                 f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    for ph in S:
        ls = ne(ph) or [l for l in e.LANGS if (l, "goose") in S[ph]]
        L.append(f"GEOMEAN {ph}: " + ", ".join(f"{v} {gm(ph, v, [l for l in ls if (l, v) in S[ph]]):.3f}x" for v in VARS))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(next(iter(paths.values()))), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


# ------------------------------------------------------------------------------------------------------------ main
def main():
    folder = os.path.join(e.RES, f"exp32_{MODE}_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    if MODE == "8b":
        tok, model = x30.load_8b()
    elif MODE == "llama":
        tok, model = e.load_target(x27.LLAMA)
    else:
        tok, model = e.load_target(next(x for x in e.CONFIGS if x["name"] == CONFIG))
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    rows = x24.answers(os.path.join(x18.PREV, "target_answers.jsonl")) if MODE in ("fair", "sample") else []
    drafters = drafters_for(model, rows)
    head_lines = [f"[{JOB}] target {CONFIG}; corpus answers per language: {dict(Counter(r['lang'] for r in rows))}; "
                  f"variants {VARS}; budget {x31.BUDGET}"]
    print("\n".join(head_lines), flush=True)
    n_ph = 1 if TRIAL else {"fair": 40, "8b": 20, "llama": 30, "sample": 30}[MODE]
    if MODE == "8b":
        langs = x30.LANGS8
    elif MODE == "llama":
        langs = ["English"] + (x26.INDIC if JOB == "indic" else x26.WORLD)
    else:
        langs = list(e.LANGS)
    if TRIAL:
        langs = langs[:2]
    news = x18.ood_prompts(tok, langs, n_ph)
    chat = {l: q[:n_ph] for l, q in e.prompts(40).items() if l in langs} if MODE in ("fair", "sample") else {}
    sb = {}
    if MODE in ("fair", "8b") or (MODE == "llama" and JOB == "indic"):
        if MODE != "fair" or JOB == "indic":
            try:
                sb = x29.specbench(1 if TRIAL else 10)
            except Exception as ex:  # noqa: BLE001
                print("Spec-Bench download failed:", ex, flush=True)
    e.LANGS = {k: None for k in list(news) + list(chat) + list(sb)}
    print(f"[{MODE}/{JOB}] news {list(news)}, chat {list(chat)}, spec-bench {list(sb)} ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")
    for d in drafters.values():
        for part in getattr(d, "parts", [d]):
            if hasattr(part, "last"):
                part.last = None
    paths, missing = {}, []
    phases = [("news", news), ("chat", chat), ("specbench", sb)]
    if MODE == "sample":
        x27.VARS = VARS
        for ph, P in phases:
            if P:
                paths[ph] = os.path.join(folder, f"{ph}.jsonl")
                x27.evaluate_s(model, tok, stop, P, drafters, paths[ph], ph)
    else:
        sets = lambda lang: {v: (v, 0.0, False) for v in VARS}  # noqa: E731
        for ph, P in phases:
            if P:
                paths[ph] = os.path.join(folder, f"{ph}.jsonl")
                x18.run_phase(model, tok, stop, P, drafters, sets, paths[ph], ph, missing)
    analyze({k: p for k, p in paths.items() if os.path.exists(p)}, head_lines, missing)


if __name__ == "__main__":
    main()
