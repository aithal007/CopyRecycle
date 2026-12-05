"""Experiment 33: the OFFICIAL Goose code (github.com/2kinto/GOOSE_Speculative_Decoding, commit c5c8bb3, COLM 2026,
MIT) against ours_g, in the same session, on the same prompts, timed against the same plain greedy decoding.

Why: exp29-exp32 compared ours_g with our own Goose-style reimplementation, which is simpler than the released code
(official: bigram + unigram adjacency table, top-10 with probability scores and a 0.01 cut-off, 60-node budget that
grows to 100 on confident matches, spine share 15/30/50% from the spine acceptance EMA, context match over 5/4/3-gram
contexts up to 20 tokens, adjacency seeded from the prompt's prefill logits).

Official variants (called through goose.decode, default GooseConfig = the authors' configuration):
  goose_off       fresh draft sources per request (the released default).
  goose_off_keep  the adjacency table is kept across requests (as our TR matrix is); spine source fresh.
Ours (exp31/exp32 definitions, own TR matrix each): goose (our Goose-style), ours_g (corpus), ours_g_nc (no corpus).
Timing: x13.time_one around the whole call (goose.decode includes its own setup, as the authors intend).

MODE=qwen   SPEC_CONFIG=qwen3-4b|qwen3-1.7b; indic and world jobs; news (40), chat (40), indic job Spec-Bench English.
            Variants goose_off, goose_off_keep, goose, ours_g, ours_g_nc.
MODE=llama  Llama-3.2-3B-Instruct, no corpus; news (30; English + 10 Indic / 10 world), indic job Spec-Bench.
            Variants goose_off, goose_off_keep, ours_g_nc.
MODE=8b     Qwen3-8B across two T4s, no corpus; news (20, English + 10 NE as exp30) + Spec-Bench.
            Variants goose_off, goose_off_keep, ours_g_nc.

Pass/fail rules (fixed 2026-11-22 before any exp33 run). best_off = the faster of goose_off / goose_off_keep in
that cell (a stricter bar than either alone). NE = non-English languages, n = their number.
  OURS_G >= OFFICIAL GOOSE (news)  ours_g_nc >= 0.98 x best_off in >= n-1 NE news languages (llama: n-2).
  OURS_G >= OFFICIAL GOOSE (chat)  qwen only: ours_g >= best_off in >= n-1 NE chat languages.
  SPEC-BENCH                       geomean ours_g_nc >= 0.95 x geomean best_off (English; Goose's home ground).
  OFFICIAL EXACT                   goose_off outputs pass the same near-tie rule (validity of the official run here).
  REIMPL GAP (qwen, diagnostic)    geomean goose / goose_off per phase, reported; FAITHFUL if within 0.90-1.10.
  FLOOR, EXACT                     as before (FLOOR over all variants; EXACT over ours).
Run: SPEC_MODE=qwen|llama|8b SPEC_JOB=indic|world SPEC_LANGSET=... SPEC_CONFIG=... [SPEC_PREV=<exp17 folder>]
     python -u code/exp33_official_goose.py [trial]
"""
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("GOOSE_PATH"):
    sys.path.insert(0, os.environ["GOOSE_PATH"])
import goose  # noqa: E402  (official package)
from goose.adjacency import AdjacencyTable  # noqa: E402

import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp21_tree as x21  # noqa: E402  (installs x13.run = run_any)
import exp23_fertility_tree as x23  # noqa: E402
import exp24_fair as x24  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp26_sweep as x26  # noqa: E402
import exp27_sample_family as x27  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp30_scale as x30  # noqa: E402
import exp31_oursg as x31  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
MODE = os.environ.get("SPEC_MODE", "qwen")
CONFIG = {"8b": "qwen3-8b", "llama": "llama3.2-3b"}.get(MODE, x18.CONFIG)
VARS = (["goose_off", "goose_off_keep", "goose", "ours_g", "ours_g_nc"] if MODE == "qwen"
        else ["goose_off", "goose_off_keep", "ours_g_nc"])
OFF = ("goose_off", "goose_off_keep")


class OfficialGoose:
    """Calls the released goose.decode for a whole request. keep=True passes one AdjacencyTable for every request."""
    tree, hidden = False, False

    def __init__(self, tok, model, keep=False):
        self.tok, self.cfg = tok, goose.GooseConfig()
        self.table = None
        if keep:
            dev = model.get_input_embeddings().weight.device
            self.table = AdjacencyTable(model.config.vocab_size, self.cfg.adjacency_top_k, dev)

    def run_full(self, model, ids, stop):
        out, st = goose.decode(model, self.tok, ids, max_new_tokens=e.NEW_TOKENS, eos_token_id=sorted(stop),
                               config=self.cfg, branch_source=self.table)
        resp = out[0, ids.shape[1]:].tolist()
        cycles = max(1, st.forward_calls - 1)
        a = max(0.0, (len(resp) - 1) / cycles - 1)
        return resp, [(st.draft_nodes / cycles, a)] * cycles


_run = x13.run


def run_off(model, dr, ids, stop, thr, fallback=True, lang=None):
    if hasattr(dr, "run_full"):
        return dr.run_full(model, ids, stop)
    return _run(model, dr, ids, stop, thr, fallback, lang)


x13.run = run_off      # x13.time_one calls x13.run at call time


def drafters_for(tok, model, rows):
    vocab, V = x25.Vocab(), model.get_output_embeddings().weight.shape[0]
    d = {"goose_off": OfficialGoose(tok, model), "goose_off_keep": OfficialGoose(tok, model, keep=True)}
    if MODE == "qwen":
        d["goose"] = x29.GooseDraft(x29.Adjacency(V))
        d["ours_g"] = x31.make(rows, vocab, x29.Adjacency(V))
    d["ours_g_nc"] = x31.make([], vocab, x29.Adjacency(V))
    return d


# ------------------------------------------------------------------------------------------------------------ analysis
def analyze(paths, head_lines, missing):
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    ng = torch.cuda.device_count() if DEVICE == "cuda" else 0
    L = [f"Exp33 {MODE} ({JOB}): {CONFIG} fp16 on {gpu} x {ng}; official Goose (c5c8bb3, default GooseConfig) vs ours; "
         f"greedy, {e.NEW_TOKENS} new tokens.", *head_lines, ""]
    S, R = {}, {}
    pairs = [("ours_g_nc", "goose_off"), ("ours_g_nc", "goose_off_keep"), ("ours_g", "goose_off"), ("goose", "goose_off")]
    pairs = [p for p in pairs if p[0] in VARS]
    for ph, p in paths.items():
        R[ph] = x18.load_merged(p)
        L += [f"PHASE {ph}"] + x18.table(R[ph], VARS, pairs, ph) + [""]
        S[ph] = x18.speeds(R[ph], VARS)

    def s(ph, l, v):
        return S[ph][l, v][0]

    def best(ph, l):
        return max(s(ph, l, v) for v in OFF)

    def ne(ph):
        return [l for l in e.LANGS if (l, VARS[-1]) in S.get(ph, {}) and l != "English" and not l.startswith("SB|")]

    def gm(xs):
        return float(np.exp(np.mean(np.log(xs)))) if len(xs) else float("nan")

    def rule(name, ls, ok, slack):
        good = [l for l in ls if ok(l)]
        need = len(ls) - slack
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(ls)}, need {need}) -> "
                 f"{'PASS' if ls and len(good) >= need else 'FAIL'}")

    if missing:
        L.append(f"PARTIAL: not run {missing}")
    if "news" in S:
        rule("OURS_G >= OFFICIAL GOOSE (news, ours_g_nc >= 0.98 x best_off)", ne("news"),
             lambda l: s("news", l, "ours_g_nc") >= 0.98 * best("news", l), 2 if MODE == "llama" else 1)
    if "chat" in S:
        rule("OURS_G >= OFFICIAL GOOSE (chat, ours_g >= best_off)", ne("chat"),
             lambda l: s("chat", l, "ours_g") >= best("chat", l), 1)
    if "specbench" in S:
        sb = [l for l in e.LANGS if (l, "goose_off") in S["specbench"]]
        a, b = gm([s("specbench", l, "ours_g_nc") for l in sb]), gm([best("specbench", l) for l in sb])
        L.append(f"SPEC-BENCH: ours_g_nc {a:.3f}x >= 0.95 x best_off {b:.3f}x -> {'PASS' if a >= 0.95 * b else 'FAIL'}")
    divs = {v: [] for v in VARS}
    for rs in R.values():
        for r in rs:
            for v, d in r.get("div", {}).items():
                if d[1] is not None:
                    divs[v].append(d)
    near = lambda ds: [d for d in ds if d[1] < 0.1 and d[2]]  # noqa: E731
    od = divs["goose_off"]
    L.append(f"OFFICIAL EXACT: {len(near(od))}/{len(od)} goose_off differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(near(od)) >= 0.9 * len(od) else 'FAIL'}")
    if MODE == "qwen":
        for ph in S:
            ls = ne(ph) or [l for l in e.LANGS if (l, "goose") in S[ph]]
            r = gm([s(ph, l, "goose") / s(ph, l, "goose_off") for l in ls])
            L.append(f"REIMPL GAP ({ph}, diagnostic): geomean goose / goose_off {r:.3f} -> "
                     f"{'FAITHFUL' if 0.9 <= r <= 1.1 else 'NOT FAITHFUL'}")
    fl = [f"{ph} {l} {v}" for ph in S for (l, v), sp in S[ph].items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    ours = [d for v in VARS if v not in OFF for d in divs[v]]
    L.append(f"EXACT (ours): {len(near(ours))}/{len(ours)} differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(near(ours)) >= 0.9 * len(ours) else 'FAIL'}")
    for ph in S:
        ls = ne(ph) or [l for l in e.LANGS if (l, "goose_off") in S[ph]]
        L.append(f"GEOMEAN {ph}: " + ", ".join(f"{v} {gm([s(ph, l, v) for l in ls if (l, v) in S[ph]]):.3f}x" for v in VARS)
                 + f", best_off {gm([best(ph, l) for l in ls]):.3f}x")
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(next(iter(paths.values()))), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


# ------------------------------------------------------------------------------------------------------------ main
def main():
    folder = os.path.join(e.RES, f"exp33_{MODE}_{JOB}" + ("_trial" if TRIAL else ""))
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
    print("attention implementation:", getattr(model.config, "_attn_implementation", None), flush=True)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    rows = x24.answers(os.path.join(x18.PREV, "target_answers.jsonl")) if MODE == "qwen" else []
    drafters = drafters_for(tok, model, rows)
    head_lines = [f"[{JOB}] target {CONFIG}; corpus answers per language: {dict(Counter(r['lang'] for r in rows))}; "
                  f"variants {VARS}; ours budget {x31.BUDGET}; official GooseConfig {goose.GooseConfig()}"]
    print("\n".join(head_lines), flush=True)
    n_ph = 1 if TRIAL else {"qwen": 40, "8b": 20, "llama": 30}[MODE]
    if MODE == "8b":
        langs = x30.LANGS8
    elif MODE == "llama":
        langs = ["English"] + (x26.INDIC if JOB == "indic" else x26.WORLD)
    else:
        langs = list(e.LANGS)
    if TRIAL:
        langs = langs[:2]
    news = x18.ood_prompts(tok, langs, n_ph)
    chat = {l: q[:n_ph] for l, q in e.prompts(40).items() if l in langs} if MODE == "qwen" else {}
    sb = {}
    if JOB == "indic":
        try:
            sb = x29.specbench(1 if TRIAL else 10)
        except Exception as ex:  # noqa: BLE001
            print("Spec-Bench download failed:", ex, flush=True)
    e.LANGS = {k: None for k in list(news) + list(chat) + list(sb)}
    print(f"[{MODE}/{JOB}] news {list(news)}, chat {list(chat)}, spec-bench {list(sb)} ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    ref = w.plain(model, warm, stop)
    for v, d in drafters.items():
        resp, _ = x13.run(model, d, warm, stop, 0.0, False, "English")
        print(f"warm-up {v}: identical to plain {resp == ref}", flush=True)
    for d in drafters.values():
        for part in getattr(d, "parts", [d]):
            if hasattr(part, "last"):
                part.last = None
    sets = lambda lang: {v: (v, 0.0, False) for v in VARS}  # noqa: E731
    paths, missing = {}, []
    for ph, P in [("news", news), ("chat", chat), ("specbench", sb)]:
        if P:
            paths[ph] = os.path.join(folder, f"{ph}.jsonl")
            x18.run_phase(model, tok, stop, P, drafters, sets, paths[ph], ph, missing)
    analyze({k: p for k, p in paths.items() if os.path.exists(p)}, head_lines, missing)


if __name__ == "__main__":
    main()
