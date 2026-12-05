"""Experiment 26: the fertility sweep with real models (account kaggle-user, Qwen3-4B and Qwen3-1.7B).

A factorial test of the fertility mechanism with real wall-clock timings (A1-A6 were mostly replays or 10 languages):
  drafter type (neural: the stock EAGLE-3 head; copy/retrieval: PLD, SSSD-style budget 64, ours = WAR + SSSD-style)
  x tokenizer fertility (21 XL-Sum languages, Qwen3 tokens per word ~1.3 to ~12)
  x copy density (news summarisation = copy-rich; English -> X translation = copy-poor)
  x script (5 Indic languages, the same news rendered in Latin script with the summary asked in romanized form).
No corpus and no trained/repaired drafter is used (training-free retrieval over the prompt, the reply and previous
replies; the stock published head), so any language can be added.

Jobs (one per GPU): indic = English + 10 Indic languages + 5 romanized; world = English + 10 other languages.
Phases: A news (30 XL-Sum test articles per language, first 300 tokens); T translation (20 English XL-Sum articles,
first 120 tokens, "translate into X"); R romanized news (indic job: Hindi, Marathi, Bengali, Tamil, Telugu).
Per-word metrics from the plain output: tokens per word (fertility of the actual output), target calls per word.

Pass/fail rules (fixed 2026-11-21 before any exp26 run). Computed per model by `code/analysis_exp26.py` over both
jobs; F = output tokens per word in the news phase; space-delimited languages only (Thai, Japanese excluded).
  COPY REFUND (news)        Spearman(F, PLD speedup) >= 0.6.
  NO NEURAL REFUND (news)   Spearman(F, stock EAGLE-3 speedup) <= 0.2.
  COPY-POOR CONTROL         PLD speedup on translation < on news in >= 80% of the non-English languages.
  REAL SCRIPT SWAP          native-script news speedup > romanized news speedup for PLD in >= 4 of 5 languages,
                            and for ours in >= 4 of 5.
  OURS >= EQUAL BUDGET      ours >= sssd64 (news) in all but two non-English languages.
  FLOOR (retrieval only)    pld, sssd64, ours >= 0.97x plain in every language and phase.
  EXACT                     >= 90% of differing outputs first differ at a near-tie.
Descriptive: per-word target calls (plain vs each drafter) = the size of the refund per language.

Run:  SPEC_JOB=indic|world SPEC_CONFIG=qwen3-4b|qwen3-1.7b python -u code/exp26_sweep.py [trial]
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp21_tree as x21  # noqa: E402  (routes tree drafters through run_tree)
import exp23_fertility_tree as x23  # noqa: E402
import exp25_war as x25  # noqa: E402  (patches x13.evaluate: word counts of plain replies)
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
VARS = ["eagle3", "pld", "sssd64", "ours"]
INDIC = ["Hindi", "Marathi", "Bengali", "Tamil", "Telugu", "Gujarati", "Punjabi", "Nepali", "Urdu", "Sinhala"]
WORLD = ["Russian", "Arabic", "Korean", "Vietnamese", "Turkish", "Swahili", "Ukrainian", "Amharic", "Thai", "Japanese"]
ROMAN = ["Hindi", "Marathi", "Bengali", "Tamil", "Telugu"]
XLSUM_EXTRA = {"Gujarati": "gujarati", "Punjabi": "punjabi", "Nepali": "nepali", "Urdu": "urdu", "Sinhala": "sinhala",
               "Turkish": "turkish", "Swahili": "swahili", "Ukrainian": "ukrainian", "Amharic": "amharic"}
N_NEWS = 1 if TRIAL else int(os.environ.get("SPEC_N_NEWS", 30))
N_TRANS = 1 if TRIAL else int(os.environ.get("SPEC_N_TRANS", 20))
x18.XLSUM.update(XLSUM_EXTRA)
late = x18.late


def latin(s):
    from unidecode import unidecode
    return unidecode(s)


def translation_prompts(tok, langs, n):
    arts = x18.xlsum_articles("English", 200 + n)[200:]          # disjoint from the English news prompts
    cut = [tok.decode(tok(a, add_special_tokens=False).input_ids[:120], skip_special_tokens=True) for a in arts]
    return {f"{l}|tr": [f"Translate the following English text into {l}.\n\n{c}" for c in cut] for l in langs}


def roman_prompts(tok, langs, n):
    out = {}
    for l in langs:
        arts = x18.xlsum_articles(l, n)
        cut = [tok.decode(tok(a, add_special_tokens=False).input_ids[:300], skip_special_tokens=True) for a in arts]
        out[f"{l}|rom"] = [f"Summarize the following news article in two or three sentences. Write the summary in {l} "
                           f"using the Latin alphabet (romanized {l}), not the native script.\n\n{latin(c)}" for c in cut]
    return out


def analyze(paths, head_lines, missing):
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp26 ({JOB}): {CONFIG} fp16 on {gpu}; drafters {VARS}; greedy, {e.NEW_TOKENS} new tokens.", *head_lines, ""]
    for tag, p in paths.items():
        rows = x18.load_merged(p)
        L += [f"PHASE {tag}"] + x18.table(rows, VARS, [("ours", "sssd64"), ("pld", "eagle3")], tag) + [""]
        W = {}
        wp = p.replace(".jsonl", "_words.jsonl")
        if os.path.exists(wp):
            for r in map(json.loads, open(wp, encoding="utf-8")):
                W[r["lang"], r["i"]] = r
        S = x18.speeds(rows, VARS)
        for lang in e.LANGS:
            rs = [r for r in rows if r["lang"] == lang and (lang, r["i"]) in W]
            if not rs:
                continue
            words = sum(W[lang, r["i"]]["words"] for r in rs)
            toks = sum(W[lang, r["i"]]["tokens"] for r in rs)
            calls = {v: sum(len(r["rounds"][v]) for r in rs) / words for v in VARS}
            L.append(f"  PER WORD {tag} {lang}: tokens/word {toks / words:.2f}, target calls/word plain {toks / words:.2f} "
                     + " ".join(f"{v} {c:.2f}" for v, c in calls.items()) + " | speedup "
                     + " ".join(f"{v} {S[lang, v][0]:.2f}" for v in VARS if (lang, v) in S))
        L.append("")
    if missing:
        L.append(f"PARTIAL: stopped at the time limit; not run: {missing}.")
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(next(iter(paths.values()))), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp26_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    vocab = x25.Vocab()
    drafters = {"eagle3": x13.HeadDraft(head, head.lm_head.weight.detach(), base_ids), "pld": x18.PLDDraft(),
                "sssd64": x25.SSSDBudget([], 64), "ours": x25.Union([x25.WARDraft([], 32, vocab), x25.SSSDBudget([], 32)])}
    head_lines = [f"[{JOB}] target {c['target']}, stock head {c['head']} (published, untouched); retrieval drafters use "
                  "no corpus (prompt, reply and previous replies of the language only)"]

    langs = ["English"] + (INDIC if JOB == "indic" else WORLD)
    if TRIAL:
        langs = ["English", langs[1]]
    news = x18.ood_prompts(tok, langs, N_NEWS)
    trans = translation_prompts(tok, [l for l in langs if l != "English"], N_TRANS)
    rom = roman_prompts(tok, [l for l in ROMAN if l in langs], N_NEWS) if JOB == "indic" else {}
    e.LANGS = {k: None for k in list(news) + list(trans) + list(rom)}
    print(f"[{JOB}] news {list(news)}, translation {len(trans)}, romanized {list(rom)} ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")
    for d in drafters.values():
        for part in getattr(d, "parts", [d]):
            if hasattr(part, "last"):
                part.last = None

    sets = lambda lang: {"eagle3": ("eagle3", 0.0, False), "pld": ("pld", 0.0, False),  # noqa: E731
                         "sssd64": ("sssd64", 0.0, False), "ours": ("ours", 0.0, False)}
    paths, missing = {"news": os.path.join(folder, "news.jsonl"), "translation": os.path.join(folder, "translation.jsonl"),
                      "romanized": os.path.join(folder, "romanized.jsonl")}, []
    x18.run_phase(model, tok, stop, news, drafters, sets, paths["news"], "news", missing)
    x18.run_phase(model, tok, stop, trans, drafters, sets, paths["translation"], "tr", missing)
    if rom:
        x18.run_phase(model, tok, stop, rom, drafters, sets, paths["romanized"], "rom", missing)
    analyze({k: p for k, p in paths.items() if os.path.exists(p)}, head_lines, missing)


if __name__ == "__main__":
    main()
