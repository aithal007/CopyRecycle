"""Experiment 28: cross-language store sharing between related languages (account kaggle-user, Qwen3-4B).

Hindi and Marathi share the Devanagari script and much vocabulary. Does a retrieval store built from one language's
answers help drafting in the other (no data in the target language at all), and does adding it to the language's own
store help further? Drafter = exp25 `ours` (word-aligned + SSSD-style token retrieval, one tree), greedy.
Variants (store contents; all also use the prompt, the reply and previous replies):
  own        the language's own corpus (exp17 target answers, 400)
  own+other  own + the other language's corpus
  other      only the other language's corpus
  none       no corpus
Phase: chat (40 Aya test prompts) for Hindi and Marathi; also Bengali with Hindi as "other" (different script: control).

Pass/fail rules (fixed 2026-11-21 before the run):
  OTHER HELPS (Devanagari)   other > none in Hindi and in Marathi.
  SHARING ADDS               own+other >= 1.02 x own in at least one of Hindi, Marathi.
  SCRIPT CONTROL             Bengali: other (Hindi corpus) <= 1.02 x none (a different script should not help).
  FLOOR, EXACT               as before.

Run:  SPEC_JOB=indic SPEC_LANGSET=indic SPEC_CONFIG=qwen3-4b SPEC_PREV=<exp17_indic folder> python -u code/exp28_share.py [trial]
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
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402
import exp24_fair as x24  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
PREV = x18.PREV
OTHER = {"Hindi": "Marathi", "Marathi": "Hindi", "Bengali": "Hindi"}
VARS = ["own", "own+other", "other", "none"]


def relabel(rows, src, dst):
    return [{"lang": dst, "answer_ids": r["answer_ids"]} for r in rows if r["lang"] == src]


def stores(rows):
    out = {v: [] for v in VARS}
    for l, o in OTHER.items():
        out["own"] += relabel(rows, l, l)
        out["own+other"] += relabel(rows, l, l) + relabel(rows, o, l)
        out["other"] += relabel(rows, o, l)
    return out


def ours(rows, vocab):
    return x25.Union([x25.WARDraft(rows, 32, vocab), x25.SSSDBudget(rows, 32)])


def analyze(path, head_lines):
    rows = x18.load_merged(path)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp28: {CONFIG} fp16 on {gpu}; cross-language store sharing, drafter = exp25 ours; greedy.", *head_lines, "",
         "PHASE chat"] + x18.table(rows, VARS, [("own+other", "own"), ("other", "none")], "Aya") + [""]
    S = x18.speeds(rows, VARS)
    s = lambda l, v: S[l, v][0]  # noqa: E731
    dv = [l for l in ("Hindi", "Marathi") if (l, "own") in S]
    ok = all(s(l, "other") > s(l, "none") for l in dv)
    L.append(f"OTHER HELPS (Devanagari): " + ", ".join(f"{l} other {s(l, 'other'):.2f} vs none {s(l, 'none'):.2f}" for l in dv)
             + f" -> {'PASS' if dv and ok else 'FAIL'}")
    add = [l for l in dv if s(l, "own+other") >= 1.02 * s(l, "own")]
    L.append(f"SHARING ADDS: own+other >= 1.02 x own in {add or 'none'} -> {'PASS' if add else 'FAIL'}")
    if ("Bengali", "own") in S:
        L.append(f"SCRIPT CONTROL (Bengali other {s('Bengali', 'other'):.2f} <= 1.02 x none {s('Bengali', 'none'):.2f}) -> "
                 f"{'PASS' if s('Bengali', 'other') <= 1.02 * s('Bengali', 'none') else 'FAIL'}")
    fl = [f"{l} {v}" for (l, v), sp in S.items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in rows for d in r.get("div", {}).values() if d[1] is not None]
    tie = [d for d in divs if d[1] < 0.1 and d[2]]
    L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs at near-ties -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(path), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, "exp28" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    rows = x24.answers(os.path.join(PREV, "target_answers.jsonl"))
    st = stores(rows)
    vocab = x25.Vocab()
    drafters = {v: ours(st[v], vocab) for v in VARS}
    head_lines = [f"store answers per variant: { {v: len(r) for v, r in st.items()} }"]
    langs = list(OTHER) if not TRIAL else ["Hindi"]
    allp = e.prompts(40)
    test = {l: allp[l][:1 if TRIAL else x14.N_TEST] for l in langs}
    e.LANGS = {l: None for l in langs}
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")
        for part in d.parts:
            part.last = None
    print(f"prompts ready ({time.time() - t0:.0f}s)", flush=True)
    path, missing = os.path.join(folder, "indomain.jsonl"), []
    x18.run_phase(model, tok, stop, test, drafters, lambda l: {v: (v, 0.0, False) for v in VARS}, path, "in", missing)
    analyze(path, head_lines)


if __name__ == "__main__":
    main()
