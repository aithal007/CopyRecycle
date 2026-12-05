"""Experiment 17: does the method transfer to a second, larger target? The exp14 recipe on Qwen3-4B.

Everything so far is on Qwen3-1.7B. Here the same pipeline runs on Qwen3-4B with its published EAGLE-3 head
(AngelSlim/Qwen3-4B_eagle3), one job per language set as before:
  - Diagnosis: is the published 4B head also slower than plain decoding outside English (fixed chain, as in exp1/exp4)?
  - Repair: published rows frozen + new rows (chosen from the 4B target's own answers) + LoRA rank 16 on the body (merged),
    training-time test depth 3, soft distillation on greedy 4B answers, 2 epochs; per-language gate chosen on dev.
Nothing is tuned for 4B: every hyperparameter is exp14's. Only the training size is smaller (SPEC_N_TRAIN=400 prompts
per language instead of 600) so the run fits one 12-hour Kaggle session with a 4B target; prompts are the first 400
of exp14's training positions (56-455), same test (0-39) and dev (40-55) prompts as exp12-exp16.

Test variants (40 prompts per language; plain greedy 4B is the timing baseline):
  base_fx   published 4B head, fixed chain of 7 (the diagnosis setting)
  base_ad   published 4B head, gate + fallback, one global threshold chosen on dev
  ngram_ad  bigram drafter (tables from the 4B training answers), thr 0.4 (exp13/14 choice)
  big_fx    repaired 4B head, fixed chain of 7
  big_pl    repaired 4B head, per-language setting chosen on dev (fixed chain or thr in {0,.2,.4,.6,.8} with fallback)

Pass/fail rules (fixed before the run). NE = the 6 non-English languages of the job.
  DIAGNOSIS  base_fx < 1.0x in >= 4 of 6 NE languages.                       (the problem exists on 4B too)
  REPAIR     big_pl >= 1.10 x base_ad in >= 5 of 6 NE languages.             (the repair helps beyond gating alone)
  ABOVE 1    big_pl 95% lower bound > 1.0x in >= 5 of 6 NE languages.
  FLOOR      big_pl >= 0.97x in every language.
  ENGLISH    big_pl >= 0.97 x base_ad in English.
  VS NGRAM   big_pl > ngram_ad in >= 5 of 6 NE languages.
  EXACT      >= 90% of differing outputs first differ at a near-tie.
Ratios are reported with paired prompt-level 95% bootstrap intervals.

Run:  SPEC_JOB=indic|world SPEC_CONFIG=qwen3-4b python -u code/exp17_qwen3_4b.py [trial]
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp10_train_time_test as x10  # noqa: E402
import exp12_wallclock_ablate as x12  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x10.TRIAL
CONFIG = os.environ.get("SPEC_CONFIG", "qwen3-4b")
NGRAM_THR = 0.4
DEADLINE = float(os.environ.get("SPEC_DEADLINE", 0))  # absolute time (s); 0 = none. Stop between languages after it.


def late():
    return DEADLINE > 0 and time.time() > DEADLINE

THRS = x14.THRS
VARIANTS = ["base_fx", "base_ad", "ngram_ad", "big_fx", "big_pl"]
NON_EN = [l for l in e.LANGS if l != "English"]


def choose(dev_path):
    rows = x13.load_rows(dev_path)
    langs = [l for l in e.LANGS if any(r["lang"] == l for r in rows)]
    sp = {(l, v): x12.speed([r for r in rows if r["lang"] == l], v, B=1)[0]
          for l in langs for v in rows[0]["time"] if v != "plain"}
    L = ["DEV choice (pooled speedup over plain on dev prompts):"]
    g = {t: float(np.mean([np.log(sp[l, f"base@{t}"]) for l in langs])) for t in THRS}
    base_thr = max(g, key=g.get)
    L.append("   base_ad global: " + "  ".join(f"thr {t}: {np.exp(s):.3f}x" for t, s in g.items()) + f"  -> {base_thr}")
    pl = {}
    for l in langs:
        cand = {"fx": sp[l, "big@fx"], **{t: sp[l, f"big@{t}"] for t in THRS}}
        pl[l] = max(cand, key=cand.get)
        L.append(f"   {l:<10} big: " + " ".join(f"{k}:{v:.2f}" for k, v in cand.items()) + f" -> {pl[l]}")
    return {"base": base_thr, "perlang": pl}, L


def analyze(path, ch, head_lines, cname, missing=()):
    rows = x13.load_rows(path)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp17 ({JOB}): {cname} fp16 on {gpu}, max chain {x13.KMAX}, greedy, {e.NEW_TOKENS} new tokens.",
         *head_lines, "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical", ""]
    S = {}
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        L.append(f"{lang} ({len(rs)} prompts)  base_ad thr {ch['base']}, big_pl {ch['perlang'].get(lang)}")
        for v in VARIANTS:
            S[lang, v] = x12.speed(rs, v)
            rd = [q for r in rs for q in r["rounds"][v]]
            L.append(f"   {v:<9} {S[lang, v][0]:.2f}x [{S[lang, v][1]:.2f}, {S[lang, v][2]:.2f}]   tau {np.mean([a + 1 for _, a in rd]):.2f}"
                     f"   drafts {np.mean([k for k, _ in rd]):.2f}   plain {np.mean([k == 0 for k, _ in rd]):.0%}"
                     f"   identical {np.mean([r['same'][v] for r in rs]):.0%}")
        for a, b in (("big_pl", "base_ad"), ("big_pl", "ngram_ad")):
            q = x14.ratio_ci(rs, a, b)
            L.append(f"   ratio {a}/{b}: {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]")
    L.append("")
    if missing:
        L.append(f"PARTIAL: stopped at the time limit; test not run for {list(missing)}. The rules below use finished languages only.")
    langs = [l for l in e.LANGS if (l, "big_pl") in S]
    sp = lambda l, v: S[l, v][0]  # noqa: E731
    ne = [l for l in NON_EN if l in langs]
    n4, n5 = min(4, len(ne)), min(5, len(ne))
    slow = [l for l in ne if sp(l, "base_fx") < 1.0]
    L.append(f"DIAGNOSIS: base_fx < 1.0x in {slow or 'none'} (need {n4} of {len(ne)}) -> {'PASS' if len(slow) >= n4 else 'FAIL'}")
    rep = [l for l in ne if sp(l, "big_pl") >= 1.10 * sp(l, "base_ad")]
    L.append(f"REPAIR: big_pl >= 1.10 x base_ad in {rep or 'none'} (need {n5} of {len(ne)}) -> {'PASS' if len(rep) >= n5 else 'FAIL'}")
    up = [l for l in ne if S[l, "big_pl"][1] > 1.0]
    L.append(f"ABOVE 1: big_pl lower bound > 1.0x in {up or 'none'} (need {n5} of {len(ne)}) -> {'PASS' if len(up) >= n5 else 'FAIL'}")
    fl = [l for l in langs if sp(l, "big_pl") < 0.97]
    L.append(f"FLOOR: big_pl < 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    if "English" in langs:
        r = sp("English", "big_pl") / sp("English", "base_ad")
        L.append(f"ENGLISH: big_pl / base_ad = {r:.3f} (need >= 0.97) -> {'PASS' if r >= 0.97 else 'FAIL'}")
    beat = [l for l in ne if sp(l, "big_pl") > sp(l, "ngram_ad")]
    L.append(f"VS NGRAM: big_pl > ngram_ad in {beat or 'none'} (need {n5} of {len(ne)}) -> {'PASS' if len(beat) >= n5 else 'FAIL'}")
    divs = [d for r in rows for d in r.get("div", {}).values() if d[1] is not None]
    if divs:
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie; median gap "
                 f"{np.median([d[1] for d in divs]):.3f} -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    else:
        L.append("EXACT: every output identical to plain greedy -> PASS")
    text = "\n".join(L)
    print(text)
    with open(path.replace(".jsonl", "_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp17_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    stop = set(x3.end_ids(tok))

    test, dev, train_p, src = x14.layout()
    info = [f"[{JOB}] target {c['target']}, head {c['head']}",
            f"[{JOB}] training prompts per language (source counts): {src}"]
    print("\n".join(info), flush=True)
    flat = [(l, i, u, None) for l, ps in train_p.items() for i, u in enumerate(ps)]
    recs = x10.generate_target_answers(tok, model, flat, folder)
    print(f"[{JOB}] target answers ready ({time.time() - t0:.0f}s)", flush=True)
    pairs = {l: [(u, tok.decode(recs[(l, i)]["answer_ids"], skip_special_tokens=True)) for i, u in enumerate(ps)]
             for l, ps in train_p.items()}
    ids_new = x3.choose_vocabs(tok, pairs, head)["union_frozen"].to(DEVICE)
    info.append(f"[{JOB}] repaired head: {len(ids_new)} rows ({len(ids_new) - len(base_ids)} new), chosen from target answers")
    print(info[-1], flush=True)
    x12.SPEC.clear()
    x12.SPEC["lora"] = (True, True, None)
    v = x12.train(tok, model, head, c["head"], pairs, recs, ids_new, base_ids, folder)["lora"]
    print(f"[{JOB}] LoRA merged (max change {x12.merge_lora(v.head):.2e}) ({time.time() - t0:.0f}s)", flush=True)
    for p in v.head.parameters():
        p.requires_grad_(False)

    if late():
        print(f"[{JOB}] time limit reached after training; head saved in {folder}, no evaluation", flush=True)
        return
    tables = x13.bigram_tables(os.path.join(folder, "target_answers.jsonl"))
    drafters = {"base": x13.HeadDraft(head, head.lm_head.weight.detach(), base_ids), "ngram": x13.NgramDraft(tables),
                "big": x13.HeadDraft(v.head, v.W.detach(), v.ids)}
    if TRIAL:
        keep = ("English", NON_EN[0])
        test, dev = ({l: q for l, q in d.items() if l in keep} for d in (test, dev))
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, True, "English")

    dev_path = os.path.join(folder, "dev.jsonl")
    dset = {**{f"base@{t}": ("base", t, True) for t in THRS}, "big@fx": ("big", 0.0, False),
            **{f"big@{t}": ("big", t, True) for t in THRS}}
    for lang in dev:
        if late():
            print(f"[{JOB}] time limit reached during dev tuning; stopping at {lang}", flush=True)
            break
        x13.evaluate(model, tok, stop, {lang: dev[lang]}, drafters, dset, dev_path, "dev")
    if not os.path.exists(dev_path):
        print(f"[{JOB}] no dev results before the time limit; heads and answers are saved", flush=True)
        return
    ch, ch_lines = choose(dev_path)
    print("\n".join(ch_lines), flush=True)
    with open(os.path.join(folder, "choices.json"), "w") as f:
        json.dump(ch, f)

    path = os.path.join(folder, f"{c['name']}.jsonl")
    missing = []
    for lang in test:
        if late():
            missing.append(lang)
            continue
        pl = ch["perlang"].get(lang, "fx")
        if lang not in ch["perlang"]:
            print(f"[{JOB}] no usable dev prompt for {lang}: big_pl falls back to the fixed chain", flush=True)
        s = {"base_fx": ("base", 0.0, False), "base_ad": ("base", ch["base"], True), "ngram_ad": ("ngram", NGRAM_THR, True),
             "big_fx": ("big", 0.0, False),
             "big_pl": ("big", 0.0, False) if pl == "fx" else ("big", float(pl), True)}
        x13.evaluate(model, tok, stop, {lang: test[lang]}, drafters, s, path, "test", gaps=True)
    if missing:
        print(f"[{JOB}] time limit reached: test skipped for {missing}", flush=True)
    if os.path.exists(path):
        analyze(path, ch, info + ch_lines, c["name"], missing)


if __name__ == "__main__":
    main()
