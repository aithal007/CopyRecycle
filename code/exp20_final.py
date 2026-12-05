"""Experiment 20: the final system (per-language drafter choice) + replication of exp19 on a fresh account (kaggle-user).

exp19's combined drafter `mix` (PLD if its match is >= M tokens, else the repaired head; one M per job, M=1 everywhere)
beat both components in-domain on 23/24 non-English job-languages, but in English it was 0.93-0.96x of the head alone.
Here each language picks its drafter on the Aya dev prompts from: head alone (the exp17/exp14 per-language head
setting, = `big_pl`), mix@1, mix@2, mix@3. Default = mix@1 (exp19's choice); another candidate replaces it only if its
dev speedup is >= 1.03 x mix@1's. The chosen drafter is `final`. Heads, rows and gate settings are reused unchanged
(4B = exp17 heads, 1.7B = exp14-recipe heads saved by exp16), copied into a private kaggle-user dataset.

Phases as exp19: A = 40 XL-Sum test articles per language (no Hinglish), B = the 40 Aya test prompts. Variants: pld,
big_pl, mix (M=1), and final. When final's choice is head alone or mix@1 its numbers are those of big_pl / mix on the
same prompts (same drafter, same setting); otherwise final is timed as its own variant.

Pass/fail rules (fixed before the run). L = all languages present in the phase (English included); NE = L minus
English; "all but one" = len - 1. best(l) = max(pld, big_pl).
  ENGLISH FIX        B: final English >= 0.98 x big_pl English.
  FINAL BEST (IN)    B: final >= 0.97 x best in all but one language of L.
  FINAL BEST (OOD)   A: final >= 0.97 x best in all but one language of L.
  NO HARM            final >= 0.97 x mix in every language of both phases.
  REPLICATE          mix within +-10% of exp19's mix (same model, same prompts) in all but one language of each phase.
  FLOOR              final >= 0.97x plain in every language of both phases.
  EXACT              >= 90% of differing outputs first differ at a near-tie.
Descriptive: dev choice per language, final / mix and final / best with paired 95% CI.

Run:  SPEC_JOB=indic|world SPEC_LANGSET=... SPEC_CONFIG=qwen3-4b|qwen3-1.7b SPEC_PREV=<heads folder>
      SPEC_EXP19=<exp19 results folder for this job> python -u code/exp20_final.py [trial]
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
import exp19_mix as x19  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
PREV = x18.PREV
EXP19 = os.environ.get("SPEC_EXP19", "")
N_DEV = 1 if TRIAL else int(os.environ.get("SPEC_N_DEV", 16))
CANDS = ["head", "mix@1", "mix@2", "mix@3"]
DEFAULT = "mix@1"
SWITCH = 1.03
ALIAS = {"head": "big_pl", "mix@1": "mix"}   # final's choice -> the variant already timed with the same drafter
VARS = ["pld", "big_pl", "mix", "final"]
late = x18.late


def choose(dev_path):
    """Per language: mix@1 unless another candidate's dev speedup is >= SWITCH x mix@1's (then the best one)."""
    rows = x13.load_rows(dev_path)
    ch, L = {}, [f"DEV choice per language (default {DEFAULT}; switch if >= {SWITCH} x {DEFAULT}; Aya dev prompts):"]
    for l in e.LANGS:
        rs = [r for r in rows if r["lang"] == l]
        if not rs:
            continue
        s = {c: x12.speed(rs, c, B=1)[0] for c in CANDS}
        top = max(s, key=s.get)
        ch[l] = top if s[top] >= SWITCH * s[DEFAULT] else DEFAULT
        L.append(f"   {l:<10} " + " ".join(f"{c}:{s[c]:.2f}" for c in CANDS) + f"  -> {ch[l]}")
    return ch, L


def with_final(rows, ch):
    """Fill `final` from the aliased variant where final was not timed separately."""
    for r in rows:
        src = ALIAS.get(ch.get(r["lang"], DEFAULT))
        if "final" in r["time"] or src is None:
            continue
        for k in ("time", "rounds", "same", "ntok"):
            r[k]["final"] = r[k][src]
        if src in r.get("div", {}):
            r["div"]["final"] = r["div"][src]
    return rows


def exp19_speeds(name):
    p = os.path.join(EXP19, name)
    return x18.speeds(x18.load_merged(p), ["mix"]) if EXP19 and os.path.exists(p) else {}


def analyze(pa, pb, ch, pl, head_lines, missing):
    ra, rb = with_final(x18.load_merged(pa), ch), with_final(x18.load_merged(pb), ch)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp20 ({JOB}): {CONFIG} fp16 on {gpu}, final = per-language drafter choice, max chain {x13.KMAX}, greedy, "
         f"{e.NEW_TOKENS} new tokens.", *head_lines, f"head settings: {pl}", f"final choice: {ch}", "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical",
         "", "PHASE A: out of domain (XL-Sum news summarisation)"]
    pairs = [("final", "mix"), ("final", "pld"), ("final", "big_pl")]
    L += x18.table(ra, VARS, pairs, "XL-Sum")
    L += ["", "PHASE B: in domain (Aya test prompts)"]
    L += x18.table(rb, VARS, pairs, "Aya")
    L.append("")
    if missing:
        L.append(f"PARTIAL: stopped at the time limit; not run: {missing}. Rules use finished languages only.")
    A, B = x18.speeds(ra, VARS), x18.speeds(rb, VARS)
    la = [l for l in e.LANGS if (l, "final") in A]
    lb = [l for l in e.LANGS if (l, "final") in B]

    def best(S, l):
        return max(S[l, "pld"][0], S[l, "big_pl"][0])

    def rule(name, langs, ok, need):
        good = [l for l in langs if ok(l)]
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(langs)}, need {need}) -> "
                 f"{'PASS' if langs and len(good) >= need else 'FAIL'}")

    if ("English", "final") in B:
        f, h = B["English", "final"][0], B["English", "big_pl"][0]
        L.append(f"ENGLISH FIX (final {f:.2f}x >= 0.98 x big_pl {h:.2f}x) -> {'PASS' if f >= 0.98 * h else 'FAIL'}")
    else:
        L.append("ENGLISH FIX: English not run -> FAIL")
    rule("FINAL BEST (IN) (final >= 0.97 x max(pld, big_pl))", lb, lambda l: B[l, "final"][0] >= 0.97 * best(B, l), len(lb) - 1)
    rule("FINAL BEST (OOD) (final >= 0.97 x max(pld, big_pl))", la, lambda l: A[l, "final"][0] >= 0.97 * best(A, l), len(la) - 1)
    nh = [f"{l} {t}" for t, S, ls in (("A", A, la), ("B", B, lb)) for l in ls if S[l, "final"][0] < 0.97 * S[l, "mix"][0]]
    L.append(f"NO HARM: final < 0.97 x mix in {nh or 'none'} -> {'PASS' if not nh else 'FAIL'}")
    for t, S, name in (("A", A, "ood.jsonl"), ("B", B, "indomain.jsonl")):
        old = exp19_speeds(name)
        ls = [l for l in e.LANGS if (l, "mix") in S and (l, "mix") in old]
        if not ls:
            L.append(f"REPLICATE {t}: no exp19 results found -> FAIL")
            continue
        L.append(f"REPLICATE {t} detail (exp20 mix / exp19 mix): " + ", ".join(
            f"{l} {S[l, 'mix'][0] / old[l, 'mix'][0]:.2f}" for l in ls))
        rule(f"REPLICATE {t} (mix within +-10% of exp19)", ls,
             lambda l: abs(S[l, "mix"][0] / old[l, "mix"][0] - 1) <= 0.10, len(ls) - 1)
    fl = [f"{l} {t}" for t, S, ls in (("A", A, la), ("B", B, lb)) for l in ls if S[l, "final"][0] < 0.97]
    L.append(f"FLOOR: final < 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in ra + rb for v, d in r.get("div", {}).items() if v != "final" or ALIAS.get(ch.get(r["lang"], DEFAULT)) is None
            if d[1] is not None]
    if divs:
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie; median gap "
                 f"{np.median([d[1] for d in divs]):.3f} -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    else:
        L.append("EXACT: every output identical to plain greedy -> PASS")
    for t, rows, S, ls in (("A", ra, A, la), ("B", rb, B, lb)):
        g = []
        for l in ls:
            b = "pld" if S[l, "pld"][0] >= S[l, "big_pl"][0] else "big_pl"
            rl = [r for r in rows if r["lang"] == l]
            q, m = x14.ratio_ci(rl, "final", b), x14.ratio_ci(rl, "final", "mix")
            g.append(f"{l} vs {b} {q[0]:.2f} [{q[1]:.2f}, {q[2]:.2f}], vs mix {m[0]:.2f}")
        L.append(f"FINAL GAIN {t} (descriptive): " + "; ".join(g))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(pa), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp20_{JOB}" + ("_trial" if TRIAL else ""))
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
    drafters = {"pld": x18.PLDDraft(), "big": hd,
                **{f"mix{M}_{fb}": x19.MixDraft(hd, M, fb) for M in x19.MS for fb in (False, True)}}
    head_lines = [f"[{JOB}] target {c['target']}, head {c['head']}, repaired head from {PREV}; exp19 results {EXP19}"]

    langs = list(e.LANGS)
    if TRIAL:
        langs = ["English", x18.NON_EN[0]]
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
        thr, fb = x19.head_setting(pl, lang)
        return (f"mix{M}_{fb}", thr, False)

    def big_of(lang):
        thr, fb = x19.head_setting(pl, lang)
        return ("big", thr, fb)

    def cand(name, lang):
        return big_of(lang) if name == "head" else mix_of(int(name[-1]), lang)

    dev_path, missing = os.path.join(folder, "dev.jsonl"), []
    for lang in dev:
        if late():
            print(f"[{JOB}] time limit during dev at {lang}", flush=True)
            break
        x13.evaluate(model, tok, stop, {lang: dev[lang]}, drafters, {cn: cand(cn, lang) for cn in CANDS}, dev_path, "dev")
    if not os.path.exists(dev_path):
        print(f"[{JOB}] no dev results before the time limit", flush=True)
        return
    ch, c_lines = choose(dev_path)
    print("\n".join(c_lines), flush=True)
    with open(os.path.join(folder, "choice.json"), "w") as f:
        json.dump(ch, f)
    head_lines += c_lines

    def sets(lang):
        s = {"pld": ("pld", 0.0, False), "big_pl": big_of(lang), "mix": mix_of(1, lang)}
        if ALIAS.get(ch.get(lang, DEFAULT)) is None:
            s["final"] = cand(ch[lang], lang)
        return s

    pa, pb = os.path.join(folder, "ood.jsonl"), os.path.join(folder, "indomain.jsonl")
    x18.run_phase(model, tok, stop, ood, drafters, sets, pa, "ood", missing, script=True)
    x18.run_phase(model, tok, stop, test, drafters, sets, pb, "in", missing)
    if missing:
        print(f"[{JOB}] time limit reached: not run {missing}", flush=True)
    analyze(pa, pb, ch, pl, head_lines, missing)


if __name__ == "__main__":
    main()
