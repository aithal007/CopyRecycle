"""CPU analyses A4, A5, A6 (no GPU). Fixed in advance 2026-11-18 before the first run.

A4  Script swap for WORLD languages (Russian, Arabic, Thai, Japanese, Korean): same XL-Sum articles and reference
    summaries, native script vs Latin (unidecode; Japanese kanji become Chinese readings: lossy but deterministic),
    replay emulation as A2. Content-fixed fertility measure: token count of the same text, native / Latin (works for
    languages without spaces). Corpus for LW = exp17's world target answers (transliterated for Latin).
    Rule FOLLOWS FERTILITY: sign(tau_native - tau_latin) == sign(tokens_native - tokens_latin) for pld7 in >= 4 of 5.
    Rule LW FOLLOWS: same for LW in >= 4 of 5.
A5  Is the replay a valid proxy? Replay tau (Qwen3, native script, reference summaries; A3 for En + 5 Indic, A4 for the
    5 world languages) vs real tau of PLD in exp22 (4B, XL-Sum, the target's own outputs) per language.
    Rule REPLAY VALID: Spearman(replay tau, real tau) >= 0.7 over the 11 languages.
    Descriptive: real / replay ratio per language.
A6  Does the long copy cap work as claimed in the REAL runs? From exp23 rounds (both models, news and chat): share of
    output tokens written by rounds that accepted >= 8 tokens (impossible with the 7-token cap of tree3) for variant L.
    Rule CAP MECHANISM: Spearman over the 10 space-delimited languages between Qwen3 tokens/word (A1) and that share
    (news, 4B) >= 0.6.  Rule INDIC USES IT: share >= 10% in >= 4 of 5 Indic languages (news, 4B).

Run:  python -u code/analysis_cpu_batch2.py
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("SPEC_LANGSET", "indic")
import analysis_script_swap as a2  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402

RES = os.path.join(HERE, "..", "results")
WORLD = {"Russian": "russian", "Arabic": "arabic", "Thai": "thai", "Japanese": "japanese", "Korean": "korean"}
WORLD_ANSWERS = a2.ANSWERS.replace("exp17_indic", "exp17_world")
rng = np.random.default_rng(0)


def a4(tok):
    a2.LANGS.update(WORLD)
    raw = [json.loads(ln) for ln in open(WORLD_ANSWERS, encoding="utf-8")] if os.path.exists(WORLD_ANSWERS) else []
    out = {}
    for lang in WORLD:
        corp = {"native": a2.corpus_from(raw, lang, None), "latin": a2.corpus_from(raw, lang, (tok, a2.latin))} if raw else {}
        res = {}
        for script in ("native", "latin"):
            tr = (lambda s: s) if script == "native" else a2.latin
            p7, lw, ntok = [], [], []
            for text, summ in a2.articles(lang):
                cut = tok.decode(tok(text, add_special_tokens=False).input_ids[:a2.ART_TOKENS], skip_special_tokens=True)
                prompt = tok(f"Summarize the following news article in two or three sentences. Write the summary in {lang}.\n\n{tr(cut)}",
                             add_special_tokens=False).input_ids
                ref = tok(tr(summ), add_special_tokens=False).input_ids
                if len(ref) < 8:
                    continue
                ntok.append(len(tok(tr(cut), add_special_tokens=False).input_ids) + len(ref))
                cap = x23.copy_cap(prompt, x23.word_starts(tok)) if script == "native" and False else None
                p7.append(a2.emulate(prompt, ref, x23.KMAX, None)[0])
                if corp:
                    lw.append(a2.emulate(prompt, ref, x23.KMAX, x23.PPMTree({"L": corp[script]}, a2.G))[0])
            res[script] = {"pld7": p7, "LW": lw, "tokens": ntok}
        out[lang] = res
        n, l = res["native"], res["latin"]
        print(f"A4 {lang:9s} tokens native/latin {np.sum(n['tokens']) / np.sum(l['tokens']):.2f}  "
              f"tau pld7 {np.mean(n['pld7']):.2f} vs {np.mean(l['pld7']):.2f}  "
              + (f"LW {np.mean(n['LW']):.2f} vs {np.mean(l['LW']):.2f}" if n["LW"] else ""), flush=True)
    ok7 = okw = 0
    for lang, r in out.items():
        sf = np.sign(np.sum(r["native"]["tokens"]) - np.sum(r["latin"]["tokens"]))
        ok7 += np.sign(np.mean(r["native"]["pld7"]) - np.mean(r["latin"]["pld7"])) == sf
        if r["native"]["LW"]:
            okw += np.sign(np.mean(r["native"]["LW"]) - np.mean(r["latin"]["LW"])) == sf
    print(f"A4 FOLLOWS FERTILITY (pld7): {ok7} of 5 (need 4) -> {'PASS' if ok7 >= 4 else 'FAIL'}")
    print(f"A4 LW FOLLOWS: {okw} of 5 (need 4) -> {'PASS' if okw >= 4 else 'FAIL'}")
    return {l: float(np.mean(r["native"]["pld7"])) for l, r in out.items()}, out


def a5(world_replay):
    rep = {k.split("|")[1]: v["pld7"] for k, v in json.load(open(os.path.join(RES, "analysis_tokenizers.json"))).items()
           if k.startswith("Qwen3|")}
    rep.update(world_replay)
    real = {}
    for r in csv.DictReader(open(os.path.join(RES, "master_speedups.csv"), encoding="utf-8")):
        if r["exp"] == "exp22" and r["phase"] == "news" and r["variant"] == "pld":
            real[r["lang"]] = float(r["tau"])
    langs = [l for l in rep if l in real]
    rho = spearmanr([rep[l] for l in langs], [real[l] for l in langs])[0]
    print("\nA5 replay tau vs real tau (exp22 4B PLD, XL-Sum):")
    for l in sorted(langs, key=lambda l: real[l]):
        print(f"   {l:10s} replay {rep[l]:.2f}  real {real[l]:.2f}  real/replay {real[l] / rep[l]:.2f}")
    print(f"A5 REPLAY VALID (Spearman >= 0.7 over {len(langs)} languages): {rho:+.2f} -> {'PASS' if rho >= 0.7 else 'FAIL'}")
    return rho


def a6():
    fert = {k: v[0] for k, v in json.load(open(os.path.join(RES, "analysis_fertility.json")))["fertility_xlsum"].items()}
    print("\nA6 share of output tokens from rounds accepting >= 8 tokens (variant L vs tree3), exp23:")
    share = {}
    for f in sorted(glob.glob(os.path.join(RES, "kaggle_exp23_*", "specdec_results", "exp23_*", "*.jsonl"))):
        name = os.path.basename(f)
        if name not in ("ood.jsonl", "indomain.jsonl") or "_trial" in f:
            continue
        model = "4b" if "exp23_4b" in f.replace("\\", "/") else "1.7b"
        phase = "news" if name == "ood.jsonl" else "chat"
        acc = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for ln in open(f, encoding="utf-8"):
            r = json.loads(ln)
            if "rounds" not in r:
                continue
            for v in ("tree3", "L"):
                for _, a in r["rounds"].get(v, []):
                    acc[r["lang"]][v][1] += a + 1
                    if a >= 8:
                        acc[r["lang"]][v][0] += a + 1
        for lang, d in acc.items():
            s = {v: d[v][0] / max(d[v][1], 1) for v in ("tree3", "L")}
            share[model, phase, lang] = s["L"]
            print(f"   {model:4s} {phase:4s} {lang:10s} tree3 {s['tree3']:.3f}  L {s['L']:.3f}")
    langs = [l for l in fert if l not in ("Thai", "Japanese") and ("4b", "news", l) in share]
    rho = spearmanr([fert[l] for l in langs], [share["4b", "news", l] for l in langs])[0]
    ind = [l for l in ("Hindi", "Bengali", "Tamil", "Telugu", "Marathi") if ("4b", "news", l) in share]
    ok = sum(share["4b", "news", l] >= 0.10 for l in ind)
    print(f"A6 CAP MECHANISM (rho(tokens/word, long-round share), 4B news, n={len(langs)}): {rho:+.2f} -> {'PASS' if rho >= 0.6 else 'FAIL'}")
    print(f"A6 INDIC USES IT (share >= 10% in >= 4 of 5 Indic, 4B news): {ok} of {len(ind)} -> {'PASS' if ok >= 4 else 'FAIL'}")
    return share


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    world_replay, a4out = a4(tok)
    a5(world_replay)
    share = a6()
    json.dump({"a4": {l: {s: {k: [float(x) for x in v] for k, v in d.items()} for s, d in r.items()} for l, r in a4out.items()},
               "a6": {"|".join(k): v for k, v in share.items()}},
              open(os.path.join(RES, "analysis_cpu_batch2.json"), "w"))


if __name__ == "__main__":
    main()
