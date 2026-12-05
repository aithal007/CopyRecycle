"""Analysis A2 (no GPU): is the fertility effect causal? Same news text, native script vs Latin transliteration.

The correlation in A1 (fertility vs speedup across languages) is confounded by language and content. Here the content is
held fixed: the XL-Sum articles and reference summaries of Hindi, Marathi, Bengali, Tamil and Telugu are rendered in
Latin script with a deterministic character map (unidecode: not linguistically faithful, but a fixed function of the
text, so repeated strings stay repeated), which lowers Qwen3 tokens per word. Verification is emulated on the reference
summary (replay: a draft step accepts the longest prefix of any chain that matches the reference, then one token more,
exactly the greedy trie walk), so the measure is tokens per target call (tau), hardware independent. The model's own
summaries are not used, so this isolates the drafting sources from the model.

Variants (all training-free; the repaired head is not emulated):
  pld7   prompt lookup, copy cap 7 tokens                 (exp18-22)
  pldL   prompt lookup, cap = clip(round(2 x tokens/word of the prompt), 7, 24)   (exp23 L)
  LW     pldL + PPM n-gram tree (corpus = exp17's target answers for the language, transliterated for Latin; G = 16)

Pass/fail rules (fixed 2026-11-17 before the first run). 5 languages, paired per prompt (40 prompts each).
  FERT DROP   Latin tokens per word < 0.75 x native in every language (the manipulation works).
  NATIVE > LATIN (pld7)   tau_native(pld7) > tau_latin(pld7) in >= 4 of 5 languages.
  CAP MATTERS             tau(pldL)/tau(pld7) is larger for native than for Latin in >= 4 of 5 languages.
  LW NATIVE > LATIN       tau_native(LW) > tau_latin(LW) in >= 4 of 5 languages.
Descriptive: tau and 95% bootstrap CI of the native/Latin ratio per language, fertility, copy cap, fraction of steps with
a PLD draft, fraction of Latin-script outputs where unidecode merged distinct strings (not measured).

Run:  python -u code/analysis_script_swap.py
"""
import json
import os
import sys
import tarfile

import numpy as np
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("SPEC_LANGSET", "indic")
import exp19_mix as x19  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402

RES = os.path.join(HERE, "..", "results")
LANGS = {"Hindi": "hindi", "Marathi": "marathi", "Bengali": "bengali", "Tamil": "tamil", "Telugu": "telugu"}
N, ART_TOKENS, G = 40, 300, 16
ANSWERS = os.environ.get("SPEC_ANSWERS", os.path.join(
    os.environ.get("TEMP", "."), "ds",
    "4b", "exp17_indic", "target_answers.jsonl"))
rng = np.random.default_rng(0)


def articles(lang):
    from huggingface_hub import hf_hub_download
    name = LANGS[lang]
    path = hf_hub_download("csebuetnlp/xlsum", f"data/{name}_XLSum_v2.0.tar.bz2", repo_type="dataset")
    with tarfile.open(path, "r:bz2") as tf:
        mem = next(x for x in tf.getmembers() if x.name.endswith(f"{name}_test.jsonl"))
        rows = [json.loads(ln) for ln in tf.extractfile(mem).read().decode("utf-8").splitlines() if ln.strip()]
    rows = [r for r in rows if len(r["text"]) >= 400]
    order = np.random.default_rng(0).permutation(len(rows))      # same order as exp18+ (xlsum_articles)
    return [(rows[i]["text"], rows[i]["summary"]) for i in order[:N]]


def corpus_from(raw, lang, tf):
    """exp23.load_corpus tables for one language; tf = (tokenizer, fn): decode each answer, apply fn, re-encode."""
    import tempfile
    rows = [r for r in raw if r["lang"] == lang]
    if tf is not None:
        tok, fn = tf
        rows = [{"lang": lang, "answer_ids": tok(fn(tok.decode(r["answer_ids"], skip_special_tokens=True)),
                                                  add_special_tokens=False).input_ids} for r in rows]
    path = os.path.join(tempfile.mkdtemp(), "a.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return x23.load_corpus(path)[lang]


def latin(s):
    from unidecode import unidecode
    return unidecode(s)


def emulate(prompt, ref, cap, ng):
    """Tokens per target call when replaying `ref` after `prompt`; chains: PLD (cap) and, if ng, the PPM tree."""
    seq, j, steps, drafts = list(prompt) + [ref[0]], 1, 0, 0
    if ng is not None:
        ng.start("L", seq)
    while j < len(ref):
        chains = []
        d, _ = x19.pld_match_len(seq, kmax=cap)
        if d:
            chains.append(d)
            drafts += 1
        if ng is not None:
            ng.update(seq)
            chains += ng.chains(seq, x23.KMAX)
        rest = ref[j:]
        acc = 0
        for c in chains:
            k = 0
            while k < len(c) and k < len(rest) and c[k] == rest[k]:
                k += 1
            acc = max(acc, k)
        steps += 1
        j += acc + 1
        seq = list(prompt) + ref[:j]
    return len(ref) / steps, drafts / max(steps, 1)


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    ws = x23.word_starts(tok)
    corp = {}
    if os.path.exists(ANSWERS):
        raw = [json.loads(ln) for ln in open(ANSWERS, encoding="utf-8")]
        corp["native"] = {l: corpus_from(raw, l, None) for l in LANGS if any(r["lang"] == l for r in raw)}
        corp["latin"] = {l: corpus_from(raw, l, (tok, latin)) for l in LANGS if any(r["lang"] == l for r in raw)}
    else:
        print("corpus file not found: LW skipped", ANSWERS)
    out, rows = {}, []
    for lang in LANGS:
        arts = articles(lang)
        res = {}
        for script in ("native", "latin"):
            tr = (lambda s: s) if script == "native" else latin
            per = defaultdict_list()
            for text, summ in arts:
                cut = tok.decode(tok(text, add_special_tokens=False).input_ids[:ART_TOKENS], skip_special_tokens=True)
                prompt = tok(f"Summarize the following news article in two or three sentences. Write the summary in {lang}.\n\n{tr(cut)}",
                             add_special_tokens=False).input_ids
                ref = tok(tr(summ), add_special_tokens=False).input_ids
                if len(ref) < 8:
                    continue
                words = len(tr(cut).split())
                fert = len(tok(tr(cut), add_special_tokens=False).input_ids) / max(words, 1)
                cap = x23.copy_cap(prompt, ws)
                per["fert"].append(fert)
                per["cap"].append(cap)
                per["pld7"].append(emulate(prompt, ref, x23.KMAX, None)[0])
                t, dr = emulate(prompt, ref, cap, None)
                per["pldL"].append(t)
                per["draft_share"].append(dr)
                if lang in corp.get(script, {}):
                    ng = x23.PPMTree({"L": corp[script][lang]}, G)
                    per["LW"].append(emulate(prompt, ref, cap, ng)[0])
            res[script] = per
            print(f"{lang:8s} {script:6s} n={len(per['pld7'])} fert {np.mean(per['fert']):.2f} cap {np.mean(per['cap']):.1f} "
                  f"tau pld7 {np.mean(per['pld7']):.2f} pldL {np.mean(per['pldL']):.2f}"
                  + (f" LW {np.mean(per['LW']):.2f}" if per["LW"] else ""), flush=True)
        out[lang] = res

    def ratio_ci(a, b):
        a, b = np.asarray(a), np.asarray(b)
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        idx = rng.integers(0, n, (2000, n))
        r = a[idx].mean(1) / b[idx].mean(1)
        return a.mean() / b.mean(), *np.percentile(r, [2.5, 97.5])

    print("\nnative / latin tau ratio [95% bootstrap CI], paired by prompt")
    ok1 = ok2 = ok3 = ok0 = 0
    for lang, res in out.items():
        n, l = res["native"], res["latin"]
        r7, rL = ratio_ci(n["pld7"], l["pld7"]), ratio_ci(n["pldL"], l["pldL"])
        gain_n = np.mean(n["pldL"]) / np.mean(n["pld7"])
        gain_l = np.mean(l["pldL"]) / np.mean(l["pld7"])
        line = (f"  {lang:8s} fert {np.mean(n['fert']):.2f} -> {np.mean(l['fert']):.2f}  pld7 {r7[0]:.2f} [{r7[1]:.2f}, {r7[2]:.2f}]  "
                f"pldL {rL[0]:.2f} [{rL[1]:.2f}, {rL[2]:.2f}]  cap gain native {gain_n:.3f} latin {gain_l:.3f}")
        if n["LW"] and l["LW"]:
            rw = ratio_ci(n["LW"], l["LW"])
            line += f"  LW {rw[0]:.2f} [{rw[1]:.2f}, {rw[2]:.2f}]"
            ok3 += rw[0] > 1
        print(line)
        ok0 += np.mean(l["fert"]) < 0.75 * np.mean(n["fert"])
        ok1 += r7[0] > 1
        ok2 += gain_n > gain_l
    print(f"\nFERT DROP (Latin < 0.75 x native tokens/word): {ok0} of 5 languages (need 5) -> {'PASS' if ok0 == 5 else 'FAIL'}")
    print(f"NATIVE > LATIN (pld7): {ok1} of 5 (need 4) -> {'PASS' if ok1 >= 4 else 'FAIL'}")
    print(f"CAP MATTERS (cap gain larger for native): {ok2} of 5 (need 4) -> {'PASS' if ok2 >= 4 else 'FAIL'}")
    if corp:
        print(f"LW NATIVE > LATIN: {ok3} of 5 (need 4) -> {'PASS' if ok3 >= 4 else 'FAIL'}")
    json.dump({l: {s: {k: [float(x) for x in v] for k, v in d.items()} for s, d in r.items()} for l, r in out.items()},
              open(os.path.join(RES, "analysis_script_swap.json"), "w"))


def defaultdict_list():
    from collections import defaultdict
    return defaultdict(list)


if __name__ == "__main__":
    main()
