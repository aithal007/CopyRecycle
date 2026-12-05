"""Analysis A3 (no GPU): is the fertility effect general across tokenizers?

Same XL-Sum articles and reference summaries as A2 (English, Hindi, Marathi, Bengali, Tamil, Telugu; 40 per language),
tokenised by several public tokenizers. Content is fixed; only the tokenizer (hence tokens per word) changes. Replay
emulation as in A2: tau = tokens per target call when the reference summary is verified greedily against the drafts.
Variants: pld7 (prompt lookup, cap 7), pldL (cap = clip(round(2 x prompt tokens/word), 7, 24)), LW (pldL + PPM n-gram
tree; corpus = exp17's Qwen3-4B answers, decoded and re-tokenised with each tokenizer, G = 16).
Tokenizers tried (whichever load): Qwen3, BLOOM, mT5, Mistral-7B v0.1, Llama-3.2 (unsloth mirror), Gemma-3 (unsloth
mirror), Sarvam-1 (Indic-optimised). A tokenizer that fails to download is skipped and listed.

Pass/fail rules (fixed 2026-11-18 before the first run):
  WITHIN-LANGUAGE   for each Indic language, Spearman rho over tokenizers between tokens/word and tau(pld7) >= 0.6,
                    in >= 4 of the 5 Indic languages (needs >= 4 tokenizers loaded).
  POOLED            Spearman rho over all (tokenizer, language) pairs incl. English between tokens/word and tau(pld7) >= 0.6.
  LW POOLED         same for tau(LW) >= 0.6.
Descriptive: table of tokens/word and tau per tokenizer x language; rho per language for pldL and LW.

Run:  python -u code/analysis_tokenizers.py
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("SPEC_LANGSET", "indic")
import analysis_script_swap as a2  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402

RES = os.path.join(HERE, "..", "results")
TOKENIZERS = {"Qwen3": "Qwen/Qwen3-4B", "BLOOM": "bigscience/bloom-560m", "mT5": "google/mt5-base",
              "Mistral-v0.1": "mistralai/Mistral-7B-v0.1", "Llama-3.2": "unsloth/Llama-3.2-1B-Instruct",
              "Gemma-3": "unsloth/gemma-3-1b-it", "Sarvam-1": "sarvamai/sarvam-1"}
LANGS = ["English", "Hindi", "Marathi", "Bengali", "Tamil", "Telugu"]
a2.LANGS["English"] = "english"


def word_starts(tok):
    """Ids of tokens that begin a word: byte-level BPE marker (U+0120 / U+010A) or SentencePiece marker (U+2581)."""
    toks = tok.convert_ids_to_tokens(list(range(len(tok))))
    return {i for i, s in enumerate(toks) if s and s[0] in ("Ġ", "Ċ", "▁")}


def enc(tok, s):
    return tok(s, add_special_tokens=False).input_ids


def main():
    qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    raw = [json.loads(ln) for ln in open(a2.ANSWERS, encoding="utf-8")] if os.path.exists(a2.ANSWERS) else []
    texts = {l: [qwen.decode(r["answer_ids"], skip_special_tokens=True) for r in raw if r["lang"] == l] for l in LANGS}
    data = {l: a2.articles(l) for l in LANGS}
    loaded, failed, table = {}, {}, {}
    for name, repo in TOKENIZERS.items():
        try:
            loaded[name] = AutoTokenizer.from_pretrained(repo)
        except Exception as ex:  # noqa: BLE001
            failed[name] = f"{type(ex).__name__}: {str(ex)[:120]}"
    print("tokenizers loaded:", list(loaded), "| failed:", failed, flush=True)
    for name, tok in loaded.items():
        ws = word_starts(tok)
        for lang in LANGS:
            corpus = {}
            if texts.get(lang):
                tab = {}
                for t in texts[lang]:
                    a = enc(tok, t)
                    for n in (1, 2, 3):
                        for j in range(n, len(a)):
                            tab.setdefault(tuple(a[j - n:j]), {}).setdefault(a[j], 0)
                            tab[tuple(a[j - n:j])][a[j]] += 1
                from collections import Counter
                corpus = {"L": {k: (sum(c.values()), len(c), tuple(Counter(c).most_common(x23.TOPK))) for k, c in tab.items()}}
            fert, p7, pL, lw = [], [], [], []
            for text, summ in data[lang]:
                cut = qwen.decode(qwen(text, add_special_tokens=False).input_ids[:a2.ART_TOKENS], skip_special_tokens=True)
                prompt = enc(tok, f"Summarize the following news article in two or three sentences. Write the summary in {lang}.\n\n{cut}")
                ref = enc(tok, summ)
                if len(ref) < 8:
                    continue
                fert.append(len(enc(tok, cut)) / max(len(cut.split()), 1))
                cap = x23.copy_cap(prompt, ws) if ws else x23.KMAX
                p7.append(a2.emulate(prompt, ref, x23.KMAX, None)[0])
                pL.append(a2.emulate(prompt, ref, cap, None)[0])
                if corpus:
                    lw.append(a2.emulate(prompt, ref, cap, x23.PPMTree(corpus, a2.G))[0])
            table[name, lang] = {"fert": float(np.mean(fert)), "pld7": float(np.mean(p7)), "pldL": float(np.mean(pL)),
                                 "LW": float(np.mean(lw)) if lw else None, "n": len(p7)}
            r = table[name, lang]
            print(f"{name:12s} {lang:8s} n={r['n']} tok/word {r['fert']:5.2f}  tau pld7 {r['pld7']:.2f}  pldL {r['pldL']:.2f}"
                  + (f"  LW {r['LW']:.2f}" if r["LW"] else ""), flush=True)

    print("\nwithin-language Spearman over tokenizers (tokens/word vs tau)")
    ok, ind = 0, LANGS[1:]
    for lang in ind:
        rows = [table[n, lang] for n in loaded]
        x = [r["fert"] for r in rows]
        rr = {v: spearmanr(x, [r[v] for r in rows])[0] for v in ("pld7", "pldL", "LW") if all(r[v] for r in rows)}
        ok += rr.get("pld7", -1) >= 0.6
        print(f"  {lang:8s} " + "  ".join(f"{v} {r:+.2f}" for v, r in rr.items()))
    pooled = {v: spearmanr([r["fert"] for r in table.values()], [r[v] for r in table.values()])
              for v in ("pld7", "pldL", "LW") if all(r[v] for r in table.values())}
    for v, (r, p) in pooled.items():
        print(f"POOLED {v}: rho {r:+.2f} (p {p:.4f}, n {len(table)})")
    enough = len(loaded) >= 4
    print(f"\nWITHIN-LANGUAGE (rho >= 0.6 in >= 4 of 5 Indic languages, >= 4 tokenizers): {ok} of 5, "
          f"{len(loaded)} tokenizers -> {'PASS' if enough and ok >= 4 else 'FAIL'}")
    print(f"POOLED (pld7 rho >= 0.6): {pooled['pld7'][0]:+.2f} -> {'PASS' if pooled['pld7'][0] >= 0.6 else 'FAIL'}")
    if "LW" in pooled:
        print(f"LW POOLED (rho >= 0.6): {pooled['LW'][0]:+.2f} -> {'PASS' if pooled['LW'][0] >= 0.6 else 'FAIL'}")
    json.dump({f"{n}|{l}": r for (n, l), r in table.items()} | {"failed": failed},
              open(os.path.join(RES, "analysis_tokenizers.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
