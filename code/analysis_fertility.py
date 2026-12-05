"""Analysis A1 (no GPU): does tokenizer fertility predict which drafter wins?

Fixed in advance (2026-11-17, before computing):
  H1 COPY REFUND: Spearman rho(fertility, PLD speedup on XL-Sum) >= 0.6 on both models.
  H2 NO NEURAL REFUND: rho(fertility, stock EAGLE-3 head speedup on XL-Sum, 4B) <= 0.
  Fertility = Qwen3 tokens per whitespace word, measured on the same XL-Sum articles (first 300 tokens, as in the runs)
  and the same Aya prompts. Japanese and Thai have no spaces, so they are left out of the word-based correlation;
  tokens per character is reported for all languages. With ~10 languages, |rho| >= 0.65 is needed for p < 0.05.

Run:  python -u code/analysis_fertility.py
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("SPEC_LANGSET", "indic")
import exp18_ood_pld as x18  # noqa: E402

RES = os.path.join(HERE, "..", "results")
N = 40
NOSPACE = {"Japanese", "Thai"}
WORLD = ["English", "Russian", "Arabic", "Thai", "Japanese", "Korean", "Vietnamese"]
INDIC = ["English", "Hindi", "Bengali", "Tamil", "Telugu", "Marathi"]


def fert(tok, texts):
    t = sum(len(tok(s, add_special_tokens=False).input_ids) for s in texts)
    w = sum(len(s.split()) for s in texts)
    c = sum(len(s) for s in texts)
    return t / w, t / c


def aya(lang_codes, n):
    from datasets import load_dataset
    rng = np.random.default_rng(0)
    data = load_dataset("CohereForAI/aya_dataset", split="train")
    out = {}
    for lang, code in lang_codes.items():
        rows = [r["inputs"] for r in data if r["language_code"] == code and 20 <= len(r["inputs"]) <= 400]
        out[lang] = [rows[i] for i in rng.permutation(len(rows))[:n]]
    return out


def speed(path_glob, phase):
    """Per language and method: speedup = sum(plain time) / sum(method time); tau = tokens / target calls."""
    sp, tau = defaultdict(dict), defaultdict(dict)
    for f in glob.glob(path_glob):
        rows = [json.loads(ln) for ln in open(os.path.join(f, f"{phase}.jsonl"), encoding="utf-8")]
        rows = [r for r in rows if "time" in r and "rounds" in r]
        by = defaultdict(list)
        for r in rows:
            by[r["lang"]].append(r)
        for lang, rs in by.items():
            for m in rs[0]["rounds"]:
                sp[lang][m] = sum(r["time"]["plain"] for r in rs) / sum(r["time"][m] for r in rs)
                tau[lang][m] = sum(r["tokens"] for r in rs) / sum(len(r["rounds"][m]) for r in rs)
    return sp, tau


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    F = {}
    cache = os.path.join(RES, "fertility_cache.json")
    if os.path.exists(cache):
        F = {k: tuple(v) for k, v in json.load(open(cache, encoding="utf-8")).items()}
    for lang in [l for l in INDIC + WORLD[1:] if l not in F]:
        arts = x18.xlsum_articles(lang, N)
        cut = [tok.decode(tok(a, add_special_tokens=False).input_ids[:300], skip_special_tokens=True) for a in arts]
        F[lang] = fert(tok, cut)
        json.dump(F, open(cache, "w", encoding="utf-8"))
    codes = {"English": "eng", "Hindi": "hin", "Bengali": "ben", "Tamil": "tam", "Telugu": "tel", "Marathi": "mar",
             "Russian": "rus", "Arabic": "arb", "Thai": "tha", "Japanese": "jpn", "Korean": "kor", "Vietnamese": "vie"}
    try:
        A = {k: fert(tok, v) for k, v in aya(codes, N).items()}
    except ImportError as ex:  # pyarrow blocked on the laptop: use XL-Sum fertility for both phases (deviation noted)
        print("Aya unavailable locally (", str(ex)[:80], "): using XL-Sum fertility for the Aya phase too")
        A = dict(F)
    print("fertility (Qwen3 tokenizer): tokens/word, tokens/char  [XL-Sum | Aya]")
    for lang in F:
        print(f"  {lang:11s} {F[lang][0]:5.2f} {F[lang][1]:5.3f} | {A[lang][0]:5.2f} {A[lang][1]:5.3f}")

    runs = {"4B exp22": f"{RES}/kaggle_exp22_4b/specdec_results/exp22_*[!l]",
            "4B exp21": f"{RES}/kaggle_exp21_4b/specdec_results/exp21_*[!l]",
            "1.7B exp21": f"{RES}/kaggle_exp21_17b/specdec_results/exp21_*[!l]"}
    out = {"fertility_xlsum": F, "fertility_aya": A, "corr": {}}
    for phase, FF in (("ood", F), ("indomain", A)):
        print(f"\n=== {phase} ({'XL-Sum news' if phase == 'ood' else 'Aya chat'})")
        for name, g in runs.items():
            sp, tau = speed(g, phase)
            langs = [l for l in sp if l in FF and l not in NOSPACE]
            methods = list(next(iter(sp.values())).keys())
            x = [FF[l][0] for l in langs]
            for m in methods:
                r1, p1 = spearmanr(x, [sp[l][m] for l in langs])
                r2, p2 = spearmanr(x, [tau[l][m] for l in langs])
                out["corr"][f"{phase}|{name}|{m}"] = {"rho_speed": r1, "p_speed": p1, "rho_tau": r2, "p_tau": p2,
                                                      "n": len(langs)}
                print(f"  {name:10s} {m:8s} rho(fert, speedup) {r1:+.2f} (p {p1:.3f})   rho(fert, tau) {r2:+.2f} (p {p2:.3f})   n={len(langs)}")
            print(f"  {name} per language (fert | " + " ".join(methods) + "):")
            for l in sorted(langs, key=lambda l: FF[l][0]):
                print(f"     {l:11s} {FF[l][0]:5.2f} | " + " ".join(f"{sp[l][m]:4.2f}" for m in methods))

    c = out["corr"]
    h1 = all(c[f"ood|{n}|pld"]["rho_speed"] >= 0.6 for n in ("4B exp22", "1.7B exp21"))
    h2 = c["ood|4B exp22|eagle3"]["rho_speed"] <= 0
    print(f"\nH1 COPY REFUND (rho(fert, PLD speedup, XL-Sum) >= 0.6, 4B and 1.7B): "
          f"{c['ood|4B exp22|pld']['rho_speed']:+.2f}, {c['ood|1.7B exp21|pld']['rho_speed']:+.2f} -> {'PASS' if h1 else 'FAIL'}")
    print(f"H2 NO NEURAL REFUND (rho(fert, EAGLE-3 speedup, XL-Sum, 4B) <= 0): "
          f"{c['ood|4B exp22|eagle3']['rho_speed']:+.2f} -> {'PASS' if h2 else 'FAIL'}")
    with open(os.path.join(RES, "analysis_fertility.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
