"""Figure: news speedup against the token tax over 28 languages (exp46: 11 + English; exp49: 17), per model and method.
Token tax = tokens of the FLORES-200 devtest in the language / tokens of the English devtest, with that model's
tokenizer (Qwen3 for the Qwen3 models, Llama-3 for Llama-3.2-3B, Tekken for Mistral-Nemo-12B). Speedup of a method on a key = plain time per token
over method time per token, pooled over the key's prompts; every method of a key ran in the same session.
Outputs: results/tax28.json (points, Spearman rho per model and method), figures/tax28.tex (pgfplots groupplot)
Run: python code/make_fig_tax28.py
"""
import glob
import io
import json
import os
import sys
import tarfile
import urllib.request

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = [sys.argv[0], "analyze"]
import exp46_final as t  # noqa: E402

RES = os.path.join(HERE, "..", "results")
GEN = os.path.join(HERE, "..", "figures")
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
OLD = {"Hindi": "hin_Deva", "Bengali": "ben_Beng", "Tamil": "tam_Taml", "Telugu": "tel_Telu", "Marathi": "mar_Deva",
       "Russian": "rus_Cyrl", "Arabic": "arb_Arab", "Thai": "tha_Thai", "Japanese": "jpn_Jpan", "Korean": "kor_Hang",
       "Vietnamese": "vie_Latn"}
NEW = {"Swahili": "swh_Latn", "Amharic": "amh_Ethi", "Yoruba": "yor_Latn", "Hausa": "hau_Latn", "Somali": "som_Latn",
       "Igbo": "ibo_Latn", "Persian": "pes_Arab", "Urdu": "urd_Arab", "Pashto": "pbt_Arab", "Turkish": "tur_Latn",
       "Kyrgyz": "kir_Cyrl", "Ukrainian": "ukr_Cyrl", "Serbian": "srp_Cyrl", "Burmese": "mya_Mymr",
       "Indonesian": "ind_Latn", "Nepali": "npi_Deva", "Sinhala": "sin_Sinh"}
MODELS = {"qwen3-4b": ("Qwen3-4B", "Qwen/Qwen3-4B", ["kaggle_exp46_qwen3_4b_a"],
                       ["kaggle_exp49_qwen3_4b_e", "kaggle_exp49_qwen3_4b_g"]),
          "qwen3-1.7b": ("Qwen3-1.7B", "Qwen/Qwen3-4B", ["kaggle_exp46_qwen3_17b_a"],
                         ["kaggle_exp49_qwen3_17b_j", "kaggle_exp49_qwen3_17b_i"]),
          "llama3.2-3b": ("Llama-3.2-3B", "unsloth/Llama-3.1-8B-Instruct", ["kaggle_exp46_llama32_3b_a_r2"],
                          ["kaggle_exp49_llama32_3b_j", "kaggle_exp49_llama32_3b_f"]),
          "qwen3-8b": ("Qwen3-8B", "Qwen/Qwen3-4B", ["kaggle_exp50_qwen3_8b_b", "kaggle_exp50_qwen3_8b_c",
                                                   "kaggle_exp50_qwen3_8b_d", "kaggle_exp50_qwen3_8b_e"],
                       ["kaggle_exp49_qwen3_8b_k0", "kaggle_exp49_qwen3_8b_m1", "kaggle_exp49_qwen3_8b_k2",
                        "kaggle_exp49_qwen3_8b_k3"]),
          "mistral-nemo-12b": ("Mistral-Nemo-12B", "unsloth/Mistral-Nemo-Instruct-2407",
                               ["kaggle_exp52_main_a", "kaggle_exp52_main_c", "kaggle_exp52_main_d", "kaggle_exp52_main_i"],
                               ["kaggle_exp52_low_e", "kaggle_exp52_low_f", "kaggle_exp52_low_g", "kaggle_exp52_low_h"])}
VARS = [("pld", "PLD"), ("tr", "Token Recycling"), ("goose_off", "Goose"), ("L4cap", "CopyRecycle")]


def tax():
    path = os.path.join(RES, "tax28_features.json")
    old = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    if all(v[1] in old for v in MODELS.values()):
        return old
    from transformers import AutoTokenizer
    raw = urllib.request.urlopen(FLORES_URL, timeout=600).read()
    fl = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for l, c in [("English", "eng_Latn")] + list(OLD.items()) + list(NEW.items()):
            m = next(x for x in tf.getmembers() if x.name.endswith(f"devtest/{c}.devtest"))
            fl[l] = tf.extractfile(m).read().decode("utf-8").splitlines()
    out = dict(old)
    for name in sorted({v[1] for v in MODELS.values()} - set(old)):
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)  # cached tokenizers only
        n = {l: sum(len(tok(s, add_special_tokens=False)["input_ids"]) for s in ss) for l, ss in fl.items()}
        out[name] = {l: n[l] / n["English"] for l in fl}
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    return out


def speed(rs, v):
    tp = sum(r["time"]["plain"] for r in rs); npl = sum(r["tokens"] for r in rs)
    tv = sum(r["time"][v] for r in rs); nv = sum(r["ntok"][v] for r in rs)
    return (tp / npl) / (tv / nv)


def news_speeds(dirs, pattern):
    folders = sorted(f for d in dirs for f in glob.glob(os.path.join(RES, d, "specdec_results", pattern)))
    rows = [r for r in t.x43.load_rows(folders) if r["lang"].startswith("NEWS|") and all(v in r["time"] for v, _ in VARS)]
    by = {}
    for r in rows:
        by.setdefault(r["lang"].split("|")[1], []).append(r)
    return {l: {v: speed(rs, v) for v, _ in VARS} for l, rs in by.items()}


def main():
    T = tax()
    out = {}
    for m, (label, tk, d46, d49) in MODELS.items():
        S = {**news_speeds(d46, "exp46_*_s?of[24]"), **news_speeds(d49, "exp49_*_s?of4")}
        langs = sorted(l for l in S if l != "English")
        x = [T[tk][l] for l in langs]
        out[m] = {"label": label, "langs": langs, "tax": x, "eng": S.get("English"),
                  "speed": {v: [S[l][v] for l in langs] for v, _ in VARS},
                  "rho": {v: float(spearmanr(x, [S[l][v] for l in langs]).statistic) for v, _ in VARS},
                  "wins": sum(S[l]["L4cap"] >= max(S[l][v] for v in ("pld", "tr", "goose_off")) for l in langs)}
        print(m, len(langs), "langs; rho", {v: round(r, 2) for v, r in out[m]["rho"].items()}, "wins", out[m]["wins"])
    json.dump(out, open(os.path.join(RES, "tax28.json"), "w", encoding="utf-8"), indent=1)

    style = {"pld": "draw=grayc, mark=square*, mark options={fill=grayc!35}",
             "tr": "draw=recc, mark=triangle*, mark options={fill=recc!40}",
             "goose_off": "draw=retc, mark=diamond, mark options={fill=white}",
             "L4cap": "draw=copyc, mark=*, mark options={fill=copyc}"}
    L = [r"\begin{figure*}[t]", r"\centering", r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=5 by 1, horizontal sep=0.5cm}, width=0.238\textwidth, height=4.4cm,",
         r"  xmode=log, ymode=log, log basis x=2, xmin=0.9, xmax=12, xtick={1,2,4,8}, xticklabels={1,2,4,8},",
         r"  ytick={1.5,2,3,4,6,8,12}, yticklabels={1.5,2,3,4,6,8,12}, ymin=1.2, ymax=16,",
         r"  tick label style={font=\scriptsize}, label style={font=\footnotesize}, title style={font=\footnotesize, yshift=-1ex},",
         r"  xlabel={Token tax}, grid=major, grid style={gray!20}, every axis plot/.append style={mark size=1.3pt}]"]
    for i, (m, o) in enumerate(out.items()):
        opts = f"title={{{o['label']}}}" + (", ylabel={News speedup over plain}" if i == 0 else "")
        opts += (", legend to name=taxleg, legend columns=5, legend style={font=\\scriptsize, draw=none, "
                 "/tikz/every even column/.append style={column sep=8pt}}" if i == 0 else "")
        L.append(f"\\nextgroupplot[{opts}]")
        for v, name in VARS:
            pts = " ".join(f"({x:.3f},{y:.3f})" for x, y in zip(o["tax"], o["speed"][v]))
            L.append(f"\\addplot[{style[v]}, only marks] coordinates {{{pts}}};")
            if i == 0:
                L.append(f"\\addlegendentry{{{name if v != 'L4cap' else chr(92) + 'ours{}'}}}")
            b = np.polyfit(np.log(o["tax"]), np.log(o["speed"][v]), 1)
            xs = np.exp(np.linspace(np.log(min(o["tax"])), np.log(max(o["tax"])), 2))
            L.append(f"\\addplot[{style[v].split(',')[0]}, no marks, sharp plot, thick, forget plot] coordinates {{"
                     + " ".join(f"({a:.3f},{np.exp(np.polyval(b, np.log(a))):.3f})" for a in xs) + "};")
        if o["eng"]:
            L.append(f"\\addplot[black, dashed, no marks, sharp plot, forget plot] coordinates "
                     f"{{(0.9,{o['eng']['L4cap']:.3f}) (12,{o['eng']['L4cap']:.3f})}};")
    L += [r"\end{groupplot}", r"\end{tikzpicture}", r"\\[1pt]\pgfplotslegendfromname{taxleg}"]
    rr = "; ".join(f"{o['label']}: " + ", ".join(f"{name.replace('CopyRecycle', chr(92) + 'ours{}')} {o['rho'][v]:+.2f}"
                                                   for v, name in VARS) for o in out.values())
    wins = ", ".join(str(o["wins"]) for o in out.values())
    L += [r"\caption{\textbf{The copy refund across 28 languages.} News speedup over plain decoding against the token "
          r"tax (FLORES-200 tokens relative to English, model's own tokenizer; log axes) for the 11 languages of the main "
          r"benchmark and 17 further, mostly low-resource ones. Lines: log-log fits; dashed: \ours{} on English news. "
          r"Copying drafters gain more the more tokens a language spends, recycling alone barely does. Spearman $\rho$ with "
          r"the tax: " + rr + r".}", r"\label{fig:tax28}", r"\end{figure*}"]
    open(os.path.join(GEN, "tax28.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote figures/tax28.tex")


if __name__ == "__main__":
    main()
