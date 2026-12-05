"""Exp49 rule 6, step 1 (run before any exp49 result exists): freeze out-of-sample predictions of CopyRecycle's speedup
for the 17 new languages from text-only features, with the theory-v2 model fitted on the exp46 cells of each model.
Features (as analysis_theory_v2.py): TAX = Qwen3 tokens of FLORES-200 devtest / English tokens; REFCOPY = prompt-lookup
tokens per round when replaying the human reference (XL-Sum summary, Aya target, FLORES translation) against the prompt,
first 12 prompts of each key in the exp49 prompt order.
Output: results/exp49_features.json, results/exp49_predictions.json
Run: python code/exp49_predict.py
"""
import io
import json
import os
import sys
import tarfile
import urllib.request
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis_theory_v2 as th  # noqa: E402

RES = os.path.join(HERE, "..", "results")
LR = {"Swahili": ("swahili", "swh", "swh_Latn"), "Amharic": ("amharic", "amh", "amh_Ethi"),
      "Yoruba": ("yoruba", "yor", "yor_Latn"), "Hausa": ("hausa", "hau", "hau_Latn"),
      "Somali": ("somali", "som", "som_Latn"), "Igbo": ("igbo", "ibo", "ibo_Latn"),
      "Persian": ("persian", "pes", "pes_Arab"), "Urdu": ("urdu", "urd", "urd_Arab"),
      "Pashto": ("pashto", "pbt", "pbt_Arab"), "Turkish": ("turkish", "tur", "tur_Latn"),
      "Kyrgyz": ("kyrgyz", "kir", "kir_Cyrl"), "Ukrainian": ("ukrainian", "ukr", "ukr_Cyrl"),
      "Serbian": ("serbian_cyrillic", "srp", "srp_Cyrl"), "Burmese": ("burmese", "mya", "mya_Mymr"),
      "Indonesian": ("indonesian", "ind", "ind_Latn"), "Nepali": ("nepali", "npi", "npi_Deva"),
      "Sinhala": ("sinhala", "sin", "sin_Sinh")}   # identical to code/exp49_lowres.py (same order)
EXP46 = {"qwen3-4b": "kaggle_exp46_qwen3_4b_a", "qwen3-1.7b": "kaggle_exp46_qwen3_17b_a",
         "llama3.2-3b": "kaggle_exp46_llama32_3b_a_r2"}
N = th.N


def xlsum_rows(name):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("csebuetnlp/xlsum", f"data/{name}_XLSum_v2.0.tar.bz2", repo_type="dataset")
    with tarfile.open(path, "r:bz2") as tf:
        mem = next(x for x in tf.getmembers() if x.name.endswith(f"{name}_test.jsonl"))
        rows = [json.loads(ln) for ln in tf.extractfile(mem).read().decode("utf-8").splitlines() if ln.strip()]
    rows = [r for r in rows if len(r["text"]) >= 400]
    order = np.random.default_rng(0).permutation(len(rows))
    return [rows[i] for i in order[:N]]


def features():
    path = os.path.join(RES, "exp49_features.json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    raw = urllib.request.urlopen(th.FLORES_URL, timeout=600).read()
    fl = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for l, c in [("English", "eng_Latn")] + [(l, v[2]) for l, v in LR.items()]:
            mem = next(m for m in tf.getmembers() if m.name.endswith(f"devtest/{c}.devtest"))
            fl[l] = tf.extractfile(mem).read().decode("utf-8").splitlines()
    en_tok = sum(len(th.ids(s)) for s in fl["English"])
    F = {"TAX": {l: sum(len(th.ids(s)) for s in fl[l]) / en_tok for l in LR}, "REFCOPY": {}}
    for l, (xs, _, _) in LR.items():
        F["REFCOPY"][f"NEWS|{l}"] = float(np.mean([th.refcopy(
            th.tok.decode(th.ids(r["text"])[:th.ART_TOKENS], skip_special_tokens=True), r["summary"])
            for r in xlsum_rows(xs)]))
    from datasets import load_dataset
    rng = np.random.default_rng(0)
    aya = load_dataset("CohereForAI/aya_dataset", split="train")
    for lang, code in {"English": "eng", **{l: v[1] for l, v in LR.items()}}.items():   # exp49 order
        rows = [r for r in aya if r["language_code"] == code and 20 <= len(r["inputs"]) <= 400]
        sel = [rows[i] for i in rng.permutation(len(rows))[:2 * N]][:N]       # exp49 draws 24, uses the first 12 here
        if lang != "English":
            F["REFCOPY"][f"CHAT|{lang}"] = float(np.mean([th.refcopy(r["inputs"], r["targets"]) for r in sel]))
    en = fl["English"]
    for l in LR:
        F["REFCOPY"][f"TRANS|{l}"] = float(np.mean([th.refcopy(" ".join(en[i:i + 3]), " ".join(fl[l][i:i + 3]))
                                                    for i in range(0, 3 * N, 3)]))
    json.dump(F, open(path, "w", encoding="utf-8"), indent=1)
    return F


def exp46_speeds(folder):
    acc = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    base = os.path.join(RES, folder, "specdec_results")
    for d in os.listdir(base):
        if d.startswith("exp46_") and not d.endswith("trial"):
            for line in open(os.path.join(base, d, "text.jsonl"), encoding="utf-8"):
                r = json.loads(line)
                if "time" in r and "L4cap" in r["time"]:
                    a = acc[r["lang"]]
                    a[0] += r["time"]["plain"]; a[1] += r["tokens"]; a[2] += r["time"]["L4cap"]; a[3] += r["ntok"]["L4cap"]
    return {k: (a[0] / a[1]) / (a[2] / a[3]) for k, a in acc.items()}


def main():
    old = json.load(open(th.CACHE, encoding="utf-8"))
    new = features()
    out = {"features": new, "fit": {}, "pred": {}}
    for m, folder in EXP46.items():
        S = exp46_speeds(folder)
        cells = [(k, old["TAX"][k.split("|")[1]], rc, S[k]) for k, rc in old["REFCOPY"].items() if k in S]
        X = np.array([[1.0, np.log(t), np.log(r)] for _, t, r, _ in cells])
        y = np.log([s for *_, s in cells])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        out["fit"][m] = {"n_cells": len(cells), "beta": beta.tolist()}
        out["pred"][m] = {k: float(np.exp(beta @ [1.0, np.log(new["TAX"][k.split("|")[1]]), np.log(rc)]))
                          for k, rc in new["REFCOPY"].items()}
        print(m, len(cells), "cells, beta", np.round(beta, 3).tolist())
    print("TAX", {l: round(x, 2) for l, x in sorted(new["TAX"].items(), key=lambda x: x[1])})
    json.dump(out, open(os.path.join(RES, "exp49_predictions.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
