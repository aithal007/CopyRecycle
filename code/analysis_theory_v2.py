"""Theory v2 (fixed in advance 2026-11-27 in the experiment log): predict measured speedups from exogenous text only.

Predictors (no model output, no drafter, no timing):
  TAX      Qwen3 tokens of the FLORES-200 devtest text in the language / tokens of the parallel English text.
  REFCOPY  prompt-lookup (3/2/1-gram, earliest match, <= 24 tokens) tokens per round when greedily replaying the HUMAN
           reference answer against the prompt: XL-Sum summary vs article (NEWS), Aya target vs input (CHAT),
           FLORES reference translation vs English source (TRANS). Same prompt selection as the runs (n = 12).
Targets: speedups of L4cap, L4, goose_off, tr per (model, task, language) from exp44 text.jsonl.
Models: M0 log TAX; M1 log TAX + log REFCOPY; leave-one-language-out R^2.
Run: python code/analysis_theory_v2.py
"""
import io
import json
import os
import sys
import tarfile
import urllib.request
from collections import defaultdict

import numpy as np
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.join(HERE, "..", "results")
CACHE = os.path.join(ROOT, "theory_v2_features.json")
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES = {"English": "eng_Latn", "Hindi": "hin_Deva", "Bengali": "ben_Beng", "Tamil": "tam_Taml", "Telugu": "tel_Telu",
          "Marathi": "mar_Deva", "Russian": "rus_Cyrl", "Arabic": "arb_Arab", "Thai": "tha_Thai", "Japanese": "jpn_Jpan",
          "Korean": "kor_Hang", "Vietnamese": "vie_Latn"}
AYA = {"English": "eng", "Hindi": "hin", "Bengali": "ben", "Tamil": "tam", "Telugu": "tel", "Marathi": "mar",
       "Hinglish": None, "Russian": "rus", "Arabic": "arb", "Thai": "tha", "Japanese": "jpn", "Korean": "kor",
       "Vietnamese": "vie"}           # same order as exp43 (e.LANGS = indic + world): the shared rng depends on it
N, ART_TOKENS, GEN, SPINE = 12, 300, 128, 24
RUNS = {"1.7B": ["kaggle_exp44_qwen3_17b_a"], "4B": ["kaggle_exp44_qwen3_4b_a", "kaggle_exp44_qwen3_4b_b"]}
VARS = ["L4cap", "L4", "goose_off", "tr"]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)


def ids(text):
    return tok(text, add_special_tokens=False).input_ids


def pld_match(seq, kmax=SPINE, ngram_max=3):
    a = np.asarray(seq)
    L = len(a)
    for n in range(min(ngram_max, L - 1), 0, -1):
        win = np.lib.stride_tricks.sliding_window_view(a[:L - 1], n)
        hits = np.flatnonzero((win == a[L - n:]).all(1))
        if len(hits):
            s = int(hits[0]) + n
            return a[s:s + kmax].tolist()
    return []


def refcopy(prompt, ref):
    P, R = ids(prompt), ids(ref)[:GEN]
    n = rounds = 0
    while n < len(R):
        ch = pld_match(P + R[:n])
        a = 0
        while a < len(ch) and n + a < len(R) and ch[a] == R[n + a]:
            a += 1
        n += a + 1
        rounds += 1
    return len(R) / max(1, rounds)


# ------------------------------------------------------------------------------------------------ features
def flores_lines():
    raw = urllib.request.urlopen(FLORES_URL, timeout=600).read()
    out = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for l, c in FLORES.items():
            mem = next(m for m in tf.getmembers() if m.name.endswith(f"devtest/{c}.devtest"))
            out[l] = tf.extractfile(mem).read().decode("utf-8").splitlines()
    return out


def xlsum_rows(lang):
    from huggingface_hub import hf_hub_download
    name = lang.lower()
    path = hf_hub_download("csebuetnlp/xlsum", f"data/{name}_XLSum_v2.0.tar.bz2", repo_type="dataset")
    with tarfile.open(path, "r:bz2") as tf:
        mem = next(x for x in tf.getmembers() if x.name.endswith(f"{name}_test.jsonl"))
        rows = [json.loads(ln) for ln in tf.extractfile(mem).read().decode("utf-8").splitlines() if ln.strip()]
    rows = [r for r in rows if len(r["text"]) >= 400]
    order = np.random.default_rng(0).permutation(len(rows))
    return [rows[i] for i in order[:N]]


def aya_rows():
    from datasets import load_dataset
    rng = np.random.default_rng(0)
    aya = load_dataset("CohereForAI/aya_dataset", split="train")
    out = {}
    for lang, code in AYA.items():
        if code is None:
            continue
        rows = [r for r in aya if r["language_code"] == code and 20 <= len(r["inputs"]) <= 400]
        out[lang] = [rows[i] for i in rng.permutation(len(rows))[:N]]
    return out


def features():
    if os.path.exists(CACHE):
        return json.load(open(CACHE, encoding="utf-8"))
    fl = flores_lines()
    en_tok = sum(len(ids(s)) for s in fl["English"])
    F = {"TAX": {l: sum(len(ids(s)) for s in fl[l]) / en_tok for l in FLORES}, "REFCOPY": {}}
    for l in FLORES:
        arts = xlsum_rows(l)
        F["REFCOPY"][f"NEWS|{l}"] = float(np.mean([refcopy(
            tok.decode(ids(r["text"])[:ART_TOKENS], skip_special_tokens=True), r["summary"]) for r in arts]))
    for l, rows in aya_rows().items():
        F["REFCOPY"][f"CHAT|{l}"] = float(np.mean([refcopy(r["inputs"], r["targets"]) for r in rows]))
    en = fl["English"]
    for l in FLORES:
        if l == "English":
            continue
        F["REFCOPY"][f"TRANS|{l}"] = float(np.mean([refcopy(" ".join(en[i:i + 3]), " ".join(fl[l][i:i + 3]))
                                                    for i in range(0, 3 * N, 3)]))
    json.dump(F, open(CACHE, "w", encoding="utf-8"), indent=1)
    return F


# ------------------------------------------------------------------------------------------------ targets
def speeds(folders):
    acc = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for fo in folders:
        base = os.path.join(ROOT, fo, "specdec_results")
        for d in os.listdir(base):
            if "_s" in d and "of2" in d and not d.endswith("trial"):
                for line in open(os.path.join(base, d, "text.jsonl"), encoding="utf-8"):
                    r = json.loads(line)
                    if "time" not in r:
                        continue
                    for v in VARS:
                        if v in r["time"]:
                            a = acc[fo, r["lang"], v]
                            a[0] += r["time"]["plain"]; a[1] += r["tokens"]; a[2] += r["time"][v]; a[3] += r["ntok"][v]
    S = defaultdict(list)
    for (fo, k, v), a in acc.items():
        S[k, v].append((a[0] / a[1]) / (a[2] / a[3]))
    return {kv: float(np.exp(np.mean(np.log(x)))) for kv, x in S.items()}


def lolo(cells, cols, v):
    y = np.log([c[v] for c in cells])
    X = np.array([[1.0] + [np.log(c[k]) for k in cols] for c in cells])
    pred = np.zeros(len(y))
    for lang in {c["lang"] for c in cells}:
        tr = [i for i, c in enumerate(cells) if c["lang"] != lang]
        te = [i for i, c in enumerate(cells) if c["lang"] == lang]
        beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
        pred[te] = X[te] @ beta
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(r2), beta


def main():
    F = features()
    L = ["Theory v2 (exogenous predictors)", "TAX " + ", ".join(f"{l} {x:.2f}" for l, x in F["TAX"].items()), ""]
    ok_all = True
    for model, folders in RUNS.items():
        S = speeds(folders)
        cells = []
        for k, rc in F["REFCOPY"].items():
            task, lang = k.split("|")
            if all((k, v) in S for v in VARS):
                cells.append(dict(key=k, task=task, lang=lang, TAX=F["TAX"][lang], REFCOPY=rc, **{v: S[k, v] for v in VARS}))
        L.append(f"[{model}] {len(cells)} cells, {len({c['lang'] for c in cells})} languages")
        for c in sorted(cells, key=lambda c: c["key"]):
            L.append(f"  {c['key']:<18} TAX {c['TAX']:.2f} REFCOPY {c['REFCOPY']:.2f} | " +
                     " ".join(f"{v} {c[v]:.2f}" for v in VARS))
        for v in VARS:
            r0, b0 = lolo(cells, ["TAX"], v)
            r1, b1 = lolo(cells, ["TAX", "REFCOPY"], v)
            L.append(f"  {v:<9} M0 R^2 {r0:+.3f} | M1 R^2 {r1:+.3f} coef (const, logTAX, logREFCOPY) "
                     f"{np.round(b1, 3).tolist()}")
            if v == "L4cap":
                ok = r1 >= 0.60 and r1 >= r0 + 0.20
                ok_all &= ok
                L.append(f"  V2 RULE [{model}] L4cap: M1 {r1:.3f} >= 0.60 and >= M0 {r0:.3f} + 0.20 -> "
                         f"{'PASS' if ok else 'FAIL'}")
        L.append("")
    L.append(f"V2 overall -> {'PASS' if ok_all else 'FAIL'}")
    text = "\n".join(L)
    print(text)
    open(os.path.join(ROOT, "theory_v2.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
