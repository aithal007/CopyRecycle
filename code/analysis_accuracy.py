"""Task accuracy and exactness-threshold sensitivity on exp46 (fixed in advance 2026-11-28 in the experiment log).
ACCURACY: GSM8K + MGSM answers (last number) of each method vs plain; PASS if <= 1 changed answer per model and method.
THRESHOLD: share of differing outputs that first differ at a near-tie, for several gap thresholds.
Run: python code/analysis_accuracy.py   (needs the Qwen3 and Llama tokenizers in the HF cache)
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "analyze"]   # analysis-only imports of the experiment modules
from transformers import AutoTokenizer  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
MODELS = {"qwen3-4b": ("kaggle_exp46_qwen3_4b_a", "Qwen/Qwen3-4B"),
          "qwen3-1.7b": ("kaggle_exp46_qwen3_17b_a", "Qwen/Qwen3-1.7B"),
          "llama3.2-3b": ("kaggle_exp46_llama32_3b_a_r2", "unsloth/Llama-3.1-8B-Instruct"),
          "qwen3-8b": ("kaggle_exp50_qwen3_8b_[b-e]", "Qwen/Qwen3-8B"),
          "mistral-nemo-12b": ("kaggle_exp52_main_[acdi]", "unsloth/Mistral-Nemo-Instruct-2407")}
VARS = ["pld", "goose_off", "tr", "L4", "L4cap"]
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def answer(text):
    nums = NUM.findall(text.replace("٫", "."))
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def gold():
    """Gold answers by key and prompt index (results/gold_math: GSM8K test.jsonl and MGSM tsv, as fetched by exp34)."""
    g = os.path.join(ROOT, "gold_math")
    G = {("GSM8K", i): json.loads(line)["answer"].split("####")[-1].strip().replace(",", "")
         for i, line in enumerate(open(os.path.join(g, "gsm8k_test.jsonl"), encoding="utf-8"))}
    for f in glob.glob(os.path.join(g, "mgsm_*.tsv")):
        lg = os.path.basename(f)[5:-4]
        rows = [line.rstrip("\n").split("\t") for line in open(f, encoding="utf-8") if line.strip()]
        G.update({(f"MGSM|{lg}", i): r[-1].strip().replace(",", "") for i, r in enumerate(rows)})
    return G


def correct(ans, g):
    try:
        return ans is not None and abs(float(ans) - float(g)) < 1e-6
    except ValueError:
        return False


def main():
    G = gold()
    L, ok = [], True
    for m, (d, tk) in MODELS.items():
        tok = AutoTokenizer.from_pretrained(tk, local_files_only=True)
        folders = sorted(glob.glob(os.path.join(ROOT, d, "specdec_results", "exp46_*_s?of[24]")))
        outs = [json.loads(line) for f in folders for line in open(os.path.join(f, "outputs.jsonl"), encoding="utf-8")]
        same = {v: sum(o[v] == o["plain"] for o in outs if v in o) for v in VARS}
        n = len(outs)
        math = [o for o in outs if o["lang"] == "GSM8K" or o["lang"].startswith("MGSM")]
        ch = {}
        for v in VARS:
            ch[v] = [(o["lang"], o["i"]) for o in math if v in o and o[v] != o["plain"] and
                     answer(tok.decode(o[v], skip_special_tokens=True)) !=
                     answer(tok.decode(o["plain"], skip_special_tokens=True))]
        acc = {v: sum(correct(answer(tok.decode(o[v], skip_special_tokens=True)), G[o["lang"], o["i"]])
                      for o in math if v in o) for v in ["plain"] + VARS}
        bad = {v: acc[v] - acc["plain"] for v in VARS if abs(acc[v] - acc["plain"]) > 1}
        ok &= not bad
        L.append(f"== {m}: {n} bench outputs, {len(math)} GSM8K/MGSM")
        L.append("identical to plain: " + ", ".join(f"{v} {same[v]}/{n}" for v in VARS))
        L.append("GOLD accuracy (last number, %d problems): " % len(math) +
                 ", ".join(f"{v} {acc[v]}" for v in ["plain"] + VARS) + f"; |diff| > 1: {bad or 'none'}")
        L.append("math answers changed vs plain: " + ", ".join(f"{v} {len(ch[v])}" for v in VARS) +
                 (f"  {ch}" if any(ch.values()) else ""))
        import exp43_ccr as x43  # noqa: E402
        rows = x43.load_rows(folders)
        divs = [dd for r in rows for v, dd in r.get("div", {}).items() if dd[1] is not None]
        ours = [dd for r in rows for v, dd in r.get("div", {}).items() if v in ("L4", "L4cap") and dd[1] is not None]
        for name, ds in (("all methods", divs), ("L4+L4cap", ours)):
            L.append(f"near-tie share ({name}, {len(ds)} differing): " +
                     ", ".join(f"t={t} {sum(x[1] < t and x[2] for x in ds) / max(1, len(ds)):.2f}"
                               for t in (0.01, 0.05, 0.1, 0.2)))
    L.append(f"ACCURACY (gold accuracy within +-1 problem of plain, every model and method): {'PASS' if ok else 'FAIL'}")
    text = "\n".join(L)
    print(text)
    open(os.path.join(ROOT, "accuracy_exp46.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
