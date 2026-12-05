"""HumanEval pass@1 of plain decoding and every method on exp46 (the first 60 HumanEval problems, 256 new tokens).
Each reply is turned into a program (code block of the reply; if it does not define the entry point, the prompt is
prepended), followed by the official tests, and run in a separate isolated Python process with a 10 s timeout.
Output: results/humaneval_exp46.txt
Run: python code/analysis_humaneval.py
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
MODELS = {"qwen3-4b": ("kaggle_exp46_qwen3_4b_a", "Qwen/Qwen3-4B"),
          "qwen3-1.7b": ("kaggle_exp46_qwen3_17b_a", "Qwen/Qwen3-1.7B"),
          "llama3.2-3b": ("kaggle_exp46_llama32_3b_a_r2", "unsloth/Llama-3.1-8B-Instruct"),
          "qwen3-8b": ("kaggle_exp50_qwen3_8b_[b-e]", "Qwen/Qwen3-8B"),
          "mistral-nemo-12b": ("kaggle_exp52_main_[acdi]", "unsloth/Mistral-Nemo-Instruct-2407")}
VARS = ["plain", "pld", "goose_off", "tr", "L4", "L4cap"]
BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|$)", re.S)


def problems():
    from datasets import load_dataset
    return list(load_dataset("openai/openai_humaneval", split="test"))


def program(reply, p):
    m = BLOCK.search(reply)
    code = m.group(1) if m else reply
    if f"def {p['entry_point']}" not in code:
        code = p["prompt"] + code
    else:
        head = "\n".join(ln for ln in p["prompt"].splitlines() if ln.startswith(("import ", "from ")))
        code = head + "\n" + code
    return code + "\n\n" + p["test"] + f"\n\ncheck({p['entry_point']})\n"


def passes(src, work):
    f = os.path.join(work, "prog.py")
    open(f, "w", encoding="utf-8").write(src)
    try:
        r = subprocess.run([sys.executable, "-I", f], cwd=work, capture_output=True, timeout=10)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def main():
    P = problems()
    L = []
    work = tempfile.mkdtemp(prefix="he_")
    for m, (d, tk) in MODELS.items():
        tok = AutoTokenizer.from_pretrained(tk, local_files_only=True)
        outs = [json.loads(line) for f in sorted(glob.glob(os.path.join(ROOT, d, "specdec_results", "exp46_*_s?of[24]",
                                                                     "outputs.jsonl")))
                for line in open(f, encoding="utf-8")]
        he = [o for o in outs if o["lang"] == "HumanEval"]
        cache, res = {}, {v: 0 for v in VARS}
        flips = {v: [0, 0] for v in VARS}          # (plain passes, method fails), (plain fails, method passes)
        for o in he:
            p = P[o["i"]]
            ok = {}
            for v in VARS:
                if v not in o:
                    continue
                key = tuple(o[v])
                if key not in cache:
                    cache[key] = passes(program(tok.decode(o[v], skip_special_tokens=True), p), work)
                ok[v] = cache[key]
                res[v] += ok[v]
            for v in VARS[1:]:
                if v in ok:
                    flips[v][0] += ok["plain"] and not ok[v]
                    flips[v][1] += ok[v] and not ok["plain"]
        L.append(f"== {m}: {len(he)} HumanEval problems, pass@1 " + ", ".join(f"{v} {res[v]}" for v in VARS))
        L.append("   discordant vs plain (plain-only pass, method-only pass): " +
                 ", ".join(f"{v} {flips[v][0]}/{flips[v][1]}" for v in VARS[1:]))
    text = "\n".join(L)
    print(text)
    open(os.path.join(ROOT, "humaneval_exp46.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
