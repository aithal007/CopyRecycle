"""How many tokens of each language can an EAGLE-3 drafter never propose?

EAGLE-3 heads predict over a reduced "draft vocabulary" (t2d / d2t tables in the checkpoint). A target token outside it can
never be drafted, so every such position is a guaranteed rejection. This reads only those tables from public checkpoints
(HTTP range requests on the safetensors file, no weights downloaded) and tokenizes text in several languages.

Run from kv/specdec_paper:  python -u code/check_draft_vocab_coverage.py
"""
import json
import os
import struct

import numpy as np
import requests
from transformers import AutoTokenizer

HEADS = {
    "RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3": "unsloth/Llama-3.1-8B-Instruct",
    "RedHatAI/Qwen3-8B-speculator.eagle3": "Qwen/Qwen3-8B",
    "deepseek-ai/eagle3_qwen3_8b_ttt7": "Qwen/Qwen3-8B",
    "AngelSlim/Qwen3-4B_eagle3": "Qwen/Qwen3-4B",
    "taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3": "Qwen/Qwen3-4B-Instruct-2507",
    "thoughtworks/Qwen2.5-7B-Instruct-Eagle3": "Qwen/Qwen2.5-7B-Instruct",
}
WIKI = {"English": "en", "Hindi": "hi", "Bengali": "bn", "Tamil": "ta", "Telugu": "te", "Marathi": "mr", "Kannada": "kn"}
CHARS = 200_000
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "draft_vocab_coverage.txt")
DTYPES = {"BOOL": np.bool_, "I64": np.int64, "I32": np.int32, "U8": np.uint8}


def read_tables(repo):
    url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors"
    n = struct.unpack("<Q", requests.get(url, headers={"Range": "bytes=0-7"}, timeout=60).content)[0]
    header = json.loads(requests.get(url, headers={"Range": f"bytes=8-{7 + n}"}, timeout=60).content)
    out = {}
    for key, meta in header.items():
        if key.split(".")[-1] in ("t2d", "d2t") and meta.get("dtype") in DTYPES:
            a, b = meta["data_offsets"]
            raw = requests.get(url, headers={"Range": f"bytes={8 + n + a}-{8 + n + b - 1}"}, timeout=120).content
            out[key.split(".")[-1]] = np.frombuffer(raw, dtype=DTYPES[meta["dtype"]])
    return out


def draft_set(tables, vocab):
    if "t2d" in tables:
        return np.where(tables["t2d"].astype(bool))[0]
    d2t = tables["d2t"]
    return d2t + np.arange(len(d2t))


def texts():
    from datasets import load_dataset
    out = {}
    for name, code in WIKI.items():
        buf = []
        for row in load_dataset("wikimedia/wikipedia", f"20231101.{code}", split="train", streaming=True):
            buf.append(row["text"])
            if sum(map(len, buf)) > CHARS:
                break
        out[name] = "\n".join(buf)[:CHARS]
    for repo, col in (("findnitai/english-to-hinglish", None), ("l3cube-pune/hing-mbert-mixed", None)):
        try:
            buf = []
            for row in load_dataset(repo, split="train", streaming=True):
                vals = row.get("translation", row)
                s = vals.get("hi_ng") if isinstance(vals, dict) and "hi_ng" in vals else None
                if s is None:
                    s = next((v for k, v in (vals.items() if isinstance(vals, dict) else []) if isinstance(v, str) and k not in ("en",)), None)
                if s:
                    buf.append(s)
                if sum(map(len, buf)) > CHARS:
                    break
            if buf:
                out["Hinglish (romanized code-mix)"] = "\n".join(buf)[:CHARS]
                print("Hinglish from", repo, "sample:", buf[0][:80], flush=True)
                break
        except Exception as e:
            print("Hinglish source failed:", repo, type(e).__name__, str(e)[:100], flush=True)
    return out


def main():
    data = texts()
    lines = ["Share of target tokens that the EAGLE-3 drafter can never propose (outside its draft vocabulary).",
             f"Text: first ~{CHARS // 1000}k characters of Wikipedia per language (2023-11-01 dump); Hinglish from a public corpus.", ""]
    for repo, tok_name in HEADS.items():
        try:
            tables = read_tables(repo)
            tok = AutoTokenizer.from_pretrained(tok_name)
            allowed = np.zeros(len(tok) + 1024, dtype=bool)
            ds = draft_set(tables, len(tok))
            allowed[ds[ds < len(allowed)]] = True
        except Exception as e:
            lines.append(f"{repo}: could not read ({type(e).__name__}: {str(e)[:100]})")
            continue
        lines.append(f"{repo}  (target tokenizer {tok_name}, draft vocabulary {len(ds)} of {len(tok)})")
        for lang, text in data.items():
            ids = np.array(tok(text, add_special_tokens=False).input_ids)
            miss = (~allowed[ids]).mean()
            per_char = len(ids) / len(text)
            lines.append(f"  {lang:<30} outside draft vocab {100 * miss:5.1f}%   tokens per character {per_char:.2f}")
        lines.append("")
        print("\n".join(lines[-len(data) - 2:]), flush=True)
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
