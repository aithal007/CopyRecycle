"""Why did the vocabulary extension work for Indic (exp4/exp7) but not for Russian, Arabic, Thai, Japanese, Korean,
Vietnamese (exp8)? CPU only, no model weights.

For Qwen3-1.7B's tokenizer and the AngelSlim EAGLE-3 head's 32k draft vocabulary:
  1. Rebuild the exp8 / exp7 extension exactly as exp3.choose_vocabs does (same training text), and report how many new
     tokens each language got and the share of its tokens still outside the extended vocabulary, on held-out Wikipedia text.
  2. Tail length: on Wikipedia text, how many extra tokens (most frequent first) a language needs to bring its
     outside-vocabulary share down to 10% / 5%. A short tail means a cheap fix; a long tail needs much more.

Run from kv/specdec_paper:  python -u code/check_extension_coverage.py
"""
import os
import sys

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
WIKI = {"English": "en", "Hindi": "hi", "Bengali": "bn", "Tamil": "ta", "Telugu": "te", "Marathi": "mr",
        "Russian": "ru", "Arabic": "ar", "Thai": "th", "Japanese": "ja", "Korean": "ko", "Vietnamese": "vi"}
CHARS = 200_000
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "extension_coverage.txt")


def wiki(code):
    from datasets import load_dataset
    buf = []
    for row in load_dataset("wikimedia/wikipedia", f"20231101.{code}", split="train", streaming=True):
        buf.append(row["text"])
        if sum(map(len, buf)) > 2 * CHARS:
            break
    t = "\n".join(buf)
    return t[CHARS: 2 * CHARS]  # skip the first articles; any text, it is only for counting tokens


def union_vocab(langset, tok, t2d):
    """Same selection as exp3.choose_vocabs (union48k / union_frozen), from that run's training text."""
    os.environ["SPEC_LANGSET"] = langset
    for m in [k for k in list(sys.modules) if k.startswith("exp")]:
        del sys.modules[m]
    import exp3_train_draft_head as x
    import exp1_eagle3_languages as e
    data = x.train_texts(100, x.TRAIN_PER_LANG)
    V = t2d.shape[0]
    freq = {}
    for lang, pairs in data.items():
        c = torch.zeros(V)
        for _, a in pairs:
            c += torch.bincount(torch.tensor(tok(a, add_special_tokens=False).input_ids, dtype=torch.long), minlength=V)[:V].float()
        freq[lang] = c / c.sum().clamp_min(1)
    orig = t2d.nonzero().squeeze(1)
    indf = torch.stack([freq[l] for l in freq if l != "English"]).mean(0)
    indf[orig] = -1
    k = int((indf > 0).sum().clamp(max=x.EXTRA))
    new = indf.topk(k).indices
    allowed = t2d.clone()
    allowed[new] = True
    return allowed, new, {l: len(p) for l, p in data.items()}


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    sd = torch.load(hf_hub_download("AngelSlim/Qwen3-1.7B_eagle3", "pytorch_model.bin"), map_location="cpu", weights_only=True)
    t2d = sd["t2d"].bool()
    lines = ["Qwen3-1.7B tokenizer, AngelSlim EAGLE-3 head (32k draft vocabulary). Held-out Wikipedia text, ~200k characters each.", ""]
    ext = {}
    for langset in ("indic", "world"):
        allowed, new, ndocs = union_vocab(langset, tok, t2d)
        ext[langset] = allowed
        lines.append(f"[{langset}] extension adds {len(new)} tokens; training documents per language {ndocs}")
    lines += ["", f"{'language':<11}{'outside 32k':>12}{'after ext.':>12}{'new tokens needed for <=10% / <=5% outside':>46}"]
    for lang, code in WIKI.items():
        try:
            text = wiki(code)
        except Exception as ex:
            lines.append(f"{lang:<11} text unavailable ({type(ex).__name__})")
            continue
        ids = torch.tensor(tok(text, add_special_tokens=False).input_ids)
        out0 = float((~t2d[ids]).float().mean())
        langset = "indic" if lang in ("Hindi", "Bengali", "Tamil", "Telugu", "Marathi") else "world"
        out1 = float((~ext[langset][ids]).float().mean()) if lang != "English" else float((~ext["world"][ids]).float().mean())
        miss = ids[~t2d[ids]]
        counts = np.sort(np.bincount(miss.numpy()))[::-1]
        counts = counts[counts > 0]
        need = []
        for target in (0.10, 0.05):
            covered_needed = max(0.0, out0 - target) * len(ids)
            cum = np.cumsum(counts)
            n = int(np.searchsorted(cum, covered_needed) + 1) if covered_needed > 0 else 0
            need.append(f"{n}" if covered_needed <= cum[-1] else f">{len(counts)} (all {len(counts)} seen)")
        lines.append(f"{lang:<11}{100 * out0:>11.1f}%{100 * out1:>11.1f}%{need[0]:>24} /{need[1]:>20}")
        print(lines[-1], flush=True)
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
