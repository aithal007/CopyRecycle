"""Is the EAGLE-3 draft-vocabulary gap specific to Indic, or does it hit every under-represented script?

Same measurement as check_draft_vocab_coverage.py (share of target tokens outside each public head's draft vocabulary,
read from the checkpoint's t2d/d2t tables without downloading weights), over about 35 Wikipedia languages grouped by
script. Also reports tokens per character, since scripts that the tokenizer splits into byte pieces cost more steps.

Run from kv/specdec_paper:  python -u code/check_vocab_coverage_scripts.py
"""
import os
import sys

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_draft_vocab_coverage as c  # noqa: E402

CHARS = 100_000
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "draft_vocab_coverage_scripts.txt")
LANGS = [  # (name, wikipedia code, script)
    ("English", "en", "Latin"), ("French", "fr", "Latin"), ("German", "de", "Latin"), ("Spanish", "es", "Latin"),
    ("Vietnamese", "vi", "Latin"), ("Turkish", "tr", "Latin"), ("Indonesian", "id", "Latin"), ("Swahili", "sw", "Latin"),
    ("Russian", "ru", "Cyrillic"), ("Ukrainian", "uk", "Cyrillic"), ("Greek", "el", "Greek"),
    ("Arabic", "ar", "Arabic"), ("Persian", "fa", "Arabic"), ("Urdu", "ur", "Arabic"), ("Hebrew", "he", "Hebrew"),
    ("Chinese", "zh", "Han"), ("Japanese", "ja", "Japanese"), ("Korean", "ko", "Hangul"),
    ("Thai", "th", "Thai"), ("Burmese", "my", "Myanmar"), ("Khmer", "km", "Khmer"), ("Georgian", "ka", "Georgian"),
    ("Armenian", "hy", "Armenian"), ("Amharic", "am", "Ethiopic"), ("Sinhala", "si", "Sinhala"),
    ("Hindi", "hi", "Devanagari"), ("Marathi", "mr", "Devanagari"), ("Nepali", "ne", "Devanagari"),
    ("Bengali", "bn", "Bengali"), ("Gujarati", "gu", "Gujarati"), ("Punjabi", "pa", "Gurmukhi"), ("Odia", "or", "Odia"),
    ("Tamil", "ta", "Tamil"), ("Telugu", "te", "Telugu"), ("Kannada", "kn", "Kannada"), ("Malayalam", "ml", "Malayalam"),
]


def texts():
    from datasets import load_dataset
    out = {}
    for name, code, script in LANGS:
        try:
            buf = []
            for row in load_dataset("wikimedia/wikipedia", f"20231101.{code}", split="train", streaming=True):
                buf.append(row["text"])
                if sum(map(len, buf)) > CHARS:
                    break
            out[name] = (script, "\n".join(buf)[:CHARS])
            print("text", name, flush=True)
        except Exception as e:
            print("text failed", name, type(e).__name__, str(e)[:80], flush=True)
    return out


def main():
    data = texts()
    res = {}  # (head, lang) -> (outside %, tokens per char)
    heads = []
    for repo, tok_name in c.HEADS.items():
        try:
            tables = c.read_tables(repo)
            tok = AutoTokenizer.from_pretrained(tok_name)
            allowed = np.zeros(len(tok) + 1024, dtype=bool)
            ds = c.draft_set(tables, len(tok))
            allowed[ds[ds < len(allowed)]] = True
        except Exception as e:
            print(f"{repo}: could not read ({type(e).__name__}: {str(e)[:100]})", flush=True)
            continue
        short = repo.split("/")[0] + "/" + repo.split("/")[1][:22]
        heads.append(short)
        for lang, (script, text) in data.items():
            ids = np.array(tok(text, add_special_tokens=False).input_ids)
            res[short, lang] = (100 * float((~allowed[ids]).mean()), len(ids) / len(text))
        print("done", short, flush=True)
    lines = ["Share of target tokens (%) outside each public EAGLE-3 head's draft vocabulary; ~100k characters of Wikipedia per",
             "language (2023-11-01). Columns are heads. Last column: tokens per character for the first head's tokenizer.", "",
             f"{'language':<12}{'script':<12}" + "".join(f"{h[:16]:>17}" for h in heads) + f"{'tok/char':>10}"]
    for lang, (script, _) in data.items():
        row = f"{lang:<12}{script:<12}" + "".join(f"{res[h, lang][0]:>16.1f}%" for h in heads)
        lines.append(row + f"{res[heads[0], lang][1]:>10.2f}")
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
