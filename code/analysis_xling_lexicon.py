"""Cross-field idea E (fixed in advance in the experiment log, 2026-11-26): bilingual-lexicon drafting for translation.
Oracle on FLORES-200 devtest: English source -> reference translation in X (proxy for model output), Qwen3 tokenizer.
bag(source) = MUSE dictionary translations of every source word (plus the source words themselves, for names/numbers).
A reference character span is covered when it equals a bag word (word-bounded in space-delimited scripts, any substring
in Thai/Japanese). A token is covered when all its characters lie in covered spans.
Reports per language: fertility, cover (share of reference tokens covered by dictionary words), ident (covered by the
source words themselves, i.e. what copying the prompt could give), mid (covered tokens that are not the first token of
their word: completable once the word has started), uniq (covered words whose first token picks a unique bag word).
Run: python code/analysis_xling_lexicon.py <dir with flores200_dataset/devtest and en-XX.txt>
"""
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer

LANGS = {"hi": "hin_Deva", "bn": "ben_Beng", "ta": "tam_Taml", "ru": "rus_Cyrl", "ar": "arb_Arab", "ja": "jpn_Jpan",
         "ko": "kor_Hang", "vi": "vie_Latn", "th": "tha_Thai", "tr": "tur_Latn", "uk": "ukr_Cyrl"}
NOSPACE = {"ja", "th"}
WORD = re.compile(r"\w+", re.UNICODE)


def load_dict(path):
    d = defaultdict(set)
    for line in open(path, encoding="utf-8", errors="ignore"):
        p = line.strip().split()
        if len(p) == 2:
            d[p[0].lower()].add(p[1])
    return d


def main(root):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    dv = os.path.join(root, "flores200_dataset", "devtest")
    src = open(os.path.join(dv, "eng_Latn.devtest"), encoding="utf-8").read().splitlines()
    rows = []
    for l, code in LANGS.items():
        ref = open(os.path.join(dv, f"{code}.devtest"), encoding="utf-8").read().splitlines()
        d = load_dict(os.path.join(root, f"en-{l}.txt"))
        T = C = I = M = 0
        words = uniq_ok = uniq_n = 0
        for s, r in zip(src, ref):
            sw = [w.lower() for w in WORD.findall(s)]
            bag = set()
            for w in sw:
                bag |= d.get(w, set())
            ident = set(WORD.findall(s))
            enc = tok(r, add_special_tokens=False, return_offsets_mapping=True)
            offs = enc["offset_mapping"]
            T += len(offs)
            words += len(r.split())

            def spans(vocab):
                cov = np.zeros(len(r), bool)
                starts = []
                if l in NOSPACE:
                    for w in sorted(vocab, key=len, reverse=True):
                        if len(w) < 2:
                            continue
                        for m in re.finditer(re.escape(w), r):
                            if not cov[m.start():m.end()].any():
                                cov[m.start():m.end()] = True
                                starts.append((m.start(), m.end(), w))
                else:
                    for m in WORD.finditer(r):
                        if m.group(0) in vocab:
                            cov[m.start():m.end()] = True
                            starts.append((m.start(), m.end(), m.group(0)))
                return cov, starts

            cov, st = spans(bag)
            covi, _ = spans(ident)
            first_tok = set()
            for a, b, w in st:
                for j, (x, y) in enumerate(offs):
                    if x <= a < max(y, x + 1):
                        first_tok.add(j)
                        break
            # uniqueness: first token of the word identifies one bag word
            bag_first = defaultdict(set)
            for w in bag:
                ids = tok(" " + w if l not in NOSPACE else w, add_special_tokens=False).input_ids
                if ids:
                    bag_first[ids[0]].add(w)
            for a, b, w in st:
                ids = tok(" " + w if l not in NOSPACE else w, add_special_tokens=False).input_ids
                if ids:
                    uniq_n += 1
                    uniq_ok += len(bag_first[ids[0]]) == 1
            for j, (x, y) in enumerate(offs):
                if y > x and cov[x:y].all():
                    C += 1
                    if j not in first_tok:
                        M += 1
                if y > x and covi[x:y].all():
                    I += 1
        fert = T / max(words, 1) if l not in NOSPACE else float("nan")
        rows.append((l, fert, C / T, I / T, M / T, uniq_ok / max(uniq_n, 1)))
        print(f"{l}: fertility {fert:5.2f} | dict cover {C / T:.3f} | source-copy cover {I / T:.3f} | "
              f"mid-word {M / T:.3f} | unique-first-token {uniq_ok / max(uniq_n, 1):.3f}", flush=True)
    ok = [r for r in rows if r[2] >= 0.15]
    sp = [r for r in rows if not np.isnan(r[1])]
    rho = spearmanr([r[1] for r in sp], [r[2] for r in sp]).statistic
    print(f"RULE E: cover >= 15% in {len(ok)} languages (need 5); Spearman(fertility, cover) {rho:+.2f} (need > 0) -> "
          f"{'PROMISING' if len(ok) >= 5 and rho > 0 else 'NOT PROMISING'}")


if __name__ == "__main__":
    main(sys.argv[1])
