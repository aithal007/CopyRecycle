"""CPU checks of the two ideas that survived the novelty reviews (fixed in advance in the experiment log, 2026-11-25).

A. Predictive copy-refund theory. Predictors come from TEXT only (prompt and plain greedy output), never from
   acceptance or timing: F = output tokens per word, W = share of output words that occur in the prompt,
   Lw = mean length in words of maximal output word-spans found contiguously in the prompt. Speedups are the
   measured exp29 speedups of the copy drafters (pld, sssd64, ours = retrieval-only tree; not affected by the
   exp29 shared-matrix leak, which concerned Token Recycling matrices). Leave-one-language-out R^2.
B. Morphology / near-copy oracle. Replays each plain output with exact greedy acceptance against chains from
   PLD (exact 3/2/1-gram, earliest, <= 24 tokens), STEM copy (word sharing the first 2 tokens; propose the rest of that
   word, or the text after it once the current word is complete) and LEXICON completion (most frequent completion
   of the current word prefix in other prompts/outputs of the same language). Reports accepted tokens per round.

Run: python code/analysis_cpu_ideas.py   (needs the cached Qwen3-4B tokenizer; Qwen3 models share one tokenizer)
"""
import json
import os
import unicodedata
from collections import Counter, defaultdict

import numpy as np
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
RUNS = {"4B": "kaggle_exp29_4b", "1.7B": "kaggle_exp29_17b"}
PHASES = ["news", "chat", "romanized", "specbench"]
NO_SPACE = {"Thai", "Japanese"}          # no word delimiters: F, W, Lw undefined
COPY_VARS = ["pld", "sssd64", "ours"]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
PIECES = tok.convert_ids_to_tokens(list(range(len(tok))))
SPECIAL = set(tok.all_special_ids)


def base_lang(lang):
    return lang.split("|")[0]


def is_word_start(pieces, i):
    p = pieces[i] or ""
    return p.startswith(("Ġ", "Ċ", "ĉ")) or i == 0 or (pieces[i - 1] or "").endswith("Ċ")


def words_of(text):
    out = []
    for w in text.split():
        w = "".join(ch for ch in w if not unicodedata.category(ch).startswith("P"))
        if w:
            out.append(w)
    return out


# ------------------------------------------------------------------------------------------------ data
def load_outputs(run, job, phase):
    p = os.path.join(ROOT, run, "specdec_results", f"exp29_{job}", f"{phase}_out.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def load_speeds(run, job, phase):
    p = os.path.join(ROOT, run, "specdec_results", f"exp29_{job}", f"{phase}.jsonl")
    if not os.path.exists(p):
        return {}
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0.0, 0.0]))
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if "time" not in r or r.get("skipped"):
            continue
        for v in COPY_VARS:
            if v in r["time"]:
                a = acc[r["lang"]][v]
                a[0] += r["time"]["plain"]; a[1] += r["tokens"]; a[2] += r["time"][v]; a[3] += r["ntok"][v]
    return {(l, v): (a[0] / a[1]) / (a[2] / a[3]) for l, d in acc.items() for v, a in d.items()}


# ------------------------------------------------------------------------------------------------ A: text predictors
def text_features(rows):
    n_tok = n_words = covered = 0
    spans = []
    for r in rows:
        ptext = tok.decode([t for t in r["prompt_ids"] if t not in SPECIAL], skip_special_tokens=True)
        otext = r["out_text"]
        pw, ow = words_of(ptext), words_of(otext)
        if not ow:
            continue
        n_tok += len(r["out_ids"]); n_words += len(ow)
        pset = set(pw)
        covered += sum(w in pset for w in ow)
        grams = set()
        for n in range(1, 31):
            grams.update(tuple(pw[i:i + n]) for i in range(len(pw) - n + 1))
        i = 0
        while i < len(ow):
            k = 0
            while i + k < len(ow) and k < 30 and tuple(ow[i:i + k + 1]) in grams:
                k += 1
            if k:
                spans.append(k); i += k
            else:
                i += 1
    if not n_words:
        return None
    return {"F": n_tok / n_words, "W": covered / n_words, "Lw": float(np.mean(spans)) if spans else 0.0}


def check_a():
    cells = []
    for model, run in RUNS.items():
        for job in ("indic", "world"):
            for ph in PHASES:
                outs, sp = load_outputs(run, job, ph), load_speeds(run, job, ph)
                by = defaultdict(list)
                for r in outs:
                    by[r["lang"]].append(r)
                for lang, rows in by.items():
                    if base_lang(lang) in NO_SPACE or (lang, "pld") not in sp:
                        continue
                    f = text_features(rows)
                    if f and f["Lw"] > 0:
                        cells.append(dict(model=model, phase=ph, lang=lang, base=base_lang(lang), **f,
                                          **{v: sp[lang, v] for v in COPY_VARS if (lang, v) in sp}))
    # dedupe (Spec-Bench rows appear under several keys; English news appears in both jobs)
    seen, uniq = set(), []
    for c in cells:
        k = (c["model"], c["phase"], c["lang"])
        if k not in seen:
            seen.add(k); uniq.append(c)
    cells = uniq
    print(f"A: {len(cells)} cells (model x phase x language), {len({c['base'] for c in cells})} base languages")

    def design(cs, full):
        X = [[1.0, np.log(c["F"])] + ([np.log(np.clip(c["W"], 1e-3, 1 - 1e-3) / (1 - np.clip(c["W"], 1e-3, 1 - 1e-3))),
                                        np.log(c["Lw"])] if full else []) for c in cs]
        return np.array(X)

    out = {}
    for v in COPY_VARS:
        cs = [c for c in cells if v in c]
        y = np.log([c[v] for c in cs])
        res = {}
        for name, full in (("M0 fertility", False), ("M1 fertility+copy text", True)):
            pred = np.zeros(len(cs))
            for b in {c["base"] for c in cs}:
                tr = [i for i, c in enumerate(cs) if c["base"] != b]
                te = [i for i, c in enumerate(cs) if c["base"] == b]
                X = design(cs, full)
                beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
                pred[te] = X[te] @ beta
            r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
            beta_all, *_ = np.linalg.lstsq(design(cs, full), y, rcond=None)
            res[name] = (r2, beta_all)
            print(f"A {v:<7} {name:<24} held-out R^2 {r2:+.3f}  coef {np.round(beta_all, 3).tolist()}")
        out[v] = res
    r0, r1 = out["pld"]["M0 fertility"][0], out["pld"]["M1 fertility+copy text"][0]
    print(f"A RULE (pld): M1 held-out R^2 {r1:.3f} >= 0.60 and >= M0 {r0:.3f} + 0.20 -> "
          f"{'PASS' if r1 >= 0.60 and r1 >= r0 + 0.20 else 'FAIL'}")
    return cells


# ------------------------------------------------------------------------------------------------ B: near-copy oracle
def pld_match(seq, kmax=24, ngram_max=3):
    a = np.asarray(seq)
    L = len(a)
    for n in range(min(ngram_max, L - 1), 0, -1):
        win = np.lib.stride_tricks.sliding_window_view(a[:L - 1], n)
        hits = np.flatnonzero((win == a[L - n:]).all(1))
        if len(hits):
            s = int(hits[0]) + n
            return a[s:s + kmax].tolist()
    return []


def word_spans(ids):
    """Start indices of words in a token list."""
    pcs = [PIECES[t] if 0 <= t < len(PIECES) else "" for t in ids]
    return [i for i in range(len(ids)) if is_word_start(pcs, i)]


def stem_chains(seq, starts_set, cur_start, n_cur, kmax=24, limit=3):
    """Words elsewhere in seq that share the first 2 tokens of the current word (n_cur >= 2 tokens so far).
    Mid-word: propose the rest of the matched word and what follows it."""
    if n_cur < 2:
        return []
    key = seq[cur_start:cur_start + 2]
    chains = []
    for p in sorted(starts_set):
        if p == cur_start or p + 2 > len(seq) or seq[p:p + 2] != key:
            continue
        ch = seq[p + n_cur:p + n_cur + kmax]
        if ch and ch not in chains:
            chains.append(ch)
        if len(chains) >= limit:
            break
    return chains


def after_word_chains(seq, starts_sorted, kmax=24, limit=3):
    """The last complete word (from the previous word start to the current position) has a stem match (first 2 tokens)
    elsewhere but is not identical: propose the text that follows that other word (realign after an inflection)."""
    if len(starts_sorted) < 2:
        return []
    ws = starts_sorted[-1]
    word = seq[ws:]
    if len(word) < 2:
        return []
    chains = []
    for j, p in enumerate(starts_sorted[:-1]):
        if seq[p:p + 2] != word[:2]:
            continue
        end = starts_sorted[j + 1]
        other = seq[p:end]
        if other == word:
            continue
        ch = seq[end:end + kmax]
        if ch and ch not in chains:
            chains.append(ch)
        if len(chains) >= limit:
            break
    return chains


def build_lexicon(rows):
    lex = defaultdict(Counter)            # word prefix (1..3 tokens) -> Counter of full word tuples
    for r in rows:
        for ids in (r["prompt_ids"], r["out_ids"]):
            ids = [t for t in ids if t not in SPECIAL]
            st = word_spans(ids) + [len(ids)]
            for a, b in zip(st[:-1], st[1:]):
                w = tuple(ids[a:b])
                for k in range(1, min(3, len(w) - 1) + 1):
                    lex[w[:k]][w] += 1
    return lex


def lexicon_chains(lex, cur, limit=2):
    if not cur:
        return []
    key = tuple(cur[:3])
    cands = [w for w, _ in lex.get(key, Counter()).most_common(8) if len(w) > len(cur) and list(w[:len(cur)]) == cur]
    return [list(w[len(cur):]) for w in cands[:limit]]


def accept(chain, target):
    a = 0
    while a < len(chain) and a < len(target) and chain[a] == target[a]:
        a += 1
    return a


def replay(row, sources, lex):
    prompt = [t for t in row["prompt_ids"] if t not in SPECIAL]
    out = row["out_ids"]
    n = rounds = 0
    while n < len(out):
        seq = prompt + out[:n]
        best = accept(pld_match(seq), out[n:])
        if sources & {"stem", "lex"}:
            pcs = [PIECES[t] if 0 <= t < len(PIECES) else "" for t in seq]
            starts = [i for i in range(len(seq)) if is_word_start(pcs, i)]
            cur_start = starts[-1] if starts else 0
            n_cur = len(seq) - cur_start
            chains = []
            if "stem" in sources:
                chains += stem_chains(seq, starts, cur_start, n_cur) + after_word_chains(seq, starts)
            if "lex" in sources:
                chains += lexicon_chains(lex, seq[cur_start:])
            for ch in chains:
                best = max(best, accept(ch, out[n:]))
        n += best + 1
        rounds += 1
    return len(out), rounds


def check_b(max_per_lang=20):
    print("\nB: accepted tokens per round (tau); oracle replay of plain outputs, exact greedy acceptance")
    res = {}
    for model, run in RUNS.items():
        for job in ("indic", "world"):
            for ph in ("news", "chat"):
                rows = load_outputs(run, job, ph)
                by = defaultdict(list)
                for r in rows:
                    by[r["lang"]].append(r)
                for lang, rs in by.items():
                    if lang == "English" and job == "world":
                        continue
                    rs = rs[:max_per_lang]
                    taus = {}
                    for name, srcs in (("pld", set()), ("pld+stem", {"stem"}), ("pld+lex", {"lex"}), ("all", {"stem", "lex"})):
                        T = R = 0
                        for i, r in enumerate(rs):
                            lex = build_lexicon([x for j, x in enumerate(by[lang]) if x is not r]) if "lex" in srcs else None
                            t, k = replay(r, srcs, lex)
                            T += t; R += k
                        taus[name] = T / R
                    grp = "Indic" if job == "indic" and lang != "English" else ("English" if lang == "English" else "World")
                    res[model, ph, grp, lang] = taus
                    print(f"B {model:<4} {ph:<5} {grp:<7} {lang:<11} " + "  ".join(f"{k} {v:.2f}" for k, v in taus.items()),
                          flush=True)
    print()
    for model in RUNS:
        for ph in ("news", "chat"):
            for grp in ("Indic", "World"):
                ks = [k for k in res if k[0] == model and k[1] == ph and k[2] == grp]
                if not ks:
                    continue
                g = {s: float(np.exp(np.mean([np.log(res[k][s]) for k in ks]))) for s in ("pld", "pld+stem", "pld+lex", "all")}
                print(f"B GEOMEAN {model:<4} {ph:<5} {grp:<5} " + "  ".join(f"{s} {v:.3f}" for s, v in g.items())
                      + f"  | stem x{g['pld+stem'] / g['pld']:.3f}  lex x{g['pld+lex'] / g['pld']:.3f}  all x{g['all'] / g['pld']:.3f}")
    ok = []
    for model in RUNS:
        ks = [k for k in res if k[0] == model and k[1] == "chat" and k[2] == "Indic"]
        g = {s: float(np.exp(np.mean([np.log(res[k][s]) for k in ks]))) for s in ("pld", "pld+stem", "pld+lex")}
        ok.append(max(g["pld+stem"], g["pld+lex"]) >= 1.10 * g["pld"])
    print(f"B RULE: PLD+stem or PLD+lex >= 1.10 x PLD tau on Indic chat, both models -> {'PROMISING' if all(ok) else 'NOT PROMISING'} {ok}")


if __name__ == "__main__":
    check_a()
    check_b()
