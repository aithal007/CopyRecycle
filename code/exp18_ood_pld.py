"""Experiment 18: out-of-domain test + prompt lookup decoding baseline, on exp17's repaired Qwen3-4B heads (no retraining).

Two open questions:
  1. Out of domain. Every test so far uses Aya instruction prompts, the same source the heads were trained on. Here the
     test prompts are news articles from XL-Sum (BBC, csebuetnlp/xlsum, test split) with a summarisation instruction:
     a different source, task and length. Hinglish has no XL-Sum data, so the indic job has 5 non-English languages.
  2. Prompt lookup decoding (PLD, Saxena 2023; `prompt_lookup_num_tokens` in transformers): a no-training drafter that
     copies the continuation of the earliest earlier occurrence of the last 3 (else 2, else 1) tokens of the context.
     Strong when the answer copies from the prompt (summaries), weak otherwise. Chain cap 7 like every other drafter.

Nothing is retuned. Heads, rows, bigram tables and every gate setting are exp17's (choices.json, chosen on Aya dev).

Phase A, out of domain (40 XL-Sum test articles per language, first 300 target tokens of the article, rng(0) order):
  base_ad   published 4B head, exp17's global gate threshold, fallback
  ngram_ad  exp17's bigram drafter, thr 0.4
  pld       prompt lookup, no gate (no confidence), no fallback
  big_pl    exp17's repaired head with its per-language setting
  big_pld   descriptive hybrid: PLD's draft when it has a match, else the repaired head (big_pl setting)
Phase B, in domain (the same 40 Aya test prompts as exp12-17): pld, big_pl, big_pld.
Plain greedy 4B is the timing baseline everywhere; every variant must reproduce it (EXACT).

Pass/fail rules (fixed before the run). NE = the job's non-English languages present in the phase (A: 5 indic /
6 world; B: 6 / 6); "all but one" = len(NE) - 1.
  OOD ABOVE 1   A: big_pl 95% lower bound > 1.0x in all but one NE language.
  OOD REPAIR    A: big_pl >= 1.10 x base_ad in all but one NE language.
  OOD RETAIN    big_pl speedup on A >= 0.80 x its speedup on B (same session) in all but one NE language.
  OOD VS NGRAM  A: big_pl > ngram_ad in all but one NE language.
  VS PLD (IN)   B: big_pl > pld in all but one NE language.
  VS PLD (OOD)  A: big_pl > pld in all but one NE language.
  FLOOR         big_pl >= 0.97x in every language of both phases.
  EXACT         >= 90% of differing outputs (all variants, both phases) first differ at a near-tie.
Descriptive: HYBRID (big_pld / big_pl per language), and the share of each plain reply written in the language's script
(the summary instruction is in English and names the language, so this checks the reply really is in that language).

Run:  SPEC_JOB=indic|world SPEC_LANGSET=... SPEC_PREV=<exp17_<job> folder> python -u code/exp18_ood_pld.py [trial]
"""
import json
import os
import sys
import tarfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp10_train_time_test as x10  # noqa: E402
import exp11_lora_margin as m  # noqa: E402
import exp12_wallclock_ablate as x12  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x10.TRIAL
CONFIG = os.environ.get("SPEC_CONFIG", "qwen3-4b")
PREV = os.environ.get("SPEC_PREV", "")
N_OOD = 1 if TRIAL else int(os.environ.get("SPEC_N_OOD", 40))
ART_TOKENS = int(os.environ.get("SPEC_ART_TOKENS", 300))
NGRAM_THR = 0.4
KMAX = x13.KMAX
DEADLINE = float(os.environ.get("SPEC_DEADLINE", 0))
XLSUM = {"English": "english", "Hindi": "hindi", "Bengali": "bengali", "Tamil": "tamil", "Telugu": "telugu",
         "Marathi": "marathi", "Russian": "russian", "Arabic": "arabic", "Thai": "thai", "Japanese": "japanese",
         "Korean": "korean", "Vietnamese": "vietnamese"}
SCRIPT = {"English": [(0x41, 0x5A), (0x61, 0x7A)], "Hindi": [(0x900, 0x97F)], "Marathi": [(0x900, 0x97F)],
          "Bengali": [(0x980, 0x9FF)], "Tamil": [(0xB80, 0xBFF)], "Telugu": [(0xC00, 0xC7F)], "Russian": [(0x400, 0x4FF)],
          "Arabic": [(0x600, 0x6FF), (0x750, 0x77F)], "Thai": [(0xE00, 0xE7F)],
          "Japanese": [(0x3040, 0x30FF), (0x4E00, 0x9FFF)], "Korean": [(0xAC00, 0xD7AF), (0x1100, 0x11FF)],
          "Vietnamese": [(0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F), (0x1E00, 0x1EFF)]}
VARS_A = ["base_ad", "ngram_ad", "pld", "big_pl", "big_pld"]
VARS_B = ["pld", "big_pl", "big_pld"]
NON_EN = [l for l in e.LANGS if l != "English"]


def late():
    return DEADLINE > 0 and time.time() > DEADLINE


# ----------------------------------------------------------------------------------------------------------------- drafters
_ARR = [None, np.empty(0, dtype=np.int64)]   # (decode list, its int64 copy); see seq_array


def seq_array(seq):
    """int64 array of a token list. The decode loop's sequence only grows by appending, so for the same list object the
    copy from the previous call is extended with the new tail instead of converting the whole list (O(new tokens) of
    Python work per round instead of O(context)). Any other list, or a list that did not just grow, is converted fully.
    """
    obj, buf = _ARR
    n = len(buf)
    if obj is seq and n <= len(seq) and (n == 0 or buf[-1] == seq[n - 1]):
        if len(seq) > n:
            buf = np.concatenate([buf, np.asarray(seq[n:], dtype=np.int64)])
    else:
        buf = np.asarray(seq, dtype=np.int64)
    _ARR[0], _ARR[1] = seq, buf
    return buf


def pld_match(seq, kmax=KMAX, ngram_max=3):
    """Prompt lookup (transformers' prompt_lookup semantics): for n = 3, 2, 1, find the earliest earlier occurrence of the
    last n tokens with at least one token after it, and return up to kmax tokens that followed it."""
    a = seq_array(seq)
    L = len(a)
    for n in range(min(ngram_max, L - 1), 0, -1):
        if L - n < 1:
            continue
        win = np.lib.stride_tricks.sliding_window_view(a[:L - 1], n)  # starts 0..L-1-n: never the trailing n-gram itself
        hits = np.flatnonzero((win == a[L - n:]).all(1))
        if len(hits):
            s = int(hits[0]) + n
            return a[s: s + kmax].tolist()
    return []


class PLDDraft:
    hidden = False

    def start(self, seq, P, feats, lang=None):
        pass

    def commit(self, n, feats, seq, a):
        pass

    def propose(self, seq, n, thr):
        return pld_match(seq)


class HybridDraft:
    """PLD's draft when it finds a match, else the head's (gated) draft. The head sees every committed position."""
    hidden = True

    def __init__(self, head_draft):
        self.h = head_draft

    def start(self, seq, P, feats, lang=None):
        self.h.start(seq, P, feats, lang)

    def commit(self, n, feats, seq, a):
        self.h.commit(n, feats, seq, a)

    def propose(self, seq, n, thr):
        return pld_match(seq) or self.h.propose(seq, n, thr)


# ------------------------------------------------------------------------------------------------------------------- data
def xlsum_articles(lang, n):
    """First n XL-Sum test articles (rng(0) order, >= 400 characters) for `lang`, from the dataset repo's tarball."""
    from huggingface_hub import hf_hub_download
    name = XLSUM[lang]
    path = hf_hub_download("csebuetnlp/xlsum", f"data/{name}_XLSum_v2.0.tar.bz2", repo_type="dataset")
    with tarfile.open(path, "r:bz2") as tf:
        mem = next(x for x in tf.getmembers() if x.name.endswith(f"{name}_test.jsonl"))
        rows = [json.loads(ln) for ln in tf.extractfile(mem).read().decode("utf-8").splitlines() if ln.strip()]
    rows = [r for r in rows if len(r["text"]) >= 400]
    order = np.random.default_rng(0).permutation(len(rows))
    return [rows[i]["text"] for i in order[:n]]


def ood_prompts(tok, langs, n):
    P = {}
    for lang in langs:
        if lang not in XLSUM:
            continue
        try:
            arts = xlsum_articles(lang, n)
        except Exception as ex:  # noqa: BLE001
            print(f"[{JOB}] XL-Sum unavailable for {lang}: {type(ex).__name__} {str(ex)[:150]}", flush=True)
            continue
        cut = [tok.decode(tok(a, add_special_tokens=False).input_ids[:ART_TOKENS], skip_special_tokens=True) for a in arts]
        P[lang] = [f"Summarize the following news article in two or three sentences. Write the summary in {lang}.\n\n{a}"
                   for a in cut]
    return P


def script_share(text, lang):
    letters = [ch for ch in text if ch.isalpha()]
    if not letters or lang not in SCRIPT:
        return None
    ok = sum(any(lo <= ord(ch) <= hi for lo, hi in SCRIPT[lang]) for ch in letters)
    return ok / len(letters)


# ------------------------------------------------------------------------------------------------------------------ heads
def load_heads(tok, model, c, head, base_ids):
    """Rebuild exp17's repaired head: rows from exp17's own target answers, then its saved W + LoRA (merged)."""
    pairs = {}
    for r in map(json.loads, open(os.path.join(PREV, "target_answers.jsonl"), encoding="utf-8")):
        pairs.setdefault(r["lang"], []).append((r["i"], r["user"], tok.decode(r["answer_ids"], skip_special_tokens=True)))
    pairs = {l: [(u, a) for _, u, a in sorted(v)] for l, v in pairs.items()}
    pairs = {l: pairs[l] for l in e.LANGS if l in pairs}
    ids = x3.choose_vocabs(tok, pairs, head)["union_frozen"].to(DEVICE)
    sd = torch.load(os.path.join(PREV, "heads_exp12.pt"), map_location=DEVICE)["lora"]
    if sd["W"].shape[0] != len(ids):
        import exp16_repair_vs_retrain as x16
        rec = x16.recover_ids(ids, sd["W"], head)
        print(f"[{JOB}] saved head has {sd['W'].shape[0]} rows, recomputed {len(ids)}: "
              f"{'recovered' if rec is not None else 'NOT recoverable'}", flush=True)
        assert rec is not None and len(rec) == sd["W"].shape[0], "row ids of exp17's head cannot be rebuilt"
        ids = rec.to(DEVICE)
    v = m.V11(head, ids, "lora", lora=True, repo=c["head"], embed=model.get_input_embeddings())
    v.W.data.copy_(sd["W"].to(DEVICE))
    v.load_lora(sd["lora"])
    print(f"[{JOB}] exp17 head: {len(ids)} rows ({len(ids) - len(base_ids)} new), LoRA merged "
          f"(max change {x12.merge_lora(v.head):.2e})", flush=True)
    for p in v.head.parameters():
        p.requires_grad_(False)
    return v


# --------------------------------------------------------------------------------------------------------------- analysis
def speeds(rows, variants):
    S = {}
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if rs:
            for v in variants:
                S[lang, v] = x12.speed(rs, v)
    return S


def table(rows, variants, pairs, tag):
    L = []
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        sh = [r["script"] for r in rs if r.get("script") is not None]
        L.append(f"{lang} ({len(rs)} prompts, {tag}; plain reply in {lang} script: "
                 f"{'n/a' if not sh else f'{100 * np.mean(sh):.0f}%'}; mean prompt "
                 f"{np.mean([r['plen'] or 0 for r in rs]):.0f} tokens)")
        for v in variants:
            s = x12.speed(rs, v)
            rd = [q for r in rs for q in r["rounds"][v]]
            L.append(f"   {v:<9} {s[0]:.2f}x [{s[1]:.2f}, {s[2]:.2f}]   tau {np.mean([a + 1 for _, a in rd]):.2f}"
                     f"   drafts {np.mean([k for k, _ in rd]):.2f}   plain {np.mean([k == 0 for k, _ in rd]):.0%}"
                     f"   identical {np.mean([r['same'][v] for r in rs]):.0%}")
        for a, b in pairs:
            q = x14.ratio_ci(rs, a, b)
            L.append(f"   ratio {a}/{b}: {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]")
    return L


def analyze(pa, pb, ch, head_lines, missing):
    ra, rb = load_merged(pa), load_merged(pb)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp18 ({JOB}): {CONFIG} fp16 on {gpu}, exp17 heads and gate settings, max chain {KMAX}, greedy, "
         f"{e.NEW_TOKENS} new tokens.", *head_lines, f"gate settings (exp17 choices.json): {ch}", "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical",
         "", "PHASE A: out of domain (XL-Sum news summarisation)"]
    L += table(ra, VARS_A, [("big_pl", "base_ad"), ("big_pl", "ngram_ad"), ("big_pl", "pld"), ("big_pld", "big_pl")], "XL-Sum")
    L += ["", "PHASE B: in domain (Aya test prompts)"]
    L += table(rb, VARS_B, [("big_pl", "pld"), ("big_pld", "big_pl")], "Aya")
    L.append("")
    if missing:
        L.append(f"PARTIAL: stopped at the time limit; not run: {missing}. Rules use finished languages only.")
    A, B = speeds(ra, VARS_A), speeds(rb, VARS_B)
    na = [l for l in NON_EN if (l, "big_pl") in A]
    nb = [l for l in NON_EN if (l, "big_pl") in B]

    def rule(name, langs, ok, need):
        good = [l for l in langs if ok(l)]
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(langs)}, need {need}) -> "
                 f"{'PASS' if langs and len(good) >= need else 'FAIL'}")

    rule("OOD ABOVE 1 (big_pl lower bound > 1.0x)", na, lambda l: A[l, "big_pl"][1] > 1.0, len(na) - 1)
    rule("OOD REPAIR (big_pl >= 1.10 x base_ad)", na, lambda l: A[l, "big_pl"][0] >= 1.10 * A[l, "base_ad"][0], len(na) - 1)
    both = [l for l in na if l in nb]
    rule("OOD RETAIN (big_pl OOD >= 0.80 x in-domain)", both, lambda l: A[l, "big_pl"][0] >= 0.80 * B[l, "big_pl"][0],
         len(both) - 1)
    rule("OOD VS NGRAM (big_pl > ngram_ad)", na, lambda l: A[l, "big_pl"][0] > A[l, "ngram_ad"][0], len(na) - 1)
    rule("VS PLD (IN) (big_pl > pld)", nb, lambda l: B[l, "big_pl"][0] > B[l, "pld"][0], len(nb) - 1)
    rule("VS PLD (OOD) (big_pl > pld)", na, lambda l: A[l, "big_pl"][0] > A[l, "pld"][0], len(na) - 1)
    fl = [f"{l} {t}" for t, S in (("A", A), ("B", B)) for l in e.LANGS if (l, "big_pl") in S and S[l, "big_pl"][0] < 0.97]
    L.append(f"FLOOR: big_pl < 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in ra + rb for d in r.get("div", {}).values() if d[1] is not None]
    if divs:
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie; median gap "
                 f"{np.median([d[1] for d in divs]):.3f} -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    else:
        L.append("EXACT: every output identical to plain greedy -> PASS")
    hy = [f"{l} {t} {S[l, 'big_pld'][0] / S[l, 'big_pl'][0]:.2f}" for t, S in (("A", A), ("B", B)) for l in e.LANGS
          if (l, "big_pl") in S]
    L.append(f"HYBRID (descriptive, big_pld / big_pl): {', '.join(hy)}")
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(pa), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def run_phase(model, tok, stop, P, drafters, settings_of, path, tag, missing, script=False):
    """exp13.evaluate per language (one JSON line per prompt, resumable), then an untimed side file with each prompt's
    length and (phase A) the share of the plain reply written in the language's script."""
    xpath = path.replace(".jsonl", "_extra.jsonl")
    seen = set()
    if os.path.exists(xpath):
        seen = {(r["lang"], r["i"]) for r in map(json.loads, open(xpath, encoding="utf-8"))}
    for lang, ts in P.items():
        if late():
            missing.append(f"{tag}:{lang}")
            continue
        x13.evaluate(model, tok, stop, {lang: ts}, drafters, settings_of(lang), path, tag, gaps=True)
        for i, text in enumerate(ts):
            if (lang, i) in seen:
                continue
            ids = w.prompt_ids(tok, text)
            r = {"lang": lang, "i": i, "plen": int(ids.shape[1]), "script": None}
            if script:
                r["script"] = script_share(tok.decode(w.plain(model, ids, stop), skip_special_tokens=True), lang)
            with open(xpath, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")


def load_merged(path):
    if not os.path.exists(path):
        return []
    rows = x13.load_rows(path)
    xpath = path.replace(".jsonl", "_extra.jsonl")
    ex = {}
    if os.path.exists(xpath):
        ex = {(r["lang"], r["i"]): r for r in map(json.loads, open(xpath, encoding="utf-8"))}
    for r in rows:
        r.update({k: ex.get((r["lang"], r["i"]), {}).get(k) for k in ("plen", "script")})
    return rows


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp18_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    stop = set(x3.end_ids(tok))
    v = load_heads(tok, model, c, head, base_ids)
    ch = json.load(open(os.path.join(PREV, "choices.json")))
    tables = x13.bigram_tables(os.path.join(PREV, "target_answers.jsonl"))
    big = x13.HeadDraft(v.head, v.W.detach(), v.ids)
    drafters = {"base": x13.HeadDraft(head, head.lm_head.weight.detach(), base_ids), "ngram": x13.NgramDraft(tables),
                "pld": PLDDraft(), "big": big, "hyb": HybridDraft(x13.HeadDraft(v.head, v.W.detach(), v.ids))}
    head_lines = [f"[{JOB}] target {c['target']}, head {c['head']}, repaired head from {PREV}"]

    langs = list(e.LANGS)
    if TRIAL:
        langs = ["English", NON_EN[0]]
    ood = ood_prompts(tok, langs, N_OOD)
    test = {l: q[:x14.N_TEST] for l, q in e.prompts(40).items() if l in langs}  # = exp12-17's test prompts
    print(f"[{JOB}] OOD languages: {list(ood)}; prompt tokens (first): "
          f"{ {l: int(w.prompt_ids(tok, q[0]).shape[1]) for l, q in ood.items()} } ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, True, "English")

    def gate(lang):
        pl = ch["perlang"].get(lang, "fx")
        return ("big", 0.0, False) if pl == "fx" else ("big", float(pl), True)

    def hyb(lang):
        _, thr, fb = gate(lang)
        return ("hyb", thr, fb)

    def set_a(lang):
        return {"base_ad": ("base", ch["base"], True), "ngram_ad": ("ngram", NGRAM_THR, True), "pld": ("pld", 0.0, False),
                "big_pl": gate(lang), "big_pld": hyb(lang)}

    def set_b(lang):
        return {"pld": ("pld", 0.0, False), "big_pl": gate(lang), "big_pld": hyb(lang)}

    pa, pb, missing = os.path.join(folder, "ood.jsonl"), os.path.join(folder, "indomain.jsonl"), []
    run_phase(model, tok, stop, ood, drafters, set_a, pa, "ood", missing, script=True)
    run_phase(model, tok, stop, test, drafters, set_b, pb, "in", missing)
    if missing:
        print(f"[{JOB}] time limit reached: not run {missing}", flush=True)
    analyze(pa, pb, ch, head_lines, missing)


if __name__ == "__main__":
    main()
