"""Experiment 41: morphology-aware near-copy drafting on top of CopyRecycle (GPU confirmation of the CPU oracle in
code/analysis_cpu_ideas.py, which showed +25-32% accepted tokens per round on Indic and +6-7% on world languages).

Two new draft sources, added to CopyRecycle (= exp31 ours_g_nc: WAR 20 + n-gram 20 + PLD spine + 2 TR branches per spine
position, 64 nodes, no answer store), each method with its own Token Recycling matrix:
  STEM  (no corpus) For the word being written (from the last word-start token), find earlier words in the prompt or
        reply that share its first two tokens. (a) mid-word: propose the rest of that word and what follows it;
        (b) after-word: if that word differs from the current one (another inflection of the same stem), propose the
        text that follows it, i.e. realign the copy after the changed suffix. <= 3 + 3 chains, best-first to 16 nodes.
  LEX   (offline unlabeled corpus, no model answers) Word-completion lexicon from 3000 XL-Sum TRAIN articles of the
        language (disjoint from the test articles): word prefix (1-3 tokens) -> most frequent full words. Proposes
        the rest of the current word, top 2, best-first to 8 nodes.
Total tree stays <= 64 nodes: chains are kept in priority order spine, STEM, LEX, WAR, n-gram while the merged trie
fits; TR branches fill the rest as before. Without the new sources the tree is identical to ours_g_nc.

Variants: cr (CopyRecycle), cr_stem, cr_lex, cr_all (both). No answer store anywhere.
Phases: news (XL-Sum test, N per language) and chat (Aya, N per language); SPEC_JOB/SPEC_LANGSET indic or world.

Pass/fail rules (fixed 2026-11-25 before any exp41 run). Geomean over non-English languages per (model, job, phase).
  ALL HELPS INDIC     cr_all >= 1.05 x cr on Indic news AND Indic chat, every model run.
  STRONG (headline)   cr_all >= 1.10 x cr on Indic chat (the copy-poor phase), every model run.
  MORPH-SPECIFIC      cr_all/cr on Indic > cr_all/cr on World, both phases (4B, where both jobs run).
  PART HELPS          cr_stem and cr_lex each >= 1.02 x cr in >= 1 Indic phase.
  NO HARM             cr_all >= 0.98 x cr in every (job, phase) group.
  FLOOR, EXACT        as before.
Run:     SPEC_MODEL=qwen3-4b|qwen3-1.7b SPEC_JOB=indic SPEC_LANGSET=indic SPEC_SHARD=k/N python -u code/exp41_morph.py [trial]
Analyse: python code/exp41_morph.py analyze <folders...>
"""
import bisect
import json
import os
import sys
import tarfile
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402

ANALYZE = len(sys.argv) > 1 and sys.argv[1] == "analyze"
if not ANALYZE:
    import exp14_data_perlang_hybrid as x14  # noqa: E402
    import exp21_tree as x21  # noqa: E402
    import exp23_fertility_tree as x23  # noqa: E402
    import exp25_war as x25  # noqa: E402
    import exp29_goose as x29  # noqa: E402
    import exp30_scale as x30  # noqa: E402,F401  (device-aware keep_positions)
    import exp31_oursg as x31  # noqa: E402
    import exp34_bench as x34  # noqa: E402
    import exp3_train_draft_head as x3  # noqa: E402
    import exp4_routed_wallclock as w  # noqa: E402

TRIAL = "trial" in sys.argv[1:]
VARS = ["cr", "cr_stem", "cr_lex", "cr_all"]
N = 1 if TRIAL else int(os.environ.get("SPEC_N41", 30))
LEX_ARTICLES = 50 if TRIAL else 3000
BUDGET = 64


# ------------------------------------------------------------------------------------------------ new sources
class StemDraft:
    """Stem copy over the prompt and reply: mid-word completion and after-word realignment (see module doc)."""
    tree, hidden = True, False

    def __init__(self, ws, budget=16, kmax=24, limit=3):
        self.ws, self.budget, self.kmax, self.limit = ws, budget, kmax, limit

    def start(self, seq, P, feats, lang=None):
        self.starts, self.key, self.n, self.reg = [], defaultdict(list), 0, 0

    def _ingest(self, seq):
        for i in range(self.n, len(seq)):
            if seq[i] in self.ws:
                self.starts.append(i)
        self.n = len(seq)
        while self.reg < len(self.starts) and self.starts[self.reg] + 1 < len(seq):
            p = self.starts[self.reg]
            self.key[seq[p], seq[p + 1]].append(p)
            self.reg += 1

    def chains(self, seq):
        self._ingest(seq)
        if not self.starts:
            return []
        ws = self.starts[-1]
        word = seq[ws:]
        if len(word) < 2:
            return []
        out, mid, aft = [], 0, 0
        for p in self.key.get((word[0], word[1]), []):
            if p >= ws:
                break
            if mid < self.limit:                                   # (a) mid-word: continue inside the matched word
                ch = seq[p + len(word):p + len(word) + self.kmax]
                if ch and ch not in out:
                    out.append(ch); mid += 1
            if aft < self.limit:                                   # (b) after-word: realign after another inflection
                j = bisect.bisect_left(self.starts, p)
                if j + 1 < len(self.starts) and self.starts[j + 1] < ws:
                    end = self.starts[j + 1]
                    if seq[p:end] != word:
                        ch = seq[end:end + self.kmax]
                        if ch and ch not in out:
                            out.append(ch); aft += 1
            if mid >= self.limit and aft >= self.limit:
                break
        return out

    def propose_tree(self, seq, n, thr):
        c = self.chains(seq)
        return x25.best_first(c, self.budget) if c else []

    def commit_tree(self, n, feats, seq, a, path):
        pass


def build_lexicon(token_lists, ws, keep=4):
    """word prefix (1..3 tokens) -> up to `keep` most frequent full words (token tuples) with more tokens."""
    cnt = defaultdict(Counter)
    for ids in token_lists:
        for wtok in x25.split_words(ids, ws):
            for k in range(1, min(3, len(wtok) - 1) + 1):
                cnt[wtok[:k]][wtok] += 1
    return {k: [w for w, _ in c.most_common(keep)] for k, c in cnt.items()}


class LexDraft:
    """Word completion from an offline lexicon of the language (XL-Sum train articles)."""
    tree, hidden = True, False

    def __init__(self, lexicons, ws, budget=8, limit=2):
        self.lexicons, self.ws, self.budget, self.limit = lexicons, ws, budget, limit
        self.lex = {}

    def start(self, seq, P, feats, lang=None):
        self.lex = self.lexicons.get(lang, {})

    def chains(self, seq):
        if not self.lex:
            return []
        i = len(seq) - 1
        while i > 0 and seq[i] not in self.ws and len(seq) - i < 16:
            i -= 1
        cur = list(seq[i:])
        out = []
        for wd in self.lex.get(tuple(cur[:3]), []):
            if len(wd) > len(cur) and list(wd[:len(cur)]) == cur:
                out.append(list(wd[len(cur):]))
                if len(out) >= self.limit:
                    break
        return out

    def propose_tree(self, seq, n, thr):
        c = self.chains(seq)
        return x25.best_first(c, self.budget) if c else []

    def commit_tree(self, n, feats, seq, a, path):
        pass


if not ANALYZE:
    class CopyRecycleM(x31.OursG):
        """exp31 OursG with extra sources; chains kept in priority order while the merged trie fits the budget."""

        def __init__(self, parts, extra, adj, budget=BUDGET):
            super().__init__(parts + extra, adj, budget)
            self.base_parts, self.extra = parts, extra

        def propose_tree(self, seq, n, thr):
            spine = x18.pld_match(seq, kmax=x29.SPINE)
            base = [c for d in self.base_parts for c in d.propose_tree(seq, n, thr) if c]
            extra = [c for d in self.extra for c in d.propose_tree(seq, n, thr) if c]
            keep, kept = [], set()
            for i, c in enumerate([spine] + extra + base):           # priority for the budget: spine, new, old
                if c and x31.n_nodes(keep + [c]) <= self.budget:
                    keep.append(c)
                    kept.add(i)
            # exp31 order (retrieval parts, then spine) so that the spine choice and TR branches match ours_g_nc
            order = [1 + len(extra) + j for j in range(len(base))] + [1 + j for j in range(len(extra))] + [0]
            allc = [spine] + extra + base
            chains = [allc[i] for i in order if i in kept]
            if not chains:
                return self.adj.tree(seq[-1], self.budget)
            used = x31.n_nodes(chains)
            if used >= self.budget:
                return chains
            sp = max(chains, key=len)
            prev = [seq[-1]] + sp
            for j in range(len(sp)):
                for t in [x for x in self.adj.row(prev[j]) if x != sp[j]][:2]:
                    br = [t]
                    while len(br) < 3:
                        r = self.adj.row(br[-1])
                        if not r:
                            break
                        br.append(r[0])
                    if used + len(br) > self.budget:
                        return chains
                    chains.append(sp[:j] + br)
                    used += len(br)
            return chains

    def drafters_for(model, lexicons, ws):
        V = model.get_output_embeddings().weight.shape[0]

        def mk(stem, lex):
            vocab = x25.Vocab()
            base = [x25.WARDraft([], 20, vocab), x25.SSSDBudget([], 20)]
            extra = ([StemDraft(ws)] if stem else []) + ([LexDraft(lexicons, ws)] if lex else [])
            return CopyRecycleM(base, extra, x29.Adjacency(V))
        return {"cr": x31.make([], x25.Vocab(), x29.Adjacency(V)), "cr_stem": mk(True, False),
                "cr_lex": mk(False, True), "cr_all": mk(True, True)}


# ------------------------------------------------------------------------------------------------ data
def xlsum_train_texts(lang, n):
    from huggingface_hub import hf_hub_download
    name = x18.XLSUM[lang]
    path = hf_hub_download("csebuetnlp/xlsum", f"data/{name}_XLSum_v2.0.tar.bz2", repo_type="dataset")
    with tarfile.open(path, "r:bz2") as tf:
        mem = next(x for x in tf.getmembers() if x.name.endswith(f"{name}_train.jsonl"))
        rows = [json.loads(ln) for ln in tf.extractfile(mem).read().decode("utf-8").splitlines() if ln.strip()]
    return [r["text"] for r in rows[:n]]


def lexicons_for(tok, langs, ws):
    out = {}
    for lang in langs:
        if lang not in x18.XLSUM:
            continue
        try:
            texts = xlsum_train_texts(lang, LEX_ARTICLES)
        except Exception as ex:  # noqa: BLE001
            print(f"lexicon unavailable for {lang}: {ex}", flush=True)
            continue
        ids = [tok(t, add_special_tokens=False).input_ids for t in texts]
        out[lang] = build_lexicon(ids, ws)
        print(f"lexicon {lang}: {len(texts)} train articles, {len(out[lang])} prefixes", flush=True)
    return out


def lang_of(key):
    return key.split("|", 1)[1]


# ------------------------------------------------------------------------------------------------ analysis
def gm(xs):
    return float(np.exp(np.mean(np.log(xs)))) if len(xs) else float("nan")


def analyze(folders):
    G, fl, rows_all = {}, [], []
    for f in folders:
        job = "indic" if "indic" in os.path.basename(f.rstrip("/\\")) else "world"
        model = "1.7B" if "1.7b" in f else "4B"
        for ph in ("news", "chat"):
            p = os.path.join(f, f"{ph}.jsonl")
            if not os.path.exists(p):
                continue
            rows = [r for r in x18.load_merged(p) if "time" in r]
            rows_all += rows
            keys = []
            for r in rows:
                if r["lang"] not in keys:
                    keys.append(r["lang"])
            e.LANGS = {k: None for k in keys}
            S = x18.speeds(rows, VARS)
            ne = [k for k in keys if lang_of(k) != "English"]
            d = G.setdefault((model, job, ph), {"keys": []})
            for k in ne:
                d["keys"].append({v: S[k, v][0] for v in VARS})
            fl += [f"{model} {k} {v}" for (k, v), s in S.items() if s[0] < 0.97]
    L = ["Exp41: morphology-aware near-copy sources on CopyRecycle (no store)", ""]
    R = {}
    for (model, job, ph), d in sorted(G.items()):
        g = {v: gm([x[v] for x in d["keys"]]) for v in VARS}
        R[model, job, ph] = g
        L.append(f"GEOMEAN {model} {job} {ph} ({len(d['keys'])} langs): " + ", ".join(f"{v} {x:.3f}x" for v, x in g.items())
                 + f" | stem x{g['cr_stem'] / g['cr']:.3f} lex x{g['cr_lex'] / g['cr']:.3f} all x{g['cr_all'] / g['cr']:.3f}")

    def rat(m, j, p, v="cr_all"):
        return R[m, j, p][v] / R[m, j, p]["cr"] if (m, j, p) in R else None

    models = sorted({k[0] for k in R})
    ind = [(m, p) for m in models for p in ("news", "chat") if (m, "indic", p) in R]
    ok = [rat(m, "indic", p) >= 1.05 for m, p in ind]
    L.append(f"ALL HELPS INDIC (cr_all >= 1.05 x cr, news and chat): {[(m, p, round(rat(m, 'indic', p), 3)) for m, p in ind]} -> "
             f"{'PASS' if ok and all(ok) else 'FAIL'}")
    ch = [m for m in models if (m, "indic", "chat") in R]
    ok = [rat(m, "indic", "chat") >= 1.10 for m in ch]
    L.append(f"STRONG (Indic chat >= 1.10): {[(m, round(rat(m, 'indic', 'chat'), 3)) for m in ch]} -> "
             f"{'PASS' if ok and all(ok) else 'FAIL'}")
    ms = [(m, p) for m in models for p in ("news", "chat") if (m, "indic", p) in R and (m, "world", p) in R]
    ok = [rat(m, "indic", p) > rat(m, "world", p) for m, p in ms]
    L.append(f"MORPH-SPECIFIC (Indic gain > World gain): {[(m, p, round(rat(m, 'indic', p), 3), round(rat(m, 'world', p), 3)) for m, p in ms]}"
             f" -> {'PASS' if ok and all(ok) else ('n/a' if not ms else 'FAIL')}")
    for v in ("cr_stem", "cr_lex"):
        ok = [rat(m, "indic", p, v) >= 1.02 for m, p in ind]
        L.append(f"PART HELPS ({v} >= 1.02 x cr in >= 1 Indic phase): {[round(rat(m, 'indic', p, v), 3) for m, p in ind]} -> "
                 f"{'PASS' if any(ok) else 'FAIL'}")
    ok = [R[k]["cr_all"] >= 0.98 * R[k]["cr"] for k in R]
    L.append(f"NO HARM (cr_all >= 0.98 x cr everywhere) -> {'PASS' if ok and all(ok) else 'FAIL'}")
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [dv for r in rows_all for dv in r.get("div", {}).values() if dv[1] is not None]
    tie = [dv for dv in divs if dv[1] < 0.1 and dv[2]]
    L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    text = "\n".join(L)
    print(text)
    return text


# ------------------------------------------------------------------------------------------------ main
def main():
    k, nsh = x34.SHARD.split("/")
    folder = os.path.join(e.RES, f"exp41_{x34.MODEL}_{x13.JOB}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = x34.load_model()
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    ws = x23.word_starts(tok)
    x25.WS = ws
    langs = list(e.LANGS) if not TRIAL else ["English", x18.NON_EN[0]]
    news = {f"NEWS|{l}": v for l, v in x18.ood_prompts(tok, langs, N).items()}
    chat = {f"CHAT|{l}": q[:N] for l, q in e.prompts(max(N, 1)).items() if l in langs}
    allp = x34.shard({**news, **chat})
    lexicons = lexicons_for(tok, sorted({lang_of(k_) for k_ in allp}), ws)
    drafters = drafters_for(model, lexicons, ws)
    print(f"[exp41] keys {[(k_, len(v)) for k_, v in allp.items()]} ({time.time() - t0:.0f}s)", flush=True)
    e.NEW_TOKENS = 32
    warm = w.prompt_ids(tok, "Hello")
    ref = w.plain(model, warm, stop)
    for v, d in drafters.items():
        resp, _ = x13.run(model, d, warm, stop, 0.0, False, "English")
        print(f"warm-up {v}: identical to plain {resp == ref}", flush=True)
    e.NEW_TOKENS = 32 if TRIAL else 128
    missing = []
    for ph in ("news", "chat"):
        P = {k_: v for k_, v in allp.items() if k_.startswith(ph.upper() + "|")}
        if not P:
            continue
        e.LANGS = {k_: None for k_ in P}
        for key, ts in P.items():               # per key, so that drafters see the bare language for the lexicon
            sets = {v: (v, 0.0, False) for v in VARS}
            x18.run_phase(model, tok, stop, {key: ts}, _LangView(drafters, lang_of(key)), lambda _k: sets,
                          os.path.join(folder, f"{ph}.jsonl"), ph, missing)
    text = analyze([folder])
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, "exp41_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


class _LangView(dict):
    """Drafters whose start() receives the bare language name (keys are 'NEWS|Hindi'); x13.evaluate passes the key."""

    def __init__(self, drafters, lang):
        super().__init__({v: _Wrap(d, lang) for v, d in drafters.items()})


class _Wrap:
    def __init__(self, d, lang):
        self.d, self.lang = d, lang
        self.tree, self.hidden = getattr(d, "tree", True), getattr(d, "hidden", False)
        if hasattr(d, "adj"):
            self.adj = d.adj

    def start(self, seq, P, feats, lang=None):
        return self.d.start(seq, P, feats, self.lang)

    def propose_tree(self, seq, n, thr):
        return self.d.propose_tree(seq, n, thr)

    def commit_tree(self, n, feats, seq, a, path):
        return self.d.commit_tree(n, feats, seq, a, path)

    def __getattr__(self, name):
        return getattr(self.d, name)


if __name__ == "__main__":
    if ANALYZE:
        analyze(sys.argv[2:])
    else:
        main()
