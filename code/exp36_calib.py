"""Experiment 36: ours_cal = ours_g with online, per-language, per-source acceptance calibration and a best-first
expected-yield tree.

Why: exp34 showed pure Token Recycling (TR) beats both official Goose and ours_g on open-ended English (Spec-Bench,
Qwen3-1.7B: TR 2.17, Goose 1.85, ours_g 1.91), while exp35 showed the PLD spine carries Indic news (+21%) and TR
branches carry world languages (+14%). A fixed split (20 + 20 retrieval + 24 spine + 2 branches per spine node) cannot
be right for every language and task.

ours_cal. Every round the sources propose: word-aligned retrieval (WAR), the SSSD-style store, the PLD spine (<= 24) and
TR children (top-8 next tokens of any node, from the target's own logits). Each proposed node gets the probability that
it is accepted given its parent is, estimated online for (language, source, depth) for chain sources and
(language, rank) for TR, from the verification result of every round (free feedback; Beta prior: chains 0.6, TR ranks
0.5/0.2/0.1/0.07/0.05/0.04/0.02/0.02, weight 4; counts halved above 400 so the estimate tracks drift). The tree is grown
best-first by path probability (= expected accepted length contribution of the node) up to 64 nodes; under the T4's
flat verify cost this maximises the expected number of accepted tokens for the fixed budget (best-first selection of a
prefix-closed set with multiplicative path probabilities). A node proposed by several sources takes the highest estimate
and updates all of them. Language = the prompt's language; all English benchmark keys share "English".

MODE=bench  SPEC_MODEL=qwen3-1.7b|qwen3-4b, exp34 prompts and shards (Spec-Bench 13 categories, HumanEval, GSM8K, MGSM),
            256 new tokens. Variants goose_off_keep (official Goose, table kept; the stronger official setting in exp34),
            tr, ours_g_nc, ours_cal_nc. No corpus.
MODE=lang   Qwen3-4B, indic and world jobs, news (XL-Sum 40) and chat (Aya 40), corpus = exp17 target answers, 128 tokens.
            Variants goose_off_keep, ours_g, ours_cal, ours_cal_nc.
Each variant has its own TR matrix and calibration state.

Pass/fail rules (fixed 2026-11-22 before any exp36 run):
 bench (per model, shards merged):
  CAL FIXES SPEC-BENCH   geomean over the 13 categories: ours_cal_nc >= max(tr, goose_off_keep).
  CAL KEEPS REST         ours_cal_nc >= 0.98 x ours_g_nc on HumanEval, GSM8K and MGSM (non-English geomean), each.
  BEST OVERALL           geomean over all keys: ours_cal_nc > every other variant.
 lang (Qwen3-4B; geomean over non-English languages):
  CAL KEEPS INDIC        ours_cal >= 0.98 x ours_g on Indic news and Indic chat.
  CAL HELPS WORLD        ours_cal >= ours_g on world news and world chat, and >= 1.02 x on at least one.
  CAL >= OFFICIAL        ours_cal_nc >= goose_off_keep on news, ours_cal >= goose_off_keep on chat, both jobs.
 all: FLOOR (>= 0.97x plain everywhere), EXACT (>= 90% of differing outputs at fp16 near-ties).
Run:     SPEC_MODE=bench SPEC_MODEL=... SPEC_SHARD=k/N python -u code/exp36_calib.py [trial]
         SPEC_MODE=lang SPEC_JOB=indic|world SPEC_LANGSET=... SPEC_CONFIG=qwen3-4b SPEC_PREV=<exp17> python -u ... [trial]
Analyse: python code/exp36_calib.py analyze-bench <folders...> | analyze-lang <indic folder> <world folder>
"""
import heapq
import math
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("GOOSE_PATH"):
    sys.path.insert(0, os.environ["GOOSE_PATH"])
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402

ANALYZE = len(sys.argv) > 1 and sys.argv[1].startswith("analyze")
if not ANALYZE:
    import exp14_data_perlang_hybrid as x14  # noqa: E402
    import exp23_fertility_tree as x23  # noqa: E402
    import exp24_fair as x24  # noqa: E402
    import exp3_train_draft_head as x3  # noqa: E402
    import exp31_oursg as x31  # noqa: E402
    import exp33_official_goose as x33  # noqa: E402
    import exp34_bench as x34  # noqa: E402
    import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
MODE = os.environ.get("SPEC_MODE", "bench")
JOB = x13.JOB
TRIAL = "trial" in sys.argv[1:]
VARS = {"bench": ["goose_off_keep", "tr", "ours_g_nc", "ours_cal_nc"],
        "lang": ["goose_off_keep", "ours_g", "ours_cal", "ours_cal_nc"]}[MODE]
TR_PRIOR = [0.5, 0.2, 0.1, 0.07, 0.05, 0.04, 0.02, 0.02]
CHAIN_PRIOR, PRIOR_W, CAP, DMAX = 0.6, 4.0, 400.0, 12


def group(lang):
    """Calibration stream: the prompt's language (all English benchmark keys share one stream)."""
    if lang is None:
        return "?"
    if lang.startswith("SB|") or lang in ("HumanEval", "GSM8K", "MGSM|en"):
        return "English"
    if lang.startswith("MGSM|"):
        return lang[5:]
    return lang


class Calib:
    """Acceptance probability per key, Beta-prior mean, counts halved above CAP (tracks drift)."""

    def __init__(self):
        self.c = {}

    def p(self, key, prior):
        s, n = self.c.get(key, (0.0, 0.0))
        return (s + prior * PRIOR_W) / (n + PRIOR_W)

    def add(self, key, ok):
        s, n = self.c.get(key, (0.0, 0.0))
        s, n = s + ok, n + 1.0
        if n > CAP:
            s, n = s / 2, n / 2
        self.c[key] = (s, n)


class OursCal(x25.Union):
    """Multi-source tree grown best-first by calibrated path probability within a node budget."""
    tree = True

    def __init__(self, parts, names, adj, budget=64, spine=x29.SPINE):
        super().__init__(parts)
        self.names, self.adj, self.budget, self.spine = names, adj, budget, spine
        self.cal, self.lang, self._meta = Calib(), None, None

    def start(self, seq, P, feats, lang=None):
        super().start(seq, P, feats, lang)
        self.lang, self._meta = lang, None

    def propose_tree(self, seq, n, thr):
        L = group(self.lang)
        srcs = [(name, c) for name, d in zip(self.names, self.parts) for c in d.propose_tree(seq, n, thr) if c]
        s = x18.pld_match(seq, kmax=self.spine)
        if s:
            srcs.append(("pld", s))
        cont = {}                                   # prefix -> {token: (p, [keys])}
        for name, c in srcs:
            for d in range(1, len(c) + 1):
                key = (L, name, min(d, DMAX))
                p = self.cal.p(key, CHAIN_PRIOR)
                slot = cont.setdefault(tuple(c[:d - 1]), {})
                q, ks = slot.get(c[d - 1], (0.0, []))
                slot[c[d - 1]] = (max(q, p), ks + [key])
        heap, cnt = [], [0]

        def push(prefix, logp, last):
            kids = {t: (p, list(ks)) for t, (p, ks) in cont.get(prefix, {}).items()}
            for r, t in enumerate(self.adj.row(last)):
                key = (L, "tr", r)
                p = self.cal.p(key, TR_PRIOR[r])
                q, ks = kids.get(t, (0.0, []))
                kids[t] = (max(q, p), ks + [key])
            for t, (p, ks) in kids.items():
                cnt[0] += 1
                heapq.heappush(heap, (-(logp + math.log(max(p, 1e-6))), cnt[0], prefix + (t,), ks))

        push((), 0.0, seq[-1])
        sel = {}
        while heap and len(sel) < self.budget:
            neg, _, path, ks = heapq.heappop(heap)
            if path in sel:
                continue
            sel[path] = ks
            push(path, -neg, path[-1])
        self._meta = sel
        inner = {p[:-1] for p in sel}
        return [list(p) for p in sel if p not in inner]

    def commit_tree(self, n, feats, seq, a, path):
        super().commit_tree(n, feats, seq, a, path)
        acc = tuple(path)
        for P, ks in (self._meta or {}).items():
            d = len(P)
            if P[:-1] != acc[:d - 1]:
                continue                            # parent rejected: this node was never tested
            ok = 1.0 if acc[:d] == P else 0.0
            for key in ks:
                self.cal.add(key, ok)
        self._meta = None


def make_cal(rows, vocab, adj):
    return OursCal([x25.WARDraft(rows, 20, vocab), x25.SSSDBudget(rows, 20)], ["war", "sssd"], adj)


def drafters_for(tok, model, rows):
    vocab, V = x25.Vocab(), model.get_output_embeddings().weight.shape[0]
    A = lambda: x29.Adjacency(V)  # noqa: E731
    d = {"goose_off_keep": x33.OfficialGoose(tok, model, keep=True)}
    if MODE == "bench":
        d["tr"] = x29.TRDraft(A())
        d["ours_g_nc"] = x31.make([], vocab, A())
    else:
        d["ours_g"] = x31.make(rows, vocab, A())
        d["ours_cal"] = make_cal(rows, vocab, A())
    d["ours_cal_nc"] = make_cal([], vocab, A())
    return d


# ------------------------------------------------------------------------------------------------------------ analysis
def gm(xs):
    return float(np.exp(np.mean(np.log(xs)))) if len(xs) else float("nan")


def load(folder, names):
    rows = []
    for nm in names:
        p = os.path.join(folder, nm)
        if os.path.exists(p):
            rows += [r for r in x18.load_merged(p) if "time" in r]
    return rows


def exact_line(rows):
    divs = [d for r in rows for d in r.get("div", {}).values() if d[1] is not None]
    tie = [d for d in divs if d[1] < 0.1 and d[2]]
    return (f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
            f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")


def speeds(rows, vars_):
    keys = []
    for r in rows:
        if r["lang"] not in keys:
            keys.append(r["lang"])
    e.LANGS = {k: None for k in keys}
    return keys, x18.speeds(rows, vars_)


def analyze_bench(folders):
    vars_ = VARS
    rows = [r for f in folders for r in load(f, ["bench.jsonl"])]
    keys, S = speeds(rows, vars_)
    L = [f"Exp36 bench: folders {folders}", ""] + x18.table(rows, vars_, [("ours_cal_nc", v) for v in vars_[:-1]], "bench") + [""]

    def s(k, v):
        return S[k, v][0]

    sb = [k for k in keys if k.startswith("SB|")]
    mg = [k for k in keys if k.startswith("MGSM|") and k != "MGSM|en"]
    if sb:
        a, b = gm([s(k, "ours_cal_nc") for k in sb]), max(gm([s(k, "tr") for k in sb]), gm([s(k, "goose_off_keep") for k in sb]))
        L.append(f"CAL FIXES SPEC-BENCH: ours_cal_nc {a:.3f}x >= max(tr, goose_off_keep) {b:.3f}x -> {'PASS' if a >= b else 'FAIL'}")
    keep = []
    for name, ks in (("HumanEval", ["HumanEval"]), ("GSM8K", ["GSM8K"]), ("MGSM", mg)):
        ks = [k for k in ks if k in keys]
        if ks:
            a, b = gm([s(k, "ours_cal_nc") for k in ks]), gm([s(k, "ours_g_nc") for k in ks])
            keep.append(a >= 0.98 * b)
            L.append(f"  {name}: ours_cal_nc {a:.3f}x vs ours_g_nc {b:.3f}x")
    L.append(f"CAL KEEPS REST: -> {'PASS' if keep and all(keep) else 'FAIL'}")
    allk = [k for k in keys if all((k, v) in S for v in vars_)]
    g = {v: gm([s(k, v) for k in allk]) for v in vars_}
    L.append(f"BEST OVERALL (geomean over {len(allk)} keys): " + ", ".join(f"{v} {x:.3f}x" for v, x in g.items()) + " -> "
             + ("PASS" if all(g["ours_cal_nc"] > g[v] for v in vars_[:-1]) else "FAIL"))
    fl = [f"{k} {v}" for (k, v), sp in S.items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    L.append(exact_line(rows))
    for grp, ks in (("Spec-Bench", sb), ("MGSM non-English", mg), ("all keys", allk)):
        if ks:
            L.append(f"GEOMEAN {grp}: " + ", ".join(f"{v} {gm([s(k, v) for k in ks]):.3f}x" for v in vars_))
    text = "\n".join(L)
    print(text)
    return text


def analyze_lang(folders):
    G, rows_all = {}, []
    for f in folders:
        job = "indic" if "indic" in f else "world"
        for ph in ("news", "chat"):
            rows = load(f, [f"{ph}.jsonl"])
            rows_all += rows
            if not rows:
                continue
            keys, S = speeds(rows, VARS)
            ls = [k for k in keys if k != "English"]
            G[job, ph] = {v: gm([S[l, v][0] for l in ls if (l, v) in S]) for v in VARS}
            G[job, ph]["_floor"] = [f"{job} {ph} {l} {v}" for (l, v), sp in S.items() if sp[0] < 0.97]
    L = ["Exp36 lang: Qwen3-4B, geomean over non-English languages", ""]
    for (job, ph), g in G.items():
        L.append(f"GEOMEAN {job} {ph}: " + ", ".join(f"{v} {g[v]:.3f}x" for v in VARS))
    ok = [G[c]["ours_cal"] >= 0.98 * G[c]["ours_g"] for c in G if c[0] == "indic"]
    L.append(f"CAL KEEPS INDIC -> {'PASS' if ok and all(ok) else 'FAIL'}")
    r = [G[c]["ours_cal"] / G[c]["ours_g"] for c in G if c[0] == "world"]
    L.append(f"CAL HELPS WORLD: ratios {[round(x, 3) for x in r]} -> {'PASS' if r and all(x >= 1 for x in r) and max(r) >= 1.02 else 'FAIL'}")
    ok = [G[c]["ours_cal_nc" if c[1] == "news" else "ours_cal"] >= G[c]["goose_off_keep"] for c in G]
    L.append(f"CAL >= OFFICIAL -> {'PASS' if ok and all(ok) else 'FAIL'}")
    fl = [x for g in G.values() for x in g["_floor"]]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    L.append(exact_line(rows_all))
    text = "\n".join(L)
    print(text)
    return text


# ------------------------------------------------------------------------------------------------------------ main
def main():
    if MODE == "bench":
        e.NEW_TOKENS = 32 if TRIAL else x34.GEN
        k, nsh = x34.SHARD.split("/")
        folder = os.path.join(e.RES, f"exp36_bench_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
    else:
        if TRIAL:
            e.NEW_TOKENS = 32
        folder = os.path.join(e.RES, f"exp36_lang_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    if MODE == "bench":
        tok, model = x34.load_model()
    else:
        tok, model = e.load_target(next(x for x in e.CONFIGS if x["name"] == x18.CONFIG))
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    rows = x24.answers(os.path.join(x18.PREV, "target_answers.jsonl")) if MODE == "lang" else []
    drafters = drafters_for(tok, model, rows)
    print(f"[exp36 {MODE}] corpus {dict(Counter(r['lang'] for r in rows))}; variants {VARS}", flush=True)
    if MODE == "bench":
        phases = [("bench", x34.shard(x34.prompts()))]
    else:
        langs = list(e.LANGS) if not TRIAL else ["English", x18.NON_EN[0]]
        chat = {l: q[:1 if TRIAL else x14.N_TEST] for l, q in e.prompts(40).items() if l in langs}
        phases = [("news", x18.ood_prompts(tok, langs, 1 if TRIAL else x18.N_OOD)), ("chat", chat)]
    e.LANGS = {k: None for _, P in phases for k in P}
    print(f"keys {[(k, len(v)) for _, P in phases for k, v in P.items()]} ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    ref = w.plain(model, warm, stop)
    for v, d in drafters.items():
        resp, _ = x13.run(model, d, warm, stop, 0.0, False, "English")
        print(f"warm-up {v}: identical to plain {resp == ref}", flush=True)
    for d in drafters.values():
        for part in getattr(d, "parts", [d]):
            if hasattr(part, "last"):
                part.last = None
    sets = lambda key: {v: (v, 0.0, False) for v in VARS}  # noqa: E731
    missing = []
    for ph, P in phases:
        x18.run_phase(model, tok, stop, P, drafters, sets, os.path.join(folder, f"{ph}.jsonl"), ph, missing)
    text = analyze_bench([folder]) if MODE == "bench" else analyze_lang([folder])
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, "exp36_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if ANALYZE:
        (analyze_bench if sys.argv[1] == "analyze-bench" else analyze_lang)(sys.argv[2:])
    else:
        main()
