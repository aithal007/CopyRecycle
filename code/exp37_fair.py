"""Experiment 37: fairness runs for the method. ours_cal against (a) the official Goose code at budgets tuned
for the T4 and (b) the official SSSD code with the same corpus.

Why: official Goose's default tree has 60 nodes and grows to 100 on confident matches, while on Qwen3-4B on a T4 the
verify cost rises +20% at 64 query tokens and +53% at 128 (exp30). Part of ours' margin may come from that. And our
largest gains (chat) use a corpus of the model's own answers, which is SSSD's idea; the fair baseline there is SSSD's
own code with the same corpus.

Official code: Goose github.com/2kinto/GOOSE_Speculative_Decoding @ c5c8bb3 (MIT); SSSD
github.com/huawei-csl/sssd_speculator @ cafa179 (BSD-3-Clause-Clear), settings from its evaluation script
(query length 4, prompt trie depth 9, branch length 10 at a 64-token budget, max_search_entries 100), datastore =
the target's own answers of the language (as for ours), prompt/self-output cache on, live datastore off.
Goose variants keep their adjacency table across requests (the faster official setting in exp33/exp34):
  goose_keep    default GooseConfig (60 nodes, up to 100);
  goose64_keep  node_budget = max_extended_chain = 64 (equal budget, no extension);
  goose32_keep  node_budget = max_extended_chain = 32.
MODE=bench  SPEC_MODEL=qwen3-4b|qwen3-1.7b, exp34 prompts/shards, 256 new tokens, no corpus.
            Variants goose_keep, goose64_keep, goose32_keep, tr, ours_cal_nc.
MODE=lang   Qwen3-4B, indic and world jobs, news (40) and chat (40), corpus = exp17 target answers, 128 new tokens.
            Variants goose64_keep, sssd_off (official SSSD, corpus), ours_cal (corpus), ours_cal_nc.

Pass/fail rules (fixed 2026-11-23 before any exp37 run). best_goose = per-key max over the three Goose budgets.
 bench (per model, shards merged):
  OURS >= TUNED GOOSE (Spec-Bench)   geomean over the 13 categories: ours_cal_nc >= best_goose.
  OURS >= TUNED GOOSE (all keys)     geomean over all keys: ours_cal_nc >= best_goose.
  CODE / MATH / MGSM                 ours_cal_nc >= 0.98 x best_goose on HumanEval, GSM8K, MGSM (non-English geomean).
  BUDGET (diagnostic)                which Goose budget is fastest, per benchmark group.
 lang (Qwen3-4B; geomean over non-English languages, per job and phase):
  OURS >= OFFICIAL SSSD (chat)       ours_cal >= sssd_off in >= n-1 non-English chat languages, both jobs.
  OURS >= OFFICIAL SSSD (news)       ours_cal >= 0.98 x sssd_off in >= n-1 non-English news languages, both jobs.
  OURS >= GOOSE64                    ours_cal_nc >= goose64_keep on news, ours_cal >= goose64_keep on chat (geomeans).
 all: OFFICIAL EXACT (official variants pass the near-tie rule), FLOOR, EXACT.
Run:     SPEC_MODE=bench|lang ... python -u code/exp37_fair.py [trial]
Analyse: python code/exp37_fair.py analyze-bench <folders...> | analyze-lang <indic folder> <world folder>
"""
import os
import sys
import tempfile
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

ANALYZE = len(sys.argv) > 1 and sys.argv[1].startswith("analyze")
if not ANALYZE:
    import goose  # noqa: E402
    import exp14_data_perlang_hybrid as x14  # noqa: E402
    import exp23_fertility_tree as x23  # noqa: E402
    import exp24_fair as x24  # noqa: E402
    import exp25_war as x25  # noqa: E402
    import exp29_goose as x29  # noqa: E402
    import exp33_official_goose as x33  # noqa: E402
    import exp34_bench as x34  # noqa: E402
    import exp36_calib as x36  # noqa: E402
    import exp3_train_draft_head as x3  # noqa: E402
    import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
MODE = os.environ.get("SPEC_MODE", "bench")
JOB = x13.JOB
TRIAL = "trial" in sys.argv[1:]
GOOSES = ["goose_keep", "goose64_keep", "goose32_keep"]
VARS = {"bench": GOOSES + ["tr", "ours_cal_nc"], "lang": ["goose64_keep", "sssd_off", "ours_cal", "ours_cal_nc"]}[MODE]
OFFICIAL = set(GOOSES) | {"sssd_off"}


# ------------------------------------------------------------------------------------------------------------ drafters
if not ANALYZE:
    class OfficialGooseCfg(x33.OfficialGoose):
        """x33.OfficialGoose with a node budget; budget None = the default published configuration."""

        def __init__(self, tok, model, budget=None):
            super().__init__(tok, model, keep=True)
            if budget is not None:
                self.cfg = goose.GooseConfig(node_budget=budget, max_extended_chain=budget)


class OfficialSSSD:
    """Wraps sssd_speculator.Reader as a tree drafter: datastore per language from the corpus answers, prompt and
    self-output cache per request, candidates converted from SSSD's (ids, ancestor mask) layout to chains."""
    tree, hidden = True, False
    QUERY, TRIE, BRANCH, ENTRIES = 4, 9, 10, 100

    def __init__(self, rows, vocab_size, budget=64):
        import sssd_speculator
        self.S, self.rows, self.V, self.budget = sssd_speculator, rows, vocab_size, budget
        self.dir = tempfile.mkdtemp(prefix="sssd_")
        self.readers, self.r, self.sid, self.pos = {}, None, 0, 0
        self.bad = 0

    def reader(self, lang):
        if lang not in self.readers:
            ans = [r["answer_ids"] for r in self.rows if r["lang"] == lang and r["answer_ids"]]
            path = ""
            if ans:
                path = os.path.join(self.dir, f"{len(self.readers)}.idx")
                wr = self.S.Writer(index_file_path=path, vocab_size=self.V + 1)
                for a in ans:
                    wr.add_entry([int(t) for t in a])
                wr.finalize()
            self.readers[lang] = self.S.Reader(index_file_path=path, vocab_size=max(self.V + 1, 300_000),
                                               max_search_entries=self.ENTRIES, prompt_branch_length=self.TRIE,
                                               prompt_prefix_length=self.QUERY)
        return self.readers[lang]

    def start(self, seq, P, feats, lang=None):
        if self.r is not None:
            self.r.sync_finish_sequence(self.sid)
        self.r = self.reader(lang)
        self.sid += 1
        self.r.sync_put([int(t) for t in seq[:P]], seq_id=self.sid)
        self.r.stream_put([int(t) for t in seq[P:]], seq_id=self.sid)
        self.pos = len(seq)

    def propose_tree(self, seq, n, thr):
        ids, depths, masks = self.r.get_candidates(prefixes=[[int(t) for t in seq[-self.QUERY:]]],
                                                   decoding_lengths=[self.budget + 1], branch_lengths=[self.BRANCH],
                                                   seq_ids=[self.sid])
        ids, dep, m = list(ids[0]), list(depths[0]), np.asarray(masks[0])
        if len(ids) < 2:
            return []
        paths = []
        for i in range(len(ids) - 1):
            p = [int(ids[j + 1]) for j in range(len(ids) - 1) if m[i][j]]
            if len(p) != dep[i + 1]:
                self.bad += 1
                continue
            paths.append(tuple(p))
        inner = {p[:-1] for p in paths}
        return [list(p) for p in paths if p not in inner]

    def commit_tree(self, n, feats, seq, a, path):
        new = [int(t) for t in seq[self.pos:]]
        if new:
            self.r.stream_put(new, seq_id=self.sid)
        self.pos = len(seq)


def drafters_for(tok, model, rows):
    vocab, V = x25.Vocab(), model.get_output_embeddings().weight.shape[0]
    A = lambda: x29.Adjacency(V)  # noqa: E731
    if MODE == "bench":
        return {"goose_keep": OfficialGooseCfg(tok, model), "goose64_keep": OfficialGooseCfg(tok, model, 64),
                "goose32_keep": OfficialGooseCfg(tok, model, 32), "tr": x29.TRDraft(A()),
                "ours_cal_nc": x36.make_cal([], vocab, A())}
    d = {"goose64_keep": OfficialGooseCfg(tok, model, 64)}
    try:
        d["sssd_off"] = OfficialSSSD(rows, V)
    except Exception as ex:  # noqa: BLE001
        print("OFFICIAL SSSD UNAVAILABLE (variant dropped):", repr(ex), flush=True)
    d["ours_cal"] = x36.make_cal(rows, vocab, A())
    d["ours_cal_nc"] = x36.make_cal([], vocab, A())
    return d


# ------------------------------------------------------------------------------------------------------------ analysis
def gm(xs):
    return float(np.exp(np.mean(np.log(xs)))) if len(xs) else float("nan")


def load(folder, name):
    p = os.path.join(folder, name)
    return [r for r in x18.load_merged(p) if "time" in r] if os.path.exists(p) else []


def exact_lines(rows):
    out = []
    for name, keep in (("OFFICIAL EXACT", lambda v: v in OFFICIAL), ("EXACT (ours)", lambda v: v not in OFFICIAL)):
        divs = [d for r in rows for v, d in r.get("div", {}).items() if keep(v) and d[1] is not None]
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        out.append(f"{name}: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
                   f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    return out


def speeds(rows, vars_):
    keys = []
    for r in rows:
        if r["lang"] not in keys:
            keys.append(r["lang"])
    e.LANGS = {k: None for k in keys}
    vs = [v for v in vars_ if any(v in r["time"] for r in rows)]
    return keys, vs, x18.speeds(rows, vs)


def analyze_bench(folders):
    rows = [r for f in folders for r in load(f, "bench.jsonl")]
    keys, vs, S = speeds(rows, VARS)
    L = [f"Exp37 bench: folders {folders}", ""] + x18.table(rows, vs, [("ours_cal_nc", v) for v in vs[:-1]], "bench") + [""]

    def s(k, v):
        return S[k, v][0]

    def bg(k):
        return max(s(k, v) for v in GOOSES if v in vs)

    sb = [k for k in keys if k.startswith("SB|")]
    mg = [k for k in keys if k.startswith("MGSM|") and k != "MGSM|en"]
    allk = [k for k in keys if all((k, v) in S for v in vs)]
    for name, ks in (("Spec-Bench", sb), ("all keys", allk)):
        if ks:
            a, b = gm([s(k, "ours_cal_nc") for k in ks]), gm([bg(k) for k in ks])
            L.append(f"OURS >= TUNED GOOSE ({name}, {len(ks)} keys): ours_cal_nc {a:.3f}x >= best_goose {b:.3f}x -> "
                     f"{'PASS' if a >= b else 'FAIL'}")
    for name, ks in (("CODE (HumanEval)", ["HumanEval"]), ("MATH (GSM8K)", ["GSM8K"]), ("MGSM", mg)):
        ks = [k for k in ks if k in keys]
        if ks:
            a, b = gm([s(k, "ours_cal_nc") for k in ks]), gm([bg(k) for k in ks])
            L.append(f"{name}: ours_cal_nc {a:.3f}x >= 0.98 x best_goose {b:.3f}x -> {'PASS' if a >= 0.98 * b else 'FAIL'}")
    for name, ks in (("Spec-Bench", sb), ("HumanEval", ["HumanEval"]), ("GSM8K", ["GSM8K"]), ("MGSM", mg)):
        ks = [k for k in ks if k in keys]
        if ks:
            g = {v: gm([s(k, v) for k in ks]) for v in GOOSES if v in vs}
            L.append(f"BUDGET ({name}, diagnostic): " + ", ".join(f"{v} {x:.3f}x" for v, x in g.items())
                     + f" -> fastest {max(g, key=g.get)}")
    fl = [f"{k} {v}" for (k, v), sp in S.items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    L += exact_lines(rows)
    for grp, ks in (("Spec-Bench", sb), ("MGSM non-English", mg), ("all keys", allk)):
        if ks:
            L.append(f"GEOMEAN {grp}: " + ", ".join(f"{v} {gm([s(k, v) for k in ks]):.3f}x" for v in vs)
                     + f", best_goose {gm([bg(k) for k in ks]):.3f}x")
    text = "\n".join(L)
    print(text)
    return text


def analyze_lang(folders):
    L, rows_all, G, fl = ["Exp37 lang: Qwen3-4B, geomean over non-English languages", ""], [], {}, []
    for f in folders:
        job = "indic" if "indic" in f else "world"
        for ph in ("news", "chat"):
            rows = load(f, f"{ph}.jsonl")
            if not rows:
                continue
            rows_all += rows
            keys, vs, S = speeds(rows, VARS)
            ls = [k for k in keys if k != "English"]
            G[job, ph] = {v: gm([S[l, v][0] for l in ls]) for v in vs}
            fl += [f"{job} {ph} {l} {v}" for (l, v), sp in S.items() if sp[0] < 0.97]
            L.append(f"GEOMEAN {job} {ph}: " + ", ".join(f"{v} {x:.3f}x" for v, x in G[job, ph].items()))
            if "sssd_off" in vs:
                thr = 1.0 if ph == "chat" else 0.98
                good = [l for l in ls if S[l, "ours_cal"][0] >= thr * S[l, "sssd_off"][0]]
                L.append(f"OURS >= OFFICIAL SSSD ({job} {ph}, ours_cal >= {thr} x sssd_off): {good} "
                         f"({len(good)} of {len(ls)}, need {len(ls) - 1}) -> {'PASS' if len(good) >= len(ls) - 1 else 'FAIL'}")
    ok = [G[c]["ours_cal_nc" if c[1] == "news" else "ours_cal"] >= G[c]["goose64_keep"] for c in G]
    L.append(f"OURS >= GOOSE64 (news: ours_cal_nc, chat: ours_cal) -> {'PASS' if ok and all(ok) else 'FAIL'}")
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    L += exact_lines(rows_all)
    text = "\n".join(L)
    print(text)
    return text


# ------------------------------------------------------------------------------------------------------------ main
def main():
    if MODE == "bench":
        e.NEW_TOKENS = 32 if TRIAL else x34.GEN
        k, nsh = x34.SHARD.split("/")
        folder = os.path.join(e.RES, f"exp37_bench_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
    else:
        if TRIAL:
            e.NEW_TOKENS = 32
        folder = os.path.join(e.RES, f"exp37_lang_{JOB}" + ("_trial" if TRIAL else ""))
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
    vars_ = [v for v in VARS if v in drafters]
    print(f"[exp37 {MODE}] corpus {dict(Counter(r['lang'] for r in rows))}; variants {vars_}", flush=True)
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
    sets = lambda key: {v: (v, 0.0, False) for v in vars_}  # noqa: E731
    missing = []
    for ph, P in phases:
        x18.run_phase(model, tok, stop, P, drafters, sets, os.path.join(folder, f"{ph}.jsonl"), ph, missing)
    text = analyze_bench([folder]) if MODE == "bench" else analyze_lang([folder])
    if "sssd_off" in drafters:
        text += f"\nSSSD candidate paths dropped as inconsistent: {drafters['sssd_off'].bad}"
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, "exp37_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if ANALYZE:
        (analyze_bench if sys.argv[1] == "analyze-bench" else analyze_lang)(sys.argv[2:])
    else:
        main()
