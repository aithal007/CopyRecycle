"""Experiment 38: ours_h = ours_g's retrieved chains kept whole + the remaining budget filled best-first by calibrated
acceptance probability (Token Recycling children of any node).

Why: exp36 showed the calibrated best-first tree (ours_cal) helps on English/code/math (Qwen3-1.7B bench +5% over
ours_g) but hurts copy-rich text (Qwen3-4B Indic news -6%): the path product of a long copied spine is small even when
every conditional acceptance is high, so best-first selection cuts copies that exp35 showed are worth +21%.
ours_h keeps every retrieved chain (WAR 20, SSSD-style 20, PLD spine <= 24, merged; as ours_g) and spends only the
rest of the 64-node budget best-first, by calibrated path probability, on TR children of any node (ours_g instead adds
a fixed 2 alternatives of length 3 per spine node). Calibration as exp36: per (language, source, depth) and
(language, TR rank), updated from every verification.

MODE=lang   Qwen3-4B, indic + world, news (40) + chat (40), corpus. Variants ours_g, ours_h, ours_h_nc, sssd_off.
MODE=bench  exp34 prompts/shards, 256 new tokens, no corpus. Variants tr, ours_g_nc, ours_cal_nc, ours_h_nc.

Pass/fail rules (fixed 2026-11-23 before any exp38 run):
 lang:  H KEEPS COPY   ours_h >= 0.98 x ours_g in all 4 cells (indic/world x news/chat geomeans).
        H HELPS        ours_h >= 1.02 x ours_g in at least 1 cell.
        H >= SSSD      ours_h >= sssd_off in >= n-1 non-English chat languages and >= 0.98 x in >= n-1 news, both jobs.
 bench: H BEST        geomean over all keys: ours_h_nc > ours_g_nc and >= 0.98 x ours_cal_nc.
        H SPEC-BENCH  Spec-Bench geomean: ours_h_nc >= tr.
 all:   FLOOR, EXACT, OFFICIAL EXACT (sssd_off).
"""
import heapq
import math
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("GOOSE_PATH"):
    sys.path.insert(0, os.environ["GOOSE_PATH"])
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402

ANALYZE = len(sys.argv) > 1 and sys.argv[1].startswith("analyze")
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp36_calib as x36  # noqa: E402
if not ANALYZE:
    import exp14_data_perlang_hybrid as x14  # noqa: E402
    import exp23_fertility_tree as x23  # noqa: E402
    import exp24_fair as x24  # noqa: E402
    import exp31_oursg as x31  # noqa: E402
    import exp34_bench as x34  # noqa: E402
    import exp37_fair as x37  # noqa: E402
    import exp3_train_draft_head as x3  # noqa: E402
    import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
MODE = os.environ.get("SPEC_MODE", "lang")
JOB = x13.JOB
TRIAL = "trial" in sys.argv[1:]
VARS = {"lang": ["ours_g", "ours_h", "ours_h_nc", "sssd_off"], "bench": ["tr", "ours_g_nc", "ours_cal_nc", "ours_h_nc"]}[MODE]


class OursH(x36.OursCal):
    """Retrieved chains whole (as ours_g); remaining budget best-first over TR children by calibrated path probability."""

    def propose_tree(self, seq, n, thr):
        L = x36.group(self.lang)
        srcs = [(name, c) for name, d in zip(self.names, self.parts) for c in d.propose_tree(seq, n, thr) if c]
        s = x18.pld_match(seq, kmax=self.spine)
        if s:
            srcs.append(("pld", s))
        sel, logp = {}, {(): 0.0}
        for name, c in srcs:                       # chain nodes: whole, budget permitting, in source order
            for d in range(1, len(c) + 1):
                path = tuple(c[:d])
                key = (L, name, min(d, x36.DMAX))
                if path in sel:
                    sel[path].append(key)
                    continue
                if len(sel) >= self.budget:
                    break
                sel[path] = [key]
                logp[path] = logp[path[:-1]] + math.log(max(self.cal.p(key, x36.CHAIN_PRIOR), 1e-6))
        heap, cnt = [], 0
        for path in [()] + list(sel):              # TR children of the root and of every chain node
            last = path[-1] if path else seq[-1]
            for r, t in enumerate(self.adj.row(last)):
                child = path + (t,)
                if child in sel:
                    continue
                key = (L, "tr", r)
                cnt += 1
                heapq.heappush(heap, (-(logp[path] + math.log(max(self.cal.p(key, x36.TR_PRIOR[r]), 1e-6))), cnt, child, key))
        while heap and len(sel) < self.budget:
            neg, _, path, key = heapq.heappop(heap)
            if path in sel:
                continue
            sel[path] = [key]
            logp[path] = -neg
            for r, t in enumerate(self.adj.row(path[-1])):
                child = path + (t,)
                if child not in sel:
                    k2 = (L, "tr", r)
                    cnt += 1
                    heapq.heappush(heap, (-(-neg + math.log(max(self.cal.p(k2, x36.TR_PRIOR[r]), 1e-6))), cnt, child, k2))
        self._meta = sel
        inner = {p[:-1] for p in sel}
        return [list(p) for p in sel if p not in inner]


def make_h(rows, vocab, adj):
    return OursH([x25.WARDraft(rows, 20, vocab), x25.SSSDBudget(rows, 20)], ["war", "sssd"], adj)


def drafters_for(tok, model, rows):
    vocab, V = x25.Vocab(), model.get_output_embeddings().weight.shape[0]
    A = lambda: x29.Adjacency(V)  # noqa: E731
    if MODE == "bench":
        return {"tr": x29.TRDraft(A()), "ours_g_nc": x31.make([], vocab, A()), "ours_cal_nc": x36.make_cal([], vocab, A()),
                "ours_h_nc": make_h([], vocab, A())}
    d = {"ours_g": x31.make(rows, vocab, A()), "ours_h": make_h(rows, vocab, A()), "ours_h_nc": make_h([], vocab, A())}
    try:
        d["sssd_off"] = x37.OfficialSSSD(rows, V)
    except Exception as ex:  # noqa: BLE001
        print("OFFICIAL SSSD UNAVAILABLE (variant dropped):", repr(ex), flush=True)
    return d


# ------------------------------------------------------------------------------------------------------------ analysis
def gm(xs):
    return float(np.exp(np.mean(np.log(xs)))) if len(xs) else float("nan")


def load(folder, name):
    p = os.path.join(folder, name)
    return [r for r in x18.load_merged(p) if "time" in r] if os.path.exists(p) else []


def speeds(rows):
    keys = []
    for r in rows:
        if r["lang"] not in keys:
            keys.append(r["lang"])
    e.LANGS = {k: None for k in keys}
    vs = [v for v in VARS if any(v in r["time"] for r in rows)]
    return keys, vs, x18.speeds(rows, vs)


def exact(rows):
    out = []
    for name, keep in (("OFFICIAL EXACT", lambda v: v == "sssd_off"), ("EXACT (ours)", lambda v: v != "sssd_off")):
        divs = [d for r in rows for v, d in r.get("div", {}).items() if keep(v) and d[1] is not None]
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        out.append(f"{name}: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
                   f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    return out


def analyze_lang(folders):
    L, G, fl, allrows = ["Exp38 lang: Qwen3-4B, geomean over non-English languages", ""], {}, [], []
    for f in folders:
        job = "indic" if "indic" in f else "world"
        for ph in ("news", "chat"):
            rows = load(f, f"{ph}.jsonl")
            if not rows:
                continue
            allrows += rows
            keys, vs, S = speeds(rows)
            ls = [k for k in keys if k != "English"]
            G[job, ph] = {v: gm([S[l, v][0] for l in ls]) for v in vs}
            fl += [f"{job} {ph} {l} {v}" for (l, v), sp in S.items() if sp[0] < 0.97]
            L.append(f"GEOMEAN {job} {ph}: " + ", ".join(f"{v} {x:.3f}x" for v, x in G[job, ph].items()))
            if "sssd_off" in vs:
                thr = 1.0 if ph == "chat" else 0.98
                good = [l for l in ls if S[l, "ours_h"][0] >= thr * S[l, "sssd_off"][0]]
                L.append(f"H >= SSSD ({job} {ph}): {len(good)} of {len(ls)}, need {len(ls) - 1} -> "
                         f"{'PASS' if len(good) >= len(ls) - 1 else 'FAIL'}")
    r = {c: G[c]["ours_h"] / G[c]["ours_g"] for c in G}
    L.append(f"H KEEPS COPY: ratios ours_h/ours_g {[(c, round(x, 3)) for c, x in r.items()]} -> "
             f"{'PASS' if r and all(x >= 0.98 for x in r.values()) else 'FAIL'}")
    L.append(f"H HELPS -> {'PASS' if any(x >= 1.02 for x in r.values()) else 'FAIL'}")
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    L += exact(allrows)
    text = "\n".join(L)
    print(text)
    return text


def analyze_bench(folders):
    rows = [r for f in folders for r in load(f, "bench.jsonl")]
    keys, vs, S = speeds(rows)
    allk = [k for k in keys if all((k, v) in S for v in vs)]
    sb = [k for k in keys if k.startswith("SB|")]
    g = {v: gm([S[k, v][0] for k in allk]) for v in vs}
    gs = {v: gm([S[k, v][0] for k in sb]) for v in vs}
    L = [f"Exp38 bench: folders {folders}",
         "GEOMEAN all keys: " + ", ".join(f"{v} {x:.3f}x" for v, x in g.items()),
         "GEOMEAN Spec-Bench: " + ", ".join(f"{v} {x:.3f}x" for v, x in gs.items()),
         f"H BEST -> {'PASS' if g['ours_h_nc'] > g['ours_g_nc'] and g['ours_h_nc'] >= 0.98 * g['ours_cal_nc'] else 'FAIL'}",
         f"H SPEC-BENCH -> {'PASS' if gs['ours_h_nc'] >= gs['tr'] else 'FAIL'}"]
    fl = [f"{k} {v}" for (k, v), sp in S.items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    L += exact(rows)[1:]
    text = "\n".join(L)
    print(text)
    return text


# ------------------------------------------------------------------------------------------------------------ main
def main():
    if MODE == "bench":
        e.NEW_TOKENS = 32 if TRIAL else x34.GEN
        k, nsh = x34.SHARD.split("/")
        folder = os.path.join(e.RES, f"exp38_bench_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
        tok, model = x34.load_model()
    else:
        if TRIAL:
            e.NEW_TOKENS = 32
        folder = os.path.join(e.RES, f"exp38_lang_{JOB}" + ("_trial" if TRIAL else ""))
        tok, model = e.load_target(next(x for x in e.CONFIGS if x["name"] == x18.CONFIG))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    rows = x24.answers(os.path.join(x18.PREV, "target_answers.jsonl")) if MODE == "lang" else []
    drafters = drafters_for(tok, model, rows)
    vars_ = [v for v in VARS if v in drafters]
    print(f"[exp38 {MODE}] corpus {dict(Counter(r['lang'] for r in rows))}; variants {vars_}", flush=True)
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
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, "exp38_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if ANALYZE:
        (analyze_bench if sys.argv[1] == "analyze-bench" else analyze_lang)(sys.argv[2:])
    else:
        main()
