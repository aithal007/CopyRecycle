"""Experiment 46: final benchmark table (fixed in advance 2026-11-27 in the experiment log, before any run).

Methods: pld, goose_off (official Goose c5c8bb3), tr (Token Recycling), L4 (CopyRecycle), L4cap (CopyRecycle-Cap).
Models: qwen3-4b, qwen3-1.7b, llama3.2-3b (Llama-3.2-3B-Instruct). Data: exp43 keys at SPEC_SCALE=2.
For bench keys every method's tokens and the plain tokens are written to outputs.jsonl (task accuracy offline).
Claims, per model: MAIN L4cap >= pld, goose_off, tr in NEWS-XX, CHAT-XX, CM (95% bootstrap CIs); TRANS / SB / CHAT-EN
reported; CAP L4cap / L4 geomean; ACCURACY within +-1 problem of plain; FLOOR, EXACT as exp39.
Run:     SPEC_MODEL=qwen3-4b|qwen3-1.7b|llama3.2-3b SPEC_SCALE=2 SPEC_SHARD=k/N GOOSE_PATH=... python -u code/exp46_final.py
Analyse: python code/exp46_final.py analyze <folders...>
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp44_cap as x44  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402

x43, x39 = x44.x43, x44.x39
ANALYZE, TRIAL = x44.ANALYZE, x44.TRIAL
GROUPS, NONEN = x43.GROUPS, x43.NONEN
VARS = ["pld", "goose_off", "tr", "L4", "L4cap"]
BASES = ["pld", "goose_off", "tr"]
LLAMA = {"name": "llama3.2-3b", "target": "unsloth/Llama-3.2-3B-Instruct", "head": None, "quant": None}

if not ANALYZE:
    def drafters_for(tok, model):
        V = model.get_output_embeddings().weight.shape[0]
        dev = model.get_output_embeddings().weight.device
        d = x39.drafters_for(tok, model)
        return {"pld": x18.PLDDraft(), "goose_off": d["goose_off"], "tr": d["tr"], "L4": d["L4"],
                "L4cap": x44.CapLadder(V, dev)}

    class Recorder:
        """Keeps the plain reply and each method's reply of the current prompt (keyed by the prompt ids)."""

        def __init__(self, x13, w):
            self.cur, self.out = None, {}
            ev = sys.modules["exp13_adaptive_baselines"].__dict__   # the original evaluate's globals (exp25 wraps it)
            t1, pl = ev["time_one"], w.plain

            def time_one(model, dr, ids, stop, thr, fb, lang):
                dt, resp, rounds = t1(model, dr, ids, stop, thr, fb, lang)
                name = next((k for k, v in self.drafters.items() if v is dr), "?")
                self.out.setdefault(tuple(ids[0].tolist()), {})[name] = list(map(int, resp))
                return dt, resp, rounds

            def plain(model, ids, stop, *a, **k):
                r = pl(model, ids, stop, *a, **k)
                self.out.setdefault(tuple(ids[0].tolist()), {}).setdefault("plain", list(map(int, r)))
                return r
            ev["time_one"] = time_one
            w.plain = plain
            self.drafters = {}


def bootstrap_ratio(rows, ks, a, b, B=1000):
    """95% CI of geomean over keys of speed(a)/speed(b), resampling prompts within each key."""
    rng = np.random.default_rng(0)
    by = {k: [r for r in rows if r["lang"] == k and a in r["time"] and b in r["time"]] for k in ks}

    def sp(rs, v):
        tp = sum(r["time"]["plain"] for r in rs); npl = sum(r["tokens"] for r in rs)
        tv = sum(r["time"][v] for r in rs); nv = sum(r["ntok"][v] for r in rs)
        return (tp / npl) / (tv / nv)
    vals = []
    for _ in range(B):
        lr = []
        for k, rs in by.items():
            if rs:
                s = [rs[i] for i in rng.integers(0, len(rs), len(rs))]
                lr.append(np.log(sp(s, a) / sp(s, b)))
        vals.append(np.exp(np.mean(lr)))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def analyze(folders):
    rows = x43.load_rows(folders)
    keys = []
    for r in rows:
        if r["lang"] not in keys:
            keys.append(r["lang"])
    e.LANGS = {k: None for k in keys}
    vs = [v for v in VARS if any(v in r["time"] for r in rows)]
    S = x18.speeds(rows, vs)
    G, GK = {}, {}
    for g in GROUPS:
        ks = [k for k in keys if x43.group(k) == g and all((k, v) in S for v in vs)]
        if ks:
            GK[g] = ks
            G[g] = {v: x39.gm([S[k, v][0] for k in ks]) for v in vs}
            G[g]["_tau"] = {v: sum(r["ntok"][v] for r in rows if r["lang"] in ks and v in r["ntok"]) /
                            max(1, sum(len(r["rounds"][v]) for r in rows if r["lang"] in ks and v in r["rounds"]))
                            for v in vs}
    L = [f"Exp46 final benchmark: folders {folders}", ""]
    L += x18.table(rows, vs, [("L4cap", b) for b in BASES if b in vs] + [("L4cap", "L4")], "exp46") + [""]
    for g, d in G.items():
        L.append(f"GROUP {g}: speed " + ", ".join(f"{v} {d[v]:.3f}x" for v in vs) +
                 " | tau " + ", ".join(f"{v} {d['_tau'][v]:.2f}" for v in vs))
    L.append("")
    for g in G:
        best = max((b for b in BASES if b in vs), key=lambda b: G[g][b])
        lo, hi = bootstrap_ratio(rows, GK[g], "L4cap", best)
        L.append(f"VS BEST {g}: best baseline {best} {G[g][best]:.3f}x, L4cap {G[g]['L4cap']:.3f}x, ratio "
                 f"{G[g]['L4cap'] / G[g][best]:.3f} [95% CI {lo:.3f}, {hi:.3f}]")
    bad = [(g, b, round(G[g]["L4cap"] / G[g][b], 3)) for g in ("NEWS-XX", "CHAT-XX", "CM") if g in G
           for b in BASES if b in vs and G[g]["L4cap"] < G[g][b]]
    L.append(f"MAIN (L4cap >= pld, goose_off, tr in NEWS-XX, CHAT-XX, CM): losses {bad or 'none'} -> "
             f"{'PASS' if not bad else 'FAIL'}")
    if "L4" in vs:
        rs = [G[g]["L4cap"] / G[g]["L4"] for g in G]
        L.append(f"CAP: L4cap/L4 geomean over groups {x39.gm(rs):.3f}, min {min(rs):.3f}")
    fl = [f"{k} {v}" for (k, v), sp in S.items() if sp[0] < 0.97 and v in ("L4", "L4cap")]
    L.append(f"FLOOR (L4, L4cap): below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in rows for v, d in r.get("div", {}).items() if v in ("L4", "L4cap") and d[1] is not None]
    tie = [d for d in divs if d[1] < 0.1 and d[2]]
    L.append(f"EXACT (ours): {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    L.append(f"keys {len(keys)}, rows {len(rows)}")
    text = "\n".join(L)
    print(text)
    return text


def load_model(x34):
    if x34.MODEL == "llama3.2-3b":
        return e.load_target(LLAMA)
    return x34.load_model()


def main():
    x34, x3, x25, x23, w, x13 = x39.x34, x39.x3, x39.x25, x39.x23, x39.w, x39.x13
    k, nsh = x34.SHARD.split("/")
    folder = os.path.join(e.RES, f"exp46_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = load_model(x34)
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    drafters = drafters_for(tok, model)
    rec = Recorder(x13, w)
    rec.drafters = drafters
    B, T = x43.prompts(tok)
    allp = x34.shard({**B, **T})
    B = {k_: v for k_, v in allp.items() if k_ in B}
    T = {k_: v for k_, v in allp.items() if k_ in T}
    e.LANGS = {k_: None for k_ in list(B) + list(T)}
    print(f"[exp46] {x34.MODEL} variants {VARS}; keys {[(k_, len(v)) for k_, v in allp.items()]} "
          f"({time.time() - t0:.0f}s)", flush=True)
    e.NEW_TOKENS = 32
    warm = w.prompt_ids(tok, "Hello")
    ref = w.plain(model, warm, stop)
    for v, d in drafters.items():
        resp, _ = x13.run(model, d, warm, stop, 0.0, False, "English")
        print(f"warm-up {v}: identical to plain {resp == ref}", flush=True)
    sets = lambda key: {v: (v, 0.0, False) for v in VARS}  # noqa: E731
    missing = []
    for ph, P, gen in (("text", T, 128), ("bench", B, 256)):
        if P:
            e.NEW_TOKENS = 32 if TRIAL else gen
            rec.out = {}
            x18.run_phase(model, tok, stop, P, drafters, sets, os.path.join(folder, f"{ph}.jsonl"), ph, missing)
            if ph == "bench":
                with open(os.path.join(folder, "outputs.jsonl"), "a", encoding="utf-8") as f:
                    for key, ts in P.items():
                        for i, text in enumerate(ts):
                            o = rec.out.get(tuple(w.prompt_ids(tok, text)[0].tolist()))
                            if o:
                                f.write(json.dumps({"lang": key, "i": i, **o}) + "\n")
    text = analyze([folder])
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, "exp46_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if ANALYZE:
        analyze(sys.argv[2:])
    else:
        main()
