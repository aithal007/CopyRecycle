"""Experiment 30: scale (Qwen3-8B on two T4s) and draft-budget sweep (Qwen3-4B, Qwen3-1.7B). No corpus anywhere.

MODE=8b     Qwen/Qwen3-8B fp16 split across two T4s (device_map auto); greedy; XL-Sum news, 20 prompts per language,
            English + Hindi, Bengali, Tamil, Telugu, Marathi + Russian, Arabic, Korean, Vietnamese, Japanese.
            Variants: pld, sssd64, tr, goose, ours (exp29 definitions; retrieval stores = prompt, reply, previous replies).
MODE=sweep  per model (one GPU each): (1) verify cost: forward time of q = 1..256 query tokens after a 400- and a
            1000-token cache (best of 10); (2) budget sweep on news (English + 5 Indic, 20 each): ours with budget B in
            {8, 16, 32, 64, 128} (WAR B/2 + SSSD-style B/2) and sssd with B in {16, 64, 128}.

Pass/fail rules (fixed 2026-11-21 before the run):
  8B: OURS >= EQUAL BUDGET   ours >= sssd64 in >= 8 of 10 non-English languages.
  8B: COPY REFUND            Spearman(tokens per word, pld speedup) > 0 over the 10 non-English languages.
  8B: OURS >= GOOSE          ours >= 0.98 x goose in >= 8 of 10.
  SWEEP: VERIFY FLAT         forward(q=64) <= 1.25 x forward(q=1) at the 400-token cache, both models.
  SWEEP: BIG TREES PAY       the best ours budget (Indic geomean) is >= 32 on both models.
  FLOOR, EXACT               as before.
Run: SPEC_MODE=8b|sweep SPEC_CONFIG=qwen3-4b|qwen3-1.7b SPEC_JOB=indic python -u code/exp30_scale.py [trial]
"""
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp26_sweep as x26  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
MODE = os.environ.get("SPEC_MODE", "sweep")
TRIAL = x18.TRIAL
CONFIG = "qwen3-8b" if MODE == "8b" else x18.CONFIG
N = 1 if TRIAL else 20
LANGS8 = ["English", "Hindi", "Bengali", "Tamil", "Telugu", "Marathi", "Russian", "Arabic", "Korean", "Vietnamese", "Japanese"]
LANGS_SW = ["English", "Hindi", "Bengali", "Tamil", "Telugu", "Marathi"]
BUDGETS = [8, 16, 32, 64, 128]
SSSD_B = [16, 64, 128]
QS = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256]


def keep_positions(cache, past, rows):
    """exp21.keep_positions, with the index on each layer's own device (the 8B model spans two GPUs)."""
    if rows == list(range(len(rows))):
        x13.crop_to(cache, past + len(rows))
        return
    base = list(range(past)) + [past + r for r in rows]
    idx = {}
    for layer in cache.layers:
        d = layer.keys.device
        if d not in idx:
            idx[d] = torch.tensor(base, device=d)
        layer.keys = layer.keys.index_select(2, idx[d])
        layer.values = layer.values.index_select(2, idx[d])


x21.keep_positions = keep_positions


def load_8b():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    n = torch.cuda.device_count()
    mm = {i: "13GiB" for i in range(n)}
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.float16, device_map="auto", max_memory=mm)
    print("8B device map:", sorted(set(str(v) for v in model.hf_device_map.values())), flush=True)
    return tok, model.eval()


@torch.no_grad()
def verify_cost(model, past_len, reps=10):
    V = min(1000, model.config.vocab_size)
    ids = torch.randint(0, V, (1, past_len), device=DEVICE)
    out = {}
    for q in QS if not TRIAL else QS[:4]:
        best = float("inf")
        for _ in range(reps if not TRIAL else 2):
            cache = DynamicCache()
            model(ids, past_key_values=cache, use_cache=True)
            w.sync()
            t = time.perf_counter()
            model(torch.randint(0, V, (1, q), device=DEVICE), past_key_values=cache, use_cache=True)
            w.sync()
            best = min(best, time.perf_counter() - t)
        out[q] = best * 1e3
    return out


def ours(B, vocab):
    return x25.Union([x25.WARDraft([], B // 2, vocab), x25.SSSDBudget([], B // 2)])


def analyze(folder, path, vars_, head_lines):
    rows = x18.load_merged(path)
    S = x18.speeds(rows, vars_)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp30 ({MODE}): {CONFIG} fp16 on {gpu} x {torch.cuda.device_count() if DEVICE == 'cuda' else 0}; greedy; no corpus.",
         *head_lines, "", "PHASE news"] + x18.table(rows, vars_, [], "XL-Sum") + [""]
    ls = [l for l in e.LANGS if (l, vars_[-1]) in S and l != "English"]

    def s(l, v):
        return S[l, v][0]

    if MODE == "8b":
        ok = [l for l in ls if s(l, "ours") >= s(l, "sssd64")]
        L.append(f"OURS >= EQUAL BUDGET: {ok} ({len(ok)} of {len(ls)}, need 8) -> {'PASS' if len(ok) >= min(8, len(ls)) else 'FAIL'}")
        ok = [l for l in ls if s(l, "ours") >= 0.98 * s(l, "goose")]
        L.append(f"OURS >= GOOSE: {ok} ({len(ok)} of {len(ls)}, need 8) -> {'PASS' if len(ok) >= min(8, len(ls)) else 'FAIL'}")
        wp = path.replace(".jsonl", "_words.jsonl")
        if os.path.exists(wp):
            W = {}
            for r in map(json.loads, open(wp, encoding="utf-8")):
                a = W.setdefault(r["lang"], [0, 0])
                a[0] += r["tokens"]
                a[1] += r["words"]
            F = {l: W[l][0] / max(W[l][1], 1) for l in ls if l in W and l not in ("Japanese",)}
            from scipy.stats import spearmanr
            fl = sorted(F)
            if len(fl) > 2:
                rho = spearmanr([F[l] for l in fl], [s(l, "pld") for l in fl]).correlation
                L.append(f"COPY REFUND: Spearman(F, pld) {rho:+.2f} over {len(fl)} (Japanese dropped: no spaces) -> "
                         f"{'PASS' if rho > 0 else 'FAIL'}")
    else:
        ind = [l for l in ls]
        gm = {v: float(np.exp(np.mean([np.log(s(l, v)) for l in ind]))) for v in vars_}
        best = max(BUDGETS, key=lambda B: gm[f"ours{B}"])
        L.append("GEOMEAN Indic news: " + ", ".join(f"{v} {g:.3f}x" for v, g in gm.items()))
        L.append(f"BIG TREES PAY: best ours budget {best} (>= 32) -> {'PASS' if best >= 32 else 'FAIL'}")
    fl = [f"{l} {v}" for (l, v), sp in S.items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in rows for d in r.get("div", {}).values() if d[1] is not None]
    tie = [d for d in divs if d[1] < 0.1 and d[2]]
    L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    text = "\n".join(L)
    print(text)
    with open(os.path.join(folder, f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    folder = os.path.join(e.RES, f"exp30_{MODE}_{CONFIG}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    if MODE == "8b":
        tok, model = load_8b()
    else:
        tok, model = e.load_target(next(x for x in e.CONFIGS if x["name"] == CONFIG))
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    vocab = x25.Vocab()
    head_lines = []
    if MODE == "8b":
        adj = x29.Adjacency(model.get_output_embeddings().weight.shape[0])
        drafters = {"pld": x18.PLDDraft(), "sssd64": x25.SSSDBudget([], 64), "tr": x29.TRDraft(adj),
                    "goose": x29.GooseDraft(adj), "ours": ours(64, vocab)}
        langs = LANGS8 if not TRIAL else ["English", "Hindi"]
    else:
        cost = {p: verify_cost(model, p) for p in (400, 1000)}
        for p, c in cost.items():
            head_lines.append(f"verify cost, cache {p}: " + ", ".join(f"q={q} {t:.1f} ms" for q, t in c.items()))
        c4 = cost[400]
        head_lines.append(f"VERIFY FLAT: q=64 {c4.get(64, float('nan')):.1f} ms <= 1.25 x q=1 {c4[1]:.1f} ms -> "
                          f"{'PASS' if c4.get(64, 1e9) <= 1.25 * c4[1] else 'FAIL'}")
        with open(os.path.join(folder, f"{CONFIG}_verify_cost.json"), "w") as f:
            json.dump(cost, f)
        print("\n".join(head_lines), flush=True)
        drafters = {f"sssd{B}": x25.SSSDBudget([], B) for B in SSSD_B}
        drafters.update({f"ours{B}": ours(B, vocab) for B in BUDGETS})
        langs = LANGS_SW if not TRIAL else ["English", "Hindi"]
    vars_ = list(drafters)
    news = x18.ood_prompts(tok, langs, N)
    e.LANGS = {k: None for k in news}
    print(f"[{MODE}] news {list(news)} ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")
    for d in drafters.values():
        for part in getattr(d, "parts", [d]):
            if hasattr(part, "last"):
                part.last = None

    def sets(lang):
        return {v: (v, 0.0, False) for v in vars_}

    path, missing = os.path.join(folder, "news.jsonl"), []
    x18.run_phase(model, tok, stop, news, drafters, sets, path, "news", missing)
    if missing:
        head_lines.append(f"PARTIAL: not run {missing}")
    analyze(folder, path, vars_, head_lines)


if __name__ == "__main__":
    main()
