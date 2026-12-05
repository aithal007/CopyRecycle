"""Experiment 12: real wall-clock speed of the exp11 repair (LoRA body + new rows), its ablations, and the world languages.

Two jobs (env SPEC_JOB), run on separate GPUs when two are available:

  indic  Languages: English, Hindi, Bengali, Tamil, Telugu, Marathi, Hinglish. Same training/test split as exp11 (first 40
         Aya prompts per language are the test set; training prompts come after them). `tt` and `lora` are loaded from the
         exp11 output (same vocabulary, same data), the ablations are trained here with the identical recipe:
           base      published EAGLE-3 head (32k rows)
           tt        new rows only (body frozen)                          [exp11]
           lora      LoRA rank 16 on the body + new rows                  [exp11]  <- the method
           lora_nr   LoRA, published 32k rows only (no new rows)          separates body adaptation from support
           lora_en   LoRA trained on English answers only, 32k rows       is the gain generic adaptation to this target?
  world  Languages: English, Russian, Arabic, Thai, Japanese, Korean, Vietnamese. Per-language vocabulary as exp9
         (SPEC_VOCAB_MODE=perlang). Trained here: tt, lora, lora_nr.

Every variant is evaluated with the real draft-and-verify loop of exp4 (chain depth 7, greedy, fp16 target on a T4), with
the LoRA merged into the body weights (no extra inference cost). Plain greedy decoding with the same manual KV-cache loop is
the timing baseline. Speedup = (plain seconds per token) / (speculative seconds per token), pooled over prompts, 95%
bootstrap interval. Exactness: share of prompts whose output equals plain greedy.

Pass/fail rules:
  indic SPEED     lora speedup >= 1.3x in >= 4 of the 5 Indic languages, and English lora speedup >= English base speedup - 2%.
  world SPEED     lora speedup with 95% lower bound > 1.0x in >= 4 of the 6 non-English languages.
  ROWS MATTER     lora tau - lora_nr tau >= 0.25 in >= 2 of Bengali/Tamil/Telugu (the outside-vocabulary-heavy languages).
  GENERIC SHARE   (descriptive) lora_en's Indic tau gain over base as a share of lora's gain; >= 50% means most of the
                  gain is generic adaptation to the target's outputs rather than language repair.

Run:  SPEC_JOB=indic|world python -u code/exp12_wallclock_ablate.py [trial]
"""
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp10_train_time_test as x10  # noqa: E402
import exp11_lora_margin as m  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = os.environ.get("SPEC_JOB", "indic")
TRIAL = x10.TRIAL
N_TEST = 1 if TRIAL else int(os.environ.get("SPEC_N", 40))  # must stay 40 for indic: exp11's training starts after these
PREV = os.environ.get("SPEC_PREV", "")  # folder holding exp11's heads_exp11.pt and target_answers.jsonl (indic only)
ROWS_LANGS = None  # all languages
SPEC = {  # name: (lora, new rows, training languages or None for all)
    "indic": {"tt": (False, True, None), "lora": (True, True, None),
              "lora_nr": (True, False, None), "lora_en": (True, False, ["English"])},
    "world": {"tt": (False, True, None), "lora": (True, True, None), "lora_nr": (True, False, None)},
}[JOB]
TRAINED = list(SPEC)
VARIANTS = ["base"] + TRAINED
NON_EN = [l for l in e.LANGS if l not in ("English", "Hinglish")]


def merge_lora(head):
    """Fold every LoraLinear into a plain Linear (W + scale * B A). Returns the max output change on a random input."""
    probe = torch.randn(1, 3, 2 * head.H, device=DEVICE)
    before = head.midlayer.self_attn.q_proj(probe)
    for parent in (head.midlayer.self_attn, head.midlayer.mlp):
        for name, mod in list(parent.named_children()):
            if isinstance(mod, m.LoraLinear):
                lin = nn.Linear(mod.base.in_features, mod.base.out_features, bias=False, device=DEVICE)
                with torch.no_grad():
                    lin.weight.copy_(mod.base.weight + mod.scale * (mod.B @ mod.A))
                lin.weight.requires_grad_(False)
                setattr(parent, name, lin)
    return float((before - head.midlayer.self_attn.q_proj(probe)).abs().max())


def train(tok, model, head, repo, pairs, recs, ids_new, base_ids, folder):
    ckpt = os.path.join(folder, "heads_exp12.pt")
    embed = model.get_input_embeddings()
    vs = {k: m.V11(head, ids_new if rows else base_ids, k, lora=lora, repo=repo, embed=embed)
          for k, (lora, rows, _) in SPEC.items()}
    loaded = set()
    sources = [ckpt] + ([os.path.join(PREV, "heads_exp11.pt")] if PREV and JOB == "indic" and not TRIAL else [])
    for src in sources:
        if not os.path.exists(src):
            continue
        sd = torch.load(src, map_location=DEVICE)
        for k, v in vs.items():
            if k in sd and k not in loaded:
                assert sd[k]["W"].shape == v.W.shape, (k, sd[k]["W"].shape, v.W.shape)
                v.W.data.copy_(sd[k]["W"].to(DEVICE))
                if v.lora:
                    v.load_lora(sd[k]["lora"])
                loaded.add(k)
                print(f"{k}: loaded from {src}", flush=True)
    todo = [k for k in vs if k not in loaded]
    if todo:
        items = [(lang, i) for lang, ps in pairs.items() for i in range(len(ps)) if (lang, i) in recs]
        print(f"training {todo}: {len(items)} documents x {m.EPOCHS} epoch(s)", flush=True)
        t0, step = time.time(), 0
        for epoch in range(m.EPOCHS):
            for k in np.random.default_rng(1 + epoch).permutation(len(items)):
                lang, i = items[k]
                act = [n for n in todo if SPEC[n][2] is None or lang in SPEC[n][2]]
                if not act:
                    continue
                ft, P = x10.make_full(tok, recs[(lang, i)])
                if ft is None:
                    continue
                ft, n = ft.to(DEVICE), len(ft)
                starts = x10.choose_starts(P, n) if n - P >= 4 else []
                if len(starts) == 0:
                    continue
                feats, tlog = m.target_part(model, ft, P)
                shared = None
                if any(not vs[a].lora for a in act):
                    with torch.no_grad():
                        shared = m.head_part(head, feats, ft)
                for a in act:
                    m.train_doc(vs[a], shared, feats, tlog, ft, P, n, starts)
                step += 1
                if step % 100 == 0:
                    print(f"epoch {epoch + 1} step {step}: " + ", ".join(
                        f"{a} {np.mean(vs[a].run[-100:]):.3f}" for a in todo if vs[a].run) + f" ({time.time() - t0:.0f}s)",
                          flush=True)
            if epoch + 1 < m.EPOCHS:  # keep a usable head if the session dies before the last epoch finishes
                torch.save({k: {"W": v.W.detach(), "lora": v.lora_state()} for k, v in vs.items()},
                           ckpt.replace(".pt", f"_epoch{epoch + 1}.pt"))
        torch.save({k: {"W": v.W.detach(), "lora": v.lora_state()} for k, v in vs.items()}, ckpt)
    return vs


def speed(rs, v, B=1000):
    tp = np.array([r["time"]["plain"] for r in rs])
    npl = np.array([r["tokens"] for r in rs], float)
    ts = np.array([r["time"][v] for r in rs])
    ns = np.array([r["ntok"][v] for r in rs], float)
    f = lambda i: (tp[i].sum() / npl[i].sum()) / (ts[i].sum() / ns[i].sum())
    rng = np.random.default_rng(0)
    b = [f(rng.integers(0, len(rs), len(rs))) for _ in range(B)]
    return f(np.arange(len(rs))), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def analyze(path):
    rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if not r.get("skipped")]
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp12 ({JOB}): real speculative decoding, {e.CONFIGS[0]['name']} fp16 on {gpu}, chain depth {e.DEPTH}, greedy, "
         f"{e.NEW_TOKENS} new tokens, LoRA merged.",
         "per language: tau (tokens per target call) | per-token speedup over plain [95% CI] | output identical to plain", ""]
    T, S = {}, {}
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        L.append(f"{lang} ({len(rs)} prompts)")
        for v in VARIANTS:
            T[lang, v] = float(np.mean([np.mean([a + 1 for a in r["rounds"][v]]) for r in rs]))
            S[lang, v] = speed(rs, v)
            L.append(f"   {v:<8} tau {T[lang, v]:.2f}   speedup {S[lang, v][0]:.2f}x [{S[lang, v][1]:.2f}, {S[lang, v][2]:.2f}]"
                     f"   identical {100 * np.mean([r['same'][v] for r in rs]):.0f}%")
    L.append("")
    if ("English", "base") in S:
        en_ok = S["English", "lora"][0] >= S["English", "base"][0] * 0.98
        if JOB == "indic":
            fast = [l for l in NON_EN if (l, "lora") in S and S[l, "lora"][0] >= 1.3]
            ok = len(fast) >= 4 and en_ok
            L.append(f"INDIC SPEED: lora >= 1.3x in {fast or 'none'} (need 4 of 5); English lora {S['English', 'lora'][0]:.2f}x vs "
                     f"base {S['English', 'base'][0]:.2f}x (need >= base - 2%) -> {'PASS' if ok else 'FAIL'}")
            rows_ok = [l for l in ("Bengali", "Tamil", "Telugu") if (l, "lora") in T and T[l, "lora"] - T[l, "lora_nr"] >= 0.25]
            L.append(f"ROWS MATTER: lora - lora_nr tau >= 0.25 in {rows_ok or 'none'} (need 2 of 3) -> "
                     f"{'PASS' if len(rows_ok) >= 2 else 'FAIL'}")
            for l in NON_EN:
                if (l, "lora") in T:
                    g, ge = T[l, "lora"] - T[l, "base"], T[l, "lora_en"] - T[l, "base"]
                    L.append(f"   {l:<9} tau base {T[l, 'base']:.2f}  lora_en {T[l, 'lora_en']:.2f}  lora_nr {T[l, 'lora_nr']:.2f}  "
                             f"lora {T[l, 'lora']:.2f}   generic share {ge / g if g > 0 else float('nan'):.0%}")
        else:
            fast = [l for l in NON_EN if (l, "lora") in S and S[l, "lora"][1] > 1.0]
            ok = len(fast) >= 4
            L.append(f"WORLD SPEED: lora 95% lower bound > 1.0x in {fast or 'none'} (need 4 of {len(NON_EN)}) -> "
                     f"{'PASS' if ok else 'FAIL'}; English lora {S['English', 'lora'][0]:.2f}x vs base {S['English', 'base'][0]:.2f}x")
            for l in NON_EN:
                if (l, "lora") in T:
                    L.append(f"   {l:<10} tau base {T[l, 'base']:.2f}  tt {T[l, 'tt']:.2f}  lora_nr {T[l, 'lora_nr']:.2f}  "
                             f"lora {T[l, 'lora']:.2f}")
    text = "\n".join(L)
    print(text)
    with open(path.replace(".jsonl", "_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    e.N_PROMPTS = N_TEST
    c = e.CONFIGS[0]
    folder = os.path.join(e.RES, f"exp12_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{c['name']}.jsonl")
    if PREV and JOB == "indic" and not TRIAL:
        src = os.path.join(PREV, "target_answers.jsonl")
        dst = os.path.join(folder, "target_answers.jsonl")
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)  # same prompts as exp11: generate_target_answers re-checks each prompt's text
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    pairs = x3.train_texts(N_TEST, x10.TRAIN_PER_LANG)
    flat = [(lang, i, u, a) for lang, ps in pairs.items() for i, (u, a) in enumerate(ps)]
    print(f"[{JOB}] training prompts per language:", {k: len(v) for k, v in pairs.items()}, flush=True)
    recs = x10.generate_target_answers(tok, model, flat, folder)
    ids_new = x3.choose_vocabs(tok, pairs, head)["union_frozen"].to(DEVICE)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    print(f"[{JOB}] draft vocabulary with new rows: {len(ids_new)} ({len(ids_new) - len(base_ids)} new)", flush=True)
    vs = train(tok, model, head, c["head"], pairs, recs, ids_new, base_ids, folder)
    for k, v in vs.items():
        if v.lora:
            print(f"{k}: LoRA merged, max output change {merge_lora(v.head):.2e}", flush=True)
    dr = {"base": (head, x3.Drafter(head, head.lm_head.weight.detach(), base_ids))}
    for k, v in vs.items():
        dr[k] = (v.head, x3.Drafter(v.head, v.W.detach(), v.ids))
    stop = set(x3.end_ids(tok))

    P = e.prompts(N_TEST)
    if TRIAL:
        P = {k: v for k, v in P.items() if k in ("English", NON_EN[0])}
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for hd, d in dr.values():
        w.speculative(tok, model, hd, lambda s, h, d=d: d(h), warm, stop)
    done = set()
    if os.path.exists(path):
        done = {(r["lang"], r["i"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    for lang, ts in P.items():
        for i, text in enumerate(ts):
            if (lang, i) in done:
                continue
            ids = w.prompt_ids(tok, text)
            w.sync()
            t = time.perf_counter()
            ref = w.plain(model, ids, stop)
            w.sync()
            r = {"lang": lang, "i": i, "time": {"plain": time.perf_counter() - t}, "rounds": {}, "same": {}, "ntok": {}}
            if len(ref) < 8:
                r = {"lang": lang, "i": i, "skipped": True}
            else:
                r["tokens"] = len(ref)
                for v, (hd, d) in dr.items():
                    w.sync()
                    t = time.perf_counter()
                    resp, rounds = w.speculative(tok, model, hd, lambda s, h, d=d: d(h), ids, stop)
                    w.sync()
                    r["time"][v], r["rounds"][v], r["same"][v], r["ntok"][v] = time.perf_counter() - t, rounds, resp == ref, len(resp)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            if not r.get("skipped"):
                print(f"[{JOB}] {lang} {i}: " + ", ".join(
                    f"{v} {np.mean([a + 1 for a in r['rounds'][v]]):.2f}/x{(r['time']['plain'] / r['tokens']) / (r['time'][v] / r['ntok'][v]):.2f}"
                    for v in dr) + f" ({time.time() - t0:.0f}s)", flush=True)
    analyze(path)


if __name__ == "__main__":
    main()
