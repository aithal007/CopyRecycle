"""Experiment 51: CopyRecycle under temperature sampling (fixed in advance 2026-11-28 in the experiment log, before any run).

Qwen3-4B, temperature 0.7, top-p 0.8, top-k 20 (Qwen3's non-thinking default). Prompts: the exp46 keys (code/exp43_ccr.py)
at SPEC_SCALE. Verification: exp27's exact sampled tree verification (the target draws its token at every tree position;
a drafted child is accepted only if it equals that draw), so every method's output is distributed exactly as plain
sampling. Token Recycling tables observe every forward pass (exp32's wrapper). Plain sampling and every method use the
same seed per prompt.
Methods: pld (prompt lookup as a one-chain tree), goose (exp39 L0: the official Goose tree rebuilt in our harness; the
released goose.decode has no tree-sampling path), tr, L4 (CopyRecycle without the router), L4cap (CopyRecycle).
Rules: MAIN-SAMPLE (L4cap >= pld, goose, tr on NEWS-XX, CHAT-XX, CM), FLOOR (L4cap >= 0.97x plain in every group),
ROUTER (L4cap / L4 reported).
Run:     SPEC_MODEL=qwen3-4b SPEC_SCALE=1 SPEC_SHARD=k/N GOOSE_PATH=... python -u code/exp51_sample.py [trial]
Analyse: python code/exp51_sample.py analyze <folders...>
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ANALYZE = len(sys.argv) > 1 and sys.argv[1] == "analyze"

VARS = ["pld", "goose", "tr", "L4", "L4cap"]
BASES = ["pld", "goose", "tr"]
GROUPS = ["NEWS-EN", "NEWS-XX", "CHAT-EN", "CHAT-XX", "TRANS-XX", "CM", "SB"]


def group(k):
    import exp43_ccr as x43
    return x43.group(k)


def load(folders):
    rows = []
    for f in folders:
        for ph in ("text", "bench"):
            p = os.path.join(f, f"{ph}.jsonl")
            if os.path.exists(p):
                rows += [r for r in map(json.loads, open(p, encoding="utf-8")) if not r.get("skipped")]
    return rows


def speed(rs, v):
    tp = sum(r["time"]["plain"] for r in rs); npl = sum(r["tokens"] for r in rs)
    tv = sum(r["time"][v] for r in rs); nv = sum(r["ntok"][v] for r in rs)
    return (tp / npl) / (tv / nv)


def tau(rs, v):
    return float(np.mean([sum(a + 1 for _, a in r["rounds"][v]) / max(1, len(r["rounds"][v])) for r in rs]))


def analyze(folders, B=1000):
    rows = [r for r in load(folders) if all(v in r["time"] for v in VARS)]
    by = {}
    for r in rows:
        by.setdefault(r["lang"], []).append(r)
    gk = {g: [k for k in by if group(k) == g] for g in GROUPS}
    gk = {g: ks for g, ks in gk.items() if ks}
    gm = lambda s, ks, v: float(np.exp(np.mean([np.log(speed(s[k], v)) for k in ks])))  # noqa: E731
    L = [f"Exp51 sampling (T={'0.3' if any('mistral' in f for f in folders) else '0.7'}, top-p 0.8, top-k 20): {len(rows)} prompts, {len(by)} keys, folders {folders}"]
    main_ok, floor_ok, rr = True, True, []
    for g, ks in gk.items():
        sp = {v: gm(by, ks, v) for v in VARS}
        best = max(BASES, key=lambda v: sp[v])
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(B):
            s = {k: [by[k][i] for i in rng.integers(0, len(by[k]), len(by[k]))] for k in ks}
            bs.append(gm(s, ks, "L4cap") / gm(s, ks, best))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        win = all(sp["L4cap"] >= sp[v] for v in BASES)
        if g in ("NEWS-XX", "CHAT-XX", "CM"):
            main_ok &= win
        floor_ok &= sp["L4cap"] >= 0.97
        rr.append(sp["L4cap"] / sp["L4"])
        L.append(f"GROUP {g} ({len(ks)} keys): " + ", ".join(f"{v} {sp[v]:.2f}x" for v in VARS) +
                 f" | tau " + " ".join(f"{v} {np.mean([tau(by[k], v) for k in ks]):.2f}" for v in VARS) +
                 f" | L4cap vs best ({best}) {sp['L4cap'] / sp[best]:.3f} [{lo:.3f}, {hi:.3f}] {'win' if win else 'LOSS'}")
    L.append(f"MAIN-SAMPLE (NEWS-XX, CHAT-XX, CM): {'PASS' if main_ok else 'FAIL'}")
    L.append(f"FLOOR (L4cap >= 0.97x plain in every group): {'PASS' if floor_ok else 'FAIL'}")
    L.append(f"ROUTER (reported): L4cap / L4 geomean over groups {np.exp(np.mean(np.log(rr))):.3f}")
    text = "\n".join(L)
    print(text)
    return text


if not ANALYZE:
    import exp27_sample_family as x27  # noqa: E402
    import exp32_confirm  # noqa: E402,F401  (installs the observing run_tree_s on x27)
    import exp44_cap as x44  # noqa: E402
    import exp46_final as x46  # noqa: E402
    x43, x39 = x44.x43, x44.x39
    import torch  # noqa: E402

    def draw(logits, gen):
        """x27.draw with the distribution moved to the generator's device: on Qwen3-8B split over two GPUs the logits
        live on the last GPU and the generator on the first. A no-op on one GPU (same draws as exp27)."""
        p = x27.probs_of(logits)
        p = p.cpu() if gen.device.type == "cpu" else p.to(gen.device)
        return torch.multinomial(p, 1, generator=gen).squeeze(-1).tolist()
    x27.draw = draw          # plain_s and run_tree_s look draw up at call time
    if os.environ.get("SPEC_MODEL", "").startswith("mistral"):
        x27.TEMP = 0.3       # Mistral's recommended temperature (fixed in advance 2026-11-29); top-p 0.8, top-k 20 as Qwen3

    def drafters_for(tok, model):
        V = model.get_output_embeddings().weight.shape[0]
        dev = model.get_output_embeddings().weight.device
        return {"pld": x27.PLDTree(), "goose": x39.Ladder(*x39.LADDER["L0"], V, dev),
                "tr": x39.x29.TRDraft(x39.x29.Adjacency(V)), "L4": x39.Ladder(*x39.LADDER["L4"], V, dev),
                "L4cap": x44.CapLadder(V, dev)}


def main():
    x34, x3, x25, x23, w = x39.x34, x39.x3, x39.x25, x39.x23, x39.w
    e = x46.e
    k, nsh = x34.SHARD.split("/")
    trial = "trial" in sys.argv[1:]
    folder = os.path.join(e.RES, f"exp51_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if trial else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = x46.load_model(x34)
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    drafters = drafters_for(tok, model)
    B, T = x43.prompts(tok)
    allp = x34.shard({**B, **T})
    B = {k_: v for k_, v in allp.items() if k_ in B}
    T = {k_: v for k_, v in allp.items() if k_ in T}
    if trial:
        B = {k_: v[:1] for k_, v in list(B.items())[:2]}
        T = {k_: v[:1] for k_, v in list(T.items())[:2]}
    e.LANGS = {k_: None for k_ in list(B) + list(T)}
    print(f"[exp51] {x34.MODEL} variants {VARS}; keys {[(k_, len(v)) for k_, v in {**T, **B}.items()]} "
          f"({time.time() - t0:.0f}s)", flush=True)
    e.NEW_TOKENS = 32
    warm = w.prompt_ids(tok, "Hello")
    for v, d in drafters.items():       # warm-up, as exp46 (tables are kept across requests in both)
        x27.run_tree_s(model, d, warm, stop, x27.gen_for(0), "English")
    for ph, P, gen in (("text", T, 128), ("bench", B, 256)):
        if P:
            e.NEW_TOKENS = 32 if trial else gen
            x27.evaluate_s(model, tok, stop, P, drafters, os.path.join(folder, f"{ph}.jsonl"), ph)
    text = analyze([folder])
    with open(os.path.join(folder, "exp51_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if ANALYZE:
        analyze(sys.argv[2:])
    else:
        main()
