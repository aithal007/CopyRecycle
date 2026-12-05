"""Experiment 6: are the speculative/plain output mismatches floating-point near-ties?

In exp4/exp5 the speculative output differed from plain greedy decoding for 2-9% (Qwen3-1.7B fp16), 27-72% (Qwen3-4B fp16)
and up to 98% (Llama 4-bit) of prompts. Speculative decoding is exact in exact arithmetic; in floating point, verifying
several tokens in one forward pass and decoding one token at a time use different kernels, so a near-tie between the top
two tokens can flip. This checks that explanation, with the published draft head only (no training):

  1. Same prompts in fp32 (Qwen3-1.7B): mismatches should (nearly) disappear.
  2. At the first position where the two outputs differ, the plain run's logit gap between its own token and the
     speculative run's token should be tiny compared with the typical top-1/top-2 gap at ordinary positions.

Rule fixed before running: the near-tie explanation is SUPPORTED if (a) fp32 gives >= 98% identical outputs for
Qwen3-1.7B, and (b) in fp16, the median gap at first divergences is below 5% of the median top-2 gap at all positions.

Env: SPEC_CONFIG (exp1 config name), SPEC_DTYPE (fp16 | fp32), SPEC_N (prompts per language, default 30), SPEC_EXP.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp3_train_draft_head as x  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
CONFIG = os.environ.get("SPEC_CONFIG", "qwen3-1.7b")
DTYPE = os.environ.get("SPEC_DTYPE", "fp16")
N = int(os.environ.get("SPEC_N", 30))
EXP = os.environ.get("SPEC_EXP", "exp6")


@torch.no_grad()
def plain_with_gaps(model, ids, stop):
    """Plain greedy decoding; also returns, per step, the logits row (to measure gaps later)."""
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True)
    rows = [out.logits[0, -1].float()]
    seq = ids[0].tolist() + [int(rows[-1].argmax())]
    P = ids.shape[1]
    while len(seq) - P < e.NEW_TOKENS and seq[-1] not in stop:
        out = model(torch.tensor([[seq[-1]]], device=DEVICE), past_key_values=cache, use_cache=True)
        rows.append(out.logits[0, -1].float())
        seq.append(int(rows[-1].argmax()))
    return seq[P:], rows


def analyze(path):
    rs = [json.loads(l) for l in open(path, encoding="utf-8")]
    rs = [r for r in rs if not r.get("skipped")]
    allg = np.array([g for r in rs for g in r["sample_gaps"]])
    divg = np.array([r["div_gap"] for r in rs if r["div_gap"] is not None])
    lines = [f"{EXP}: exactness check, {CONFIG} {DTYPE}, published draft head, greedy, {e.NEW_TOKENS} new tokens, {len(rs)} prompts.",
             f"identical to plain greedy: {100 * np.mean([r['same'] for r in rs]):.1f}% of prompts"]
    for lang in e.LANGS:
        s = [r for r in rs if r["lang"] == lang]
        if s:
            lines.append(f"  {lang:<9} {100 * np.mean([r['same'] for r in s]):5.1f}% identical ({len(s)} prompts)")
    lines.append(f"top-1 minus top-2 logit gap at ordinary positions: median {np.median(allg):.3f}, 10th percentile "
                 f"{np.percentile(allg, 10):.3f} ({len(allg)} positions)")
    if len(divg):
        lines.append(f"gap at the first divergence (plain logit of plain's token minus speculative's token): median "
                     f"{np.median(divg):.4f}, 90th percentile {np.percentile(divg, 90):.4f}, max {divg.max():.4f} ({len(divg)} divergences)")
        lines.append(f"share of divergences with gap < 0.05: {100 * np.mean(divg < 0.05):.0f}%;  < 0.25: {100 * np.mean(divg < 0.25):.0f}%")
        lines.append(f"median divergence gap / median ordinary gap = {np.median(divg) / np.median(allg):.4f}")
    text = "\n".join(lines)
    print(text)
    with open(path.replace(".jsonl", "_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    e.NEW_TOKENS = int(os.environ.get("SPEC_TOKENS", e.NEW_TOKENS))
    folder = os.path.join(e.RES, EXP, f"{CONFIG}_{DTYPE}")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{CONFIG}_{DTYPE}.jsonl")
    c = next(k for k in e.CONFIGS if k["name"] == CONFIG)
    t0 = time.time()
    tok, model = e.load_target(c)
    if DTYPE == "fp32":
        model = model.float()
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    dr = x.Drafter(head, head.lm_head.weight.detach(), base_ids)
    stop = set(x.end_ids(tok))
    print(f"{CONFIG} {DTYPE} loaded ({time.time() - t0:.0f}s), model dtype {next(model.parameters()).dtype}", flush=True)
    P = e.prompts(N)
    done = set()
    if os.path.exists(path):
        done = {(r["lang"], r["i"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    rng = np.random.default_rng(0)
    for lang, ts in P.items():
        for i, text in enumerate(ts):
            if (lang, i) in done:
                continue
            ids = w.prompt_ids(tok, text)
            ref, rows = plain_with_gaps(model, ids, stop)
            r = {"lang": lang, "i": i}
            if len(ref) < 8:
                r["skipped"] = True
            else:
                spec, _ = w.speculative(tok, model, head, lambda s, h: dr(h), ids, stop)
                r["same"] = spec == ref
                top2 = [torch.topk(row, 2).values for row in rows]
                gaps = [float(t[0] - t[1]) for t in top2]
                r["sample_gaps"] = [gaps[k] for k in rng.choice(len(gaps), min(10, len(gaps)), replace=False)]
                r["div_gap"], r["div_pos"] = None, None
                if not r["same"]:
                    p = next((k for k in range(min(len(ref), len(spec))) if ref[k] != spec[k]), min(len(ref), len(spec)))
                    if p < len(rows) and p < len(spec):
                        r["div_gap"] = float(rows[p][ref[p]] - rows[p][spec[p]])
                        r["div_pos"] = p
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            if not r.get("skipped"):
                g = "" if r["div_gap"] is None else f", diverges at token {r['div_pos']} with gap {r['div_gap']:.4f}"
                print(f"{lang} {i}: {'identical' if r['same'] else 'DIFFERENT'}{g} ({time.time() - t0:.0f}s)", flush=True)
    analyze(path)


if __name__ == "__main__":
    main()
