"""Experiment 2 (a, b): how much of the Indic acceptance loss can be recovered without training?

Target Qwen3-1.7B with the public AngelSlim EAGLE-3 head, same prompts, replay and greedy chain verification (depth 7) as
exp1. The head's body (fc + decoder layer) is unchanged; only how its hidden state is turned into a draft token changes:

  base          the head's own 32k draft lm_head (reproduces exp1)
  oracle_vocab  upper bound for any vocabulary fix: a miss on a token outside the 32k draft vocabulary counts as a hit
                (the draft continues with the true token); misses inside the vocabulary still end the round
  target_full   the target's own full-vocabulary lm_head applied to the head's normed hidden state
  hybrid        the head's 32k logits for in-vocabulary tokens; for the other tokens, the target lm_head logits, mapped
                onto the head's logit scale by a least-squares fit (a * target + b) over the 32k shared tokens, per step

Rules fixed before running (Indic = Hindi, Bengali, Tamil, Telugu, Marathi):
  (a) If oracle_vocab raises tau by less than 0.25 over base in at least 3 Indic languages, no vocabulary fix alone can
      reach the bar, and the method must change the drafter itself.
  (b) A training-free fix (target_full or hybrid) PASSES if tau rises by at least 0.25 over base in at least 3 Indic
      languages and English tau drops by at most 5%.
  Expected: (a) clears the bar for Bengali/Tamil/Telugu; (b) probably fails, which motivates step (c), training.

Run:  python -u exp2_vocab_fix_notrain.py [trial]
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402

DEVICE, DEPTH = e.DEVICE, e.DEPTH
VARIANTS = ["base", "oracle_vocab", "target_full", "hybrid"]
INDIC = ["Hindi", "Bengali", "Tamil", "Telugu", "Marathi"]


class Picker:
    """Turns the head's hidden state into a draft token id (target vocabulary), for each variant."""

    def __init__(self, head, model):
        self.head = head
        self.Wh = head.lm_head.weight.float()                     # (32k, H)
        self.Wt = model.get_output_embeddings().weight.float()    # (V, H)
        self.tid = torch.arange(self.Wh.shape[0], device=DEVICE) + head.d2t  # draft index -> target id

    def __call__(self, variant, h):
        hn = self.head.norm(h)[0, -1].float()
        if variant in ("base", "oracle_vocab"):
            return int(self.tid[(self.Wh @ hn).argmax()])
        tl = self.Wt @ hn
        if variant == "target_full":
            return int(tl.argmax())
        hl = self.Wh @ hn
        x = tl[self.tid]
        a = ((x - x.mean()) * (hl - hl.mean())).mean() / x.var().clamp_min(1e-6)
        full = a * tl + (hl.mean() - a * x.mean())
        full[self.tid] = hl
        return int(full.argmax())

    def diagnostics(self):
        cos = torch.nn.functional.cosine_similarity(self.Wh, self.Wt[self.tid], dim=-1)
        return f"cosine(head lm_head row, target lm_head row of the same token): mean {cos.mean():.3f}, median {cos.median():.3f}"


@torch.no_grad()
def prepare(tok, model, head, text):
    msgs = [{"role": "system", "content": e.SYSTEM}, {"role": "user", "content": text}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    ids = ids.to(DEVICE)
    full = model.generate(ids, max_new_tokens=e.NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None,
                          pad_token_id=tok.eos_token_id)[0]
    P, n = ids.shape[1], full.shape[0]
    if n - P < 8:
        return None
    hs = model(full[None], output_hidden_states=True).hidden_states
    L = len(hs) - 1
    feats = torch.cat([hs[2], hs[L // 2], hs[L - 3]], -1).float()
    if not torch.isfinite(feats).all():
        raise RuntimeError("non-finite target hidden states")
    out_tf, cache = head.step(feats[:, : n - 1], full[None, 1:], torch.arange(n - 1, device=DEVICE))
    return full, P, n, out_tf, cache


@torch.no_grad()
def replay(head, pick, variant, full, P, n, out_tf, cache):
    t2d, rounds, m = head.t2d, [], P
    while m < n - 1:
        past = (cache[0][:, :, :m], cache[1][:, :, :m], cache[2][:m])
        hcur, accepted, cause = out_tf[:, m - 1: m], 0, "full"
        for k in range(1, DEPTH + 1):
            if m + k >= n:
                cause = "end"
                break
            d, truth = pick(variant, hcur), int(full[m + k])
            if d != truth:
                outside = not bool(t2d[truth])
                if variant == "oracle_vocab" and outside:
                    d = truth
                else:
                    cause = "outside" if outside else "wrong"
                    break
            accepted += 1
            if k < DEPTH:
                hcur, past = head.step(hcur, torch.tensor([[d]], device=DEVICE), torch.tensor([m + k - 1], device=DEVICE), past)
        rounds.append((accepted, cause))
        m += accepted + 1
    return rounds


def analyze(path, diag):
    rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if not r.get("skipped")]
    lines = ["Exp2 (no training), Qwen3-1.7B + AngelSlim EAGLE-3 head. Chain depth 7, greedy. tau = tokens per target call.",
             diag, "", f"{'lang':<10}{'prompts':>8}" + "".join(f"{v:>14}" for v in VARIANTS) + f"{'ends-outside(base)':>20}"]
    tau = {}
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        row = f"{lang:<10}{len(rs):>8}"
        for v in VARIANTS:
            rd = [x for r in rs for x in r["rounds"][v]]
            tau[lang, v] = float(np.mean([a + 1 for a, _ in rd]))
            row += f"{tau[lang, v]:>14.2f}"
        rb = [c for r in rs for _, c in r["rounds"]["base"] if c in ("outside", "wrong")]
        lines.append(row + f"{100 * rb.count('outside') / max(1, len(rb)):>19.1f}%")
    lines.append("")
    langs = [l for l in INDIC if (l, "base") in tau]
    gain = {v: [l for l in langs if tau[l, v] - tau[l, "base"] >= 0.25] for v in VARIANTS[1:]}
    lines.append(f"(a) oracle_vocab gains >= 0.25 in: {gain['oracle_vocab'] or 'none'} -> "
                 + ("a vocabulary fix CAN reach the bar" if len(gain["oracle_vocab"]) >= 3 else "a vocabulary fix alone CANNOT reach the bar"))
    if ("English", "base") in tau:
        for v in ("target_full", "hybrid"):
            en = tau["English", v] / tau["English", "base"] - 1
            ok = len(gain[v]) >= 3 and en >= -0.05
            lines.append(f"(b) {v}: gains >= 0.25 in {gain[v] or 'none'}; English change {100 * en:+.1f}% -> {'PASS' if ok else 'FAIL'}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(os.path.dirname(path), "exp2_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    trial = len(sys.argv) > 1 and sys.argv[1] == "trial"
    if trial:
        e.N_PROMPTS, e.NEW_TOKENS = 1, 32
    folder = os.path.join(e.RES, "exp2_trial" if trial else "exp2")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "qwen3-1.7b.jsonl")
    P = e.prompts(e.N_PROMPTS)
    if trial:
        P = {k: v for k, v in P.items() if k in ("English", "Tamil")}
    done = set()
    if os.path.exists(path):
        done = {(r["lang"], r["i"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    todo = [(l, i, t) for l, ts in P.items() for i, t in enumerate(ts) if (l, i) not in done]
    c = e.CONFIGS[0]
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    pick = Picker(head, model)
    diag = pick.diagnostics()
    print("loaded", f"({time.time() - t0:.0f}s);", diag, flush=True)
    for lang, i, text in todo:
        prep = prepare(tok, model, head, text)
        r = {"lang": lang, "i": i}
        if prep is None:
            r["skipped"] = True
        else:
            r["tokens"] = int(prep[2] - prep[1])
            r["rounds"] = {v: replay(head, pick, v, *prep) for v in VARIANTS}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        if prep is None:
            print(lang, i, "skipped (reply too short)", flush=True)
        else:
            print(f"{lang} {i}: " + ", ".join(f"{v} {np.mean([a + 1 for a, _ in r['rounds'][v]]):.2f}" for v in VARIANTS)
                  + f" ({time.time() - t0:.0f}s)", flush=True)
    analyze(path, diag)


if __name__ == "__main__":
    main()
