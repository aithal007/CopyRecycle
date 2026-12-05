"""Experiment 15: the strongest separate-draft-model baseline: Qwen3-0.6B fine-tuned on the target's own answers.

Exp13 ran Qwen3-0.6B off the shelf (0.62-0.75x, always slower than plain on a T4, although its tau was 1.9-3.3). One
will ask for the Yi et al. (EMNLP 2024) setting: a small draft model fine-tuned per language by distillation from the
target. This experiment trains it on exactly the data exp14's new head gets, and runs it in the same decoding loop.

Account: kaggle-user (self-contained: cannot read kaggle-user outputs, so it regenerates the target answers).

Data: exp14's layout (code in exp14.layout): per language, test = Aya shuffle positions 0-39 (same as exp12-exp14),
dev = 40-55, training = 56-655 (Aya prompts with no human-answer filter, topped up with Wikipedia-passage prompts).
Greedy target answers on the training prompts (max 192 new tokens).

Training: LoRA rank 32 on every attention and MLP projection of all 28 layers of Qwen3-0.6B (fp32 base and adapters, fp16
autocast), forward-KL distillation to the target's full next-token distribution on the answer positions, Adam LR 2e-4,
one document per step, 2 epochs (same as the EAGLE heads). One model for all languages of the job. LoRA merged, fp16.

Test variants (exp13 loop: gated chain + plain fallback; plain greedy is the timing baseline; 40 prompts per language):
  ngram_ad   bigram drafter, thr 0.4 (anchor shared with exp13/exp14)
  q06_fx     off-the-shelf 0.6B, fixed chain of 7, no fallback        (clean tau)
  q06_ad     off-the-shelf 0.6B, thr 0.6 (exp13's dev choice)
  ft_fx      fine-tuned 0.6B, fixed chain, no fallback                 (clean tau)
  ft_ad      fine-tuned 0.6B, one global threshold (dev, {0,.2,.4,.6,.8})
  ft_pl      fine-tuned 0.6B, per-language threshold (dev)

Pass/fail rules (fixed before the run). NE = non-English languages of the job (6 in each job).
  FT TAU    ft_fx tau >= q06_fx tau + 0.3 in >= 4 of the 6 NE languages (fine-tuning worked).
  FT SPEED  max(ft_ad, ft_pl) >= 1.10 x q06_ad in >= 4 of the 6 NE languages.
  VS OURS   exp13's lora_ad speedup (hard-coded below; measured in another session on the same GPU type and the same test
            prompts) > max(ft_ad, ft_pl) in >= 5 of the 6 NE languages. Cross-session, so differences < 0.05x are ties.
  (descriptive) languages where the fine-tuned 0.6B beats plain decoding (95% lower bound > 1.0).

Run:  SPEC_JOB=indic|world SPEC_LANGSET=indic|world python -u code/exp15_finetuned_draft_model.py [trial]
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp10_train_time_test as x10  # noqa: E402
import exp11_lora_margin as m  # noqa: E402
import exp12_wallclock_ablate as x12  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x10.TRIAL
DRAFT_MODEL = os.environ.get("SPEC_DRAFT_MODEL", "Qwen/Qwen3-0.6B")
RANK = int(os.environ.get("SPEC_DM_RANK", 32))
DM_LR = float(os.environ.get("SPEC_DM_LR", 2e-4))
EPOCHS = 1 if TRIAL else int(os.environ.get("SPEC_EPOCHS", 2))
THRS = x14.THRS
Q06_THR, NGRAM_THR = 0.6, 0.4  # exp13's dev choices
VARIANTS = ["ngram_ad", "q06_fx", "q06_ad", "ft_fx", "ft_ad", "ft_pl"]
NE = [l for l in e.LANGS if l != "English"]
OURS13 = x14.EXP13  # exp13 lora_ad speedups for this job


# ------------------------------------------------------------------------------------------------------------- LoRA
def add_lora(model, r):
    """Wrap every attention/MLP nn.Linear of the decoder layers with m.LoraLinear. Returns the trainable parameters."""
    params = []
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, mod in list(parent.named_children()):
                if isinstance(mod, nn.Linear):
                    lw = m.LoraLinear(mod, r)
                    setattr(parent, name, lw)
                    params += [lw.A, lw.B]
    return params


def merge(model):
    """Fold every LoraLinear back into a plain nn.Linear (W + scale * B A)."""
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, mod in list(parent.named_children()):
                if isinstance(mod, m.LoraLinear):
                    b = mod.base
                    lin = nn.Linear(b.in_features, b.out_features, bias=b.bias is not None, device=b.weight.device,
                                    dtype=b.weight.dtype)
                    with torch.no_grad():
                        lin.weight.copy_(b.weight + mod.scale * (mod.B @ mod.A).to(b.weight.dtype))
                        if b.bias is not None:
                            lin.bias.copy_(b.bias)
                    setattr(parent, name, lin)
    return model


def kd_loss(draft_logits, target_logits):
    """Forward KL(target || draft), mean over positions."""
    lp = F.log_softmax(target_logits.float(), -1)
    lq = F.log_softmax(draft_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).mean()


def train_dm(model, dm, tok, recs, folder):
    """Distil the target into the draft model on the target's answers. Saves/loads the LoRA state (resumable at the end)."""
    ckpt = os.path.join(folder, "draft_lora.pt")
    params = add_lora(dm, RANK)
    if os.path.exists(ckpt):
        for p, s in zip(params, torch.load(ckpt, map_location=DEVICE)):
            p.data.copy_(s)
        print(f"[{JOB}] fine-tuned draft model loaded from {ckpt}", flush=True)
        return dm
    opt = torch.optim.Adam(params, lr=DM_LR)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    keys = sorted(recs)
    print(f"[{JOB}] fine-tuning {DRAFT_MODEL}: {len(keys)} documents x {EPOCHS} epoch(s), LoRA rank {RANK}, "
          f"{sum(p.numel() for p in params) / 1e6:.1f}M trainable", flush=True)
    t0, step, run = time.time(), 0, []
    for epoch in range(EPOCHS):
        for k in np.random.default_rng(1 + epoch).permutation(len(keys)):
            ft, P = x10.make_full(tok, recs[keys[k]])
            if ft is None or len(ft) - P < 4:
                continue
            ft = ft.to(DEVICE)[None]
            n = ft.shape[1]
            with torch.no_grad():
                tl = model(ft).logits[0, P - 1: n - 1]
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                dl = dm(ft).logits[0, P - 1: n - 1]
            loss = kd_loss(dl, tl)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run.append(float(loss.detach()))
            step += 1
            if step % 200 == 0:
                print(f"[{JOB}] epoch {epoch + 1} step {step}: KL {np.mean(run[-200:]):.4f} ({time.time() - t0:.0f}s)",
                      flush=True)
    torch.save([p.detach() for p in params], ckpt)
    print(f"[{JOB}] fine-tuning done, mean KL first 200 {np.mean(run[:200]):.4f} last 200 {np.mean(run[-200:]):.4f}",
          flush=True)
    return dm


def load_dm():
    dm = AutoModelForCausalLM.from_pretrained(DRAFT_MODEL, dtype=torch.float32).to(DEVICE)
    for p in dm.parameters():
        p.requires_grad_(False)
    return dm


# ---------------------------------------------------------------------------------------------------------- analysis
def choose(dev_path):
    rows = x13.load_rows(dev_path)
    langs = [l for l in e.LANGS if any(r["lang"] == l for r in rows)]
    sp = {(l, t): x12.speed([r for r in rows if r["lang"] == l], f"ft@{t}", B=1)[0] for l in langs for t in THRS}
    g = {t: float(np.mean([np.log(sp[l, t]) for l in langs])) for t in THRS}
    best = max(g, key=g.get)
    pl = {l: max(THRS, key=lambda t, l=l: sp[l, t]) for l in langs}
    L = ["DEV choice (fine-tuned 0.6B, pooled speedup over plain):",
         "   global: " + "  ".join(f"thr {t}: {np.exp(s):.3f}x" for t, s in g.items()) + f"  -> {best}"]
    L += [f"   {l:<10} " + " ".join(f"{t}:{sp[l, t]:.2f}" for t in THRS) + f" -> {pl[l]}" for l in langs]
    return {"global": best, "perlang": pl}, L


def analyze(path, ch, head_lines):
    rows = x13.load_rows(path)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp15 ({JOB}): target {e.CONFIGS[0]['name']} fp16 on {gpu}, draft {DRAFT_MODEL}, max chain {x13.KMAX}, greedy, "
         f"{e.NEW_TOKENS} new tokens.", *head_lines, "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical", ""]
    S, T = {}, {}
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        L.append(f"{lang} ({len(rs)} prompts)  ft_pl thr {ch['perlang'].get(lang)}   exp13 lora_ad {OURS13.get(lang, float('nan')):.2f}x")
        for v in VARIANTS:
            S[lang, v] = x12.speed(rs, v)
            rd = [q for r in rs for q in r["rounds"][v]]
            T[lang, v] = float(np.mean([a + 1 for _, a in rd]))
            L.append(f"   {v:<9} {S[lang, v][0]:.2f}x [{S[lang, v][1]:.2f}, {S[lang, v][2]:.2f}]   tau {T[lang, v]:.2f}"
                     f"   drafts {np.mean([k for k, _ in rd]):.2f}   plain {np.mean([k == 0 for k, _ in rd]):.0%}"
                     f"   identical {np.mean([r['same'][v] for r in rs]):.0%}")
    L.append("")
    ne = [l for l in NE if (l, "ft_fx") in S]
    up = [l for l in ne if T[l, "ft_fx"] >= T[l, "q06_fx"] + 0.3]
    L.append(f"FT TAU: ft_fx tau >= q06_fx tau + 0.3 in {up or 'none'} (need 4 of {len(ne)}) -> {'PASS' if len(up) >= 4 else 'FAIL'}")
    best = {l: max(S[l, "ft_ad"][0], S[l, "ft_pl"][0]) for l in ne}
    fast = [l for l in ne if best[l] >= 1.10 * S[l, "q06_ad"][0]]
    L.append(f"FT SPEED: best fine-tuned >= 1.10 x q06_ad in {fast or 'none'} (need 4 of {len(ne)}) -> "
             f"{'PASS' if len(fast) >= 4 else 'FAIL'}")
    ours = [l for l in ne if OURS13[l] > best[l]]
    tie = [l for l in ne if abs(OURS13[l] - best[l]) < 0.05]
    L.append(f"VS OURS: exp13 lora_ad faster than the best fine-tuned 0.6B in {ours or 'none'} (need 5 of {len(ne)}; ties "
             f"< 0.05x: {tie or 'none'}) -> {'PASS' if len(ours) >= 5 else 'FAIL'}")
    above = [l for l in e.LANGS if (l, "ft_ad") in S and max(S[l, "ft_ad"][1], S[l, "ft_pl"][1]) > 1.0]
    L.append(f"(descriptive) fine-tuned 0.6B lower bound > 1.0x in {above or 'none'}")
    divs = [d for r in rows for d in r.get("div", {}).values() if d[1] is not None]
    if divs:
        t2 = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT (descriptive): {len(t2)}/{len(divs)} differing outputs first differ at a near-tie; median gap "
                 f"{np.median([d[1] for d in divs]):.3f}")
    text = "\n".join(L)
    print(text)
    with open(path.replace(".jsonl", "_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


# -------------------------------------------------------------------------------------------------------------- main
def main():
    c = e.CONFIGS[0]
    folder = os.path.join(e.RES, f"exp15_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    for p in model.parameters():
        p.requires_grad_(False)
    dtok = AutoTokenizer.from_pretrained(DRAFT_MODEL)
    assert dtok.get_vocab() == tok.get_vocab(), "draft model tokenizer differs from the target's"
    stop = set(x3.end_ids(tok))

    test, dev, train_p, src = x14.layout()
    info = [f"[{JOB}] training prompts per language (source counts): {src}"]
    print(info[0], flush=True)
    flat = [(l, i, u, None) for l, ps in train_p.items() for i, u in enumerate(ps)]
    recs = x10.generate_target_answers(tok, model, flat, folder)
    tables = x13.bigram_tables(os.path.join(folder, "target_answers.jsonl"))

    ft = train_dm(model, load_dm(), tok, recs, folder)
    ft = merge(ft).half().eval()
    q06 = AutoModelForCausalLM.from_pretrained(DRAFT_MODEL, dtype=torch.float16).to(DEVICE).eval()
    print(f"[{JOB}] draft models ready ({time.time() - t0:.0f}s)", flush=True)
    drafters = {"ngram": x13.NgramDraft(tables), "q06": x13.LMDraft(q06), "ft": x13.LMDraft(ft)}
    if TRIAL:
        keep = ("English", NE[0])
        test, dev = ({l: q for l, q in d.items() if l in keep} for d in (test, dev))
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, True, "English")

    dev_path = os.path.join(folder, "dev.jsonl")
    x13.evaluate(model, tok, stop, dev, drafters, {f"ft@{t}": ("ft", t, True) for t in THRS}, dev_path, "dev")
    ch, ch_lines = choose(dev_path)
    print("\n".join(ch_lines), flush=True)
    with open(os.path.join(folder, "choices.json"), "w") as f:
        json.dump(ch, f)

    path = os.path.join(folder, f"{c['name']}.jsonl")
    for lang in test:
        s = {"ngram_ad": ("ngram", NGRAM_THR, True), "q06_fx": ("q06", 0.0, False), "q06_ad": ("q06", Q06_THR, True),
             "ft_fx": ("ft", 0.0, False), "ft_ad": ("ft", ch["global"], True),
             "ft_pl": ("ft", ch["perlang"][lang], True)}
        x13.evaluate(model, tok, stop, {lang: test[lang]}, drafters, s, path, "test", gaps=True)
    analyze(path, ch, info + ch_lines)


if __name__ == "__main__":
    main()
