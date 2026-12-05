"""Experiment 1: how much does EAGLE-3's reduced draft vocabulary cost on Indic and code-mixed text?

For each (target, public EAGLE-3 head) and each language, the target answers prompts greedily. The EAGLE-3 head is then
replayed on the target's real hidden states exactly as in the official code (SafeAILab/EAGLE, eagle/model/cnets.py):
features from target layers 2, L//2 and L-3 are concatenated, passed through fc, paired with the next token's embedding,
and the head drafts a chain autoregressively from its own hidden states. Greedy verification: a drafted token is accepted
if it equals the target's greedy token. Each round's first rejection is labelled "outside draft vocabulary" if the
target's token is not in the head's 32k vocabulary (t2d), else "inside but wrong".

Chain drafting (top-1), not trees, so acceptance is lower than published tree numbers; the comparison is across languages
with the same head.

Rule fixed before running: the vocabulary explanation is supported only if, for at least two Indic languages,
(1) mean accepted tokens per round is at least 30% lower than English with the same head, and
(2) at least 40% of round-ending rejections are outside the draft vocabulary.

Run:  python -u code/exp1_eagle3_languages.py [trial]
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RES = os.environ.get("SPEC_RES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
CONFIGS = [
    {"name": "qwen3-1.7b", "target": "Qwen/Qwen3-1.7B", "head": "AngelSlim/Qwen3-1.7B_eagle3", "quant": None},
    {"name": "llama3.1-8b-4bit", "target": "unsloth/Llama-3.1-8B-Instruct", "head": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B", "quant": "4bit"},
    {"name": "qwen3-4b", "target": "Qwen/Qwen3-4B", "head": "AngelSlim/Qwen3-4B_eagle3", "quant": None},
]
LANGS = {"English": "eng", "Hindi": "hin", "Bengali": "ben", "Tamil": "tam", "Telugu": "tel", "Marathi": "mar", "Hinglish": None}
# exp8: other scripts (Aya codes). Chosen with SPEC_LANGSET=world; the default "indic" keeps exp1-exp7 unchanged.
LANGSETS = {"indic": LANGS, "world": {"English": "eng", "Russian": "rus", "Arabic": "arb", "Thai": "tha", "Japanese": "jpn",
                                      "Korean": "kor", "Vietnamese": "vie"}}
LANGSET = os.environ.get("SPEC_LANGSET", "indic")
LANGS = LANGSETS[LANGSET]
N_PROMPTS, NEW_TOKENS, DEPTH = 20, 128, 7
SYSTEM = "Answer helpfully and briefly, in the same language and script as the user."


class RMSNorm(nn.Module):
    def __init__(self, n, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(n)), eps

    def forward(self, x):
        x32 = x.float()
        return (self.weight.float() * x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)


class Eagle3Head(nn.Module):
    """Same parameters and computation as Model + LlamaDecoderLayeremb in the official cnets.py."""

    def __init__(self, cfg, embed):
        super().__init__()
        H, nh, nkv = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.H, self.nh, self.nkv, self.hd = H, nh, nkv, cfg.get("head_dim") or H // nh
        eps = cfg.get("rms_norm_eps", 1e-6)
        self.fc = nn.Linear(cfg.get("target_hidden_size", H) * 3, H, bias=False)
        self.midlayer = nn.Module()
        m = self.midlayer
        m.hidden_norm, m.input_layernorm, m.post_attention_layernorm = RMSNorm(H, eps), RMSNorm(H, eps), RMSNorm(H, eps)
        m.self_attn = nn.Module()
        a = m.self_attn
        a.q_proj = nn.Linear(2 * H, nh * self.hd, bias=False)
        a.k_proj = nn.Linear(2 * H, nkv * self.hd, bias=False)
        a.v_proj = nn.Linear(2 * H, nkv * self.hd, bias=False)
        a.o_proj = nn.Linear(nh * self.hd, H, bias=False)
        m.mlp = nn.Module()
        m.mlp.gate_proj = nn.Linear(H, cfg["intermediate_size"], bias=False)
        m.mlp.up_proj = nn.Linear(H, cfg["intermediate_size"], bias=False)
        m.mlp.down_proj = nn.Linear(cfg["intermediate_size"], H, bias=False)
        self.norm = RMSNorm(H, eps)
        self.lm_head = nn.Linear(H, cfg["draft_vocab_size"], bias=False)
        self.register_buffer("d2t", torch.zeros(cfg["draft_vocab_size"], dtype=torch.long))
        self.register_buffer("t2d", torch.zeros(cfg["vocab_size"], dtype=torch.bool))
        self.theta = float(cfg.get("rope_theta", 10000.0))
        self.__dict__["embed"] = embed  # the target's embedding table, as with load_emb=True; not part of the head's weights

    def rope(self, x, pos):
        inv = 1.0 / (self.theta ** (torch.arange(0, self.hd, 2, device=x.device, dtype=torch.float32) / self.hd))
        f = pos.float()[:, None] * inv[None]
        emb = torch.cat([f, f], -1)
        cos, sin = emb.cos()[None, None].to(x.dtype), emb.sin()[None, None].to(x.dtype)
        x1, x2 = x[..., : self.hd // 2], x[..., self.hd // 2:]
        return x * cos + torch.cat([-x2, x1], -1) * sin

    def step(self, h, ids, pos, past=None):
        """h: (1, T, 3H or H); ids: (1, T) tokens paired with h; pos: (T,) positions. Returns hidden (1, T, H) and cache."""
        if h.shape[-1] != self.H:
            h = self.fc(h)
        e = self.embed(ids).to(h.dtype)
        m, a = self.midlayer, self.midlayer.self_attn
        x = torch.cat([m.input_layernorm(e), m.hidden_norm(h)], -1)
        T = x.shape[1]
        q = a.q_proj(x).view(1, T, self.nh, self.hd).transpose(1, 2)
        k = a.k_proj(x).view(1, T, self.nkv, self.hd).transpose(1, 2)
        v = a.v_proj(x).view(1, T, self.nkv, self.hd).transpose(1, 2)
        q, k = self.rope(q, pos), self.rope(k, pos)
        kpos = pos
        if past is not None:
            k, v, kpos = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2), torch.cat([past[2], pos])
        rep = self.nh // self.nkv
        kk, vv = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        att = (q.float() @ kk.float().transpose(2, 3)) / math.sqrt(self.hd)
        att = att.masked_fill(kpos[None, None, None, :] > pos[None, None, :, None], float("-inf"))
        out = (att.softmax(-1) @ vv.float()).to(x.dtype).transpose(1, 2).reshape(1, T, self.nh * self.hd)
        h = h + a.o_proj(out)
        y = m.post_attention_layernorm(h)
        h = h + m.mlp.down_proj(F.silu(m.mlp.gate_proj(y)) * m.mlp.up_proj(y))
        return h, (k, v, kpos)

    def predict(self, h):
        idx = self.lm_head(self.norm(h)).argmax(-1)
        return idx + self.d2t[idx]


def load_head(repo, embed):
    with open(hf_hub_download(repo, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    try:
        sd = torch.load(hf_hub_download(repo, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    except Exception:
        from safetensors.torch import load_file
        sd = load_file(hf_hub_download(repo, "model.safetensors"))
    head = Eagle3Head(cfg, embed)
    missing, unexpected = head.load_state_dict(sd, strict=False)
    unexpected = [k for k in unexpected if "embed_tokens" not in k]
    if missing or unexpected:
        raise RuntimeError(f"head weights do not match the official structure: missing {missing}, unexpected {unexpected}")
    return head.float().to(DEVICE).eval(), cfg


def prompts(n):
    from datasets import load_dataset
    rng = np.random.default_rng(0)
    aya = load_dataset("CohereForAI/aya_dataset", split="train")
    out = {}
    for lang, code in LANGS.items():
        if code is None:
            continue
        rows = [r["inputs"] for r in aya if r["language_code"] == code and 20 <= len(r["inputs"]) <= 400]
        out[lang] = [rows[i] for i in rng.permutation(len(rows))[:n]]
    if "Hinglish" not in LANGS:
        return out
    try:
        hs = []
        for r in load_dataset("findnitai/english-to-hinglish", split="train", streaming=True):
            s = r.get("translation", {}).get("hi_ng") if isinstance(r.get("translation"), dict) else None
            if s and 20 <= len(s) <= 300:
                hs.append(s)
            if len(hs) >= 500:
                break
        hs = [hs[i] for i in rng.permutation(len(hs))[:n]]
        out["Hinglish"] = [f"Reply to this message in Hinglish (Hindi written in English letters, mixed with English): {s}" for s in hs]
    except Exception as e:
        print("Hinglish prompts unavailable:", type(e).__name__, str(e)[:100], flush=True)
    return out


def load_target(c):
    tok = AutoTokenizer.from_pretrained(c["target"])
    kw = {}
    if c["quant"] == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = {"": 0}
    else:
        kw["dtype"] = torch.float16 if DEVICE == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(c["target"], **kw)
    if c["quant"] is None:
        model = model.to(DEVICE)
    return tok, model.eval()


@torch.no_grad()
def run_prompt(tok, model, head, text):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
    except TypeError:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    ids = ids.to(DEVICE)
    gen = model.generate(ids, max_new_tokens=NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None,
                         pad_token_id=tok.eos_token_id)
    full = gen[0]
    P, n = ids.shape[1], full.shape[0]
    if n - P < 8:
        return None
    hs = model(full[None], output_hidden_states=True).hidden_states
    L = len(hs) - 1
    feats = torch.cat([hs[2], hs[L // 2], hs[L - 3]], -1).float()
    if not torch.isfinite(feats).all():
        raise RuntimeError("non-finite target hidden states (fp16 overflow?)")
    # Teacher-forced pass: pair the feature at position j with token j+1, positions 0..n-2.
    out_tf, cache = head.step(feats[:, : n - 1], full[None, 1:], torch.arange(n - 1, device=DEVICE))
    t2d = head.t2d
    m, rounds = P, []
    while m < n - 1:
        past = (cache[0][:, :, :m], cache[1][:, :, :m], cache[2][:m])
        hcur = out_tf[:, m - 1: m]
        accepted, cause = 0, "full"
        for k in range(1, DEPTH + 1):
            if m + k >= n:
                cause = "end"
                break
            d = head.predict(hcur)[0, -1]
            truth = full[m + k]
            if int(d) != int(truth):
                cause = "outside" if not bool(t2d[truth]) else "wrong"
                break
            accepted += 1
            if k < DEPTH:
                hcur, past = head.step(hcur, d.view(1, 1), torch.tensor([m + k - 1], device=DEVICE), past)
        rounds.append((accepted, cause))
        m += accepted + 1
    resp = full[P:]
    return {"tokens": int(n - P), "outside_share": float((~t2d[resp]).float().mean()), "rounds": rounds,
            "response": tok.decode(resp, skip_special_tokens=True)[:300]}


def analyze(folder):
    rows = []
    for name in sorted(os.listdir(folder)):
        if name.endswith(".jsonl"):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                rows += [r for r in map(json.loads, f) if not r.get("skipped")]
    lines = ["Chain drafting (top-1, depth 7), greedy verification. tau = mean tokens per target call (accepted + 1).",
             "outside = share of response tokens outside the draft vocabulary; ends-outside = share of rejections caused by such tokens.", ""]
    verdict = {}
    for cfg in sorted({r["config"] for r in rows}):
        lines.append(f"[{cfg}]  {'lang':<10}{'prompts':>8}{'tau':>7}{'tokens':>8}{'outside':>9}{'ends-outside':>14}{'ends-wrong':>12}")
        base = None
        for lang in LANGS:
            rs = [r for r in rows if r["config"] == cfg and r["lang"] == lang]
            if not rs:
                continue
            rounds = [x for r in rs for x in r["rounds"]]
            tau = float(np.mean([a + 1 for a, _ in rounds]))
            rej = [c for _, c in rounds if c in ("outside", "wrong")]
            eo = rej.count("outside") / max(1, len(rej))
            tok_out = float(np.average([r["outside_share"] for r in rs], weights=[r["tokens"] for r in rs]))
            lines.append(f"  {'':<8}{lang:<10}{len(rs):>8}{tau:>7.2f}{sum(r['tokens'] for r in rs):>8}{100 * tok_out:>8.1f}%{100 * eo:>13.1f}%{100 * (1 - eo):>11.1f}%")
            if lang == "English":
                base = tau
            elif lang != "Hinglish" and base:
                verdict.setdefault(cfg, []).append((lang, 1 - tau / base, eo))
        lines.append("")
    for cfg, v in verdict.items():
        ok = [l for l, drop, eo in v if drop >= 0.30 and eo >= 0.40]
        lines.append(f"{cfg}: Indic languages meeting both conditions: {ok or 'none'} -> {'SUPPORTED' if len(ok) >= 2 else 'NOT SUPPORTED'}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(folder, "exp1_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    global N_PROMPTS, NEW_TOKENS
    trial = len(sys.argv) > 1 and sys.argv[1] == "trial"
    configs = CONFIGS
    if trial:
        N_PROMPTS, NEW_TOKENS, configs = 2, 48, CONFIGS[:1]
    elif len(sys.argv) > 1:  # e.g. "python exp1_eagle3_languages.py qwen3-4b" runs only that config, then analyses all
        configs = [c for c in CONFIGS if c["name"] in sys.argv[1:]]
        assert configs, f"unknown config; choose from {[c['name'] for c in CONFIGS]}"
    folder = os.path.join(RES, "exp1_trial" if trial else "exp1")
    os.makedirs(folder, exist_ok=True)
    P = prompts(N_PROMPTS)
    if trial:
        P = {k: v for k, v in P.items() if k in ("English", "Hindi", "Hinglish")}
    print("device", DEVICE, "languages", {k: len(v) for k, v in P.items()}, "saving to", folder, flush=True)
    for c in configs:
        path = os.path.join(folder, f"{c['name']}.jsonl")
        done = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                done = {(r["lang"], r["i"]) for r in map(json.loads, f)}
        todo = [(l, i, t) for l, ts in P.items() for i, t in enumerate(ts) if (l, i) not in done]
        if not todo:
            print(c["name"], "already complete", flush=True)
            continue
        t0 = time.time()
        tok, model = load_target(c)
        head, _ = load_head(c["head"], model.get_input_embeddings())
        print(c["name"], "loaded", f"({time.time() - t0:.0f}s)", flush=True)
        for lang, i, text in todo:
            try:
                r = run_prompt(tok, model, head, text)
            except RuntimeError as e:
                print(c["name"], lang, i, "FAILED:", str(e)[:120], flush=True)
                continue
            if r is None:  # reply under 8 tokens: record it so a resume does not retry it
                r = {"skipped": True}
            r.update(config=c["name"], lang=lang, i=i)
            if r.get("skipped"):
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"{c['name']} {lang} {i}: skipped (reply too short)", flush=True)
                continue
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            taus = [a + 1 for a, _ in r["rounds"]]
            print(f"{c['name']} {lang} {i}: tau {np.mean(taus):.2f}, outside {100 * r['outside_share']:.0f}% "
                  f"({time.time() - t0:.0f}s)", flush=True)
        del model, head
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    analyze(folder)


if __name__ == "__main__":
    main()
