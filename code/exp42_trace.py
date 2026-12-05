"""Experiment 42: target traces for offline testing of every remaining drafting idea.

Plain greedy decoding only (no drafter). For every prompt it saves the prompt ids, the greedy output ids, and at every
position (prompt prefill and each output step) the target's top-8 next-token ids and the top-1/top-2 logit gap.
With these traces a CPU replay can simulate CopyRecycle (prompt lookup, retrieval, Token Recycling rows) and every
candidate idea, and measure accepted tokens per round without further GPU time.

Tasks (non-English focus): XL-Sum news (copy-rich), Aya chat (copy-poor), FLORES-200 English->X translation (non-copy),
GSM8K, MGSM (bn de es fr ja ru sw te th zh), HumanEval, Spec-Bench (13 categories); 11 non-English languages + English.
Run:  SPEC_MODEL=qwen3-4b|qwen3-1.7b SPEC_SHARD=k/N python -u code/exp42_trace.py [trial]
"""
import gzip
import io
import json
import os
import sys
import tarfile
import time
import urllib.request

import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp34_bench as x34  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

TRIAL = "trial" in sys.argv[1:]
N = 1 if TRIAL else int(os.environ.get("SPEC_N42", 20))
TOPK = 8
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES = {"Hindi": "hin_Deva", "Bengali": "ben_Beng", "Tamil": "tam_Taml", "Telugu": "tel_Telu", "Marathi": "mar_Deva",
          "Russian": "rus_Cyrl", "Arabic": "arb_Arab", "Thai": "tha_Thai", "Japanese": "jpn_Jpan", "Korean": "kor_Hang",
          "Vietnamese": "vie_Latn"}
NEWS_LANGS = ["English"] + list(FLORES)


def flores_prompts(n):
    raw = urllib.request.urlopen(FLORES_URL, timeout=300).read()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        mem = next(m for m in tf.getmembers() if m.name.endswith("devtest/eng_Latn.devtest"))
        en = tf.extractfile(mem).read().decode("utf-8").splitlines()
    paras = [" ".join(en[i:i + 3]) for i in range(0, 3 * n, 3)]
    return {f"TRANS|{l}": [f"Translate the following English text into {l}. Output only the translation.\n\n{p}"
                           for p in paras] for l in FLORES}


def all_prompts(tok):
    P = {}
    for l, v in x18.ood_prompts(tok, NEWS_LANGS if not TRIAL else ["Telugu"], N).items():
        P[f"NEWS|{l}"] = v
    e.LANGS = {**e.LANGSETS["indic"], **e.LANGSETS["world"]}
    for l, v in e.prompts(N).items():
        if not TRIAL or l == "Telugu":
            P[f"CHAT|{l}"] = v[:N]
    try:
        P.update({k: v[:N] for k, v in flores_prompts(N).items() if not TRIAL or k == "TRANS|Telugu"})
    except Exception as ex:  # noqa: BLE001
        print("FLORES unavailable:", ex, flush=True)
    for k, v in x34.prompts().items():
        if k.startswith("SB|"):
            P[k] = v[:max(1, N // 4)]
        elif k in ("HumanEval", "GSM8K"):
            P[k] = v[:N]
        elif k.startswith("MGSM|") and k != "MGSM|en":
            P[k] = v[:max(1, N // 2)]
    return P


@torch.no_grad()
def trace(model, ids, stop, max_new):
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True)
    lg = out.logits[0].float()
    top = lg.topk(TOPK, -1)
    p_top = top.indices.cpu().tolist()
    seq_out, o_top, o_gap = [], [], []
    nxt = int(top.indices[-1, 0])
    o_top.append(p_top[-1])
    o_gap.append(float(top.values[-1, 0] - top.values[-1, 1]))
    while True:
        seq_out.append(nxt)
        if nxt in stop or len(seq_out) >= max_new:
            break
        out = model(torch.tensor([[nxt]], device=ids.device), past_key_values=cache, use_cache=True)
        t = out.logits[0, -1].float().topk(TOPK)
        o_top.append(t.indices.cpu().tolist())
        o_gap.append(float(t.values[0] - t.values[1]))
        nxt = int(t.indices[0])
    # o_top[i] = target top-8 for the token at output position i (predicted from everything before it)
    return seq_out, p_top[:-1], o_top[:len(seq_out)], o_gap[:len(seq_out)]


def main():
    k, nsh = x34.SHARD.split("/")
    folder = os.path.join(e.RES, f"exp42_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = x34.load_model()
    stop = set(x3.end_ids(tok))
    P = x34.shard(all_prompts(tok))
    print(f"[exp42] keys {[(kk, len(v)) for kk, v in P.items()]} ({time.time() - t0:.0f}s)", flush=True)
    path = os.path.join(folder, "traces.jsonl.gz")
    done = set()
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            done = {(r["key"], r["i"]) for r in map(json.loads, f)}
    for key, texts in P.items():
        if x18.late():
            print("deadline reached", flush=True)
            break
        gen = 32 if TRIAL else (256 if not key.split("|")[0] in ("NEWS", "CHAT", "TRANS") else 128)
        for i, text in enumerate(texts):
            if (key, i) in done:
                continue
            ids = w.prompt_ids(tok, text)
            outp, ptop, otop, ogap = trace(model, ids, stop, gen)
            rec = {"key": key, "i": i, "prompt_ids": ids[0].tolist(), "out_ids": outp, "prompt_top": ptop,
                   "out_top": otop, "out_gap": [round(g, 3) for g in ogap]}
            with gzip.open(path, "at", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        print(f"[exp42] {key} done ({time.time() - t0:.0f}s)", flush=True)
    print("[exp42] finished", flush=True)


if __name__ == "__main__":
    main()
