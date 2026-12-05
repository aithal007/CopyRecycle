"""Kill test for "Target-Logit Multistep Predictor-Corrector" (Logit-MSPC).

Question: can the target's own recent logit vectors z_t, z_{t-1}, ... predict its next logit vector z_{t+1} well enough
to serve as a draft distribution?

Main metric: expected acceptance of one drafted token under exact speculative sampling at temperature 1,
alpha = sum_x min(p(x), q(x)), where p = softmax(z_{t+1}) is the target and q is the proposal.
Also: greedy agreement (argmax q == argmax p), KL(p || q), and top-50 overlap (mass of p on the top 50 of q).

Rules fixed before running:
  Report's own bar: order-3 extrapolation beats persistence by >= 10% relative on top-50 overlap, or lowers KL by >= 5%.
  Practical bar: its alpha must beat both a plain n-gram drafter and a running unigram drafter, else it is useless.

Run from kv/specdec_paper:  python -u code/check_logit_extrapolation.py
"""
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LEN, N_EACH, TOP = 512, 8, 50
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "logit_extrapolation.txt")


def documents(tok):
    from datasets import load_dataset
    rng = np.random.default_rng(0)
    paras = [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"] if len(t) > 2000]
    files = sorted(f for f in glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")) if os.path.getsize(f) > 30000)
    out = []
    for src, pool in (("prose", paras), ("code", files)):
        for i in rng.permutation(len(pool)):
            text = pool[i] if src == "prose" else open(pool[i], encoding="utf-8", errors="ignore").read()
            ids = tok(text, return_tensors="pt").input_ids[0]
            if len(ids) >= LEN:
                out.append((src, ids[:LEN]))
            if sum(1 for s, _ in out if s == src) == N_EACH:
                break
    return out


def ngram_guess(seq, t, order=3):
    """Most frequent continuation of the longest matching context ending at position t (inclusive), seen before t."""
    for o in range(order, 0, -1):
        if t - o + 1 < 0:
            continue
        ctx = tuple(seq[t - o + 1:t + 1])
        counts = {}
        for j in range(o - 1, t):
            if tuple(seq[j - o + 1:j + 1]) == ctx:
                counts[seq[j + 1]] = counts.get(seq[j + 1], 0) + 1
        if counts:
            return max(counts, key=counts.get)
    return -1


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    torch.set_num_threads(16)
    preds = {
        "persistence z_t": lambda z, t: z[t],
        "order 2: 2z_t - z_t-1": lambda z, t: 2 * z[t] - z[t - 1],
        "order 3: 3z_t - 3z_t-1 + z_t-2": lambda z, t: 3 * z[t] - 3 * z[t - 1] + z[t - 2],
        "mean of last 3": lambda z, t: (z[t] + z[t - 1] + z[t - 2]) / 3,
    }
    stats = {}
    for src, ids in documents(tok):
        z = model(input_ids=ids[None]).logits[0].float()
        logp = F.log_softmax(z, -1)
        p = logp.exp()
        seq = ids.tolist()
        T = range(3, LEN - 1)
        tgt = torch.tensor(list(T)) + 1
        P, LP = p[tgt], logp[tgt]
        for name, f in preds.items():
            q_logits = torch.stack([f(z, t) for t in T])
            lq = F.log_softmax(q_logits, -1)
            q = lq.exp()
            alpha = torch.minimum(P, q).sum(-1)
            agree = (q_logits.argmax(-1) == P.argmax(-1)).float()
            kl = (P * (LP - lq)).sum(-1)
            top = q_logits.topk(TOP, -1).indices
            overlap = P.gather(-1, top).sum(-1)
            for k, v in (("alpha", alpha), ("greedy", agree), ("kl", kl), ("top50", overlap)):
                stats.setdefault((src, name, k), []).append(v.mean().item())
        # Reference drafters. The n-gram drafter sees the true token t+1, as a real drafter would after the bonus token.
        a_ng, g_ng, a_uni = [], [], []
        for t in T:
            guess = ngram_guess(seq, t + 1)
            a_ng.append(P[t - 3, guess].item() if guess >= 0 else 0.0)
            g_ng.append(float(guess == int(P[t - 3].argmax())))
            counts = np.bincount(seq[:t + 2], minlength=p.shape[1])
            a_uni.append(torch.minimum(P[t - 3], torch.tensor(counts / counts.sum(), dtype=torch.float32)).sum().item())
        for k, v in (("alpha", a_ng), ("greedy", g_ng)):
            stats.setdefault((src, "n-gram drafter (order 3, prefix)", k), []).append(float(np.mean(v)))
        stats.setdefault((src, "running unigram of prefix", "alpha"), []).append(float(np.mean(a_uni)))
        print("done", src, flush=True)

    lines = ["Qwen2.5-0.5B-Instruct, CPU, 8 prose + 8 code documents of 512 tokens. Predicting the target distribution at t+1.",
             "alpha = expected acceptance of one drafted token (exact sampling, T=1); greedy = argmax agreement; top50 = mass of p on q's top 50.",
             ""]
    names = list(preds) + ["n-gram drafter (order 3, prefix)", "running unigram of prefix"]
    for src in ("prose", "code"):
        lines.append(f"[{src}]   {'alpha':>7} {'greedy':>7} {'KL':>7} {'top50':>7}")
        for n in names:
            row = [np.mean(stats[(src, n, k)]) if (src, n, k) in stats else float('nan') for k in ("alpha", "greedy", "kl", "top50")]
            lines.append(f"  {n:<34}" + " ".join(f"{x:7.3f}" for x in row))
        lines.append("")
    for src in ("prose", "code"):
        o3, pe = "order 3: 3z_t - 3z_t-1 + z_t-2", "persistence z_t"
        d_top = np.mean(stats[(src, o3, "top50")]) / np.mean(stats[(src, pe, "top50")]) - 1
        d_kl = 1 - np.mean(stats[(src, o3, "kl")]) / np.mean(stats[(src, pe, "kl")])
        best = max(np.mean(stats[(src, n, "alpha")]) for n in preds)
        ref = max(np.mean(stats[(src, "n-gram drafter (order 3, prefix)", "alpha")]), np.mean(stats[(src, "running unigram of prefix", "alpha")]))
        lines.append(f"{src}: order 3 vs persistence: top50 {100 * d_top:+.1f}%, KL {100 * d_kl:+.1f}% "
                     f"(report's bar: +10% or +5%) -> {'PASS' if d_top >= 0.10 or d_kl >= 0.05 else 'FAIL'}")
        lines.append(f"{src}: best extrapolation alpha {best:.3f} vs best simple drafter {ref:.3f} -> {'PASS' if best > ref else 'FAIL'}")
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
