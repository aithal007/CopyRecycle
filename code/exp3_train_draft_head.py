"""Experiment 3: language-aware draft vocabulary + retrained output layer (EAGLE-3 body frozen), Qwen3-1.7B.

The public head's body (fc + one decoder layer) is kept frozen; only the output layer (lm_head over a chosen draft
vocabulary) is trained, by distillation from the target on Aya answers that do not overlap the exp1/exp2 test prompts.
Training data: the target's own next-token distribution (restricted to the draft vocabulary) at every answer position,
teacher-forced on human-written answers. Rows for tokens already in the original vocabulary start from the public head.

Variants (evaluated with the same replay and greedy chain verification, depth 7, as exp1/exp2):
  base               the public 32k head (exp1)
  oracle_vocab       exp2 upper bound (misses on tokens outside the original 32k count as hits)
  orig32k_retrained  original 32k vocabulary, output layer retrained on the same data (separates retraining from vocabulary)
  lang32k            32k tokens chosen by language-balanced frequency over all 7 languages (same size as the original)
  union48k           original 32k plus the 16k most frequent Indic/Hinglish tokens not already in it   <- primary method
  union_frozen       same vocabulary as union48k, but the original 32k rows stay exactly as published; only the new
                     rows are trained (exp3b)

Exp3 result (Kaggle T4): union48k FAILED (Indic +0.53 to +0.94, English -27.5%); the same-vocabulary ablation also
lost 26% on English, so retraining the old rows caused the English loss. Only 716 tokens were added (32,716 total).
Exp3b, fixed before running: union_frozen PASSES under the same rule below.

Rule fixed before running: the primary method (union48k) PASSES if tau rises by at least 0.25 over base in at least 3
Indic languages (Hindi, Bengali, Tamil, Telugu, Marathi) and English tau drops by at most 5%. The same test is reported
for the other variants. Draft vocabulary size is reported because a larger output layer costs drafting time.

Run:  python -u exp3_train_draft_head.py [trial]
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
from exp2_vocab_fix_notrain import prepare  # noqa: E402

DEVICE, DEPTH = e.DEVICE, e.DEPTH
INDIC = ["Hindi", "Bengali", "Tamil", "Telugu", "Marathi"]
TRAINED = ["orig32k_retrained", "lang32k", "union48k", "union_frozen"]
VARIANTS = ["base", "oracle_vocab"] + TRAINED
TRAIN_PER_LANG, MAX_LEN, LR, EXTRA = 400, 512, 3e-4, 16000
# exp9 settings (defaults reproduce exp3-exp8): more Aya answers, Wikipedia passages, shorter minimum answer, per-language
# vocabulary budget.
TRAIN_PER_LANG = int(os.environ.get("SPEC_TRAIN_PER_LANG", TRAIN_PER_LANG))
WIKI_DOCS = int(os.environ.get("SPEC_WIKI_DOCS", 0))
MIN_ANSWER = int(os.environ.get("SPEC_MIN_ANSWER", 40))
VOCAB_MODE = os.environ.get("SPEC_VOCAB_MODE", "union")
PER_LANG_CAP = int(os.environ.get("SPEC_PER_LANG_CAP", 2000))
WIKI_CODES = {"English": "en", "Russian": "ru", "Arabic": "ar", "Thai": "th", "Japanese": "ja", "Korean": "ko",
              "Vietnamese": "vi", "Hindi": "hi", "Bengali": "bn", "Tamil": "ta", "Telugu": "te", "Marathi": "mr"}
# Adam moves each weight by about LR per step, so a logit moves by about LR * |h|_1. Scale LR so every model gets the step
# size Qwen3-1.7B had in exp4 (its head's mean |h|_1 is 5159, measured). New rows start at the mean of the published rows.
REF_L1 = 5159.0
LR_SCALE = os.environ.get("SPEC_LR_SCALE", "1") == "1"
NEW_ROW_INIT = os.environ.get("SPEC_INIT", "mean")  # "mean" or "zero" (exp3/exp4/first exp5 run used "zero")


def train_texts(n_test, m):
    """(user, answer) pairs per language from the same shuffles as e.prompts, skipping the first n_test (the test set)."""
    from datasets import load_dataset
    rng = np.random.default_rng(0)
    aya = load_dataset("CohereForAI/aya_dataset", split="train")
    cols = aya.select_columns(["inputs", "targets", "language_code"]).to_dict()  # plain lists (fast indexing)
    inp, tgt, code = cols["inputs"], cols["targets"], cols["language_code"]
    out = {}
    for lang, c in e.LANGS.items():
        if c is None:
            continue
        rows = [k for k in range(len(inp)) if code[k] == c and 20 <= len(inp[k]) <= 400]
        perm = rng.permutation(len(rows))
        out[lang] = [(inp[rows[k]], tgt[rows[k]]) for k in perm[n_test: n_test + m] if len(tgt[rows[k]]) >= MIN_ANSWER]
    if WIKI_DOCS > 0:  # exp9: add Wikipedia passages (~1500 characters) for every non-English language
        for lang in list(out):
            if lang == "English" or lang not in WIKI_CODES:
                continue
            chunks = []
            for row in load_dataset("wikimedia/wikipedia", f"20231101.{WIKI_CODES[lang]}", split="train", streaming=True):
                t = row["text"]
                chunks += [t[s: s + 1500] for s in range(0, max(0, len(t) - 300), 1500)]
                if len(chunks) >= WIKI_DOCS:
                    break
            out[lang] += [(f"Write a short passage in {lang}.", ch) for ch in chunks[:WIKI_DOCS]]
    if "Hinglish" not in e.LANGS:
        return out
    hs = []
    for r in load_dataset("findnitai/english-to-hinglish", split="train", streaming=True):
        s = r.get("translation", {}).get("hi_ng") if isinstance(r.get("translation"), dict) else None
        if s and 20 <= len(s) <= 300:
            hs.append(s)
        if len(hs) >= 500:
            break
    perm = rng.permutation(len(hs))
    out["Hinglish"] = [("Write a short message in Hinglish (Hindi written in English letters, mixed with English).", hs[k])
                       for k in perm[n_test: n_test + m]]
    return out


END_TOKENS = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"]


def end_ids(tok):
    """End-of-turn / end-of-text token ids that exist in this tokenizer (Qwen and Llama names)."""
    v = tok.get_vocab()
    return sorted({tok.eos_token_id, *(v[t] for t in END_TOKENS if t in v)} - {None})


def encode(tok, user, answer):
    msgs = [{"role": "system", "content": e.SYSTEM}, {"role": "user", "content": user}]
    p = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], tokenize=True, enable_thinking=False)
    p, full = list(getattr(p, "input_ids", p)), list(getattr(full, "input_ids", full))
    if full[: len(p)] != p:  # template differs for history turns: fall back to prompt + answer tokens + end of turn
        full = p + tok(answer, add_special_tokens=False).input_ids + [tok.eos_token_id]
    return torch.tensor(full[:MAX_LEN]), len(p)


def choose_vocabs(tok, data, head):
    V = head.t2d.shape[0]
    orig = head.t2d.nonzero().squeeze(1).cpu()
    freq, counts = {}, {}
    for lang, pairs in data.items():
        c = torch.zeros(V)
        for _, a in pairs:
            c += torch.bincount(torch.tensor(tok(a, add_special_tokens=False).input_ids, dtype=torch.long), minlength=V)[:V].float()
        counts[lang] = c
        freq[lang] = c / c.sum().clamp_min(1)
    special = torch.tensor(end_ids(tok))
    allf = torch.stack(list(freq.values())).mean(0)
    allf[special] = 1.0
    lang32k = allf.topk(32000).indices
    if VOCAB_MODE == "perlang":
        # exp9: per language, the fewest new tokens (most frequent first) that bring its training text to <= 5% outside the
        # vocabulary, at most PER_LANG_CAP; tokens seen 2+ times in the English training text are left out (keep English).
        inside = torch.zeros(V, dtype=torch.bool)
        inside[orig] = True
        en = counts.get("English", torch.zeros(V))
        new = set()
        for lang, c in counts.items():
            if lang == "English":
                continue
            cand = c.clone()
            cand[inside] = 0
            cand[en >= 2] = 0
            order = cand.argsort(descending=True)
            need = float(c[~inside].sum() - 0.05 * c.sum())
            cum = cand[order].cumsum(0)
            k = 0 if need <= 0 else int((cum < need).sum()) + 1
            k = min(k, PER_LANG_CAP, int((cand > 0).sum()))
            new.update(order[:k].tolist())
            after = float((c[~inside].sum() - cum[k - 1]) / c.sum()) if k > 0 else float(c[~inside].sum() / c.sum())
            print(f"vocabulary: {lang} adds {k} tokens; outside share on its training text "
                  f"{100 * float(c[~inside].sum() / c.sum()):.1f}% -> {100 * after:.1f}%", flush=True)
        union = torch.cat([orig, torch.tensor(sorted(new - set(orig.tolist())), dtype=torch.long)]).sort().values
        print(f"vocabulary: {len(union) - len(orig)} new tokens in total", flush=True)
        return {"orig32k_retrained": orig, "lang32k": orig, "union48k": union, "union_frozen": union.clone()}
    indf = torch.stack([freq[l] for l in freq if l != "English"]).mean(0)  # every non-English language in the set
    indf[orig] = -1
    k = int((indf > 0).sum().clamp(max=EXTRA))
    union = torch.cat([orig, indf.topk(k).indices])
    union = union.sort().values
    return {"orig32k_retrained": orig, "lang32k": lang32k.sort().values, "union48k": union, "union_frozen": union.clone()}


def train(tok, model, head, data, vocabs, folder):
    ckpt = os.path.join(folder, "heads.pt")
    if os.path.exists(ckpt):
        print("trained heads found, skipping training", flush=True)
        return torch.load(ckpt, map_location=DEVICE)
    Wold = head.lm_head.weight.detach().float()
    pos_in_old = torch.full((head.t2d.shape[0],), -1, dtype=torch.long, device=DEVICE)
    pos_in_old[torch.arange(Wold.shape[0], device=DEVICE) + head.d2t] = torch.arange(Wold.shape[0], device=DEVICE)
    W, opt, frozen = {}, {}, {}
    for v, ids in vocabs.items():
        ids = ids.to(DEVICE)
        w = (Wold.mean(0, keepdim=True).repeat(len(ids), 1) if NEW_ROW_INIT == "mean"
             else torch.zeros(len(ids), Wold.shape[1], device=DEVICE))
        old = pos_in_old[ids]
        w[old >= 0] = Wold[old[old >= 0]]
        if v == "union_frozen":
            frozen[v] = old >= 0  # published rows are not trained
        W[v] = (w.requires_grad_(), ids)
        opt[v] = torch.optim.Adam([w], lr=LR)
    docs = [(l, u, a) for l, ps in data.items() for u, a in ps]
    order = np.random.default_rng(1).permutation(len(docs))
    t0, run = time.time(), {v: [] for v in W}
    first = True  # first document actually used (short ones are skipped)
    for step, k in enumerate(order):
        full, P = encode(tok, docs[k][1], docs[k][2])
        full, n = full.to(DEVICE), len(full)
        if n - P < 4:
            continue
        with torch.no_grad():
            out = model(full[None], output_hidden_states=True)
            hs, L = out.hidden_states, len(out.hidden_states) - 1
            feats = torch.cat([hs[2], hs[L // 2], hs[L - 3]], -1).float()
            out_tf, _ = head.step(feats[:, : n - 1], full[None, 1:], torch.arange(n - 1, device=DEVICE))
            j = torch.arange(P - 1, n - 2, device=DEVICE)  # out_tf[j] drafts token j+2; the target's view of it is logits[j+1]
            hn = head.norm(out_tf[0, j]).float()
            tlog = out.logits[0, j + 1].float()
        if first:
            l1 = float(hn.abs().sum(-1).mean())
            lr = LR * (REF_L1 / l1 if LR_SCALE else 1.0)
            for o in opt.values():
                for g in o.param_groups:
                    g["lr"] = lr
            print(f"head |h|_1 {l1:.0f} (Qwen3-1.7B reference {REF_L1:.0f}) -> learning rate {lr:.2e}; new rows init {NEW_ROW_INIT}; "
                  f"target finite {bool(torch.isfinite(tlog).all())}", flush=True)
        for v, (w, ids) in W.items():
            loss = -(F.softmax(tlog[:, ids], -1) * F.log_softmax(hn @ w.T, -1)).sum(-1).mean()
            opt[v].zero_grad()
            loss.backward()
            if v in frozen:
                w.grad[frozen[v]] = 0
            opt[v].step()
            run[v].append(float(loss.detach()))
            if first:
                print(f"  first-document loss {v}: {float(loss.detach()):.3f}", flush=True)
        first = False
        if (step + 1) % 200 == 0:
            print(f"train {step + 1}/{len(order)}: " + ", ".join(f"{v} loss {np.mean(run[v][-200:]):.3f}" for v in W)
                  + f" ({time.time() - t0:.0f}s)", flush=True)
    for v, mask in frozen.items():  # check: published rows really unchanged
        w, ids = W[v]
        diff = float((w.detach()[mask] - Wold[pos_in_old[ids][mask]]).abs().max())
        print(f"{v}: {int(mask.sum())} published rows kept (max change {diff:.2e}), {int((~mask).sum())} new rows trained", flush=True)
    heads = {v: (w.detach(), ids) for v, (w, ids) in W.items()}
    torch.save(heads, ckpt)
    return heads


class Drafter:
    def __init__(self, head, W, ids):
        self.head, self.W, self.ids = head, W.float(), ids
        self.mask = torch.zeros(head.t2d.shape[0], dtype=torch.bool, device=DEVICE)
        self.mask[ids] = True

    def __call__(self, h):
        return int(self.ids[(self.W @ self.head.norm(h)[0, -1].float()).argmax()])


@torch.no_grad()
def replay(head, dr, oracle, full, P, n, out_tf, cache):
    rounds, m = [], P
    while m < n - 1:
        past = (cache[0][:, :, :m], cache[1][:, :, :m], cache[2][:m])
        hcur, accepted, cause = out_tf[:, m - 1: m], 0, "full"
        for k in range(1, DEPTH + 1):
            if m + k >= n:
                cause = "end"
                break
            d, truth = dr(hcur), int(full[m + k])
            if d != truth:
                outside = not bool(dr.mask[truth])
                if oracle and outside:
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


def analyze(path, sizes):
    rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if not r.get("skipped")]
    lines = ["Exp3: retrained draft output layer (EAGLE-3 body frozen), Qwen3-1.7B. Chain depth 7, greedy. tau = tokens per target call.",
             "Draft vocabulary sizes: " + ", ".join(f"{v} {s}" for v, s in sizes.items()), "",
             f"{'lang':<10}{'prompts':>8}" + "".join(f"{v:>19}" for v in VARIANTS)]
    tau, eo = {}, {}
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        row = f"{lang:<10}{len(rs):>8}"
        for v in VARIANTS:
            rd = [x for r in rs for x in r["rounds"][v]]
            tau[lang, v] = float(np.mean([a + 1 for a, _ in rd]))
            rej = [c for _, c in rd if c in ("outside", "wrong")]
            eo[lang, v] = rej.count("outside") / max(1, len(rej))
            row += f"{tau[lang, v]:>10.2f} ({100 * eo[lang, v]:>3.0f}%o)"
        lines.append(row)
    lines += ["  (Np%o = share of round-ending rejections caused by a token outside that variant's vocabulary)", ""]
    if ("English", "base") in tau:
        for v in TRAINED:
            g = [l for l in INDIC if (l, v) in tau and tau[l, v] - tau[l, "base"] >= 0.25]
            en = tau["English", v] / tau["English", "base"] - 1
            ok = len(g) >= 3 and en >= -0.05
            lines.append(f"{v}{' (primary)' if v == 'union48k' else ' (exp3b)' if v == 'union_frozen' else ''}: gains >= 0.25 in {g or 'none'}; "
                         f"English change {100 * en:+.1f}% -> {'PASS' if ok else 'FAIL'}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(os.path.dirname(path), "exp3_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    global TRAIN_PER_LANG, MAX_LEN
    trial = len(sys.argv) > 1 and sys.argv[1] == "trial"
    if trial:
        e.N_PROMPTS, e.NEW_TOKENS, TRAIN_PER_LANG, MAX_LEN = 1, 32, 1, 96
    folder = os.path.join(e.RES, "exp3_trial" if trial else "exp3")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "qwen3-1.7b.jsonl")
    c = e.CONFIGS[0]
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in head.parameters():
        p.requires_grad_(False)
    data = train_texts(e.N_PROMPTS, TRAIN_PER_LANG)
    print("training documents per language:", {k: len(v) for k, v in data.items()}, f"({time.time() - t0:.0f}s)", flush=True)
    vocabs = choose_vocabs(tok, data, head)
    heads = train(tok, model, head, data, vocabs, folder)
    sizes = {"base": int(head.t2d.sum()), **{v: len(ids) for v, (_, ids) in heads.items()}}
    base_ids = (torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t)
    drafters = {"base": Drafter(head, head.lm_head.weight.detach(), base_ids),
                **{v: Drafter(head, w, ids) for v, (w, ids) in heads.items()}}
    drafters["oracle_vocab"] = drafters["base"]
    P = e.prompts(e.N_PROMPTS)
    if trial:
        P = {k: v for k, v in P.items() if k in ("English", "Tamil")}
    done = set()
    if os.path.exists(path):
        done = {(r["lang"], r["i"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    for lang, ts in P.items():
        for i, text in enumerate(ts):
            if (lang, i) in done:
                continue
            prep = prepare(tok, model, head, text)
            r = {"lang": lang, "i": i}
            if prep is None:
                r["skipped"] = True
            else:
                r["rounds"] = {v: replay(head, drafters[v], v == "oracle_vocab", *prep) for v in VARIANTS}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            if prep is not None:
                print(f"{lang} {i}: " + ", ".join(f"{v} {np.mean([a + 1 for a, _ in r['rounds'][v]]):.2f}" for v in VARIANTS)
                      + f" ({time.time() - t0:.0f}s)", flush=True)
    analyze(path, sizes)


if __name__ == "__main__":
    main()
