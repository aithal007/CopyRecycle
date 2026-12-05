"""Experiment 10: does EAGLE-3's training-time test improve conditional acceptance at fixed draft-vocabulary support?

The current repair (exp3b / union_frozen) fixes support: the published 32k rows are frozen and only the new Indic rows are
trained. Its remaining failures are in-vocabulary wrong guesses, especially Hindi/Marathi. This experiment asks whether
the EAGLE-3 training recipe fixes those without changing the vocabulary.

Fixed support: the union_frozen vocabulary from exp3b (original 32k + the 716 most frequent new Indic tokens). All trained
variants use exactly the same rows and the same frozen published rows, so any difference is conditional acceptance C,
not target mass Z or vocabulary coverage.

2x2:
  data       Aya human answers                    vs target-generated answers (greedy, same prompts)
  objective  teacher-forced (exp3b)               vs training-time test (EAGLE-3: feed the model's own output hidden
                                                     state back, with the ground-truth next token as input)

Variants:
  base        published 32k head (support 32k)
  oracle      target-restricted oracle over the fixed union vocabulary (support ceiling; C = 1 by construction)
  tf_aya      current exp3b recipe (teacher-forced, Aya)
  tf_target   teacher-forced, target-generated
  tt_aya      training-time test, Aya
  tt_target   training-time test, target-generated   <- proposed change

Metrics, per language and variant:
  one-step diagnostic over every answer position (ground-truth prefix, independent of the draft chain):
    support   share of positions whose target greedy token is in the variant's draft vocabulary
    acc       top-1 agreement with the target greedy token
    cond      acc / support (conditional acceptance C)
    top2/top5 top-k agreement
    rank      mean rank of the target token in the draft distribution over its vocabulary
  forced-chain diagnostic over every start position (ground-truth tokens, model's own hidden states):
    accuracy at draft steps 1..TT_DEPTH (this is the quantity training-time test is meant to improve)
  replay (real chain, depth 7, greedy):
    tau, per-step acceptance, first-divergence cause (outside vocabulary vs in-vocabulary wrong)

Pass/fail rule:
  tt_target PASSES if, at fixed support, conditional acceptance C at draft step 2 rises by >= 0.05 absolute over tf_aya
  in at least 3 of the 5 Indic languages, and English tau drops by <= 2% relative. If the gain is only in tf_target (data)
  and not tt_target (objective), report the data effect, not a training-time-test effect.

Run:  python -u code/exp10_train_time_test.py [trial]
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
import exp3_train_draft_head as e3  # noqa: E402
from exp3_train_draft_head import choose_vocabs, encode, train_texts  # noqa: E402

DEVICE, DEPTH = e.DEVICE, e.DEPTH
INDIC = ["Hindi", "Bengali", "Tamil", "Telugu", "Marathi"]
TRAINED = ["tf_aya", "tf_target", "tt_aya", "tt_target"]
VARIANTS = ["base", "oracle"] + TRAINED

# exp3b's fixed support: exactly 716 new rows. e3.choose_vocabs reads EXTRA from its module global.
EXTRA = int(os.environ.get("SPEC_EXTRA", 716))
TRAIN_PER_LANG = int(os.environ.get("SPEC_TRAIN_PER_LANG", 200))
MAX_LEN = int(os.environ.get("SPEC_MAX_LEN", 512))
MAX_NEW = int(os.environ.get("SPEC_MAX_NEW", 192))
N_STARTS = int(os.environ.get("SPEC_STARTS", 32))
TT_DEPTH = int(os.environ.get("SPEC_TT_DEPTH", 3))
EPOCHS = int(os.environ.get("SPEC_EPOCHS", 1))
LR = float(os.environ.get("SPEC_LR", 3e-4))
BATCH_GEN = int(os.environ.get("SPEC_BATCH_GEN", 8))
TRIAL = len(sys.argv) > 1 and sys.argv[1] == "trial"
if TRIAL:
    e.N_PROMPTS, e.NEW_TOKENS = 1, 32
    TRAIN_PER_LANG, MAX_LEN, MAX_NEW, N_STARTS, TT_DEPTH, EPOCHS, BATCH_GEN = 2, 128, 32, 4, 2, 1, 2
e3.MAX_LEN = MAX_LEN  # encode() lives in exp3 and reads its module global
e3.EXTRA = EXTRA  # choose_vocabs() lives in exp3 and reads its module global


def chat_ids(tok, user):
    msgs = [{"role": "system", "content": e.SYSTEM}, {"role": "user", "content": user}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
    except TypeError:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    return list(getattr(ids, "input_ids", ids))


@torch.no_grad()
def generate_target_answers(tok, model, pairs, folder):
    """pairs: list of (lang, i, user, aya_answer). Returns {(lang, i): {'prompt_ids', 'answer_ids'}}.

    Greedy target generations on exactly the training prompts, batched with left padding. Cached to JSONL so reruns do
    not regenerate. The answer token ids are the target's own ids (not a decode/re-encode round trip).
    """
    cache_path = os.path.join(folder, "target_answers.jsonl")
    cache = {}
    if os.path.exists(cache_path):
        for r in map(json.loads, open(cache_path, encoding="utf-8")):
            cache[(r["lang"], r["i"])] = r
    todo = [p for p in pairs
            if (p[0], p[1]) not in cache or cache[(p[0], p[1])].get("user") != p[2]]
    print(f"target answers: {len(pairs) - len(todo)} cached, {len(todo)} to generate", flush=True)
    if todo:
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        t0 = time.time()
        for start in range(0, len(todo), BATCH_GEN):
            chunk = todo[start:start + BATCH_GEN]
            ids = [chat_ids(tok, p[2]) for p in chunk]
            m = max(len(x) for x in ids)
            input_ids = torch.full((len(ids), m), tok.pad_token_id, dtype=torch.long)
            attn = torch.zeros_like(input_ids)
            for row, x in enumerate(ids):
                input_ids[row, m - len(x):] = torch.tensor(x)
                attn[row, m - len(x):] = 1
            input_ids, attn = input_ids.to(DEVICE), attn.to(DEVICE)
            out = model.generate(input_ids, attention_mask=attn, max_new_tokens=MAX_NEW, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for row, (lang, i, user, _) in enumerate(chunk):
                gen = out[row, m:].tolist()
                cut = len(gen)
                for k, t in enumerate(gen):
                    if t == tok.eos_token_id:
                        cut = k + 1
                        break
                rec = {"lang": lang, "i": i, "user": user, "prompt_ids": ids[row], "answer_ids": gen[:cut],
                       "text": tok.decode(gen[:cut], skip_special_tokens=True)[:300]}
                cache[(lang, i)] = rec
                with open(cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"generated {min(start + BATCH_GEN, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    return cache


def make_full(tok, rec):
    """Target-generated document: raw prompt ids + raw generated ids, capped at MAX_LEN."""
    full = rec["prompt_ids"] + rec["answer_ids"]
    P = len(rec["prompt_ids"])
    if P >= MAX_LEN - 4:
        return None, P
    return torch.tensor(full[:MAX_LEN], dtype=torch.long), P


@torch.no_grad()
def forward_doc(model, head, full, P):
    """Target features/logits and the teacher-forced draft hidden states for one document."""
    n = full.shape[0]
    out = model(full[None], output_hidden_states=True)
    hs = out.hidden_states
    L = len(hs) - 1
    feats = torch.cat([hs[2], hs[L // 2], hs[L - 3]], -1).float()
    out_tf, cache = head.step(feats[:, : n - 1], full[None, 1:], torch.arange(n - 1, device=DEVICE))
    tlog = out.logits[0, P:n].float()  # positions P..n-1: predict tokens P+1..n
    return out_tf, cache, tlog


def choose_starts(P, n):
    # out_tf[j] is the draft state at position j and predicts token j+2, so the last valid j is n-3.
    lo, hi = P - 1, n - 3
    if hi < lo:
        return torch.empty(0, dtype=torch.long, device=DEVICE)
    if hi - lo + 1 <= N_STARTS:
        return torch.arange(lo, hi + 1, device=DEVICE)
    return torch.linspace(lo, hi, N_STARTS).round().long().unique().to(DEVICE)


class Variant:
    """One output layer over the fixed draft vocabulary. Published rows are frozen; new rows are trained."""

    def __init__(self, head, ids, tag):
        self.head, self.ids, self.tag = head, ids.to(DEVICE), tag
        Wold = head.lm_head.weight.detach().float()
        pos = torch.full((head.t2d.shape[0],), -1, dtype=torch.long, device=DEVICE)
        pos[torch.arange(Wold.shape[0], device=DEVICE) + head.d2t] = torch.arange(Wold.shape[0], device=DEVICE)
        old = pos[self.ids]
        w = Wold.mean(0, keepdim=True).repeat(len(self.ids), 1)
        w[old >= 0] = Wold[old[old >= 0]]
        self.W = w.requires_grad_()
        self.opt = torch.optim.Adam([self.W], lr=LR)
        self.frozen = old >= 0
        self.rev = torch.full((head.t2d.shape[0],), -1, dtype=torch.long, device=DEVICE)
        self.rev[self.ids] = torch.arange(len(self.ids), device=DEVICE)
        self.mask = torch.zeros(head.t2d.shape[0], dtype=torch.bool, device=DEVICE)
        self.mask[self.ids] = True
        self.run = []

    @classmethod
    def load(cls, head, ids, tag, W):
        v = cls(head, ids, tag)
        v.W.data.copy_(W.to(DEVICE))
        return v

    def logits(self, h):
        return self.head.norm(h)[0, -1].float() @ self.W.T

    def logits_batch(self, h):
        return self.head.norm(h).float() @ self.W.T

    def ce(self, logits, target_logits):
        target = F.softmax(target_logits[:, self.ids], -1)
        return -(target * F.log_softmax(logits, -1)).sum(-1).mean()

    def ce_one(self, logits, target_logits):
        target = F.softmax(target_logits[self.ids], -1)
        return -(target * F.log_softmax(logits, -1)).sum()


def train_doc(v, out_tf, cache, tlog, full, P, n, starts, objective):
    if objective == "tf":
        logits = v.logits_batch(out_tf[0, starts])
        loss = v.ce(logits, tlog[starts + 1 - P])
        terms = 1
    else:
        # EAGLE-3 training-time test. At step 1 the input is the teacher-forced state out_tf[j] (target feature at j +
        # token j+1) and the target is the distribution for token j+2. At step k>1 the hidden input is the model's own
        # output from step k-1, the token input is the ground-truth token j+k+1 at RoPE position j+k, and the target is
        # the distribution for token j+k+2. This matches the inference-time hidden-state recursion.
        num, den, terms = 0.0, 0.0, 0
        for j in starts.tolist():
            h = out_tf[:, j:j + 1]
            past = (cache[0][:, :, :j + 1], cache[1][:, :, :j + 1], cache[2][:j + 1])
            for k in range(1, TT_DEPTH + 1):
                if j + k + 1 >= n:  # target token is full[j+k+1]
                    break
                loss_k = v.ce_one(v.logits(h), tlog[j + k - P])
                w = 0.8 ** (k - 1)
                num, den, terms = num + w * loss_k, den + w, terms + 1
                if k < TT_DEPTH:
                    h, past = v.head.step(h, full[j + k + 1].view(1, 1),
                                          torch.tensor([j + k], device=DEVICE), past)
        if terms == 0:
            return None
        loss = num / den
    v.opt.zero_grad()
    loss.backward()
    v.W.grad[v.frozen] = 0
    v.opt.step()
    v.run.append(float(loss.detach()))
    return None


def train_all(tok, model, head, aya_pairs, target_recs, ids, folder):
    ckpt = os.path.join(folder, "heads_exp10.pt")
    if os.path.exists(ckpt):
        print("trained heads found, skipping training", flush=True)
        sd = torch.load(ckpt, map_location=DEVICE)
        return {k: Variant.load(head, ids, k, v) for k, v in sd.items()}
    vs = {k: Variant(head, ids, k) for k in TRAINED}
    items = []
    for lang, ps in aya_pairs.items():
        for i, (user, answer) in enumerate(ps):
            if (lang, i) in target_recs:
                items.append((lang, i, user, answer))
    order = np.random.default_rng(1).permutation(len(items))
    print(f"training documents: {len(items)} prompts x 2 conditions, {EPOCHS} epoch(s), "
          f"{N_STARTS} starts, TT depth {TT_DEPTH}", flush=True)
    t0 = time.time()
    for epoch in range(EPOCHS):
        for step, k in enumerate(order):
            lang, i, user, answer = items[k]
            # Aya condition
            fa, Pa = encode(tok, user, answer)
            fa, Pa, na = fa.to(DEVICE), Pa, len(fa)
            # target-generated condition
            ft, Pt = make_full(tok, target_recs[(lang, i)])
            if ft is None:
                continue
            ft, nt = ft.to(DEVICE), len(ft)
            if na - Pa < 4 or nt - Pt < 4:
                continue
            sa, st = choose_starts(Pa, na), choose_starts(Pt, nt)
            if len(sa) == 0 or len(st) == 0:
                continue
            for full, P, n, starts, suf in ((fa, Pa, na, sa, "aya"), (ft, Pt, nt, st, "target")):
                out_tf, cache, tlog = forward_doc(model, head, full, P)
                train_doc(vs["tf_" + suf], out_tf, cache, tlog, full, P, n, starts, "tf")
                train_doc(vs["tt_" + suf], out_tf, cache, tlog, full, P, n, starts, "tt")
            if (step + 1) % 50 == 0:
                print(f"epoch {epoch + 1} step {step + 1}/{len(order)}: " + ", ".join(
                    f"{k} {np.mean(v.run[-50:]):.3f}" for k, v in vs.items()) + f" ({time.time() - t0:.0f}s)",
                    flush=True)
    for v in vs.values():  # verify the frozen rows really are unchanged
        Wold = head.lm_head.weight.detach().float()
        pos = torch.full((head.t2d.shape[0],), -1, dtype=torch.long, device=DEVICE)
        pos[torch.arange(Wold.shape[0], device=DEVICE) + head.d2t] = torch.arange(Wold.shape[0], device=DEVICE)
        old = pos[v.ids]
        mask = old >= 0
        diff = float((v.W.detach()[mask] - Wold[old[mask]]).abs().max())
        mean_loss = float(np.mean(v.run)) if v.run else float("nan")
        print(f"{v.tag}: {int(mask.sum())} published rows max change {diff:.2e}, "
              f"{int((~mask).sum())} new rows trained, mean loss {mean_loss:.4f}", flush=True)
    torch.save({k: v.W.detach() for k, v in vs.items()}, ckpt)
    return vs
@torch.no_grad()
def prepare(tok, model, head, text):
    ids = torch.tensor(chat_ids(tok, text), dtype=torch.long, device=DEVICE)[None]
    full = model.generate(ids, max_new_tokens=e.NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None,
                          pad_token_id=tok.eos_token_id)[0]
    P, n = ids.shape[1], full.shape[0]
    if n - P < 8:
        return None
    out_tf, cache, tlog = forward_doc(model, head, full, P)
    return full, P, n, out_tf, cache, tlog


@torch.no_grad()
def diag_one_step(v, out_tf, tlog, full, P, n, oracle=False):
    """One-step top-1 agreement at every answer position, independent of the draft chain."""
    starts = torch.arange(P - 1, n - 2, device=DEVICE)  # out_tf[j] predicts token j+2; last j is n-3
    if len(starts) == 0:
        return None
    if oracle:
        logits = tlog[starts + 1 - P][:, v.ids]
    else:
        logits = v.logits_batch(out_tf[0, starts])
    truth = full[starts + 2]
    pred = v.ids[logits.argmax(-1)]
    correct = pred == truth
    support = v.mask[truth]
    idx = v.rev[truth]
    rank = torch.where(support, (logits > logits.gather(1, idx.clamp_min(0)[:, None])).sum(-1) + 1,
                       torch.zeros_like(idx))
    top = logits.topk(5, -1).indices
    top_ids = v.ids[top]
    p = F.softmax(tlog[starts + 1 - P], -1)
    mass = p[:, v.ids].sum(-1)
    ns = int(support.sum())
    return {"n": int(len(starts)), "support": float(support.float().mean()),
            "acc": float(correct.float().mean()),
            "cond": float((correct & support).sum()) / max(1, ns),
            "top2": float(((top_ids[:, :2] == truth[:, None]).any(-1)).float().mean()),
            "top5": float(((top_ids == truth[:, None]).any(-1)).float().mean()),
            "rank": float(rank[support].float().mean()) if ns else float("nan"),
            "mass": float(mass.mean())}


@torch.no_grad()
def forced_chain(v, out_tf, cache, tlog, full, P, n, oracle=False):
    """Training-time-test diagnostic: at each start, feed the model's own hidden state and the ground-truth next token.

    This is the quantity the EAGLE-3 objective trains: step 1 is ordinary next-token prediction, step 2 uses the model's
    own step-1 output instead of the teacher-forced state at the next position.
    """
    out = {}
    starts = choose_starts(P, n)
    for k in range(1, TT_DEPTH + 1):
        out[k] = {"n": 0, "support": 0, "correct": 0}
    for j in starts.tolist():
        h = out_tf[:, j:j + 1]
        past = (cache[0][:, :, :j + 1], cache[1][:, :, :j + 1], cache[2][:j + 1])
        for k in range(1, TT_DEPTH + 1):
            if j + k + 1 >= n:  # target token is full[j+k+1]
                break
            if oracle:
                logits = tlog[j + k - P][v.ids]
            else:
                logits = v.logits(h)
            truth = int(full[j + k + 1])
            support = bool(v.mask[truth])
            out[k]["n"] += 1
            out[k]["support"] += int(support)
            out[k]["correct"] += int(int(v.ids[logits.argmax()]) == truth and support)
            if k < TT_DEPTH:
                h, past = v.head.step(h, full[j + k + 1].view(1, 1),
                                      torch.tensor([j + k], device=DEVICE), past)
    for k, r in out.items():
        r["support"] = r["support"] / max(1, r["n"])
        r["acc"] = r["correct"] / max(1, r["n"])
        r["cond"] = r["correct"] / max(1, r["support"] * r["n"])
    return out


@torch.no_grad()
def replay(v, full, P, n, out_tf, cache, tlog, oracle=False):
    rounds, steps = [], []
    m = P
    while m < n - 1:
        past = (cache[0][:, :, :m], cache[1][:, :, :m], cache[2][:m])
        hcur, accepted, cause = out_tf[:, m - 1:m], 0, "full"
        for k in range(1, DEPTH + 1):
            if m + k >= n:
                cause = "end"
                break
            truth = int(full[m + k])
            idx = m + k - 1 - P
            if oracle:
                logits = tlog[idx][v.ids]
            else:
                logits = v.logits(hcur)
            d = int(v.ids[logits.argmax()])
            support = bool(v.mask[truth])
            correct = d == truth
            p = F.softmax(tlog[idx], -1)
            ri = int(v.rev[truth]) if support else -1
            rank = int((logits > logits[ri]).sum()) + 1 if support else None
            steps.append({"k": k, "support": support, "correct": correct, "rank": rank,
                          "mass": float(p[v.ids].sum())})
            if not correct:
                cause = "outside" if not support else "wrong"
                break
            accepted += 1
            if k < DEPTH:
                hcur, past = v.head.step(hcur, torch.tensor([[d]], device=DEVICE),
                                         torch.tensor([m + k - 1], device=DEVICE), past)
        rounds.append((accepted, cause))
        m += accepted + 1
    return rounds, steps


def summarize(rows, lang, name):
    rs = [r for r in rows if r["lang"] == lang]
    if not rs:
        return None
    rd = [x for r in rs for x in r["variants"][name]["rounds"]]
    tau = float(np.mean([a + 1 for a, _ in rd]))
    rej = [c for _, c in rd if c in ("outside", "wrong")]
    outside = rej.count("outside") / max(1, len(rej))
    steps = [x for r in rs for x in r["variants"][name]["steps"]]
    per = {}
    for k in range(1, DEPTH + 1):
        sk = [x for x in steps if x["k"] == k]
        if not sk:
            continue
        per[k] = {"n": len(sk), "acc": float(np.mean([x["correct"] for x in sk])),
                  "support": float(np.mean([x["support"] for x in sk])),
                  "cond": float(np.mean([x["correct"] and x["support"] for x in sk])) /
                          max(1e-9, float(np.mean([x["support"] for x in sk])))}
    diag = {k: float(np.mean([r["variants"][name]["diag"][k] for r in rs])) for k in rs[0]["variants"][name]["diag"]}
    forced = {}
    for k in range(1, TT_DEPTH + 1):
        fr = [r["variants"][name]["forced"].get(str(k)) for r in rs]
        fr = [x for x in fr if x]
        if fr:
            ns = sum(x["n"] for x in fr)
            sup = sum(x["support"] * x["n"] for x in fr)
            cor = sum(x["correct"] for x in fr)
            forced[k] = {"n": ns, "support": sup / max(1, ns), "acc": cor / max(1, ns),
                         "cond": cor / sup if sup else float("nan")}
        else:
            forced[k] = None
    return {"tau": tau, "outside": outside, "per": per, "diag": diag, "forced": forced,
            "prompts": len(rs), "tokens": int(sum(r["tokens"] for r in rs))}


def boot_ci(rows, lang, a, b, k=2, B=1000):
    """95% bootstrap interval over prompts for cond(b) - cond(a) at forced-chain step k."""
    A, C = [], []
    for r in rows:
        if r["lang"] != lang:
            continue
        fa = r["variants"][a]["forced"].get(str(k))
        fb = r["variants"][b]["forced"].get(str(k))
        if fa and fb:
            A.append((fa["correct"], fa["n"], fa["support"]))
            C.append((fb["correct"], fb["n"], fb["support"]))
    if len(A) < 2:
        return None
    rng = np.random.default_rng(0)
    ds = []
    for _ in range(B):
        idx = rng.integers(0, len(A), len(A))
        ca, sa = sum(A[i][0] for i in idx), sum(A[i][2] * A[i][1] for i in idx)
        cb, sb = sum(C[i][0] for i in idx), sum(C[i][2] * C[i][1] for i in idx)
        if sa > 0 and sb > 0:
            ds.append(cb / sb - ca / sa)
    return (float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))) if ds else None


def analyze(path, sizes):
    rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if not r.get("skipped")]
    S = {(lang, v): summarize(rows, lang, v) for lang in e.LANGS for v in VARIANTS}
    lines = [f"Exp10: fixed-support 2x2 (data x objective), {e.CONFIGS[0]['name']}, EAGLE-3 body frozen.",
             "Draft vocabulary sizes: " + ", ".join(f"{v} {s}" for v, s in sizes.items()),
             "All trained variants share the union_frozen rows; support is therefore fixed and only C can change.", ""]

    lines.append("ONE-STEP DIAGNOSTIC (all answer positions, ground-truth prefix): support / top-1 / conditional top-1")
    lines.append(f"{'lang':<10}" + "".join(f"{v:>28}" for v in VARIANTS))
    for lang in e.LANGS:
        if (lang, "base") not in S or S[lang, "base"] is None:
            continue
        row = f"{lang:<10}"
        for v in VARIANTS:
            d = S[lang, v]["diag"]
            row += f"{d['support']:>8.2f} {d['acc']:>7.3f} {d['cond']:>7.3f}    "
        lines.append(row)
    lines.append("")

    lines.append("FORCED-CHAIN DIAGNOSTIC (ground-truth tokens, model's own hidden states; pooled conditional top-1 at step k)")
    lines.append(f"{'lang':<10}" + "".join(f"{v:>30}" for v in VARIANTS))
    for lang in e.LANGS:
        if (lang, "base") not in S or S[lang, "base"] is None:
            continue
        row = f"{lang:<10}"
        for v in VARIANTS:
            f = S[lang, v]["forced"]
            vals = [f[k]["cond"] if f.get(k) else float("nan") for k in range(1, TT_DEPTH + 1)]
            row += " " + " ".join(f"{x:.3f}" for x in vals) + "      "
        lines.append(row)
    lines.append("")

    lines.append("REPLAY (real chain, depth 7): tau and conditional top-1 at draft step k")
    lines.append(f"{'lang':<10}" + "".join(f"{v:>34}" for v in VARIANTS))
    for lang in e.LANGS:
        if (lang, "base") not in S or S[lang, "base"] is None:
            continue
        row = f"{lang:<10}"
        for v in VARIANTS:
            s = S[lang, v]
            vals = [s["per"][k]["cond"] if k in s["per"] else float("nan") for k in range(1, DEPTH + 1)]
            row += f"{s['tau']:>7.2f} " + " ".join(f"{x:.2f}" for x in vals[:3]) + "   "
        lines.append(row)
    lines.append("")

    lines.append("VERDICT (fixed support, tt_target vs tf_aya; step-2 conditional acceptance, forced chain):")
    gains = []
    for lang in INDIC:
        if (lang, "tf_aya") not in S or S[lang, "tf_aya"] is None:
            continue
        a = S[lang, "tf_aya"]["forced"][2]["cond"]
        b = S[lang, "tt_target"]["forced"][2]["cond"]
        d = b - a
        gains.append((lang, d))
        ci = boot_ci(rows, lang, "tf_aya", "tt_target", 2)
        ci_s = f"  95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""
        lines.append(f"  {lang:<9} tf_aya {a:.3f} -> tt_target {b:.3f}  ({d:+.3f}){ci_s}")
    ok = [l for l, d in gains if d >= 0.05]
    en_s = S.get(("English", "tt_target"))
    en_b = S.get(("English", "tf_aya"))
    en = (en_s["tau"] / en_b["tau"] - 1) if en_s and en_b and en_b["tau"] else float("nan")
    passed = len(ok) >= 3 and en == en and en >= -0.02
    lines.append(f"  gains >= +0.05 in {ok or 'none'}; English tau change {100 * en:+.2f}% -> "
                 f"{'PASS' if passed else 'FAIL'}")
    lines.append("")
    lines.append("OBJECTIVE-SPECIFIC (tt_target vs tf_target, same target-generated data):")
    obj_ok = []
    for lang in INDIC:
        if (lang, "tf_target") not in S or S[lang, "tf_target"] is None:
            continue
        a = S[lang, "tf_target"]["forced"][2]["cond"]
        b = S[lang, "tt_target"]["forced"][2]["cond"]
        if b - a >= 0.05:
            obj_ok.append(lang)
        lines.append(f"  {lang:<9} tf_target {a:.3f} -> tt_target {b:.3f}  ({b - a:+.3f})")
    lines.append(f"  >= +0.05 in {obj_ok or 'none'} -> "
                 f"{'training-time-test effect' if len(obj_ok) >= 3 else 'no objective-specific effect (data effect only)'}")
    lines.append("")
    lines.append("CONTROLS (same fixed support; step-2 conditional acceptance, forced chain):")
    for v in ("tf_target", "tt_aya"):
        row = f"  {v:<10}"
        for lang in INDIC:
            if (lang, "tf_aya") not in S or S[lang, "tf_aya"] is None:
                continue
            a = S[lang, "tf_aya"]["forced"][2]["cond"]
            b = S[lang, v]["forced"][2]["cond"]
            row += f"{lang[:3]} {a:.3f}->{b:.3f} ({b - a:+.3f})  "
        lines.append(row)
    lines.append("  all variants take one optimizer step per document; a TT step averages the 3-step unrolled loss.")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(os.path.dirname(path), "exp10_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = e.CONFIGS[0]
    folder = os.path.join(e.RES, "exp10_trial" if TRIAL else "exp10")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{c['name']}.jsonl")
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in head.parameters():
        p.requires_grad_(False)
    print("loaded target and head", f"({time.time() - t0:.0f}s)", flush=True)

    aya_pairs = train_texts(e.N_PROMPTS, TRAIN_PER_LANG)
    flat = [(lang, i, u, a) for lang, ps in aya_pairs.items() for i, (u, a) in enumerate(ps)]
    print("training prompts per language:", {k: len(v) for k, v in aya_pairs.items()}, flush=True)
    target_recs = generate_target_answers(tok, model, flat, folder)

    # Fixed support: same union vocabulary as exp3b, chosen from the Aya training text. Target-generated data gets the
    # same rows; only the training signal differs, which is what the 2x2 is meant to isolate.
    vocabs = choose_vocabs(tok, aya_pairs, head)
    ids = vocabs["union_frozen"].to(DEVICE)
    print(f"fixed draft vocabulary: {len(ids)} rows "
          f"({int(head.t2d.sum())} published + {len(ids) - int(head.t2d.sum())} new)", flush=True)
    vs = train_all(tok, model, head, aya_pairs, target_recs, ids, folder)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    drafters = {"base": Variant(head, base_ids, "base"), "oracle": Variant(head, ids, "oracle"), **vs}
    sizes = {"base": int(head.t2d.sum()), "oracle": len(ids), **{k: len(ids) for k in TRAINED}}

    P = e.prompts(e.N_PROMPTS)
    if TRIAL:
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
                full, Pp, n, out_tf, cache, tlog = prep
                r["tokens"] = int(n - Pp)
                r["variants"] = {}
                for name, v in drafters.items():
                    rounds, steps = replay(v, full, Pp, n, out_tf, cache, tlog, oracle=name == "oracle")
                    r["variants"][name] = {
                        "rounds": rounds, "steps": steps,
                        "diag": diag_one_step(v, out_tf, tlog, full, Pp, n, oracle=name == "oracle"),
                        "forced": forced_chain(v, out_tf, cache, tlog, full, Pp, n, oracle=name == "oracle")}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            if prep is not None:
                print(f"{lang} {i}: " + ", ".join(
                    f"{v} {np.mean([a + 1 for a, _ in r['variants'][v]['rounds']]):.2f}" for v in VARIANTS)
                      + f" ({time.time() - t0:.0f}s)", flush=True)
    analyze(path, sizes)


if __name__ == "__main__":
    main()
