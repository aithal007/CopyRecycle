"""Experiment 11: can body adaptation (LoRA) and an acceptance-shaped loss fix the in-vocabulary wrong guesses?

Exp10 showed that, at fixed support, training-time test on the target's own answers helps Bengali/Tamil/Telugu but leaves
Hindi/Marathi at conditional top-1 ~0.27. Exp10's own decision rule says: if the output rows alone do not move them, the
gap is capacity/representation, so adapt the body. This experiment tests that, at larger scale than exp10.

Fixed support (same as exp10): published 32k rows frozen + the new Indic rows. All trained variants use the recipe that won
in exp10: training-time test (depth 3) on greedy target-generated answers. Variants:

  base       published 32k head
  oracle     target-restricted oracle over the fixed vocabulary (support ceiling)
  tt         exp10 winner at larger scale: new rows only, CE            <- control for everything below
  tt_m       + top-1 margin loss (hinge on the target's argmax inside the active vocabulary)
  lora       + LoRA (rank R) on the EAGLE-3 body's linear layers, trained jointly with the new rows, CE
  lora_m     LoRA + margin loss

Pass/fail rules (step-2 conditional acceptance, forced chain, pooled over test prompts, vs `tt`):
  margin PASSES   if tt_m  beats tt by >= 0.03 in >= 3 of 5 Indic languages
  LoRA PASSES     if lora  beats tt by >= 0.05 in >= 3 of 5 Indic languages, OR by >= 0.05 in both Hindi and Marathi
  Both are reported with 95% prompt-level bootstrap intervals. English is reported for every variant; the LoRA body would be
  used only for non-Latin text (script routing keeps English on the published head), so an English drop is a cost only if
  routing is not used. Fail = report the negative result: the gap is then not fixed by output rows, loss, or a rank-R body.

Run:  python -u code/exp11_lora_margin.py [trial]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp10_train_time_test as x  # noqa: E402
from exp3_train_draft_head import choose_vocabs, encode, train_texts  # noqa: E402

DEVICE, DEPTH, TT_DEPTH = e.DEVICE, e.DEPTH, x.TT_DEPTH
INDIC = x.INDIC
RANK = int(os.environ.get("SPEC_LORA_RANK", 16))
LORA_LR = float(os.environ.get("SPEC_LORA_LR", 2e-4))
MARGIN, LAM = float(os.environ.get("SPEC_MARGIN", 1.0)), float(os.environ.get("SPEC_MARGIN_LAMBDA", 0.3))
EPOCHS = int(os.environ.get("SPEC_EPOCHS", 2))
TRAINED = ["tt", "tt_m", "lora", "lora_m"]
VARIANTS = ["base", "oracle"] + TRAINED
TRIAL = x.TRIAL
if TRIAL:
    EPOCHS = 1


class LoraLinear(nn.Module):
    def __init__(self, base, r):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        self.scale = 2.0  # alpha / r with alpha = 2r

    def forward(self, v):
        return self.base(v) + self.scale * (v @ self.A.T) @ self.B.T


def add_lora(head, r):
    """Wrap the body's attention and MLP projections with LoRA; norms, fc and lm_head stay frozen."""
    m = head.midlayer
    params = []
    for parent in (m.self_attn, m.mlp):
        for name, mod in list(parent.named_children()):
            if isinstance(mod, nn.Linear):
                w = LoraLinear(mod, r)
                setattr(parent, name, w)
                params += [w.A, w.B]
    return params


class V11(x.Variant):
    """x.Variant plus an optional private head copy with LoRA and an optional margin loss."""

    def __init__(self, base_head, ids, tag, lora=False, margin=False, repo=None, embed=None, lora_head=None):
        super().__init__(base_head, ids, tag)
        self.lora, self.margin = lora, margin
        self.lora_params = []
        if lora:  # own copy of the body (shares the target's embedding table by reference)
            self.head = lora_head if lora_head is not None else e.load_head(repo, embed)[0]
            for p in self.head.parameters():
                p.requires_grad_(False)
            self.lora_params = add_lora(self.head, RANK)
            self.opt = torch.optim.Adam([{"params": [self.W], "lr": x.LR},
                                         {"params": self.lora_params, "lr": LORA_LR}])

    def lora_state(self):
        return [p.detach().cpu() for p in self.lora_params]

    def load_lora(self, state):
        for p, s in zip(self.lora_params, state):
            p.data.copy_(s.to(DEVICE))

    def margin_one(self, logits, target_logits):
        a = int(target_logits[self.ids].argmax())
        other = logits.clone()
        other[a] = float("-inf")
        return F.relu(MARGIN - (logits[a] - other.max()))


@torch.no_grad()
def target_part(model, full, P):
    n = full.shape[0]
    out = model(full[None], output_hidden_states=True)
    hs = out.hidden_states
    L = len(hs) - 1
    feats = torch.cat([hs[2], hs[L // 2], hs[L - 3]], -1).float()
    return feats, out.logits[0, P:n].float()


def head_part(head, feats, full):
    n = full.shape[0]
    return head.step(feats[:, : n - 1], full[None, 1:], torch.arange(n - 1, device=DEVICE))


def train_doc(v, shared, feats, tlog, full, P, n, starts):
    """One training-time-test optimizer step. LoRA variants recompute the teacher-forced states with grad."""
    if v.lora:
        out_tf, cache = head_part(v.head, feats, full)
    else:
        out_tf, cache = shared
    num, den, terms = 0.0, 0.0, 0
    for j in starts.tolist():
        h = out_tf[:, j:j + 1]
        past = (cache[0][:, :, :j + 1], cache[1][:, :, :j + 1], cache[2][:j + 1])
        for k in range(1, TT_DEPTH + 1):
            if j + k + 1 >= n:
                break
            lg = v.logits(h)
            loss_k = v.ce_one(lg, tlog[j + k - P])
            if v.margin:
                loss_k = loss_k + LAM * v.margin_one(lg, tlog[j + k - P])
            w = 0.8 ** (k - 1)
            num, den, terms = num + w * loss_k, den + w, terms + 1
            if k < TT_DEPTH:
                h, past = v.head.step(h, full[j + k + 1].view(1, 1), torch.tensor([j + k], device=DEVICE), past)
    if terms == 0:
        return
    loss = num / den
    v.opt.zero_grad()
    loss.backward()
    v.W.grad[v.frozen] = 0
    v.opt.step()
    v.run.append(float(loss.detach()))


def train_all(tok, model, head, repo, aya_pairs, target_recs, ids, folder):
    ckpt = os.path.join(folder, "heads_exp11.pt")
    embed = model.get_input_embeddings()
    spec = {"tt": (False, False), "tt_m": (False, True), "lora": (True, False), "lora_m": (True, True)}
    vs = {k: V11(head, ids, k, lora=l, margin=m, repo=repo, embed=embed) for k, (l, m) in spec.items()}
    if os.path.exists(ckpt):
        print("trained heads found, skipping training", flush=True)
        sd = torch.load(ckpt, map_location=DEVICE)
        for k, v in vs.items():
            v.W.data.copy_(sd[k]["W"].to(DEVICE))
            if v.lora:
                v.load_lora(sd[k]["lora"])
        return vs
    items = [(lang, i, u, a) for lang, ps in aya_pairs.items() for i, (u, a) in enumerate(ps) if (lang, i) in target_recs]
    print(f"training documents: {len(items)} x {EPOCHS} epoch(s), {x.N_STARTS} starts, TT depth {TT_DEPTH}, "
          f"LoRA rank {RANK}, margin {MARGIN} x {LAM}", flush=True)
    t0, step = time.time(), 0
    for epoch in range(EPOCHS):
        for k in np.random.default_rng(1 + epoch).permutation(len(items)):
            lang, i, _, _ = items[k]
            ft, P = x.make_full(tok, target_recs[(lang, i)])
            if ft is None:
                continue
            ft, n = ft.to(DEVICE), len(ft)
            if n - P < 4:
                continue
            starts = x.choose_starts(P, n)
            if len(starts) == 0:
                continue
            feats, tlog = target_part(model, ft, P)
            with torch.no_grad():
                shared = head_part(head, feats, ft)
            for v in vs.values():
                train_doc(v, shared, feats, tlog, ft, P, n, starts)
            step += 1
            if step % 50 == 0:
                print(f"epoch {epoch + 1} step {step}: " + ", ".join(
                    f"{kk} {np.mean(v.run[-50:]):.3f}" for kk, v in vs.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
    Wold = head.lm_head.weight.detach().float()
    pos = torch.full((head.t2d.shape[0],), -1, dtype=torch.long, device=DEVICE)
    pos[torch.arange(Wold.shape[0], device=DEVICE) + head.d2t] = torch.arange(Wold.shape[0], device=DEVICE)
    for v in vs.values():
        old = pos[v.ids]
        mask = old >= 0
        diff = float((v.W.detach()[mask] - Wold[old[mask]]).abs().max())
        print(f"{v.tag}: published rows max change {diff:.2e}, {int((~mask).sum())} new rows, "
              f"mean loss {np.mean(v.run):.4f}", flush=True)
    torch.save({k: {"W": v.W.detach(), "lora": v.lora_state()} for k, v in vs.items()}, ckpt)
    return vs


def summarize(rows, lang, name):
    return x.summarize(rows, lang, name)


def analyze(path, sizes):
    rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if not r.get("skipped")]
    S = {(lang, v): summarize(rows, lang, v) for lang in e.LANGS for v in VARIANTS}
    L = [f"Exp11: LoRA + margin loss at fixed support, {e.CONFIGS[0]['name']}; LoRA rank {RANK}, margin {MARGIN} x {LAM}.",
         "Draft vocabulary sizes: " + ", ".join(f"{k} {s}" for k, s in sizes.items()), ""]
    L.append("REPLAY (real chain, depth 7): tau / cond top-1 at draft steps 1-3")
    L.append(f"{'lang':<10}" + "".join(f"{v:>26}" for v in VARIANTS))
    for lang in e.LANGS:
        if S.get((lang, "base")) is None:
            continue
        row = f"{lang:<10}"
        for v in VARIANTS:
            s = S[lang, v]
            vals = [s["per"][k]["cond"] if k in s["per"] else float("nan") for k in (1, 2, 3)]
            row += f"{s['tau']:>6.2f} " + " ".join(f"{q:.2f}" for q in vals) + "  "
        L.append(row)
    L.append("")
    L.append("FORCED-CHAIN conditional top-1 at steps 1-3 (what training-time test trains)")
    L.append(f"{'lang':<10}" + "".join(f"{v:>26}" for v in VARIANTS))
    for lang in e.LANGS:
        if S.get((lang, "base")) is None:
            continue
        row = f"{lang:<10}"
        for v in VARIANTS:
            f = S[lang, v]["forced"]
            row += " " + " ".join(f"{f[k]['cond']:.3f}" if f.get(k) else " nan " for k in (1, 2, 3)) + "   "
        L.append(row)
    L.append("")
    verdicts = {}
    for var, thr, label in (("tt_m", 0.03, "MARGIN"), ("lora", 0.05, "LoRA"), ("lora_m", 0.05, "LoRA+margin")):
        L.append(f"{label}: {var} vs tt, step-2 conditional acceptance (forced chain), pass if >= {thr}")
        gains = {}
        for lang in INDIC:
            if S.get((lang, "tt")) is None:
                continue
            a, b = S[lang, "tt"]["forced"][2]["cond"], S[lang, var]["forced"][2]["cond"]
            ci = x.boot_ci(rows, lang, "tt", var, 2)
            gains[lang] = b - a
            L.append(f"  {lang:<9} tt {a:.3f} -> {var} {b:.3f} ({b - a:+.3f})"
                     + (f"  95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""))
        ok = [lang for lang, d in gains.items() if d >= thr]
        both = all(gains.get(lang, -1) >= thr for lang in ("Hindi", "Marathi"))
        rule = (len(ok) >= 3) if var == "tt_m" else (len(ok) >= 3 or both)
        en_t, en_v = S.get(("English", "tt")), S.get(("English", var))
        en = (en_v["tau"] / en_t["tau"] - 1) if en_t and en_v else float("nan")
        verdicts[var] = rule
        L.append(f"  gains >= {thr} in {ok or 'none'}; Hindi+Marathi both: {both}; English tau vs tt {100 * en:+.2f}% "
                 f"(unaffected under script routing) -> {'PASS' if rule else 'FAIL'}")
        L.append("")
    L.append("TAU gain vs base (real chain): " + "; ".join(
        f"{lang} {S[lang, 'base']['tau']:.2f}->{S[lang, 'tt']['tau']:.2f} (tt) ->{S[lang, 'lora_m']['tau']:.2f} (lora_m)"
        for lang in INDIC if S.get((lang, 'base'))))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(path), "exp11_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    if not TRIAL:
        e.N_PROMPTS = int(os.environ.get("SPEC_N", 40))  # test prompts per language (training prompts come after these)
    c = e.CONFIGS[0]
    folder = os.path.join(e.RES, "exp11_trial" if TRIAL else "exp11")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{c['name']}.jsonl")
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    print("loaded target and head", f"({time.time() - t0:.0f}s)", flush=True)

    aya_pairs = train_texts(e.N_PROMPTS, x.TRAIN_PER_LANG)
    flat = [(lang, i, u, a) for lang, ps in aya_pairs.items() for i, (u, a) in enumerate(ps)]
    print("training prompts per language:", {k: len(v) for k, v in aya_pairs.items()}, flush=True)
    target_recs = x.generate_target_answers(tok, model, flat, folder)

    ids = choose_vocabs(tok, aya_pairs, head)["union_frozen"].to(DEVICE)
    print(f"fixed draft vocabulary: {len(ids)} rows ({int(head.t2d.sum())} published + {len(ids) - int(head.t2d.sum())} new)",
          flush=True)
    vs = train_all(tok, model, head, c["head"], aya_pairs, target_recs, ids, folder)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    drafters = {"base": x.Variant(head, base_ids, "base"), "oracle": x.Variant(head, ids, "oracle"), **vs}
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
            ids_t = torch.tensor(x.chat_ids(tok, text), dtype=torch.long, device=DEVICE)[None]
            with torch.no_grad():
                full = model.generate(ids_t, max_new_tokens=e.NEW_TOKENS, do_sample=False, temperature=None, top_p=None,
                                      top_k=None, pad_token_id=tok.eos_token_id)[0]
            Pp, n = ids_t.shape[1], full.shape[0]
            r = {"lang": lang, "i": i}
            if n - Pp < 8:
                r["skipped"] = True
            else:
                feats, tlog = target_part(model, full, Pp)
                r["tokens"] = int(n - Pp)
                r["variants"] = {}
                with torch.no_grad():
                    shared = head_part(head, feats, full)
                    for name, v in drafters.items():
                        out_tf, cache = head_part(v.head, feats, full) if getattr(v, "lora", False) else shared
                        orc = name == "oracle"
                        rounds, steps = x.replay(v, full, Pp, n, out_tf, cache, tlog, oracle=orc)
                        r["variants"][name] = {
                            "rounds": rounds, "steps": steps,
                            "diag": x.diag_one_step(v, out_tf, tlog, full, Pp, n, oracle=orc),
                            "forced": x.forced_chain(v, out_tf, cache, tlog, full, Pp, n, oracle=orc)}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            if "variants" in r:
                print(f"{lang} {i}: " + ", ".join(
                    f"{v} {np.mean([a + 1 for a, _ in r['variants'][v]['rounds']]):.2f}" for v in VARIANTS)
                      + f" ({time.time() - t0:.0f}s)", flush=True)
    analyze(path, sizes)


if __name__ == "__main__":
    main()
