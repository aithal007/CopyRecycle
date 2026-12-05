"""Experiment 16: is repairing the published head better than retraining it? Same data, same loop, same tuning.

Question this answers: "why repair the published EAGLE-3 head instead of training a new one on your data?"
All arms see exactly exp14's training data (prompts 56-655 per language, the target's own greedy answers, reused from the
exp14 output), the same vocabulary rows, training-time test depth 3, the same soft-distillation loss and 2 epochs.

Arms (one job per language set, as in exp12-exp14):
  ours     exp14's head, loaded unchanged: published rows frozen + new rows, LoRA rank 16 on the body, merged.
           Its per-language gate setting is exp14's dev choice (it is not re-tuned here).
  full     published head, ALL body weights trained (fc, attention, MLP, norms) instead of LoRA; published rows frozen,
           new rows trained (as ours). Body LR FULL_LR = 5e-5, rows LR as ours (3e-4). Grad-norm clip 1.0.
  scratch  a NEW EAGLE-3 head with the same architecture, randomly initialised (body and every row), trained on the same
           data with every parameter free. Body LR SCRATCH_LR = 2e-4, rows LR 3e-4. Grad-norm clip 1.0.
For full and scratch the per-language gate setting is chosen on the same 16 dev prompts (40-55) from the same candidates
as exp14 (fixed chain, or thr in {0, .2, .4, .6, .8} with plain fallback). Clipping is only given to the baselines.

Test variants (40 test prompts per language, 0-39, same as exp12-exp14; plain greedy is the timing baseline):
  ours_fx / full_fx / scratch_fx    fixed chain of 7, no fallback (raw drafting quality)
  ours_pl / full_pl / scratch_pl    per-language gate setting (the deployable method)

Pass/fail rules (fixed before the run). NE = the 6 non-English languages of the job.
  VS SCRATCH  ours_pl >= 1.10 x scratch_pl in >= 5 of 6 NE languages.          (repair beats retraining at equal data)
  VS FULL     ours_pl >= 0.97 x full_pl in >= 5 of 6 NE languages.             (LoRA is not worse than full fine-tuning)
  ENGLISH     ours_pl >= 0.97 x full_pl and >= 0.97 x scratch_pl in English.
  EXACT       >= 90% of differing outputs first differ at a near-tie (all arms pooled).
  Descriptive: languages where full_pl > 1.03 x ours_pl (if any, full fine-tuning should be reconsidered); scratch_pl
  languages below 1.0x; ours_pl vs exp14 big_pl (REPLICATE, > 0.10x difference flagged); tau of every fx arm.
Ratios are reported with paired prompt-level 95% bootstrap intervals.

Run:  SPEC_JOB=indic|world SPEC_PREV=<exp14 output folder exp14_<job>> python -u code/exp16_repair_vs_retrain.py [trial]
"""
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F  # noqa: F401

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
PREV = os.environ.get("SPEC_PREV", "")  # exp14_<job> output folder: heads_exp12.pt, target_answers.jsonl, choices.json
FULL_LR = float(os.environ.get("SPEC_FULL_LR", 5e-5))
SCRATCH_LR = float(os.environ.get("SPEC_SCRATCH_LR", 2e-4))
CLIP = 1.0
ARMS = ["full", "scratch"]
THRS = x14.THRS
VARIANTS = ["ours_fx", "ours_pl", "full_fx", "full_pl", "scratch_fx", "scratch_pl"]
NON_EN = [l for l in e.LANGS if l != "English"]
EXP14 = {"indic": {"English": 1.43, "Hindi": 1.34, "Bengali": 1.88, "Tamil": 2.44, "Telugu": 2.04, "Marathi": 1.49,
                   "Hinglish": 1.30},
         "world": {"English": 1.37, "Russian": 1.27, "Arabic": 1.16, "Thai": 1.39, "Japanese": 1.21, "Korean": 1.27,
                   "Vietnamese": 1.16}}[JOB]  # exp14 big_pl test speedups


# ------------------------------------------------------------------------------------------------------------ arms
def build_arm(kind, head, cfg, repo, embed, ids):
    """A trainable head copy over the draft rows `ids`. full: published weights; scratch: random weights and rows."""
    v = m.V11(head, ids, kind)  # rows initialised from the published head (published rows frozen)
    if kind == "full":
        h = e.load_head(repo, embed)[0]
        lr = FULL_LR
    else:
        torch.manual_seed(0)
        h = e.Eagle3Head(cfg, embed).float().to(DEVICE)
        h.d2t.copy_(head.d2t)
        h.t2d.copy_(head.t2d)
        with torch.no_grad():
            v.W.normal_(0.0, float(head.lm_head.weight.float().std()))
        v.frozen = torch.zeros_like(v.frozen)
        lr = SCRATCH_LR
    for p in h.parameters():
        p.requires_grad_(False)
    v.body = [p for n, p in h.named_parameters() if not n.startswith("lm_head")]
    for p in v.body:
        p.requires_grad_(True)
    v.head = h.train()
    v.opt = torch.optim.Adam([{"params": [v.W], "lr": x10.LR}, {"params": v.body, "lr": lr}])
    return v


def recover_ids(ids, W_old, head):
    """Recover the draft-row ids of a saved head whose row count differs from `ids` (the vocabulary step re-tokenizes
    decoded answers, so a library update can tip one cutoff token). Published rows are frozen copies of the published
    lm_head, so they locate themselves in the saved W; that gives how many new rows sit between each pair of consecutive
    published ids. Where `ids` has more new ids in a gap than the saved head, they are dropped if that is unambiguous
    (the gap's surplus equals its whole new-id count). Returns the recovered ids, or None if ambiguous."""
    Wpub = head.lm_head.weight.detach().float()
    pub_t = torch.arange(Wpub.shape[0], device=Wpub.device) + head.d2t
    order = pub_t.argsort()
    pub_sorted, Wpub = pub_t[order].cpu(), Wpub[order]
    W_old = W_old.to(Wpub.device).float()
    g_old, p = torch.zeros(len(pub_sorted) + 1, dtype=torch.long), 0
    for r in range(W_old.shape[0]):
        if p < len(pub_sorted) and torch.equal(W_old[r], Wpub[p]):
            p += 1
        else:
            g_old[p] += 1
    if p != len(pub_sorted):
        return None
    ids = ids.cpu()
    is_pub = torch.isin(ids, pub_sorted)
    new = ids[~is_pub]
    gap = torch.searchsorted(pub_sorted, new)
    g_new = torch.bincount(gap, minlength=len(pub_sorted) + 1)
    d = g_new - g_old
    if (d < 0).any() or int(d.sum()) != len(ids) - W_old.shape[0]:
        return None
    drop = []
    for gi in d.nonzero().squeeze(1).tolist():
        cand = new[gap == gi]
        if len(cand) != int(d[gi]):
            return None
        drop += cand.tolist()
    keep = ~torch.isin(ids, torch.tensor(drop, dtype=ids.dtype))
    return ids[keep]


def train_doc(v, feats, tlog, full, P, n, starts):
    """exp11's training-time-test step (same loss, depth, weights), with the arm's own head under grad + grad clipping."""
    out_tf, cache = m.head_part(v.head, feats, full)
    num, den, terms = 0.0, 0.0, 0
    for j in starts.tolist():
        h = out_tf[:, j:j + 1]
        past = (cache[0][:, :, :j + 1], cache[1][:, :, :j + 1], cache[2][:j + 1])
        for k in range(1, m.TT_DEPTH + 1):
            if j + k + 1 >= n:
                break
            loss_k = v.ce_one(v.logits(h), tlog[j + k - P])
            wk = 0.8 ** (k - 1)
            num, den, terms = num + wk * loss_k, den + wk, terms + 1
            if k < m.TT_DEPTH:
                h, past = v.head.step(h, full[j + k + 1].view(1, 1), torch.tensor([j + k], device=DEVICE), past)
    if terms == 0:
        return
    loss = num / den
    if not torch.isfinite(loss):
        v.bad += 1
        return
    v.opt.zero_grad()
    loss.backward()
    v.W.grad[v.frozen] = 0
    torch.nn.utils.clip_grad_norm_([v.W] + v.body, CLIP)
    v.opt.step()
    v.run.append(float(loss.detach()))


def train_arms(tok, model, vs, pairs, recs, folder):
    """Same document order as exp12/exp14 (rng 1 + epoch). Checkpoint after every epoch; resumes from it."""
    ckpt = os.path.join(folder, "heads_exp16.pt")
    done_ep = 0
    if os.path.exists(ckpt):
        sd = torch.load(ckpt, map_location=DEVICE)
        done_ep = sd["epoch"]
        for k, v in vs.items():
            v.W.data.copy_(sd[k]["W"].to(DEVICE))
            v.head.load_state_dict(sd[k]["body"], strict=False)
        print(f"[{JOB}] resumed {list(vs)} after epoch {done_ep}", flush=True)
    for v in vs.values():
        v.bad = 0
    items = [(lang, i) for lang, ps in pairs.items() for i in range(len(ps)) if (lang, i) in recs]
    print(f"[{JOB}] training {list(vs)}: {len(items)} documents x {m.EPOCHS} epoch(s)", flush=True)
    t0, step = time.time(), 0
    for epoch in range(done_ep, m.EPOCHS):
        for k in np.random.default_rng(1 + epoch).permutation(len(items)):
            lang, i = items[k]
            ft, P = x10.make_full(tok, recs[(lang, i)])
            if ft is None:
                continue
            ft, n = ft.to(DEVICE), len(ft)
            starts = x10.choose_starts(P, n) if n - P >= 4 else []
            if len(starts) == 0:
                continue
            feats, tlog = m.target_part(model, ft, P)
            for v in vs.values():
                train_doc(v, feats, tlog, ft, P, n, starts)
            step += 1
            if step % 100 == 0:
                print(f"[{JOB}] epoch {epoch + 1} step {step}: " + ", ".join(
                    f"{a} {np.mean(v.run[-100:]):.3f}" for a, v in vs.items() if v.run)
                      + f" ({time.time() - t0:.0f}s)", flush=True)
        torch.save({"epoch": epoch + 1, **{k: {"W": v.W.detach(), "body": {n: p for n, p in v.head.state_dict().items()
                                                                           if not n.startswith("lm_head")}}
                                           for k, v in vs.items()}}, ckpt)
        print(f"[{JOB}] epoch {epoch + 1} saved; non-finite losses skipped: "
              + ", ".join(f"{k} {v.bad}" for k, v in vs.items()), flush=True)
    for v in vs.values():
        v.head.eval()
        for p in v.head.parameters():
            p.requires_grad_(False)


# --------------------------------------------------------------------------------------------------------- analysis
def choose(dev_path):
    rows = x13.load_rows(dev_path)
    langs = [l for l in e.LANGS if any(r["lang"] == l for r in rows)]
    sp = {(l, v): x12.speed([r for r in rows if r["lang"] == l], v, B=1)[0]
          for l in langs for v in rows[0]["time"] if v != "plain"}
    L = ["DEV choice for full / scratch (pooled speedup over plain on dev prompts):"]
    ch = {a: {} for a in ARMS}
    for l in langs:
        parts = []
        for a in ARMS:
            cand = {"fx": sp[l, f"{a}@fx"], **{t: sp[l, f"{a}@{t}"] for t in THRS}}
            ch[a][l] = max(cand, key=cand.get)
            parts.append(f"{a}: " + " ".join(f"{k}:{v:.2f}" for k, v in cand.items()) + f" -> {ch[a][l]}")
        L.append(f"   {l:<10} " + "   ".join(parts))
    return ch, L


def setting(name, pl):
    return (name, 0.0, False) if pl == "fx" else (name, float(pl), True)


def analyze(path, ch, head_lines):
    rows = x13.load_rows(path)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp16 ({JOB}): {e.CONFIGS[0]['name']} fp16 on {gpu}, max chain {x13.KMAX}, greedy, {e.NEW_TOKENS} new tokens.",
         *head_lines, "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical", ""]
    S = {}
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        L.append(f"{lang} ({len(rs)} prompts)  settings: " + ", ".join(f"{a} {ch[a].get(lang)}" for a in ch))
        for v in VARIANTS:
            S[lang, v] = x12.speed(rs, v)
            rd = [q for r in rs for q in r["rounds"][v]]
            L.append(f"   {v:<10} {S[lang, v][0]:.2f}x [{S[lang, v][1]:.2f}, {S[lang, v][2]:.2f}]   tau {np.mean([a + 1 for _, a in rd]):.2f}"
                     f"   drafts {np.mean([k for k, _ in rd]):.2f}   plain {np.mean([k == 0 for k, _ in rd]):.0%}"
                     f"   identical {np.mean([r['same'][v] for r in rs]):.0%}")
        for a, b in (("ours_pl", "scratch_pl"), ("ours_pl", "full_pl")):
            q = x14.ratio_ci(rs, a, b)
            L.append(f"   ratio {a}/{b}: {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]")
    L.append("")
    langs = [l for l in e.LANGS if (l, "ours_pl") in S]
    sp = lambda l, v: S[l, v][0]  # noqa: E731
    ne = [l for l in NON_EN if l in langs]
    need = min(5, len(ne))
    win = [l for l in ne if sp(l, "ours_pl") >= 1.10 * sp(l, "scratch_pl")]
    L.append(f"VS SCRATCH: ours_pl >= 1.10 x scratch_pl in {win or 'none'} (need {need} of {len(ne)}) -> "
             f"{'PASS' if len(win) >= need else 'FAIL'}")
    ok = [l for l in ne if sp(l, "ours_pl") >= 0.97 * sp(l, "full_pl")]
    L.append(f"VS FULL: ours_pl >= 0.97 x full_pl in {ok or 'none'} (need {need} of {len(ne)}) -> "
             f"{'PASS' if len(ok) >= need else 'FAIL'}")
    if "English" in langs:
        a, b = sp("English", "ours_pl") / sp("English", "full_pl"), sp("English", "ours_pl") / sp("English", "scratch_pl")
        L.append(f"ENGLISH: ours_pl / full_pl = {a:.3f}, ours_pl / scratch_pl = {b:.3f} (need both >= 0.97) -> "
                 f"{'PASS' if a >= 0.97 and b >= 0.97 else 'FAIL'}")
    divs = [d for r in rows for d in r.get("div", {}).values() if d[1] is not None]
    if divs:
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie; median gap "
                 f"{np.median([d[1] for d in divs]):.3f} -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    else:
        L.append("EXACT: every output identical to plain greedy -> PASS")
    better = [f"{l} {sp(l, 'full_pl'):.2f} vs {sp(l, 'ours_pl'):.2f}" for l in langs if sp(l, "full_pl") > 1.03 * sp(l, "ours_pl")]
    L.append(f"FULL BETTER (descriptive): full_pl > 1.03 x ours_pl in {better or 'none'}")
    slow = [f"{l} {sp(l, 'scratch_pl'):.2f}" for l in langs if sp(l, "scratch_pl") < 1.0]
    L.append(f"SCRATCH SLOW (descriptive): scratch_pl < 1.0x in {slow or 'none'}")
    rep = [f"{l} {sp(l, 'ours_pl'):.2f} vs {EXP14[l]:.2f}" for l in langs if abs(sp(l, "ours_pl") - EXP14[l]) > 0.10]
    L.append(f"REPLICATE (descriptive): ours_pl differs from exp14 big_pl by > 0.10x in {rep or 'none'}")
    text = "\n".join(L)
    print(text)
    with open(path.replace(".jsonl", "_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


# ------------------------------------------------------------------------------------------------------------ main
def main():
    c = e.CONFIGS[0]
    folder = os.path.join(e.RES, f"exp16_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    head, cfg = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    stop = set(x3.end_ids(tok))

    test, dev, train_p, src = x14.layout()
    info = [f"[{JOB}] training prompts per language (source counts): {src}"]
    flat = [(l, i, u, None) for l, ps in train_p.items() for i, u in enumerate(ps)]
    ans_path = os.path.join(folder, "target_answers.jsonl")
    reused = x14.seed_answers(ans_path, flat, os.path.join(PREV, "target_answers.jsonl") if PREV else "")
    info.append(f"[{JOB}] reused {reused} of {len(flat)} target answers from exp14")
    print("\n".join(info), flush=True)
    recs = x10.generate_target_answers(tok, model, flat, folder)
    pairs = {l: [(u, tok.decode(recs[(l, i)]["answer_ids"], skip_special_tokens=True)) for i, u in enumerate(ps)]
             for l, ps in train_p.items()}
    ids_new = x3.choose_vocabs(tok, pairs, head)["union_frozen"].to(DEVICE)
    info.append(f"[{JOB}] draft rows: {len(ids_new)} ({len(ids_new) - len(base_ids)} new), same for every arm")
    print(info[-1], flush=True)

    # ours: exp14's head (in the trial, a fresh exp14-recipe head trained on the trial data)
    if PREV and not TRIAL:
        src_ck, dst = os.path.join(PREV, "heads_exp12.pt"), os.path.join(folder, "heads_exp12.pt")
        W14 = torch.load(src_ck, map_location=DEVICE)["lora"]["W"]
        if W14.shape[0] != len(ids_new):
            rec = recover_ids(ids_new, W14, head)
            if rec is not None and len(rec) == W14.shape[0]:
                info.append(f"[{JOB}] exp14 rows recovered from its saved head: dropped "
                            f"{sorted(set(ids_new.tolist()) - set(rec.tolist()))} (this run's vocabulary step had "
                            f"{len(ids_new)} rows, exp14 {W14.shape[0]}); every arm uses exp14's rows")
                ids_new = rec.to(DEVICE)
            else:
                info.append(f"[{JOB}] exp14 rows NOT recoverable ({W14.shape[0]} vs {len(ids_new)}): ours is retrained "
                            f"here with the exp14 recipe on this run's rows")
                src_ck = None
            print(info[-1], flush=True)
        if src_ck and not os.path.exists(dst):
            shutil.copy(src_ck, dst)
        del W14
    x12.SPEC.clear()
    x12.SPEC["lora"] = (True, True, None)
    ours = x12.train(tok, model, head, c["head"], pairs, recs, ids_new, base_ids, folder)["lora"]
    print(f"[{JOB}] ours: LoRA merged (max change {x12.merge_lora(ours.head):.2e})", flush=True)
    for p in ours.head.parameters():
        p.requires_grad_(False)
    if PREV and not TRIAL:
        ours_ch = json.load(open(os.path.join(PREV, "choices.json"), encoding="utf-8"))["perlang"]
    else:
        ours_ch = {l: "fx" for l in e.LANGS}

    embed = model.get_input_embeddings()
    vs = {a: build_arm(a, head, cfg, c["head"], embed, ids_new) for a in ARMS}
    train_arms(tok, model, vs, pairs, recs, folder)
    print(f"[{JOB}] arms trained ({time.time() - t0:.0f}s)", flush=True)

    drafters = {"ours": x13.HeadDraft(ours.head, ours.W.detach(), ours.ids),
                **{a: x13.HeadDraft(v.head, v.W.detach(), v.ids) for a, v in vs.items()}}
    if TRIAL:
        keep = ("English", NON_EN[0])
        test, dev = ({l: q for l, q in d.items() if l in keep} for d in (test, dev))
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, True, "English")

    dev_path = os.path.join(folder, "dev.jsonl")
    dset = {k: v for a in ARMS for k, v in {f"{a}@fx": (a, 0.0, False), **{f"{a}@{t}": (a, t, True) for t in THRS}}.items()}
    x13.evaluate(model, tok, stop, dev, drafters, dset, dev_path, "dev")
    ch, ch_lines = choose(dev_path)
    ch = {"ours": {l: ours_ch.get(l, "fx") for l in e.LANGS}, **ch}
    ch_lines.append("   ours: exp14's dev choice " + str(ch["ours"]))
    print("\n".join(ch_lines), flush=True)
    with open(os.path.join(folder, "choices.json"), "w") as f:
        json.dump(ch, f)

    path = os.path.join(folder, f"{c['name']}.jsonl")
    for lang in test:
        s = {}
        for a in ("ours", "full", "scratch"):
            s[f"{a}_fx"] = (a, 0.0, False)
            s[f"{a}_pl"] = setting(a, ch[a][lang])
        x13.evaluate(model, tok, stop, {lang: test[lang]}, drafters, s, path, "test", gaps=True)
    analyze(path, ch, info + ch_lines)


if __name__ == "__main__":
    main()
