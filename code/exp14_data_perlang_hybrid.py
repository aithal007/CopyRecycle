"""Experiment 14: more training data, per-language gating, and a head + bigram hybrid drafter.

Exp13 (gated loop, no retraining) passed FLOOR / WORLD / VS NGRAM / VS 0.6B / EXACT but left three weaknesses:
  (1) the world heads were data-starved (exp12 training docs: Japanese 66, Thai 182, Arabic 198) because the >= 40-character
      filter on Aya's *human* answers dropped most prompts, although training uses the *target's* answers;
  (2) one global threshold per job cost Tamil/Telugu 4-8% vs the fixed chain (KEEP failed);
  (3) the bigram drafter beat the head on Hinglish (1.39x vs 1.17x) and Japanese (1.23x vs 1.06x).

Changes (one job per language set, as in exp12/exp13):
  DATA     Retrain the exp12 recipe (published rows frozen + new rows + LoRA rank 16, training-time test depth 3, soft
           distillation on greedy target answers, 2 epochs) on N_TRAIN=600 prompts per language: Aya prompts with no
           human-answer filter, topped up with Wikipedia-passage prompts where Aya runs out. New vocabulary rows are
           chosen from the target's answers. Target answers already generated in exp11/exp12 are reused by prompt text.
  PERLANG  Gate threshold chosen per language on dev prompts, including "fixed chain, no fallback" as a candidate.
  HYBRID   Head first; if the head declines to draft (top-1 probability < thr), propose the bigram chain instead.

Prompt layout per language (same Aya shuffle as exp1-exp13): test = positions 0-39 (identical to exp12/exp13),
dev = 40-55, training = 56-655. The old exp11/exp12 heads were trained on 40-339, so they are never tuned on dev here:
they keep exp13's dev-chosen threshold.

Test variants (same loop as exp13: gated chain + plain fallback with back-off; plain greedy is the timing baseline):
  old_ad    exp12/exp11 repaired head, exp13 threshold (indic 0.4, world 0.6)      reference = exp13's method
  ngram_ad  bigram drafter, tables from the new training answers, thr 0.4 (exp13's choice)
  big_fx    new head, fixed chain of 7, no fallback
  big_ad    new head, one global threshold (dev)
  big_pl    new head, per-language setting (dev; candidates: fixed chain or thr in {0,.2,.4,.6,.8} with fallback)
  hy_pl     new head + bigram hybrid, per-language threshold (dev; thr in {.2,.4,.6,.8})

Pass/fail rules (fixed before the run). NE = non-English languages of the job (indic: 5 Indic + Hinglish; world: 6).
  DATA      big_ad >= 1.05 x old_ad in >= 4 of 6 world languages (world job) / in >= 3 of the 5 Indic languages (indic job).
  ENGLISH   big_ad >= 0.97 x old_ad in English.
  KEEP      big_pl >= 0.97 x big_fx in every language.
  FLOOR     big_pl >= 0.97x in every language.
  HYBRID    hy_pl > big_pl in Hinglish (indic job) / Japanese (world job), and hy_pl >= 0.97 x big_pl in every language.
  VS NGRAM  final (hy_pl if HYBRID passes, else big_pl) > ngram_ad in >= 5 of the 6 NE languages.
  EXACT     >= 90% of differing outputs first differ at a near-tie (gap < 0.1 and our token = target's 2nd choice).
Ratios are reported with paired prompt-level 95% bootstrap intervals.

Run:  SPEC_JOB=indic|world SPEC_HEADS=<old ckpt with 'lora'> SPEC_ANSWERS=<old target_answers.jsonl>
      python -u code/exp14_data_perlang_hybrid.py [trial]
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp10_train_time_test as x10  # noqa: E402
import exp11_lora_margin as m  # noqa: E402
import exp12_wallclock_ablate as x12  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x10.TRIAL
N_TEST = 1 if TRIAL else int(os.environ.get("SPEC_N", 40))
N_DEV = 1 if TRIAL else int(os.environ.get("SPEC_N_DEV", 16))
DEV_OFFSET = 40
TRAIN_OFFSET = 56  # fixed (also in trial) so the layout never changes
N_TRAIN = 4 if TRIAL else int(os.environ.get("SPEC_N_TRAIN", 600))
WIKI_CHARS = 250
OLD_ANSWERS = os.environ.get("SPEC_ANSWERS", "")
OLD_THR = {"indic": 0.4, "world": 0.6}[JOB]  # exp13's dev choice for lora_ad
NGRAM_THR = 0.4  # exp13's dev choice for ngram_ad in both jobs
THRS = [0.0, 0.4] if TRIAL else [0.0, 0.2, 0.4, 0.6, 0.8]
HY_THRS = [0.4] if TRIAL else [0.2, 0.4, 0.6, 0.8]
VARIANTS = ["old_ad", "ngram_ad", "big_fx", "big_ad", "big_pl", "hy_pl"]
NON_EN = [l for l in e.LANGS if l != "English"]  # includes Hinglish (indic job)
INDIC5 = [l for l in e.LANGS if l not in ("English", "Hinglish")]
HY_LANG = {"indic": "Hinglish", "world": "Japanese"}[JOB]
EXP13 = {"indic": {"English": 1.45, "Hindi": 1.30, "Bengali": 1.74, "Tamil": 1.96, "Telugu": 1.82, "Marathi": 1.39,
                   "Hinglish": 1.17},
         "world": {"English": 1.37, "Russian": 1.20, "Arabic": 1.11, "Thai": 1.30, "Japanese": 1.06, "Korean": 1.23,
                   "Vietnamese": 1.11}}[JOB]


# ------------------------------------------------------------------------------------------------------------ drafter
class HybridDraft:
    """EAGLE head first; when it declines to draft (first-token confidence < thr), the bigram drafter proposes instead.
    Both drafters see every committed token, so the head's features stay in sync whoever drafted."""
    hidden = True

    def __init__(self, hd, ng, nthr=NGRAM_THR):
        self.hd, self.ng, self.nthr = hd, ng, nthr

    def start(self, seq, P, feats, lang=None):
        self.hd.start(seq, P, feats, lang)
        self.ng.start(seq, P, None, lang)

    def commit(self, n, feats, seq, a):
        self.hd.commit(n, feats, seq, a)
        self.ng.commit(n, None, seq, a)

    def propose(self, seq, n, thr):
        out = self.hd.propose(seq, n, thr)
        return out if out else self.ng.propose(seq, n, self.nthr)


# --------------------------------------------------------------------------------------------------------------- data
def wiki_prompts(lang, k):
    """k prompts built from the first long paragraph of k Wikipedia articles (one per article)."""
    from datasets import load_dataset
    out = []
    for row in load_dataset("wikimedia/wikipedia", f"20231101.{x3.WIKI_CODES[lang]}", split="train", streaming=True):
        para = next((p for p in row["text"].split("\n") if len(p) >= 150), None)
        if para:
            out.append(f"Here is a passage in {lang}:\n\n{para[:WIKI_CHARS]}\n\nExplain the main points of this passage in {lang}.")
        if len(out) >= k:
            break
    return out


def layout():
    """test / dev / train prompts per language, plus training-source counts."""
    allp = e.prompts(TRAIN_OFFSET + N_TRAIN)
    test = {l: ps[:N_TEST] for l, ps in allp.items()}
    dev = {l: ps[DEV_OFFSET: DEV_OFFSET + N_DEV] for l, ps in allp.items()}
    train, src = {}, {}
    for l, ps in allp.items():
        aya = ps[TRAIN_OFFSET: TRAIN_OFFSET + N_TRAIN]
        need = N_TRAIN - len(aya)
        if TRIAL and l == NON_EN[0]:
            need = 2  # exercise the Wikipedia path in the trial
        wiki = []
        if need > 0 and l in x3.WIKI_CODES:
            try:
                wiki = wiki_prompts(l, need)
            except Exception as ex:  # noqa: BLE001
                print(f"[{JOB}] Wikipedia unavailable for {l}: {type(ex).__name__} {str(ex)[:100]}", flush=True)
        train[l] = aya + wiki
        src[l] = {"aya": len(aya), "wiki": len(wiki)}
    return test, dev, train, src


def seed_answers(dst, flat, old_path):
    """Write old target answers whose (language, prompt text) match a new training prompt, re-indexed. Returns count."""
    if os.path.exists(dst) or not old_path or not os.path.exists(old_path):
        return 0
    old = {(r["lang"], r["user"]): r for r in map(json.loads, open(old_path, encoding="utf-8"))}
    n = 0
    with open(dst, "w", encoding="utf-8") as f:
        for lang, i, user, _ in flat:
            r = old.get((lang, user))
            if r is not None:
                f.write(json.dumps(dict(r, i=i), ensure_ascii=False) + "\n")
                n += 1
    return n


# ----------------------------------------------------------------------------------------------------------- analysis
def ratio_ci(rs, a, b, B=1000):
    """Pooled speed of a relative to b (= speedup_a / speedup_b), paired prompt bootstrap."""
    ta, na = np.array([r["time"][a] for r in rs]), np.array([r["ntok"][a] for r in rs], float)
    tb, nb = np.array([r["time"][b] for r in rs]), np.array([r["ntok"][b] for r in rs], float)
    f = lambda i: (tb[i].sum() / nb[i].sum()) / (ta[i].sum() / na[i].sum())  # noqa: E731
    rng = np.random.default_rng(0)
    bs = [f(rng.integers(0, len(rs), len(rs))) for _ in range(B)]
    return f(np.arange(len(rs))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def choose(dev_path):
    rows = x13.load_rows(dev_path)
    langs = [l for l in e.LANGS if any(r["lang"] == l for r in rows)]
    sp = {(l, v): x12.speed([r for r in rows if r["lang"] == l], v, B=1)[0]
          for l in langs for v in rows[0]["time"] if v != "plain"}
    L = ["DEV choice (pooled speedup over plain on dev prompts):"]
    g = {t: float(np.mean([np.log(sp[l, f"big@{t}"]) for l in langs])) for t in THRS}
    glob_thr = max(g, key=g.get)
    L.append("   big_ad global: " + "  ".join(f"thr {t}: {np.exp(s):.3f}x" for t, s in g.items()) + f"  -> {glob_thr}")
    pl, hy = {}, {}
    for l in langs:
        cand = {"fx": sp[l, "big@fx"], **{t: sp[l, f"big@{t}"] for t in THRS}}
        pl[l] = max(cand, key=cand.get)
        hc = {t: sp[l, f"hy@{t}"] for t in HY_THRS}
        hy[l] = max(hc, key=hc.get)
        L.append(f"   {l:<10} big: " + " ".join(f"{k}:{v:.2f}" for k, v in cand.items()) + f" -> {pl[l]}   hy: "
                 + " ".join(f"{k}:{v:.2f}" for k, v in hc.items()) + f" -> {hy[l]}")
    return {"global": glob_thr, "perlang": pl, "hybrid": hy}, L


def analyze(path, ch, head_lines):
    rows = x13.load_rows(path)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp14 ({JOB}): {e.CONFIGS[0]['name']} fp16 on {gpu}, max chain {x13.KMAX}, greedy, {e.NEW_TOKENS} new tokens.",
         *head_lines, "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical", ""]
    S, R = {}, {}
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        L.append(f"{lang} ({len(rs)} prompts)  per-language choice: big_pl {ch['perlang'].get(lang)}, hy_pl {ch['hybrid'].get(lang)}")
        for v in VARIANTS:
            S[lang, v] = x12.speed(rs, v)
            rd = [q for r in rs for q in r["rounds"][v]]
            L.append(f"   {v:<9} {S[lang, v][0]:.2f}x [{S[lang, v][1]:.2f}, {S[lang, v][2]:.2f}]   tau {np.mean([a + 1 for _, a in rd]):.2f}"
                     f"   drafts {np.mean([k for k, _ in rd]):.2f}   plain {np.mean([k == 0 for k, _ in rd]):.0%}"
                     f"   identical {np.mean([r['same'][v] for r in rs]):.0%}")
        for a, b in (("big_ad", "old_ad"), ("big_pl", "big_fx"), ("hy_pl", "big_pl")):
            R[lang, a, b] = ratio_ci(rs, a, b)
            q = R[lang, a, b]
            L.append(f"   ratio {a}/{b}: {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]")
    L.append("")
    langs = [l for l in e.LANGS if (l, "big_ad") in S]
    sp = lambda l, v: S[l, v][0]  # noqa: E731
    if JOB == "world":
        pool, need = [l for l in NON_EN if l in langs], 4
    else:
        pool, need = [l for l in INDIC5 if l in langs], 3
    up = [l for l in pool if sp(l, "big_ad") >= 1.05 * sp(l, "old_ad")]
    L.append(f"DATA: big_ad >= 1.05 x old_ad in {up or 'none'} (need {need} of {len(pool)}) -> {'PASS' if len(up) >= need else 'FAIL'}")
    if "English" in langs:
        r = sp("English", "big_ad") / sp("English", "old_ad")
        L.append(f"ENGLISH: big_ad / old_ad = {r:.3f} (need >= 0.97) -> {'PASS' if r >= 0.97 else 'FAIL'}")
    keep = [l for l in langs if sp(l, "big_pl") < 0.97 * sp(l, "big_fx")]
    L.append(f"KEEP: big_pl < 0.97 x big_fx in {keep or 'none'} -> {'PASS' if not keep else 'FAIL'}")
    slow = [l for l in langs if sp(l, "big_pl") < 0.97]
    L.append(f"FLOOR: big_pl < 0.97x in {slow or 'none'} -> {'PASS' if not slow else 'FAIL'}")
    hurt = [l for l in langs if sp(l, "hy_pl") < 0.97 * sp(l, "big_pl")]
    win = HY_LANG in langs and sp(HY_LANG, "hy_pl") > sp(HY_LANG, "big_pl")
    hyb = win and not hurt
    L.append(f"HYBRID: hy_pl > big_pl in {HY_LANG}: {win}; hy_pl < 0.97 x big_pl in {hurt or 'none'} -> {'PASS' if hyb else 'FAIL'}")
    final = "hy_pl" if hyb else "big_pl"
    ne = [l for l in NON_EN if l in langs]
    beat = [l for l in ne if sp(l, final) > sp(l, "ngram_ad")]
    L.append(f"VS NGRAM: final = {final}; faster than ngram_ad in {beat or 'none'} (need 5 of {len(ne)}) -> "
             f"{'PASS' if len(beat) >= 5 else 'FAIL'}")
    divs = [d for r in rows for d in r.get("div", {}).values() if d[1] is not None]
    if divs:
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie; median gap "
                 f"{np.median([d[1] for d in divs]):.3f} -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    else:
        L.append("EXACT: every output identical to plain greedy -> PASS")
    rep = [f"{l} {sp(l, 'old_ad'):.2f} vs {EXP13[l]:.2f}" for l in langs if abs(sp(l, "old_ad") - EXP13[l]) > 0.10]
    L.append(f"REPLICATE (descriptive): old_ad differs from exp13 lora_ad by > 0.10x in {rep or 'none'}")
    text = "\n".join(L)
    print(text)
    with open(path.replace(".jsonl", "_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


# --------------------------------------------------------------------------------------------------------------- main
def main():
    c = e.CONFIGS[0]
    folder = os.path.join(e.RES, f"exp14_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    stop = set(x3.end_ids(tok))

    test, dev, train_p, src = layout()
    info = [f"[{JOB}] training prompts per language (source counts): {src}",
            f"[{JOB}] test {[(l, len(v)) for l, v in test.items()]}, dev {[(l, len(v)) for l, v in dev.items()]}"]
    print("\n".join(info), flush=True)
    flat = [(l, i, u, None) for l, ps in train_p.items() for i, u in enumerate(ps)]
    ans_path = os.path.join(folder, "target_answers.jsonl")
    print(f"[{JOB}] reused {seed_answers(ans_path, flat, OLD_ANSWERS)} target answers from {OLD_ANSWERS or 'nothing'}", flush=True)
    recs = x10.generate_target_answers(tok, model, flat, folder)
    pairs = {l: [(u, tok.decode(recs[(l, i)]["answer_ids"], skip_special_tokens=True)) for i, u in enumerate(ps)]
             for l, ps in train_p.items()}
    ids_new = x3.choose_vocabs(tok, pairs, head)["union_frozen"].to(DEVICE)
    info.append(f"[{JOB}] new head: {len(ids_new)} rows ({len(ids_new) - len(base_ids)} new), chosen from target answers")
    print(info[-1], flush=True)
    x12.SPEC.clear()
    x12.SPEC["lora"] = (True, True, None)
    v = x12.train(tok, model, head, c["head"], pairs, recs, ids_new, base_ids, folder)["lora"]
    print(f"[{JOB}] new head LoRA merged (max change {x12.merge_lora(v.head):.2e}) ({time.time() - t0:.0f}s)", flush=True)
    for p in v.head.parameters():
        p.requires_grad_(False)

    tables = x13.bigram_tables(ans_path)
    big = x13.HeadDraft(v.head, v.W.detach(), v.ids)
    drafters = {"old": x13.load_repaired(tok, model, head, c["head"]), "ngram": x13.NgramDraft(tables), "big": big,
                "hy": HybridDraft(x13.HeadDraft(v.head, v.W.detach(), v.ids), x13.NgramDraft(tables))}
    if TRIAL:
        keep = ("English", NON_EN[0])
        test, dev = ({l: q for l, q in d.items() if l in keep} for d in (test, dev))
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, True, "English")

    dev_path = os.path.join(folder, "dev.jsonl")
    dset = {"big@fx": ("big", 0.0, False), **{f"big@{t}": ("big", t, True) for t in THRS},
            **{f"hy@{t}": ("hy", t, True) for t in HY_THRS}}
    x13.evaluate(model, tok, stop, dev, drafters, dset, dev_path, "dev")
    ch, ch_lines = choose(dev_path)
    print("\n".join(ch_lines), flush=True)
    with open(os.path.join(folder, "choices.json"), "w") as f:
        json.dump(ch, f)

    path = os.path.join(folder, f"{c['name']}.jsonl")
    for lang in test:
        pl = ch["perlang"][lang]
        s = {"old_ad": ("old", OLD_THR, True), "ngram_ad": ("ngram", NGRAM_THR, True), "big_fx": ("big", 0.0, False),
             "big_ad": ("big", ch["global"], True),
             "big_pl": ("big", 0.0, False) if pl == "fx" else ("big", float(pl), True),
             "hy_pl": ("hy", float(ch["hybrid"][lang]), True)}
        x13.evaluate(model, tok, stop, {lang: test[lang]}, drafters, s, path, "test", gaps=True)
    analyze(path, ch, info + ch_lines)


if __name__ == "__main__":
    main()
