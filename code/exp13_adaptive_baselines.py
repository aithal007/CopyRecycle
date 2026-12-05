"""Experiment 13: never slower than plain decoding, exact-output check, and baselines.

Exp12 showed the repaired head (LoRA body + new rows) is 1.2-2.1x on Indic but below 1.0x on Arabic, Japanese, Vietnamese:
the fixed 7-token draft chain costs about 30-40% of a target call per round, which is wasted when few drafts are accepted.
Exp13 changes only the decoding loop (no retraining) and adds further baselines.

Decoding loop (`run`), shared by every drafter:
  * confidence-gated chain: draft at most 7 tokens, stop as soon as the drafter's top-1 probability < thr (thr = 0 is the
    fixed chain of exp12); 0 drafts means a plain decoding step;
  * plain fallback with back-off: after 2 consecutive rounds with drafts but none accepted, decode plainly for `back`
    tokens (8, doubling up to 64 on repeated failure, reset after an accepted draft). The EAGLE head catches up on the
    skipped positions in one batched step when drafting resumes.
  Output is the target's greedy output (lossless) up to fp16 ties; test_exp13.py checks exact equality in fp32.

Drafters (per job; indic = English + 5 Indic + Hinglish, world = English + Russian, Arabic, Thai, Japanese, Korean,
Vietnamese):
  base       published EAGLE-3 head, fixed chain                    (exp12 reference)
  lora       repaired head (exp11 indic / exp12 world), fixed chain (exp12 reference; replication check)
  base_ad    published head + gating + fallback                     (is the loop alone enough?)
  lora_ad    repaired head + gating + fallback                      <- the method
  ngram_ad   bigram drafter (Paudel et al. 2026 style): per-language bigram counts from the target's own answers on the
             training prompts, plus online counts from the prompt and the reply so far; gating + fallback
  q06_ad     separate draft model Qwen3-0.6B (same tokenizer, off the shelf); gating + fallback

Threshold: chosen per drafter on DEV prompts (Aya shuffle positions 340-347, never used for training or testing) from
{0, 0.2, 0.4, 0.6}, maximising the mean over languages of log pooled speedup. The test set is the same 40 prompts per
language as exp12.

Exactness diagnosis: for each output that differs from plain greedy, the first differing position j, the target's top-1 vs
top-2 logit gap there (from an untimed plain pass), and whether our token is the target's second choice.

Pass/fail rules (fixed before the run):
  FLOOR     lora_ad speedup >= 0.97x in every language of the job.
  WORLD     (world job) lora_ad 95% lower bound > 1.0x in >= 4 of the 6 non-English languages.
  KEEP      (indic job) lora_ad >= 0.97 x lora (fixed chain) in each of the 5 Indic languages.
  VS NGRAM  (indic job) lora_ad speedup > ngram_ad in >= 4 of the 5 Indic languages.
  VS 0.6B   (indic job) lora_ad speedup > q06_ad in >= 4 of the 5 Indic languages.
  EXACT     >= 90% of differing outputs first differ at a near-tie (gap < 0.1 logit and our token is the target's 2nd choice).
  REPLICATE (sanity, descriptive) fixed-chain lora within 0.10x of exp12 in each language.

Run:  SPEC_JOB=indic|world SPEC_HEADS=<ckpt with 'lora'> SPEC_ANSWERS=<target_answers.jsonl> python -u code/exp13_adaptive_baselines.py [trial]
"""
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp10_train_time_test as x10  # noqa: E402
import exp11_lora_margin as m  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402
import exp12_wallclock_ablate as x12  # noqa: E402

DEVICE = e.DEVICE
JOB = os.environ.get("SPEC_JOB", "indic")
TRIAL = x10.TRIAL
N_TEST = 1 if TRIAL else int(os.environ.get("SPEC_N", 40))
N_DEV = 1 if TRIAL else int(os.environ.get("SPEC_N_DEV", 8))
TEST_OFFSET = 40                                                     # training prompts start after the 40 test prompts
TRAIN_N = int(os.environ.get("SPEC_TRAIN_PER_LANG", 300))           # must match the run that trained the heads
DEV_OFFSET = TEST_OFFSET + TRAIN_N
HEADS = os.environ.get("SPEC_HEADS", "")
ANSWERS = os.environ.get("SPEC_ANSWERS", "")
DRAFT_MODEL = os.environ.get("SPEC_DRAFT_MODEL", "Qwen/Qwen3-0.6B")
KMAX = e.DEPTH
THRS = [0.0, 0.4] if TRIAL else [0.0, 0.2, 0.4, 0.6]
TUNED = ["base_ad", "lora_ad", "ngram_ad", "q06_ad"]
VARIANTS = ["base", "lora"] + TUNED
NON_EN = [l for l in e.LANGS if l not in ("English", "Hinglish")]
BACK0, BACK_MAX, FAILS = 8, 64, 2


# ----------------------------------------------------------------------------------------------------------------- drafters
class HeadDraft:
    """EAGLE-3 head over draft rows W / ids. Target features of committed positions are queued and stepped in one batch."""
    hidden = True

    def __init__(self, head, W, ids):
        self.head, self.W, self.ids = head, W.float(), ids

    def start(self, seq, P, feats, lang=None):
        self.hh, self.hc = self.head.step(feats, torch.tensor([seq[1:P + 1]], device=DEVICE), torch.arange(P, device=DEVICE))
        self.pf, self.pt, self.p0 = [], [], None

    def commit(self, n, feats, seq, a):
        if self.p0 is None:
            self.p0 = n
        self.pf.append(feats)
        self.pt += seq[n + 1: n + 1 + feats.shape[1]]

    def flush(self):
        if self.p0 is None:
            return
        f = torch.cat(self.pf, 1)
        hc = (self.hc[0][:, :, :self.p0], self.hc[1][:, :, :self.p0], self.hc[2][:self.p0])
        self.hh, self.hc = self.head.step(f, torch.tensor([self.pt], device=DEVICE),
                                          torch.arange(self.p0, self.p0 + f.shape[1], device=DEVICE), hc)
        self.pf, self.pt, self.p0 = [], [], None

    def top(self, h):
        p = (self.W @ self.head.norm(h)[0, -1].float()).softmax(-1)
        c, i = p.max(0)
        return int(self.ids[i]), float(c)

    def propose(self, seq, n, thr):
        self.flush()
        hcur, past, out = self.hh[:, -1:], self.hc, []
        for k in range(KMAX):
            d, c = self.top(hcur)
            if c < thr:
                break
            out.append(d)
            if k < KMAX - 1:
                hcur, past = self.head.step(hcur, torch.tensor([[d]], device=DEVICE), torch.tensor([n + k], device=DEVICE), past)
        return out


class NgramDraft:
    """Bigram drafter: static per-language counts (target answers on training prompts) + online counts from this reply."""
    hidden = False

    def __init__(self, tables):
        self.tables, self.static = tables, {}

    def start(self, seq, P, feats, lang=None):
        self.static = self.tables.get(lang, {})
        self.loc = defaultdict(Counter)
        for a, b in zip(seq[:-1], seq[1:]):
            self.loc[a][b] += 1

    def commit(self, n, feats, seq, a):
        for j in range(n + 1, len(seq)):
            self.loc[seq[j - 1]][seq[j]] += 1

    def propose(self, seq, n, thr):
        out, last = [], seq[-1]
        for _ in range(KMAX):
            c = Counter(self.static.get(last, {}))
            c.update(self.loc.get(last, {}))
            if not c:
                break
            d, top = c.most_common(1)[0]
            if top / sum(c.values()) < thr:
                break
            out.append(d)
            last = d
        return out


def crop_to(cache, L):
    """Keep the first L positions (newer transformers only accept a negative count of tokens to drop)."""
    extra = cache.get_seq_length() - L
    if extra > 0:
        cache.crop(-extra)


class LMDraft:
    """Separate small draft model with its own KV cache (holds seq[:L]); rejected drafts are cropped away."""
    hidden = False

    def __init__(self, dm):
        self.dm = dm

    def start(self, seq, P, feats, lang=None):
        self.cache, self.L, self.fed, self.base = DynamicCache(), 0, 0, 0

    def commit(self, n, feats, seq, a):
        if self.base:  # a proposal was made this round
            self.L = self.base + min(a, self.fed)
            crop_to(self.cache, self.L)
            self.base = 0

    def propose(self, seq, n, thr):
        crop_to(self.cache, self.L)
        x, out, fwd = torch.tensor([seq[self.L:]], device=DEVICE), [], 0
        self.base = len(seq)
        while True:
            lo = self.dm(x, past_key_values=self.cache, use_cache=True).logits[0, -1].float().softmax(-1)
            fwd += 1
            c, d = lo.max(0)
            if float(c) < thr:
                break
            out.append(int(d))
            if len(out) == KMAX:
                break
            x = torch.tensor([[out[-1]]], device=DEVICE)
        self.fed = fwd - 1
        self.L = self.base  # committed prefix in cache; drafts beyond it are kept only if accepted (see commit)
        return out


# ------------------------------------------------------------------------------------------------------------- the loop
@torch.no_grad()
def run(model, dr, ids, stop, thr, fallback=True, lang=None):
    """Greedy speculative decoding with gated chains and plain fallback. Returns (response tokens, [(k, a) per round])."""
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True, output_hidden_states=dr.hidden)
    P = ids.shape[1]
    seq = ids[0].tolist() + [int(out.logits[0, -1].argmax())]
    dr.start(seq, P, w.feats_of(out.hidden_states) if dr.hidden else None, lang)
    rounds, cool, fails, back = [], 0, 0, BACK0
    while len(seq) - P < e.NEW_TOKENS and seq[-1] not in stop:
        n = len(seq) - 1
        drafts = [] if cool > 0 else dr.propose(seq, n, thr)
        k = len(drafts)
        out = model(torch.tensor([[seq[n]] + drafts], device=DEVICE), past_key_values=cache, use_cache=True,
                    output_hidden_states=dr.hidden)
        g = out.logits[0].argmax(-1).tolist()
        a = 0
        while a < k and drafts[a] == g[a]:
            a += 1
        new = drafts[:a] + [g[a]]
        if a < k:
            cache.crop(-(k - a))
        seq += new
        dr.commit(n, w.feats_of(out.hidden_states)[:, :a + 1] if dr.hidden else None, seq, a)
        hit = next((j for j, t in enumerate(new) if t in stop), None)
        if hit is not None:
            del seq[len(seq) - len(new) + hit + 1:]
            rounds.append((k, hit))
            break
        rounds.append((k, a))
        if cool > 0:
            cool -= 1
        elif fallback and k > 0:
            if a == 0:
                fails += 1
                if fails >= FAILS:
                    cool, back, fails = back, min(2 * back, BACK_MAX), 0
            else:
                fails, back = 0, BACK0
    return seq[P:][: e.NEW_TOKENS], rounds


@torch.no_grad()
def plain_gaps(model, ids, stop):
    """Untimed plain greedy pass that also records, per generated token, the top-1 minus top-2 logit gap and the 2nd id."""
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True)
    seq, gaps, second = [], [], []
    while True:
        v, i = out.logits[0, -1].float().topk(2)
        seq.append(int(i[0]))
        gaps.append(float(v[0] - v[1]))
        second.append(int(i[1]))
        if len(seq) >= e.NEW_TOKENS or seq[-1] in stop:
            break
        out = model(torch.tensor([[seq[-1]]], device=DEVICE), past_key_values=cache, use_cache=True)
    return seq, gaps, second


def divergence(resp, ref, gaps, second):
    j = next((k for k in range(min(len(resp), len(ref))) if resp[k] != ref[k]), min(len(resp), len(ref)))
    if j >= len(gaps) or j >= len(resp):
        return [j, None, False]
    return [j, gaps[j], resp[j] == second[j]]


# ------------------------------------------------------------------------------------------------------------- setup
def bigram_tables(path):
    t = defaultdict(lambda: defaultdict(Counter))
    if path and os.path.exists(path):
        for r in map(json.loads, open(path, encoding="utf-8")):
            a = r["answer_ids"]
            for x, y in zip(a[:-1], a[1:]):
                t[r["lang"]][x][y] += 1
    return {lang: {k: dict(v) for k, v in d.items()} for lang, d in t.items()}


def load_repaired(tok, model, head, repo):
    pairs = x3.train_texts(TEST_OFFSET, TRAIN_N)
    ids_new = x3.choose_vocabs(tok, pairs, head)["union_frozen"].to(DEVICE)
    v = m.V11(head, ids_new, "lora", lora=True, repo=repo, embed=model.get_input_embeddings())
    sd = torch.load(HEADS, map_location=DEVICE)["lora"]
    assert sd["W"].shape == v.W.shape, (sd["W"].shape, v.W.shape)
    v.W.data.copy_(sd["W"].to(DEVICE))
    v.load_lora(sd["lora"])
    print(f"[{JOB}] repaired head: {len(ids_new)} rows, LoRA merged (max change {x12.merge_lora(v.head):.2e})", flush=True)
    for p in v.head.parameters():
        p.requires_grad_(False)
    return HeadDraft(v.head, v.W.detach(), v.ids)


def time_one(model, dr, ids, stop, thr, fallback, lang):
    w.sync()
    t = time.perf_counter()
    resp, rounds = run(model, dr, ids, stop, thr, fallback, lang)
    w.sync()
    return time.perf_counter() - t, resp, rounds


def evaluate(model, tok, stop, P, drafters, settings, path, tag, gaps=False):
    """settings: {variant: (drafter name, thr, fallback)}. Appends one JSON line per prompt (resumable)."""
    done = set()
    if os.path.exists(path):
        done = {(r["lang"], r["i"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    t0 = time.time()
    for lang, ts in P.items():
        for i, text in enumerate(ts):
            if (lang, i) in done:
                continue
            ids = w.prompt_ids(tok, text)
            w.sync()
            t = time.perf_counter()
            ref = w.plain(model, ids, stop)
            w.sync()
            r = {"lang": lang, "i": i, "time": {"plain": time.perf_counter() - t}, "rounds": {}, "same": {}, "ntok": {}}
            if len(ref) < 8:
                r = {"lang": lang, "i": i, "skipped": True}
            else:
                r["tokens"] = len(ref)
                for v, (dn, thr, fb) in settings.items():
                    dt, resp, rounds = time_one(model, drafters[dn], ids, stop, thr, fb, lang)
                    r["time"][v], r["rounds"][v], r["same"][v], r["ntok"][v] = dt, rounds, resp == ref, len(resp)
                    if gaps and resp != ref:
                        r.setdefault("resp", {})[v] = resp
                if gaps and r.get("resp"):
                    g_ref, g, s = plain_gaps(model, ids, stop)
                    r["div"] = {v: divergence(resp, g_ref, g, s) for v, resp in r.pop("resp").items()}
                    r["ref_stable"] = g_ref == ref
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            if not r.get("skipped"):
                print(f"[{JOB}/{tag}] {lang} {i}: " + ", ".join(
                    f"{v} x{(r['time']['plain'] / r['tokens']) / (r['time'][v] / r['ntok'][v]):.2f}" for v in settings)
                      + f" ({time.time() - t0:.0f}s)", flush=True)


def load_rows(path):
    return [r for r in map(json.loads, open(path, encoding="utf-8")) if not r.get("skipped")]


def choose_thresholds(dev_path):
    rows = load_rows(dev_path)
    best, lines = {}, ["DEV threshold choice (mean over languages of log pooled speedup):"]
    for d in TUNED:
        score = {}
        for thr in THRS:
            v = f"{d}@{thr}"
            ls = [np.log(x12.speed([r for r in rows if r["lang"] == l], v, B=1)[0]) for l in e.LANGS
                  if any(r["lang"] == l for r in rows)]
            score[thr] = float(np.mean(ls))
        best[d] = max(score, key=score.get)
        lines.append(f"   {d:<9} " + "  ".join(f"thr {t}: {np.exp(s):.3f}x" for t, s in score.items()) + f"  -> {best[d]}")
    return best, lines


def analyze(path, best, dev_lines):
    rows = load_rows(path)
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp13 ({JOB}): {e.CONFIGS[0]['name']} fp16 on {gpu}, max chain {KMAX}, greedy, {e.NEW_TOKENS} new tokens.",
         *dev_lines, "",
         "per language: speedup over plain [95% CI] | tokens per target call | mean drafts per round | plain-step share | identical", ""]
    S = {}
    exp12 = {"indic": {"English": 1.44, "Hindi": 1.23, "Bengali": 1.76, "Tamil": 2.06, "Telugu": 1.99, "Marathi": 1.33,
                       "Hinglish": 1.09},
             "world": {"English": 1.36, "Russian": 1.08, "Arabic": 0.93, "Thai": 1.20, "Japanese": 0.91, "Korean": 1.10,
                       "Vietnamese": 0.96}}[JOB]
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        L.append(f"{lang} ({len(rs)} prompts)")
        for v in VARIANTS:
            S[lang, v] = x12.speed(rs, v)
            rd = [x for r in rs for x in r["rounds"][v]]
            L.append(f"   {v:<9} {S[lang, v][0]:.2f}x [{S[lang, v][1]:.2f}, {S[lang, v][2]:.2f}]   tau {np.mean([a + 1 for _, a in rd]):.2f}"
                     f"   drafts {np.mean([k for k, _ in rd]):.2f}   plain {np.mean([k == 0 for k, _ in rd]):.0%}"
                     f"   identical {np.mean([r['same'][v] for r in rs]):.0%}")
    L.append("")
    langs = [l for l in e.LANGS if (l, "lora_ad") in S]
    slow = [l for l in langs if S[l, "lora_ad"][0] < 0.97]
    L.append(f"FLOOR: lora_ad < 0.97x in {slow or 'none'} -> {'PASS' if not slow else 'FAIL'}")
    if JOB == "world":
        fast = [l for l in NON_EN if (l, "lora_ad") in S and S[l, "lora_ad"][1] > 1.0]
        L.append(f"WORLD: lora_ad lower bound > 1.0x in {fast or 'none'} (need 4 of {len(NON_EN)}) -> "
                 f"{'PASS' if len(fast) >= 4 else 'FAIL'}")
    else:
        ind = [l for l in NON_EN if (l, "lora_ad") in S]
        keep = [l for l in ind if S[l, "lora_ad"][0] < 0.97 * S[l, "lora"][0]]
        L.append(f"KEEP: lora_ad < 0.97 x lora in {keep or 'none'} -> {'PASS' if not keep else 'FAIL'}")
        for b, name in (("ngram_ad", "VS NGRAM"), ("q06_ad", "VS 0.6B")):
            win = [l for l in ind if S[l, "lora_ad"][0] > S[l, b][0]]
            L.append(f"{name}: lora_ad faster in {win or 'none'} (need 4 of 5) -> {'PASS' if len(win) >= 4 else 'FAIL'}")
    divs = [d for r in rows for d in r.get("div", {}).values() if d[1] is not None]
    if divs:
        tie = [d for d in divs if d[1] < 0.1 and d[2]]
        L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie (gap < 0.1, our token = target's "
                 f"2nd choice); median gap {np.median([d[1] for d in divs]):.3f} -> {'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
        L.append(f"   plain reference reproducible in the untimed pass: "
                 f"{np.mean([r['ref_stable'] for r in rows if 'ref_stable' in r]):.0%}")
    else:
        L.append("EXACT: every output identical to plain greedy -> PASS")
    rep = [f"{l} {S[l, 'lora'][0]:.2f} vs {exp12[l]:.2f}" for l in langs if abs(S[l, "lora"][0] - exp12[l]) > 0.10]
    L.append(f"REPLICATE: fixed-chain lora differs from exp12 by > 0.10x in {rep or 'none'}")
    text = "\n".join(L)
    print(text)
    with open(path.replace(".jsonl", "_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = e.CONFIGS[0]
    folder = os.path.join(e.RES, f"exp13_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in list(head.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    dtok = AutoTokenizer.from_pretrained(DRAFT_MODEL)
    assert dtok.get_vocab() == tok.get_vocab(), "draft model tokenizer differs from the target's"
    dm = AutoModelForCausalLM.from_pretrained(DRAFT_MODEL, dtype=torch.float16 if DEVICE == "cuda" else torch.float32).to(DEVICE).eval()
    tables = bigram_tables(ANSWERS)
    print(f"[{JOB}] bigram tables: " + ", ".join(f"{l} {len(t)}" for l, t in tables.items()), flush=True)
    drafters = {"base": HeadDraft(head, head.lm_head.weight.detach(), base_ids),
                "lora": load_repaired(tok, model, head, c["head"]),
                "ngram": NgramDraft(tables), "q06": LMDraft(dm)}
    stop = set(x3.end_ids(tok))

    allp = e.prompts(DEV_OFFSET + N_DEV)
    test = {l: ps[:N_TEST] for l, ps in allp.items()}
    dev = {l: ps[DEV_OFFSET: DEV_OFFSET + N_DEV] for l, ps in allp.items()}
    if TRIAL:
        keep = ("English", NON_EN[0])
        test, dev = ({l: v for l, v in d.items() if l in keep} for d in (test, dev))
    print(f"[{JOB}] test prompts {[(l, len(v)) for l, v in test.items()]}, dev {[(l, len(v)) for l, v in dev.items()]}", flush=True)

    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        run(model, d, warm, stop, 0.0, True, "English")

    dev_path = os.path.join(folder, "dev.jsonl")
    evaluate(model, tok, stop, dev, {**drafters}, {f"{d}@{t}": (d.split("_")[0], t, True) for d in TUNED for t in THRS},
             dev_path, "dev")
    best, dev_lines = choose_thresholds(dev_path)
    print("\n".join(dev_lines), flush=True)
    with open(os.path.join(folder, "thresholds.json"), "w") as f:
        json.dump(best, f)

    settings = {"base": ("base", 0.0, False), "lora": ("lora", 0.0, False)}
    settings.update({d: (d.split("_")[0], best[d], True) for d in TUNED})
    path = os.path.join(folder, f"{c['name']}.jsonl")
    evaluate(model, tok, stop, test, drafters, settings, path, "test", gaps=True)
    analyze(path, best, dev_lines)


if __name__ == "__main__":
    main()
