"""Experiment 4: script-routed draft heads, real speculative decoding with wall-clock timing, 100 prompts per language.

Target Qwen3-1.7B (fp16, T4) with the public AngelSlim EAGLE-3 head. Unlike exp1-3 (replay), this runs the real loop:
the head drafts a chain of DEPTH tokens with its own KV cache, the target verifies them in one forward pass with its KV
cache, the longest matching prefix plus the target's own next token is kept, and both caches are cropped. Greedy, so the
output must equal plain greedy decoding (checked per prompt).

Draft heads (EAGLE-3 body always the published one, frozen):
  base      published 32k output layer
  frozen    exp3b: published 32k rows unchanged + 716 new Indic rows trained          (keeps English)
  routed    per round, if the recent text (last 24 tokens) has at least as many Indic-script characters as Latin
            letters, use the exp3 head (union vocabulary, all rows retrained: best on Indic); otherwise use `frozen`
Plain greedy decoding with the same manual KV-cache loop is the timing baseline.

Training data as exp3 (Aya answers, distillation), excluding the first 100 prompts per language, which are the test set.

Rule fixed before running (Indic = Hindi, Bengali, Tamil, Telugu, Marathi):
  routed PASSES if (1) tau rises by >= 0.25 over base in all 5 Indic languages, (2) English tau is within 2% of base, and
  (3) wall-clock speedup over plain decoding is >= 1.1x in at least 4 of the 5 Indic languages.
Reported with 95% bootstrap intervals over prompts. Exactness: share of prompts whose output equals plain greedy.

Run:  python -u exp4_routed_wallclock.py [trial]
"""
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp3_train_draft_head as x  # noqa: E402

DEVICE, DEPTH = e.DEVICE, e.DEPTH
INDIC = [l for l in e.LANGS if l not in ("English", "Hinglish")]  # target languages (the Indic five by default)
VARIANTS = ["base", "frozen", "routed"]
N_TEST = int(os.environ.get("SPEC_N", 100))              # test prompts per language (training never uses these)
EVAL_N = int(os.environ.get("SPEC_EVAL_N", N_TEST))      # evaluate only the first EVAL_N of them (a later run can continue)
CONFIG = os.environ.get("SPEC_CONFIG", "qwen3-1.7b")      # a name from exp1 CONFIGS
EXP = os.environ.get("SPEC_EXP", "exp4")                  # results folder
INDIC_RANGE = (0x0900, 0x0DFF)  # Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def is_indic_text(s):
    if e.LANGSET == "world":  # any letter beyond basic Latin / Latin-1 / Latin Extended-A,B counts as the target script
        nl = sum(ch.isalpha() and ord(ch) > 0x024F for ch in s)
        lat = sum(ch.isascii() and ch.isalpha() for ch in s)
        return nl > 0 and nl >= lat
    ind = sum(INDIC_RANGE[0] <= ord(ch) <= INDIC_RANGE[1] for ch in s)
    lat = sum(ch.isascii() and ch.isalpha() for ch in s)
    return ind > 0 and ind >= lat


def feats_of(hs):
    L = len(hs) - 1
    return torch.cat([hs[2], hs[L // 2], hs[L - 3]], -1).float()


def prompt_ids(tok, text):
    msgs = [{"role": "system", "content": e.SYSTEM}, {"role": "user", "content": text}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    return ids.to(DEVICE)


@torch.no_grad()
def plain(model, ids, stop):
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True)
    seq = ids[0].tolist() + [int(out.logits[0, -1].argmax())]
    P = ids.shape[1]
    while len(seq) - P < e.NEW_TOKENS and seq[-1] not in stop:
        out = model(torch.tensor([[seq[-1]]], device=DEVICE), past_key_values=cache, use_cache=True)
        seq.append(int(out.logits[0, -1].argmax()))
    return seq[P:]


@torch.no_grad()
def speculative(tok, model, head, pick, ids, stop):
    """pick(seq, hcur) -> draft token id. Returns (response tokens, accepted counts per round)."""
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True, output_hidden_states=True)
    P = ids.shape[1]
    seq = ids[0].tolist() + [int(out.logits[0, -1].argmax())]
    hh, hc = head.step(feats_of(out.hidden_states), torch.tensor([seq[1:P + 1]], device=DEVICE),
                       torch.arange(P, device=DEVICE))
    rounds = []
    while len(seq) - P < e.NEW_TOKENS and seq[-1] not in stop:
        n = len(seq) - 1  # position of the newest token, not yet seen by the target
        hcur, past, drafts = hh[:, -1:], hc, []
        for k in range(DEPTH):
            d = pick(seq, hcur)
            drafts.append(d)
            if k < DEPTH - 1:
                hcur, past = head.step(hcur, torch.tensor([[d]], device=DEVICE), torch.tensor([n + k], device=DEVICE), past)
        out = model(torch.tensor([[seq[n]] + drafts], device=DEVICE), past_key_values=cache, use_cache=True,
                    output_hidden_states=True)
        g = out.logits[0].argmax(-1).tolist()  # g[i] is the target's token for position n+i+1
        a = 0
        while a < DEPTH and drafts[a] == g[a]:
            a += 1
        new = drafts[:a] + [g[a]]
        if a < DEPTH:
            cache.crop(-(DEPTH - a))  # drop the rejected drafts (keeps positions 0..n+a)
        seq += new
        hit = next((k for k, t in enumerate(new) if t in stop), None)
        if hit is not None:  # end of reply inside this round: keep it, drop anything after it, stop
            del seq[len(seq) - len(new) + hit + 1:]
            rounds.append(hit)
            break
        rounds.append(a)
        hc = (hc[0][:, :, :n], hc[1][:, :, :n], hc[2][:n])
        hh, hc = head.step(feats_of(out.hidden_states)[:, : a + 1], torch.tensor([seq[n + 1: n + a + 2]], device=DEVICE),
                           torch.arange(n, n + a + 1, device=DEVICE), hc)
    resp = seq[P:]
    if len(resp) > e.NEW_TOKENS:
        resp = resp[: e.NEW_TOKENS]
    return resp, rounds


def boot(vals, n=1000):
    v = np.asarray(vals, float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(0)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_ratio(num, den, n=1000):
    a, b = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(0)
    r = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        r.append(a[i].sum() / b[i].sum())
    return float(a.sum() / b.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def analyze(path):
    rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if not r.get("skipped")]
    lines = [f"{EXP}: real speculative decoding, {CONFIG} on " + (torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU")
             + f", chain depth {DEPTH}, greedy, {e.NEW_TOKENS} new tokens. Mean [95% bootstrap interval] over prompts.",
             "tau = tokens per target call; speedup = plain decoding time / speculative time (same prompts).", ""]
    tau, spd = {}, {}
    for lang in e.LANGS:
        rs = [r for r in rows if r["lang"] == lang]
        if not rs:
            continue
        lines.append(f"{lang} ({len(rs)} prompts; output identical to plain greedy: "
                     + ", ".join(f"{v} {100 * np.mean([r['same'][v] for r in rs]):.0f}%" for v in VARIANTS) + ")")
        for v in VARIANTS:
            t = boot([np.mean([a + 1 for a in r["rounds"][v]]) for r in rs])
            s = boot_ratio([r["time"]["plain"] for r in rs], [r["time"][v] for r in rs])
            tau[lang, v], spd[lang, v] = t[0], s[0]
            extra = f"   routed to retrained head in {100 * np.mean([r['routed_share'] for r in rs]):.0f}% of rounds" if v == "routed" else ""
            lines.append(f"   {v:<8} tau {t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]   speedup {s[0]:.2f}x [{s[1]:.2f}, {s[2]:.2f}]{extra}")
    lines.append("")
    if ("English", "base") in tau:
        g = [l for l in INDIC if (l, "routed") in tau and tau[l, "routed"] - tau[l, "base"] >= 0.25]
        en = tau["English", "routed"] / tau["English", "base"] - 1
        fast = [l for l in INDIC if (l, "routed") in spd and spd[l, "routed"] >= 1.1]
        k = len(INDIC)
        ok = len(g) == k and abs(en) <= 0.02 and len(fast) >= k - 1
        lines.append(f"routed: tau +0.25 in {g or 'none'} (need all {k}); English change {100 * en:+.1f}% (need within 2%); "
                     f"speedup >= 1.1x in {fast or 'none'} (need {k - 1} of {k}) -> {'PASS' if ok else 'FAIL'}")
    text = "\n".join(lines)
    print(text)
    with open(path.replace(".jsonl", "_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    global N_TEST
    trial = len(sys.argv) > 1 and sys.argv[1] == "trial"
    if trial:
        N_TEST, e.NEW_TOKENS, x.TRAIN_PER_LANG, x.MAX_LEN = 1, 24, 1, 96
    e.N_PROMPTS = N_TEST
    folder = os.path.join(e.RES, EXP + "_trial" if trial else EXP, CONFIG)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{CONFIG}.jsonl")
    c = next(k for k in e.CONFIGS if k["name"] == CONFIG)
    t0 = time.time()
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    for p in head.parameters():
        p.requires_grad_(False)
    data = x.train_texts(N_TEST, x.TRAIN_PER_LANG)
    print("training documents per language:", {k: len(v) for k, v in data.items()}, f"({time.time() - t0:.0f}s)", flush=True)
    vocabs = x.choose_vocabs(tok, data, head)
    vocabs = {k: vocabs[k] for k in ("union48k", "union_frozen")}
    heads = x.train(tok, model, head, data, vocabs, folder)
    base_ids = torch.arange(head.lm_head.weight.shape[0], device=DEVICE) + head.d2t
    dr = {"base": x.Drafter(head, head.lm_head.weight.detach(), base_ids),
          "frozen": x.Drafter(head, *heads["union_frozen"]), "indic": x.Drafter(head, *heads["union48k"])}
    stop = set(x.end_ids(tok))
    route = {"n": 0, "indic": 0, "last_len": -1, "use": False, "P": 0, "prompt_indic": False}

    def pick_routed(seq, h):
        if len(seq) != route["last_len"]:  # first draft of a new round: decide once per round
            resp = seq[route["P"]:]
            # the reply's own recent text once it has 8+ tokens, else the user's message (the chat template is English)
            use = is_indic_text(tok.decode(resp[-24:], skip_special_tokens=True)) if len(resp) >= 8 else route["prompt_indic"]
            route["last_len"], route["use"] = len(seq), use
            route["n"] += 1
            route["indic"] += route["use"]
        return (dr["indic"] if route["use"] else dr["frozen"])(h)

    picks = {"base": lambda s, h: dr["base"](h), "frozen": lambda s, h: dr["frozen"](h), "routed": pick_routed}
    P = e.prompts(N_TEST)
    if trial:
        P = {k: v for k, v in P.items() if k in ("English", "Tamil")}
    w = prompt_ids(tok, "Hello")  # warm-up so the first timed prompt does not pay CUDA start-up
    plain(model, w, stop)
    speculative(tok, model, head, picks["base"], w, stop)
    done = set()
    if os.path.exists(path):
        done = {(r["lang"], r["i"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    for lang, ts in P.items():
        for i, text in enumerate(ts):
            if (lang, i) in done or i >= EVAL_N:
                continue
            ids = prompt_ids(tok, text)
            sync()
            t = time.perf_counter()
            ref = plain(model, ids, stop)
            sync()
            r = {"lang": lang, "i": i, "time": {"plain": time.perf_counter() - t}, "rounds": {}, "same": {}}
            if len(ref) < 8:
                r = {"lang": lang, "i": i, "skipped": True}
            else:
                for v in VARIANTS:
                    route.update(n=0, indic=0, last_len=-1, P=ids.shape[1], prompt_indic=is_indic_text(text))
                    sync()
                    t = time.perf_counter()
                    resp, rounds = speculative(tok, model, head, picks[v], ids, stop)
                    sync()
                    r["time"][v] = time.perf_counter() - t
                    r["rounds"][v] = rounds
                    r["same"][v] = resp == ref
                    if v == "routed":
                        r["routed_share"] = route["indic"] / max(1, route["n"])
                r["tokens"] = len(ref)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            if not r.get("skipped"):
                print(f"{lang} {i}: " + ", ".join(f"{v} tau {np.mean([a + 1 for a in r['rounds'][v]]):.2f} "
                                                  f"x{r['time']['plain'] / r['time'][v]:.2f}" for v in VARIANTS)
                      + f", routed {100 * r['routed_share']:.0f}%, same {sum(r['same'].values())}/3"
                      + f" ({time.time() - t0:.0f}s)", flush=True)
    analyze(path)


if __name__ == "__main__":
    main()
