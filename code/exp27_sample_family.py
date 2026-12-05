"""Experiment 27: (a) temperature sampling and (b) a second model family (account kaggle-user).

MODE=sample  Qwen3-4B, Qwen3's recommended non-thinking sampling (temperature 0.7, top-p 0.8, top-k 20). Drafts are
             deterministic token chains/trees (point masses), so exact speculative sampling reduces to: at every tree
             node draw the target's token from the target distribution given the true prefix, and continue down the tree
             while the drawn token is a child (one fresh draw per position; draws at nodes off the taken path are
             ignored). Every emitted token is then distributed exactly as in ancestral sampling (Leviathan et al. 2023;
             Chen et al. 2023, min(1, p/q) with q a point mass; tree form as in SpecInfer, Miao et al. 2024). The unit
             test checks the output distribution statistically against plain sampling.
             Variants: pld (as a one-chain tree), sssd64, ours (= exp25 war + sssd), corpus = exp17 target answers.
             Phases: news (30 XL-Sum) and chat (30 Aya) per language; indic and world jobs.
MODE=llama   Llama-3.2-3B-Instruct (unsloth mirror of the Meta model), greedy, a different tokenizer (Llama-3 byte-level
             BPE; Telugu ~13.6 tokens per word vs Qwen3 ~11.5, Hindi ~2.6 vs ~4.6). No published EAGLE-3 head and no
             corpus: training-free retrieval only (pld, sssd64, ours over prompt + reply + previous replies).
             Phases as exp26: news (30) and English -> X translation (20); jobs indic (English + 10 Indic) and world.

Pass/fail rules (fixed 2026-11-21 before any exp27 run). NE = non-English languages.
 sample:
  SAMPLED FLOOR           pld, sssd64, ours >= 0.97x plain sampling in every language and phase.
  OURS >= EQUAL BUDGET    chat: ours >= sssd64 in all but one NE language.
  OURS KEEPS NEWS         news: ours >= 0.98 x sssd64 in all but one NE language.
  SAMPLING KEEPS GAIN     geomean NE speedup of ours (chat) >= 1.3x.
 llama:
  COPY REFUND (news)      Spearman(output tokens per word, PLD speedup) >= 0.6 over space-delimited languages (both jobs,
                          computed by code/analysis_exp26.py --llama).
  OURS >= EQUAL BUDGET    news: ours >= sssd64 in all but two NE languages.
  FLOOR, EXACT            as before.

Run:  SPEC_MODE=sample|llama SPEC_JOB=indic|world SPEC_LANGSET=... [SPEC_PREV=<exp17 folder>] python -u code/exp27_sample_family.py [trial]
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
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402
import exp24_fair as x24  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp26_sweep as x26  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
MODE = os.environ.get("SPEC_MODE", "sample")
PREV = x18.PREV
TEMP, TOP_P, TOP_K = 0.7, 0.8, 20
N_PH = 1 if TRIAL else int(os.environ.get("SPEC_N_PHASE", 30))
LLAMA = {"name": "llama3.2-3b", "target": "unsloth/Llama-3.2-3B-Instruct", "head": None, "quant": None}
VARS = ["pld", "sssd64", "ours"]
late = x18.late


# ------------------------------------------------------------------------------------------------------------ sampling
def probs_of(logits):
    """Rows of logits -> filtered sampling distributions (temperature, top-k, top-p), float32."""
    z = logits.float() / TEMP
    k = min(TOP_K, z.shape[-1])
    kth = z.topk(k, -1).values[..., -1:]
    z = z.masked_fill(z < kth, float("-inf"))
    p = z.softmax(-1)
    sp, si = p.sort(-1, descending=True)
    cum = sp.cumsum(-1)
    drop = (cum - sp) > TOP_P                # keep the smallest prefix whose mass reaches top-p (always >= 1 token)
    sp = sp.masked_fill(drop, 0.0)
    p = torch.zeros_like(p).scatter(-1, si, sp)
    return p / p.sum(-1, keepdim=True)


def draw(logits, gen):
    p = probs_of(logits)
    return torch.multinomial(p.cpu() if gen.device.type == "cpu" else p, 1, generator=gen).squeeze(-1).tolist()


@torch.no_grad()
def plain_s(model, ids, stop, gen):
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True)
    seq = ids[0].tolist() + draw(out.logits[0, -1:], gen)
    P = ids.shape[1]
    while len(seq) - P < e.NEW_TOKENS and seq[-1] not in stop:
        out = model(torch.tensor([[seq[-1]]], device=DEVICE), past_key_values=cache, use_cache=True)
        seq += draw(out.logits[0, -1:], gen)
    return seq[P:]


@torch.no_grad()
def run_tree_s(model, dr, ids, stop, gen, lang=None):
    """x21.run_tree with the target's token at each query position DRAWN (one fresh draw per position) instead of argmax."""
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True, output_hidden_states=getattr(dr, "hidden", False))
    P = ids.shape[1]
    seq = ids[0].tolist() + draw(out.logits[0, -1:], gen)
    dr.start(seq, P, None, lang)
    rounds, dtype = [], next(model.parameters()).dtype
    while len(seq) - P < e.NEW_TOKENS and seq[-1] not in stop:
        n = len(seq) - 1
        chains = [c for c in dr.propose_tree(seq, n, 0.0) if c]
        toks, par, kids = x21.build_trie(chains)
        past = cache.get_seq_length()
        if toks:
            mask, pos = x21.tree_inputs(toks, par, past, dtype)
            out = model(torch.tensor([[seq[n]] + toks], device=DEVICE), past_key_values=cache, use_cache=True,
                        attention_mask=mask, position_ids=pos)
        else:
            out = model(torch.tensor([[seq[n]]], device=DEVICE), past_key_values=cache, use_cache=True)
        g = draw(out.logits[0], gen)
        cur, rows, new = -1, [0], []
        while True:
            t = g[cur + 1]
            nxt = kids[cur].get(t) if toks else None
            new.append(t)
            if nxt is None:
                break
            cur = nxt
            rows.append(cur + 1)
        a = len(new) - 1
        x21.keep_positions(cache, past, rows)
        seq += new
        dr.commit_tree(n, None, seq, a, [toks[r - 1] for r in rows[1:]])
        hit = next((j for j, t in enumerate(new) if t in stop), None)
        if hit is not None:
            del seq[len(seq) - len(new) + hit + 1:]
            rounds.append((len(toks), hit))
            break
        rounds.append((len(toks), a))
    return seq[P:][: e.NEW_TOKENS], rounds


class PLDTree:
    """Prompt lookup as a one-chain tree drafter (so sampling uses the same verification code for every variant)."""
    hidden = False
    tree = True

    def start(self, seq, P, feats, lang=None):
        pass

    def propose_tree(self, seq, n, thr):
        return [x18.pld_match(seq)]

    def commit_tree(self, n, feats, seq, a, path):
        pass


def gen_for(seed):
    g = torch.Generator(device=DEVICE if DEVICE == "cuda" else "cpu")
    g.manual_seed(seed)
    return g


def evaluate_s(model, tok, stop, P, drafters, path, tag):
    done = set()
    if os.path.exists(path):
        done = {(r["lang"], r["i"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    t0 = time.time()
    for li, (lang, ts) in enumerate(P.items()):
        for i, text in enumerate(ts):
            if (lang, i) in done:
                continue
            if late():
                return
            ids = w.prompt_ids(tok, text)
            seed = 1000 * li + i
            w.sync()
            t = time.perf_counter()
            ref = plain_s(model, ids, stop, gen_for(seed))
            w.sync()
            r = {"lang": lang, "i": i, "time": {"plain": time.perf_counter() - t}, "rounds": {}, "same": {}, "ntok": {},
                 "tokens": len(ref), "words": len(tok.decode(ref, skip_special_tokens=True).split())}
            if len(ref) < 8:
                r = {"lang": lang, "i": i, "skipped": True}
            else:
                for v, dr in drafters.items():
                    w.sync()
                    t = time.perf_counter()
                    resp, rounds = run_tree_s(model, dr, ids, stop, gen_for(seed), lang)
                    w.sync()
                    r["time"][v], r["rounds"][v], r["ntok"][v], r["same"][v] = time.perf_counter() - t, rounds, len(resp), resp == ref
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            if not r.get("skipped"):
                print(f"[{JOB}/{tag}] {lang} {i}: " + ", ".join(
                    f"{v} x{(r['time']['plain'] / r['tokens']) / (r['time'][v] / r['ntok'][v]):.2f}" for v in drafters)
                      + f" ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------------------ analysis
def analyze(paths, head_lines):
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp27 {MODE} ({JOB}): {CFG['name']} fp16 on {gpu}; variants {VARS}; "
         + (f"sampling T={TEMP}, top-p {TOP_P}, top-k {TOP_K}" if MODE == "sample" else "greedy") + f", {e.NEW_TOKENS} new tokens.",
         *head_lines, ""]
    S = {}
    for tag, p in paths.items():
        rows = x18.load_merged(p)
        L += [f"PHASE {tag}"] + x18.table(rows, VARS, [("ours", "sssd64"), ("ours", "pld")], tag) + [""]
        S[tag] = x18.speeds(rows, VARS)
    ne = lambda tag: [l for l in e.LANGS if l != "English" and (l, "ours") in S.get(tag, {})]  # noqa: E731

    def rule(name, langs, ok, slack=1):
        good = [l for l in langs if ok(l)]
        need = len(langs) - slack
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(langs)}, need {need}) -> "
                 f"{'PASS' if langs and len(good) >= need else 'FAIL'}")

    fl = [f"{tag} {l} {v}" for tag, St in S.items() for (l, v), sp in St.items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    if MODE == "sample":
        B, A = S.get("chat", {}), S.get("news", {})
        rule("OURS >= EQUAL BUDGET (chat)", ne("chat"), lambda l: B[l, "ours"][0] >= B[l, "sssd64"][0])
        rule("OURS KEEPS NEWS (news)", ne("news"), lambda l: A[l, "ours"][0] >= 0.98 * A[l, "sssd64"][0])
        gm = float(np.exp(np.mean([np.log(B[l, "ours"][0]) for l in ne("chat")]))) if ne("chat") else 0.0
        L.append(f"SAMPLING KEEPS GAIN (geomean NE chat ours {gm:.3f}x >= 1.3x) -> {'PASS' if gm >= 1.3 else 'FAIL'}")
    else:
        A = S.get("news", {})
        rule("OURS >= EQUAL BUDGET (news)", ne("news"), lambda l: A[l, "ours"][0] >= A[l, "sssd64"][0], slack=2)
        divs = [d for p in paths.values() for r in x18.load_merged(p) for d in r.get("div", {}).values() if d[1] is not None]
        if divs:
            tie = [d for d in divs if d[1] < 0.1 and d[2]]
            L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
                     f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
        else:
            L.append("EXACT: every output identical to plain greedy -> PASS")
    for tag, St in S.items():
        gm = {v: float(np.exp(np.mean([np.log(St[l, v][0]) for l in e.LANGS if l != "English" and (l, v) in St]))) for v in VARS}
        L.append(f"GEOMEAN {tag} over NE languages: " + ", ".join(f"{v} {g:.3f}x" for v, g in gm.items()))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(next(iter(paths.values()))), f"{CFG['name']}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


CFG = LLAMA if MODE == "llama" else next(x for x in e.CONFIGS if x["name"] == "qwen3-4b")


def main():
    folder = os.path.join(e.RES, f"exp27_{MODE}_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(CFG)
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    rows = x24.answers(os.path.join(PREV, "target_answers.jsonl")) if MODE == "sample" else []
    vocab = x25.Vocab()
    drafters = {"pld": PLDTree() if MODE == "sample" else x18.PLDDraft(), "sssd64": x25.SSSDBudget(rows, 64),
                "ours": x25.Union([x25.WARDraft(rows, 32, vocab), x25.SSSDBudget(rows, 32)])}
    head_lines = [f"[{JOB}] target {CFG['target']}; corpus answers: {len(rows)}; word starts {len(x25.WS)}"]
    print("\n".join(head_lines), flush=True)
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")
    for d in drafters.values():
        for part in getattr(d, "parts", [d]):
            if hasattr(part, "last"):
                part.last = None
    if MODE == "sample":
        langs = list(e.LANGS) if not TRIAL else ["English", x18.NON_EN[0]]
        chat = {l: q[:N_PH] for l, q in e.prompts(40).items() if l in langs}
        news = x18.ood_prompts(tok, langs, N_PH)
        paths = {"news": os.path.join(folder, "news.jsonl"), "chat": os.path.join(folder, "chat.jsonl")}
        print(f"[{JOB}] sampling: news {list(news)}, chat {list(chat)} ({time.time() - t0:.0f}s)", flush=True)
        evaluate_s(model, tok, stop, news, drafters, paths["news"], "news")
        evaluate_s(model, tok, stop, chat, drafters, paths["chat"], "chat")
    else:
        langs = ["English"] + (x26.INDIC if JOB == "indic" else x26.WORLD)
        if TRIAL:
            langs = ["English", langs[1]]
        news = x18.ood_prompts(tok, langs, N_PH)
        trans = x26.translation_prompts(tok, [l for l in langs if l != "English"], 1 if TRIAL else 20)
        e.LANGS = {k: None for k in list(news) + list(trans)}
        sets = lambda lang: {v: (v, 0.0, False) for v in VARS}  # noqa: E731
        paths, missing = {"news": os.path.join(folder, "news.jsonl"), "translation": os.path.join(folder, "translation.jsonl")}, []
        x18.run_phase(model, tok, stop, news, drafters, sets, paths["news"], "news", missing)
        x18.run_phase(model, tok, stop, trans, drafters, sets, paths["translation"], "tr", missing)
    analyze({k: p for k, p in paths.items() if os.path.exists(p)}, head_lines)


if __name__ == "__main__":
    main()
