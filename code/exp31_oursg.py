"""Experiment 31: ours + Token Recycling branches in every round ("ours_g"), equal 64-node budget, vs Goose-style.

Why: exp29/exp30 showed the Goose-style tree (PLD spine + the target's own top-k alternatives as branches) beats our
retrieval-only tree on news, world chat and Spec-Bench, while ours wins Indic chat via the corpus. ours_g joins both:
  chains = word-aligned retrieval (20 nodes) + SSSD-style retrieval (20 nodes) + PLD spine (up to 24 tokens);
  spine = the longest of these chains; then 2 TR alternatives (each extended greedily by M to 3 tokens) at each spine
  position, until the merged tree holds 64 nodes; no chain at all -> the TR tree (64 nodes).
Variants: sssd64, goose, ours (exp25, 32 + 32), ours_g (with corpus), ours_g_nc (ours_g without corpus: same stores as
goose, isolates the tree design from the corpus).
Phases: news (XL-Sum, 40), chat (Aya, 40); indic job also Spec-Bench English (10 per category).

Pass/fail rules (fixed 2026-11-22 before the run):
  OURS_G >= GOOSE (news)   ours_g_nc >= 0.98 x goose in >= n-1 of the non-English news languages (no corpus either side).
  OURS_G >= GOOSE (chat)   ours_g >= goose in >= n-1 of the non-English chat languages.
  OURS_G KEEPS INDIC CHAT  ours_g >= 0.98 x ours in >= n-1 of the non-English Indic chat languages.
  SPEC-BENCH               geomean ours_g_nc >= 0.95 x goose.
  FLOOR, EXACT             as before.
Run: SPEC_JOB=indic SPEC_LANGSET=indic SPEC_CONFIG=qwen3-4b SPEC_PREV=<exp17_indic> python -u code/exp31_oursg.py [trial]
"""
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp14_data_perlang_hybrid as x14  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp21_tree as x21  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402
import exp24_fair as x24  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402  (installs run_tree with logit observation)
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
PREV = x18.PREV
VARS = ["sssd64", "goose", "ours", "ours_g", "ours_g_nc"]
BUDGET = 64


def n_nodes(chains):
    return len(x21.build_trie(chains)[0])


class OursG(x25.Union):
    """Retrieval chains + PLD spine, then TR branches along the longest chain, up to BUDGET merged nodes."""

    def __init__(self, parts, adj, budget=BUDGET):
        super().__init__(parts)
        self.adj, self.budget = adj, budget

    def propose_tree(self, seq, n, thr):
        chains = [c for d in self.parts for c in d.propose_tree(seq, n, thr) if c]
        s = x18.pld_match(seq, kmax=x29.SPINE)
        if s:
            chains.append(s)
        if not chains:
            return self.adj.tree(seq[-1], self.budget)
        used = n_nodes(chains)
        if used >= self.budget:
            return chains
        spine = max(chains, key=len)
        prev = [seq[-1]] + spine
        for j in range(len(spine)):
            for t in [x for x in self.adj.row(prev[j]) if x != spine[j]][:2]:
                br = [t]
                while len(br) < 3:
                    r = self.adj.row(br[-1])
                    if not r:
                        break
                    br.append(r[0])
                if used + len(br) > self.budget:
                    return chains
                chains.append(spine[:j] + br)
                used += len(br)
        return chains


def make(rows, vocab, adj):
    return OursG([x25.WARDraft(rows, 20, vocab), x25.SSSDBudget(rows, 20)], adj)


def analyze(paths, head_lines, missing):
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp31 ({JOB}): {CONFIG} fp16 on {gpu}; ours + TR branches every round (ours_g) vs Goose-style; greedy.",
         *head_lines, ""]
    S, R = {}, {}
    pairs = [("ours_g", "goose"), ("ours_g_nc", "goose"), ("ours_g", "ours")]
    for ph, p in paths.items():
        R[ph] = x18.load_merged(p)
        L += [f"PHASE {ph}"] + x18.table(R[ph], VARS, pairs, ph) + [""]
        S[ph] = x18.speeds(R[ph], VARS)

    def s(ph, l, v):
        return S[ph][l, v][0]

    def ne(ph):
        return [l for l in e.LANGS if (l, "ours_g") in S.get(ph, {}) and l != "English" and not l.startswith("SB|")]

    def rule(name, ls, ok, need):
        good = [l for l in ls if ok(l)]
        L.append(f"{name}: {good or 'none'} ({len(good)} of {len(ls)}, need {need}) -> "
                 f"{'PASS' if ls and len(good) >= need else 'FAIL'}")

    if missing:
        L.append(f"PARTIAL: not run {missing}")
    if "news" in S:
        ls = ne("news")
        rule("OURS_G >= GOOSE (news, ours_g_nc >= 0.98 x goose)", ls,
             lambda l: s("news", l, "ours_g_nc") >= 0.98 * s("news", l, "goose"), len(ls) - 1)
    if "chat" in S:
        ls = ne("chat")
        rule("OURS_G >= GOOSE (chat)", ls, lambda l: s("chat", l, "ours_g") >= s("chat", l, "goose"), len(ls) - 1)
        if JOB == "indic":
            rule("OURS_G KEEPS INDIC CHAT (ours_g >= 0.98 x ours)", ls,
                 lambda l: s("chat", l, "ours_g") >= 0.98 * s("chat", l, "ours"), len(ls) - 1)
    if "specbench" in S:
        sb = [l for l in e.LANGS if (l, "goose") in S["specbench"]]
        g = {v: float(np.exp(np.mean([np.log(s("specbench", l, v)) for l in sb]))) for v in VARS}
        L.append(f"SPEC-BENCH: ours_g_nc {g['ours_g_nc']:.3f}x >= 0.95 x goose {g['goose']:.3f}x -> "
                 f"{'PASS' if g['ours_g_nc'] >= 0.95 * g['goose'] else 'FAIL'}")
    fl = [f"{ph} {l} {v}" for ph in S for (l, v), sp in S[ph].items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for rs in R.values() for r in rs for d in r.get("div", {}).values() if d[1] is not None]
    tie = [d for d in divs if d[1] < 0.1 and d[2]]
    L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    for ph in S:
        ls = ne(ph) or [l for l in e.LANGS if (l, "goose") in S[ph]]
        gm = {v: float(np.exp(np.mean([np.log(S[ph][l, v][0]) for l in ls if (l, v) in S[ph]]))) for v in VARS}
        L.append(f"GEOMEAN {ph}: " + ", ".join(f"{v} {g:.3f}x" for v, g in gm.items()))
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(next(iter(paths.values()))), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp31_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    rows = x24.answers(os.path.join(PREV, "target_answers.jsonl"))
    vocab = x25.Vocab()
    adj = x29.Adjacency(model.get_output_embeddings().weight.shape[0])
    drafters = {"sssd64": x25.SSSDBudget(rows, 64), "goose": x29.GooseDraft(adj),
                "ours": x25.Union([x25.WARDraft(rows, 32, vocab), x25.SSSDBudget(rows, 32)]),
                "ours_g": make(rows, vocab, adj), "ours_g_nc": make([], vocab, adj)}
    head_lines = [f"[{JOB}] target {c['target']}; corpus answers per language: {dict(Counter(r['lang'] for r in rows))} "
                  f"(sssd64, ours, ours_g only); one TR matrix shared by goose, ours_g, ours_g_nc; budget {BUDGET}"]
    print("\n".join(head_lines), flush=True)
    langs = list(e.LANGS)
    if TRIAL:
        langs = ["English", x18.NON_EN[0]]
    test = {l: q[:1 if TRIAL else x14.N_TEST] for l, q in e.prompts(40).items() if l in langs}
    news = x18.ood_prompts(tok, langs, x18.N_OOD)
    sb = {}
    if JOB == "indic":
        try:
            sb = x29.specbench(1 if TRIAL else 10)
        except Exception as ex:  # noqa: BLE001
            print("Spec-Bench download failed:", ex, flush=True)
    e.LANGS = {k: None for k in list(news) + list(test) + list(sb)}
    print(f"[{JOB}] news {list(news)}, chat {list(test)}, spec-bench {list(sb)} ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")
    for d in drafters.values():
        for part in getattr(d, "parts", [d]):
            if hasattr(part, "last"):
                part.last = None

    def sets(lang):
        return {v: (v, 0.0, False) for v in VARS}

    paths, missing = {}, []
    for ph, P in [("news", news), ("chat", test), ("specbench", sb)]:
        if not P:
            continue
        paths[ph] = os.path.join(folder, f"{ph}.jsonl")
        x18.run_phase(model, tok, stop, P, drafters, sets, paths[ph], ph, missing)
    analyze({k: p for k, p in paths.items() if os.path.exists(p)}, head_lines, missing)


if __name__ == "__main__":
    main()
