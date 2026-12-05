"""Experiment 35: component ablation of ours_g (exp31) on Qwen3-4B, corpus setting, greedy, each variant its own TR matrix.

Variants (all 64 nodes unless named):
  ours_g     full: WAR 20 + SSSD-style 20 + PLD spine (<= 24) + 2 TR alternatives of length 3 per spine node.
  no_war     without word-aligned retrieval (SSSD-style 20 only).
  no_sssd    without the SSSD-style n-gram store (WAR 20 only).
  no_spine   without the PLD spine (spine = longest retrieval chain).
  no_branch  without TR branches (retrieval + PLD chains only; empty round -> no draft).
  b32, b128  total budget 32 (WAR 10 + SSSD 10) / 128 (WAR 40 + SSSD 40).
Phases: news (XL-Sum 40) and chat (Aya 40, corpus = exp17 target answers); indic and world jobs.

Pass/fail rules (fixed 2026-11-22 before the run). Cells = (job, phase) geomeans over non-English languages (4 cells).
  PART HELPS (war, sssd, spine, branch, each)  ours_g >= 1.02 x no_<part> in >= 1 cell and >= 0.98 x in all 4 cells.
  BUDGET 64                                     ours_g >= 0.98 x b32 and >= 0.98 x b128 in all 4 cells.
  FLOOR, EXACT                                  as before.
Run: SPEC_JOB=indic SPEC_LANGSET=indic SPEC_CONFIG=qwen3-4b SPEC_PREV=<exp17_indic> python -u code/exp35_ablate.py [trial]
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
import exp23_fertility_tree as x23  # noqa: E402
import exp24_fair as x24  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp31_oursg as x31  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

DEVICE = e.DEVICE
JOB = x13.JOB
TRIAL = x18.TRIAL
CONFIG = x18.CONFIG
VARS = ["ours_g", "no_war", "no_sssd", "no_spine", "no_branch", "b32", "b128"]
PARTS = ["war", "sssd", "spine", "branch"]


class OursGAbl(x31.OursG):
    """exp31 OursG with switches for the PLD spine and the TR branches."""

    def __init__(self, parts, adj, budget, spine=True, branch=True):
        super().__init__(parts, adj, budget)
        self.use_spine, self.use_branch = spine, branch

    def propose_tree(self, seq, n, thr):
        chains = [c for d in self.parts for c in d.propose_tree(seq, n, thr) if c]
        room = self.budget - (x31.n_nodes(chains) if chains else 0)
        if self.use_spine and room > 0:   # spine capped by the budget left (= 24 at 64/128 nodes, as exp31)
            s = x18.pld_match(seq, kmax=min(x29.SPINE, room))
            if s:
                chains.append(s)
        if not chains:
            return self.adj.tree(seq[-1], self.budget) if self.use_branch else []
        used = x31.n_nodes(chains)
        if used >= self.budget or not self.use_branch:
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


def make_all(rows, V):
    vocab = x25.Vocab()
    A = lambda: x29.Adjacency(V)  # noqa: E731
    war = lambda k: x25.WARDraft(rows, k, vocab)  # noqa: E731
    sssd = lambda k: x25.SSSDBudget(rows, k)  # noqa: E731
    return {"ours_g": OursGAbl([war(20), sssd(20)], A(), 64),
            "no_war": OursGAbl([sssd(20)], A(), 64),
            "no_sssd": OursGAbl([war(20)], A(), 64),
            "no_spine": OursGAbl([war(20), sssd(20)], A(), 64, spine=False),
            "no_branch": OursGAbl([war(20), sssd(20)], A(), 64, branch=False),
            "b32": OursGAbl([war(10), sssd(10)], A(), 32),
            "b128": OursGAbl([war(40), sssd(40)], A(), 128)}


def analyze(paths, head_lines, missing):
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    L = [f"Exp35 ({JOB}): {CONFIG} fp16 on {gpu}; ours_g component ablation, own TR matrix per variant; greedy.",
         *head_lines, ""]
    S, R = {}, {}
    pairs = [("ours_g", v) for v in VARS[1:]]
    for ph, p in paths.items():
        R[ph] = x18.load_merged(p)
        L += [f"PHASE {ph}"] + x18.table(R[ph], VARS, pairs, ph) + [""]
        S[ph] = x18.speeds(R[ph], VARS)
    if missing:
        L.append(f"PARTIAL: not run {missing}")
    for ph in S:
        ls = [l for l in e.LANGS if (l, "ours_g") in S[ph] and l != "English"]
        g = {v: float(np.exp(np.mean([np.log(S[ph][l, v][0]) for l in ls]))) for v in VARS}
        L.append(f"GEOMEAN {ph}: " + ", ".join(f"{v} {x:.3f}x" for v, x in g.items()))
        L.append(f"RATIO {ph}: " + ", ".join(f"ours_g/{v} {g['ours_g'] / g[v]:.3f}" for v in VARS[1:]))
    fl = [f"{ph} {l} {v}" for ph in S for (l, v), sp in S[ph].items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for rs in R.values() for r in rs for d in r.get("div", {}).values() if d[1] is not None]
    tie = [d for d in divs if d[1] < 0.1 and d[2]]
    L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    L.append("(PART HELPS and BUDGET 64 are decided over both jobs: python code/exp35_ablate.py rules <indic.txt> <world.txt>)")
    text = "\n".join(L)
    print(text)
    with open(os.path.join(os.path.dirname(next(iter(paths.values()))), f"{CONFIG}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def rules(files):
    """Cross-job rules from the RATIO lines of the two analysis files."""
    cells = {}
    for f in files:
        job = "indic" if "indic" in f else "world"
        for line in open(f, encoding="utf-8"):
            if line.startswith("RATIO "):
                ph = line.split()[1].rstrip(":")
                cells[job, ph] = {kv.split()[0].split("/")[1]: float(kv.split()[1]) for kv in line.split(": ", 1)[1].split(", ")}
    out = []
    for part in PARTS:
        r = [c[f"no_{part}"] for c in cells.values()]
        ok = any(x >= 1.02 for x in r) and all(x >= 0.98 for x in r)
        out.append(f"PART HELPS ({part}): ratios {[round(x, 3) for x in r]} -> {'PASS' if ok else 'FAIL'}")
    r = [min(c["b32"], c["b128"]) for c in cells.values()]
    out.append(f"BUDGET 64: min(ours_g/b32, ours_g/b128) per cell {[round(x, 3) for x in r]} -> "
               f"{'PASS' if all(x >= 0.98 for x in r) else 'FAIL'}")
    print("\n".join(out))


def main():
    c = next(x for x in e.CONFIGS if x["name"] == CONFIG)
    folder = os.path.join(e.RES, f"exp35_{JOB}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = e.load_target(c)
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    rows = x24.answers(os.path.join(x18.PREV, "target_answers.jsonl"))
    drafters = make_all(rows, model.get_output_embeddings().weight.shape[0])
    head_lines = [f"[{JOB}] target {c['target']}; corpus answers per language: {dict(Counter(r['lang'] for r in rows))}; "
                  f"variants {VARS}"]
    print("\n".join(head_lines), flush=True)
    langs = list(e.LANGS) if not TRIAL else ["English", x18.NON_EN[0]]
    test = {l: q[:1 if TRIAL else x14.N_TEST] for l, q in e.prompts(40).items() if l in langs}
    news = x18.ood_prompts(tok, langs, x18.N_OOD)
    e.LANGS = {k: None for k in list(news) + list(test)}
    print(f"[{JOB}] news {list(news)}, chat {list(test)} ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    w.plain(model, warm, stop)
    for d in drafters.values():
        x13.run(model, d, warm, stop, 0.0, False, "English")
    for d in drafters.values():
        for part in getattr(d, "parts", [d]):
            if hasattr(part, "last"):
                part.last = None
    sets = lambda lang: {v: (v, 0.0, False) for v in VARS}  # noqa: E731
    paths, missing = {}, []
    for ph, P in [("news", news), ("chat", test)]:
        paths[ph] = os.path.join(folder, f"{ph}.jsonl")
        x18.run_phase(model, tok, stop, P, drafters, sets, paths[ph], ph, missing)
    analyze({k: p for k, p in paths.items() if os.path.exists(p)}, head_lines, missing)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rules":
        rules(sys.argv[2:])
    else:
        main()
