"""Experiment 45: TR-heavier 2-gram rounds, a 128-node budget on Qwen3-1.7B, and a drafting-time breakdown.

Fixed in advance 2026-11-27 in the experiment log (before any run).
Variants (exp39 harness, same data and phases as exp43/exp44):
  tr        Token Recycling (reference)
  L4cap     CopyRecycle-Cap (exp44): cap recipe in 1-gram rounds
  L4cap2    cap recipe (spine 8 + retrieval chains + TR best-first fill) in 1-gram AND 2-gram rounds
  L4cap128  L4cap with a 128-node budget (Qwen3-1.7B only; exp30: 1.7B verify cost flat to q = 128)
Timing: CPU wall time inside propose_tree + commit_tree per variant, saved to timing.json, reported per round.
Rules:
  CAP2 ADOPT  L4cap2 / L4cap >= 0.99 in every group AND geomean >= 1.02, both models.
  B128 ADOPT  L4cap128 / L4cap >= 0.99 in every group AND geomean >= 1.02 (1.7B).
  Reported: L4cap / tr on TRANS-XX, SB, CHAT-EN; drafting ms per round. FLOOR, EXACT as exp39.
Run:     SPEC_MODEL=qwen3-4b|qwen3-1.7b SPEC_SHARD=k/N GOOSE_PATH=... python -u code/exp45_trheavy.py [trial]
Analyse: python code/exp45_trheavy.py analyze <folders...>
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp44_cap as x44  # noqa: E402
import exp1_eagle3_languages as e  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402

x43, x39 = x44.x43, x44.x39
ANALYZE, TRIAL = x44.ANALYZE, x44.TRIAL
GROUPS, NONEN = x43.GROUPS, x43.NONEN
ALL_VARS = ["tr", "L4cap", "L4cap2", "L4cap128"]


def vars_for(model_name):
    return ALL_VARS if "1.7b" in model_name else ALL_VARS[:3]


if not ANALYZE:
    class CapLadderN(x44.CapLadder):
        """CapLadder whose cap recipe applies to every round with match length 1..nmax."""

        def __init__(self, V, device, nmax=1, budget=x39.BUDGET):
            super().__init__(V, device, budget)
            self.nmax = nmax

        def propose_tree(self, seq, n, thr):
            chain, nm = x44.pld_match_n(seq, x39.x29.SPINE)
            if not 1 <= nm <= self.nmax:
                return x39.Ladder.propose_tree(self, seq, n, thr)
            self.cap_rounds += 1
            chains = [c for c in self.retr.propose_tree(seq, n, thr) if c] + [chain[:x44.CAP]]
            room = self.budget - x39.x31.n_nodes(chains)
            if room > 0:
                chains += self.adj.tree(seq[-1], room)
            while x39.x31.n_nodes(chains) > self.budget:
                chains.pop()
            self.spine_drafted = []
            return [c for c in chains if c]

    class Timed:
        """Wraps a drafter: sums CPU time in propose_tree / commit_tree and counts rounds."""

        def __init__(self, d):
            self.__dict__["_d"] = d
            self.__dict__["t_prop"] = self.__dict__["t_com"] = 0.0
            self.__dict__["rounds"] = 0

        def __getattr__(self, k):
            return getattr(self._d, k)

        def __setattr__(self, k, v):
            setattr(self._d, k, v)

        def propose_tree(self, *a):
            t = time.perf_counter()
            out = self._d.propose_tree(*a)
            self.__dict__["t_prop"] += time.perf_counter() - t
            self.__dict__["rounds"] += 1
            return out

        def commit_tree(self, *a):
            t = time.perf_counter()
            out = self._d.commit_tree(*a)
            self.__dict__["t_com"] += time.perf_counter() - t
            return out

    def drafters_for(tok, model, names):
        V = model.get_output_embeddings().weight.shape[0]
        dev = model.get_output_embeddings().weight.device
        d = x39.drafters_for(tok, model)
        mk = {"tr": lambda: d["tr"], "L4cap": lambda: x44.CapLadder(V, dev),
              "L4cap2": lambda: CapLadderN(V, dev, nmax=2), "L4cap128": lambda: x44.CapLadder(V, dev, budget=128)}
        return {v: mk[v]() for v in names}


def analyze(folders):
    rows = x43.load_rows(folders)
    keys = []
    for r in rows:
        if r["lang"] not in keys:
            keys.append(r["lang"])
    e.LANGS = {k: None for k in keys}
    vs = [v for v in ALL_VARS if any(v in r["time"] for r in rows)]
    S = x18.speeds(rows, vs)
    G = {}
    for g in GROUPS:
        ks = [k for k in keys if x43.group(k) == g and all((k, v) in S for v in vs)]
        if ks:
            G[g] = {v: x39.gm([S[k, v][0] for k in ks]) for v in vs}
            G[g]["_tau"] = {v: sum(r["ntok"][v] for r in rows if r["lang"] in ks and v in r["ntok"]) /
                            max(1, sum(len(r["rounds"][v]) for r in rows if r["lang"] in ks and v in r["rounds"]))
                            for v in vs}
    L = [f"Exp45 TR-heavier rounds / budget 128 / timing: folders {folders}", ""]
    pairs = [(v, "L4cap") for v in ("L4cap2", "L4cap128") if v in vs] + [("L4cap", "tr")]
    L += x18.table(rows, vs, pairs, "exp45") + [""]
    for g, d in G.items():
        L.append(f"GROUP {g}: speed " + ", ".join(f"{v} {d[v]:.3f}x" for v in vs) +
                 " | tau " + ", ".join(f"{v} {d['_tau'][v]:.2f}" for v in vs))
    for v, name in (("L4cap2", "CAP2"), ("L4cap128", "B128")):
        if v in vs:
            rs = {g: G[g][v] / G[g]["L4cap"] for g in G}
            ok = min(rs.values()) >= 0.99 and x39.gm(list(rs.values())) >= 1.02
            L.append(f"{name} ADOPT: {v}/L4cap {[(g, round(x, 3)) for g, x in rs.items()]}, geomean "
                     f"{x39.gm(list(rs.values())):.3f} -> {'PASS' if ok else 'FAIL'}")
    L.append("L4cap vs TR: " + ", ".join(f"{g} {G[g]['L4cap'] / G[g]['tr']:.3f}" for g in ("TRANS-XX", "SB", "CHAT-EN")
                                         if g in G))
    for fo in folders:
        p = os.path.join(fo, "timing.json")
        if os.path.exists(p):
            T = json.load(open(p))
            L.append(f"TIMING {os.path.basename(fo)}: " + ", ".join(
                f"{v} draft {t['prop_ms']:.2f} + commit {t['com_ms']:.2f} ms/round" for v, t in T.items()))
    fl = [f"{k} {v}" for (k, v), sp in S.items() if sp[0] < 0.97 and v != "tr"]
    L.append(f"FLOOR (ours): below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in rows for v, d in r.get("div", {}).items() if v != "tr" and d[1] is not None]
    tie = [d for d in divs if d[1] < 0.1 and d[2]]
    L.append(f"EXACT (ours): {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    L.append(f"keys {len(keys)}, rows {len(rows)}")
    text = "\n".join(L)
    print(text)
    return text


def main():
    x34, x3, x25, x23, w, x13 = x39.x34, x39.x3, x39.x25, x39.x23, x39.w, x39.x13
    k, nsh = x34.SHARD.split("/")
    folder = os.path.join(e.RES, f"exp45_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = x34.load_model()
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    names = vars_for(x34.MODEL)
    drafters = {v: Timed(d) for v, d in drafters_for(tok, model, names).items()}
    B, T = x43.prompts(tok)
    allp = x34.shard({**B, **T})
    B = {k_: v for k_, v in allp.items() if k_ in B}
    T = {k_: v for k_, v in allp.items() if k_ in T}
    e.LANGS = {k_: None for k_ in list(B) + list(T)}
    print(f"[exp45] variants {names}; keys {[(k_, len(v)) for k_, v in allp.items()]} ({time.time() - t0:.0f}s)",
          flush=True)
    e.NEW_TOKENS = 32
    warm = w.prompt_ids(tok, "Hello")
    ref = w.plain(model, warm, stop)
    for v, d in drafters.items():
        resp, _ = x13.run(model, d, warm, stop, 0.0, False, "English")
        print(f"warm-up {v}: identical to plain {resp == ref}", flush=True)
    for d in drafters.values():
        d.__dict__["t_prop"] = d.__dict__["t_com"] = 0.0
        d.__dict__["rounds"] = 0
    sets = lambda key: {v: (v, 0.0, False) for v in names}  # noqa: E731
    missing = []
    for ph, P, gen in (("text", T, 128), ("bench", B, 256)):
        if P:
            e.NEW_TOKENS = 32 if TRIAL else gen
            x18.run_phase(model, tok, stop, P, drafters, sets, os.path.join(folder, f"{ph}.jsonl"), ph, missing)
    timing = {v: {"rounds": d.rounds, "prop_ms": 1e3 * d.t_prop / max(1, d.rounds),
                  "com_ms": 1e3 * d.t_com / max(1, d.rounds)} for v, d in drafters.items()}
    json.dump(timing, open(os.path.join(folder, "timing.json"), "w"), indent=1)
    print(f"[exp45] timing {timing}", flush=True)
    text = analyze([folder])
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, "exp45_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if ANALYZE:
        analyze(sys.argv[2:])
    else:
        main()
