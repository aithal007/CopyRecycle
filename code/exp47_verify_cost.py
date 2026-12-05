"""Experiment 47: where does a tree round's time go on a T4? (fixed in advance 2026-11-27 in the experiment log)

exp45 found L4cap rounds 3.5-5 ms slower than Token Recycling rounds on Qwen3-1.7B with fewer nodes, while CPU drafting
costs only ~0.6 ms more. This micro-benchmark times the pieces of one round at a fixed cache length:
  mask      tree_inputs (CPU mask build + host-to-device copy)
  forward   the verify forward pass with the tree mask
  argmax    logits argmax + .tolist() (host sync)
  keep_crop     keep_positions with a contiguous accepted path (cache.crop only)
  keep_select   keep_positions with a non-contiguous path (index_select of the WHOLE cache in every layer; current code)
  keep_gather   proposed: copy only the accepted rows to past.. in place, then crop (exact, same cache contents)
Shapes at q = 64 nodes: chain (one chain), bushy (8-ary breadth-first), mixed (3 chains of 12 + spine 24 + side
branches, like L4cap). Cache lengths 256 / 512 / 1024. Models qwen3-1.7b, qwen3-4b. 30 timed repetitions, median.
Run: GOOSE_PATH=... python -u code/exp47_verify_cost.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp21_tree as x21  # noqa: E402

DEVICE = e.DEVICE
REPS, Q = 30, 64
LENS = [256, 512, 1024]


def shapes(rng, V):
    t = lambda n: [int(z) for z in rng.integers(1, V - 1, n)]  # noqa: E731
    chain = [t(Q)]
    bushy, frontier = [], [[]]
    while len(x21.build_trie(bushy)[0]) < Q:
        nxt = []
        for p in frontier:
            for c in t(8):
                if len(x21.build_trie(bushy + [p + [c]])[0]) > Q:
                    break
                bushy.append(p + [c])
                nxt.append(p + [c])
        frontier = nxt
    sp = t(24)
    mixed = [t(12), t(12), t(12), sp]
    j = 0
    while len(x21.build_trie(mixed)[0]) + 3 <= Q:
        mixed.append(sp[:j] + t(3))
        j += 1
    return {"chain": chain, "bushy": bushy, "mixed": mixed}


def keep_gather(cache, past, rows):
    """Exact alternative to keep_positions: move only the accepted query rows to past.., then crop."""
    if rows == list(range(len(rows))):
        x13.crop_to(cache, past + len(rows))
        return
    src = torch.tensor([past + r for r in rows], device=DEVICE)
    for layer in cache.layers:
        layer.keys[:, :, past:past + len(rows)] = layer.keys.index_select(2, src)
        layer.values[:, :, past:past + len(rows)] = layer.values.index_select(2, src)
    x13.crop_to(cache, past + len(rows))


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def bench(model, V, rng):
    dtype = next(model.parameters()).dtype
    res = {}
    for L in LENS:
        cache = x13.DynamicCache()
        ids = torch.tensor([[int(z) for z in rng.integers(1, V - 1, L)]], device=DEVICE)
        model(ids, past_key_values=cache, use_cache=True)
        for name, chains in shapes(rng, V).items():
            toks, par, kids = x21.build_trie(chains)
            # an accepted path of 4 nodes: contiguous (first chain) and non-contiguous (last chain)
            first = [0, 1, 2, 3, 4]
            leaf = len(toks) - 1
            path = [leaf]
            while par[path[-1]] >= 0:
                path.append(par[path[-1]])
            noncontig = [0] + [p + 1 for p in reversed(path)][:4]
            T = {k: [] for k in ("mask", "forward", "argmax", "keep_crop", "keep_select", "keep_gather")}
            for rep in range(REPS + 5):
                for keep in ("keep_crop", "keep_select", "keep_gather"):
                    past = cache.get_seq_length()
                    sync(); t0 = time.perf_counter()
                    mask, pos = x21.tree_inputs(toks, par, past, dtype)
                    sync(); t1 = time.perf_counter()
                    out = model(torch.tensor([[1] + toks], device=DEVICE), past_key_values=cache, use_cache=True,
                                attention_mask=mask, position_ids=pos)
                    sync(); t2 = time.perf_counter()
                    g = out.logits[0].argmax(-1).tolist()  # noqa: F841
                    t3 = time.perf_counter()
                    rows = first if keep == "keep_crop" else noncontig
                    if keep == "keep_gather":
                        keep_gather(cache, past, rows)
                    else:
                        x21.keep_positions(cache, past, rows)
                    sync(); t4 = time.perf_counter()
                    x13.crop_to(cache, past)
                    if rep >= 5:
                        if keep == "keep_crop":
                            T["mask"].append(t1 - t0); T["forward"].append(t2 - t1); T["argmax"].append(t3 - t2)
                        T[keep].append(t4 - t3)
            res[f"L{L}|{name}|q{len(toks)}"] = {k: 1e3 * float(np.median(v)) for k, v in T.items()}
            print(f"  L {L} {name:<6} q {len(toks)}: " + ", ".join(f"{k} {v:.2f}" for k, v in
                                                                 res[f'L{L}|{name}|q{len(toks)}'].items()) + " ms",
                  flush=True)
        # one plain decode step at this length, for scale
        T1 = []
        for rep in range(REPS + 5):
            past = cache.get_seq_length()
            sync(); t0 = time.perf_counter()
            out = model(torch.tensor([[1]], device=DEVICE), past_key_values=cache, use_cache=True)
            int(out.logits[0, -1].argmax())
            sync(); T1.append(time.perf_counter() - t0)
            x13.crop_to(cache, past)
        res[f"L{L}|plain_step"] = 1e3 * float(np.median(T1[5:]))
        print(f"  L {L} plain step {res[f'L{L}|plain_step']:.2f} ms", flush=True)
    return res


def check_gather(model, V, rng):
    """keep_gather leaves exactly the same cache contents as keep_positions."""
    dtype = next(model.parameters()).dtype
    outs = []
    for fn in (x21.keep_positions, keep_gather):
        r2 = np.random.default_rng(1)
        cache = x13.DynamicCache()
        ids = torch.tensor([[int(z) for z in r2.integers(1, V - 1, 64)]], device=DEVICE)
        with torch.no_grad():
            model(ids, past_key_values=cache, use_cache=True)
            chains = shapes(r2, V)["mixed"]
            toks, par, kids = x21.build_trie(chains)
            past = cache.get_seq_length()
            mask, pos = x21.tree_inputs(toks, par, past, dtype)
            model(torch.tensor([[1] + toks], device=DEVICE), past_key_values=cache, use_cache=True,
                  attention_mask=mask, position_ids=pos)
            fn(cache, past, [0, 5, 9, 17])
        outs.append([(l.keys.clone(), l.values.clone()) for l in cache.layers])
    ok = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(*outs))
    print(f"CHECK keep_gather == keep_positions: {ok}", flush=True)
    return ok


SEGS = ["propose", "trie", "mask", "forward", "observe", "argmax", "walk", "keep", "commit"]


@torch.no_grad()
def run_timed(model, dr, ids, stop, T):
    """exp29.run_tree_obs with a GPU sync and a timer around each segment of a round (diagnostic only)."""
    import exp29_goose as x29
    cache = x13.DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True)
    dr.adj.observe(ids[0], out.logits[0])
    P = ids.shape[1]
    seq = ids[0].tolist() + [int(out.logits[0, -1].argmax())]
    dr.start(seq, P, None, "L")
    dtype = next(model.parameters()).dtype
    rounds = 0
    while len(seq) - P < e.NEW_TOKENS and seq[-1] not in stop:
        n = len(seq) - 1
        c = [time.perf_counter()]
        chains = [ch for ch in dr.propose_tree(seq, n, 0.0) if ch]; c.append(time.perf_counter())
        toks, par, kids = x21.build_trie(chains); c.append(time.perf_counter())
        past = cache.get_seq_length()
        inp = [seq[n]] + toks
        mask, pos = x21.tree_inputs(toks, par, past, dtype); sync(); c.append(time.perf_counter())
        out = model(torch.tensor([inp], device=DEVICE), past_key_values=cache, use_cache=True,
                    attention_mask=mask, position_ids=pos); sync(); c.append(time.perf_counter())
        dr.adj.observe(inp, out.logits[0]); sync(); c.append(time.perf_counter())
        g = out.logits[0].argmax(-1).tolist(); c.append(time.perf_counter())
        cur, rows, new = -1, [0], []
        while True:
            t_ = g[cur + 1]
            nxt = kids[cur].get(t_)
            new.append(t_)
            if nxt is None:
                break
            cur = nxt
            rows.append(cur + 1)
        a = len(new) - 1; c.append(time.perf_counter())
        x21.keep_positions(cache, past, rows); sync(); c.append(time.perf_counter())
        seq += new
        dr.commit_tree(n, None, seq, a, [toks[r - 1] for r in rows[1:]]); c.append(time.perf_counter())
        for k, (u, v) in zip(SEGS, zip(c, c[1:])):
            T[k] = T.get(k, 0.0) + (v - u)
        T["contig"] = T.get("contig", 0) + (rows == list(range(len(rows))))
        T["nodes"] = T.get("nodes", 0) + len(toks)
        T["tokens"] = T.get("tokens", 0) + a + 1
        rounds += 1
        if any(t_ in stop for t_ in new):
            break
    T["rounds"] = T.get("rounds", 0) + rounds


def profile_real(name, tok, model):
    import exp18_ood_pld as x18
    import exp23_fertility_tree as x23
    import exp25_war as x25
    import exp29_goose as x29
    import exp3_train_draft_head as x3
    import exp44_cap as x44
    import exp4_routed_wallclock as w
    import exp1_eagle3_languages as e1
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    V = model.get_output_embeddings().weight.shape[0]
    P = {f"NEWS|{l}": v for l, v in x18.ood_prompts(tok, ["English", "Hindi", "Telugu"], 4).items()}
    e1.LANGS = {"English": "eng", "Hindi": "hin", "Telugu": "tel"}
    P.update({f"CHAT|{l}": v for l, v in e1.prompts(4).items()})
    e.NEW_TOKENS = 128
    res = {}
    for v in ("tr", "L4cap"):
        T = {}
        for key, ts in P.items():
            dr = x29.TRDraft(x29.Adjacency(V)) if v == "tr" else x44.CapLadder(V, DEVICE)
            for i, text in enumerate(ts):
                ids = w.prompt_ids(tok, text)
                if i == 0:
                    run_timed(model, dr, ids, stop, {})       # warm-up per key (not counted)
                run_timed(model, dr, ids, stop, T)
        R = T["rounds"]
        res[v] = {**{k: 1e3 * T[k] / R for k in SEGS}, "total": 1e3 * sum(T[k] for k in SEGS) / R,
                  "contig_share": T["contig"] / R, "nodes": T["nodes"] / R, "tau": T["tokens"] / R}
        print(f"  REAL {name} {v}: " + ", ".join(f"{k} {res[v][k]:.2f}" for k in SEGS + ["total"]) +
              f" ms/round | contiguous keep {res[v]['contig_share']:.2f}, nodes {res[v]['nodes']:.1f}, "
              f"tau {res[v]['tau']:.2f}", flush=True)
    return res


def main():
    out = {}
    for name in ("qwen3-1.7b", "qwen3-4b"):
        tok, model = e.load_target(next(c for c in e.CONFIGS if c["name"] == name))
        V = model.get_output_embeddings().weight.shape[0]
        rng = np.random.default_rng(0)
        print(f"[exp47] {name}", flush=True)
        out[name] = {"gather_exact": check_gather(model, V, rng), **bench(model, V, rng),
                     "real": profile_real(name, tok, model)}
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.join(e.RES, "exp47"), exist_ok=True)
    with open(os.path.join(e.RES, "exp47", "verify_cost.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
