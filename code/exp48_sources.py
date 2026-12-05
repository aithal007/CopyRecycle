"""Experiment 48: where CopyRecycle's accepted tokens come from (descriptive; planned 2026-11-28 in the experiment log).

For every verification round of CopyRecycle (= exp44 CapLadder, the match-length router) we record the length n of
the context match (0..3) and, for every accepted draft token, the source whose chain proposed it:
  C = copy spine (prompt-lookup continuation, 24 tokens, or 8 after a 1-token match)
  R = retrieval chain (word-aligned or n-gram retriever)
  M = recycled prediction (TR matrix branch or best-first tree)
A token on several chains is credited in that order (C, then R, then M). The bonus token of each round is the target's
own and is counted separately. Outputs are checked against plain greedy decoding.
Data: exp43 keys (NEWS, CHAT, TRANS in 12 languages, GSM8K, HumanEval, MGSM), first 6 prompts per key.
Run:     SPEC_MODEL=qwen3-4b|llama3.2-3b GOOSE_PATH=... python -u code/exp48_sources.py
Output:  <SPEC_RES>/exp48_<model>/rounds.jsonl  (one line per prompt: key, i, prompt ids, output ids, rounds)
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp46_final as x46  # noqa: E402

x44, x43, x39 = x46.x44, x46.x43, x46.x39
e = x46.e
N_PER_KEY = int(os.environ.get("SPEC_N48", "6"))
BENCH_KEEP = ("GSM8K", "HumanEval", "MGSM|")

if not x46.ANALYZE:
    x13, x21, x29 = x39.x13, x39.x21, x39.x29

    class Tagged(x44.CapLadder):
        """CopyRecycle (router) that remembers, per round, the spine and retrieval chains it proposed."""

        def __init__(self, V, device):
            super().__init__(V, device)
            self.last_extras = []
            f = self.retr.propose_tree

            def rec(seq, n, thr):
                out = f(seq, n, thr)
                self.last_extras = [list(c) for c in out if c]
                return out
            self.retr.propose_tree = rec

        def propose_tree(self, seq, n, thr):
            chains = super().propose_tree(seq, n, thr)
            spine, nm = x44.pld_match_n(seq, x29.SPINE)
            self.last = (nm, list(spine[:x44.CAP] if nm == 1 else spine[:x29.SPINE]), self.last_extras)
            return chains

    def credit(path, spine, extras):
        """Source letter of every accepted draft token (C, R, M)."""
        src = []
        for k in range(len(path)):
            pre = path[:k + 1]
            if spine[:k + 1] == pre:
                src.append("C")
            elif any(c[:k + 1] == pre for c in extras):
                src.append("R")
            else:
                src.append("M")
        return "".join(src)

    @torch.no_grad()
    def run_tagged(model, dr, ids, stop):
        """exp29.run_tree_obs with per-round source records; returns (reply ids, rounds)."""
        dev = ids.device
        cache = x13.DynamicCache()
        out = model(ids, past_key_values=cache, use_cache=True)
        dr.adj.observe(ids[0], out.logits[0])
        P = ids.shape[1]
        seq = ids[0].tolist() + [int(out.logits[0, -1].argmax())]
        dr.start(seq, P, None, "L")
        dtype = next(model.parameters()).dtype
        rounds = []
        while len(seq) - P < e.NEW_TOKENS and seq[-1] not in stop:
            n = len(seq) - 1
            chains = [ch for ch in dr.propose_tree(seq, n, 0.0) if ch]
            toks, par, kids = x21.build_trie(chains)
            past = cache.get_seq_length()
            inp = [seq[n]] + toks
            mask, pos = x21.tree_inputs(toks, par, past, dtype)
            out = model(torch.tensor([inp], device=dev), past_key_values=cache, use_cache=True,
                        attention_mask=mask, position_ids=pos)
            dr.adj.observe(inp, out.logits[0])
            g = out.logits[0].argmax(-1).tolist()
            cur, rows, new = -1, [0], []
            while True:
                t_ = g[cur + 1]
                nxt = kids[cur].get(t_)
                new.append(t_)
                if nxt is None:
                    break
                cur = nxt
                rows.append(cur + 1)
            a = len(new) - 1
            path = [toks[r - 1] for r in rows[1:]]
            nm, spine, extras = dr.last
            rounds.append([nm, credit(path, spine, extras)])
            x21.keep_positions(cache, past, rows)
            seq += new
            dr.commit_tree(n, None, seq, a, path)
            if any(t_ in stop for t_ in new):
                break
        reply = seq[P:]
        for i, t_ in enumerate(reply):
            if t_ in stop:
                reply = reply[:i + 1]
                break
        return reply[:e.NEW_TOKENS], rounds


def main():
    x34, x3, x25, x23, w = x39.x34, x39.x3, x39.x25, x39.x23, x39.w
    folder = os.path.join(e.RES, f"exp48_{x34.MODEL}")
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = x46.load_model(x34)
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    V = model.get_output_embeddings().weight.shape[0]
    dev = model.get_output_embeddings().weight.device
    B, T = x43.prompts(tok)
    P = {k: v[:N_PER_KEY] for k, v in T.items()}
    P.update({k: v[:N_PER_KEY] for k, v in B.items() if k.startswith(BENCH_KEEP)})
    print(f"[exp48] {x34.MODEL}: {len(P)} keys x <= {N_PER_KEY} prompts ({time.time() - t0:.0f}s)", flush=True)
    same = total = 0
    with open(os.path.join(folder, "rounds.jsonl"), "w", encoding="utf-8") as f:
        for key, texts in P.items():
            e.NEW_TOKENS = 128 if key.split("|")[0] in ("NEWS", "CHAT", "TRANS") else 256
            dr = Tagged(V, dev)                      # one drafter per key: the matrix persists across its prompts
            for i, text in enumerate(texts):
                ids = w.prompt_ids(tok, text)
                ref = w.plain(model, ids, stop)
                reply, rounds = run_tagged(model, dr, ids, stop)
                same += reply == list(ref)
                total += 1
                f.write(json.dumps({"key": key, "i": i, "prompt": ids[0].tolist(), "out": reply, "plain_same": reply == list(ref),
                                    "rounds": rounds}) + "\n")
            print(f"  {key}: done ({time.time() - t0:.0f}s)", flush=True)
    print(f"[exp48] identical to plain greedy: {same}/{total}", flush=True)


if __name__ == "__main__":
    main()
