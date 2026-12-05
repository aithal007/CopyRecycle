"""Find which input convention the AngelSlim Qwen3-1.7B EAGLE-3 head was trained with.

Teacher-forced first-draft accuracy (does the head's top token equal the token two steps ahead?) over all response
positions, for several conventions: which target layers, their order, and the rope base. The right convention should
stand out clearly.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
from validate_eagle3_replay import PROMPTS  # noqa: E402


@torch.no_grad()
def main():
    c = e.CONFIGS[0]
    tok, model = e.load_target(c)
    head, cfg = e.load_head(c["head"], model.get_input_embeddings())
    seqs = []
    for p in PROMPTS[:4]:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        full = model.generate(ids, max_new_tokens=96, do_sample=False, temperature=None, top_p=None, top_k=None)[0]
        hs = model(full[None], output_hidden_states=True).hidden_states
        seqs.append((full, ids.shape[1], [h.float() for h in hs]))
    L = len(seqs[0][2]) - 1
    variants = {
        "inputs to 2, L/2, L-3 (official code)": (2, L // 2, L - 3),
        "outputs of 2, L/2, L-3": (3, L // 2 + 1, L - 2),
        "inputs to 1, L/2-1, L-4": (1, L // 2 - 1, L - 4),
        "reversed order": (L - 3, L // 2, 2),
        "last layer before norm x3": (L - 1, L - 1, L - 1),
    }
    for theta in (head.theta, 10000.0):
        head.theta = theta
        for name, (a, b, cc) in variants.items():
            hit, tot = 0, 0
            for full, P, hs in seqs:
                n = full.shape[0]
                feats = torch.cat([hs[a], hs[b], hs[cc]], -1)
                out, _ = head.step(feats[:, : n - 1], full[None, 1:], torch.arange(n - 1))
                pred = head.predict(out)[0]  # pred[j] is the guess for token j+2
                j = torch.arange(P - 1, n - 2)
                hit += int((pred[j] == full[j + 2]).sum())
                tot += len(j)
            print(f"rope {theta:>9.0f}  {name:<40} first-draft accuracy {hit / tot:.3f}", flush=True)


if __name__ == "__main__":
    main()
