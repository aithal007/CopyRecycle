"""Check that the EAGLE-3 replay in exp1 reproduces AngelSlim's reported acceptance for Qwen3-1.7B.

AngelSlim reports accept length 2.13-2.2 for Qwen3-1.7B on MT-bench and similar sets, with 2 speculative tokens in vLLM
(default chat template, so thinking mode on). Here: same code as exp1, thinking on, no system prompt, MT-bench style
English prompts, and tau capped at 2 drafted tokens. If the result is near 2.1, the replay is faithful.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402

PROMPTS = [
    "Compose an engaging travel blog post about a recent trip to Hawaii, highlighting cultural experiences and must-see attractions.",
    "Write a persuasive email to convince your introverted friend, who dislikes public speaking, to volunteer as a guest speaker at a local event.",
    "Explain the difference between a stack and a queue, and give a short Python example of each.",
    "A train travels 300 km in 4 hours. What is its average speed in m/s? Explain your steps.",
    "Describe the process of photosynthesis in simple terms for a ten-year-old.",
    "What are the main causes of inflation, and how do central banks respond to it?",
]


@torch.no_grad()
def main():
    c = e.CONFIGS[0]
    tok, model = e.load_target(c)
    head, _ = e.load_head(c["head"], model.get_input_embeddings())
    e.SYSTEM = None
    rounds = []
    for p in PROMPTS:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        orig = tok.apply_chat_template
        tok.apply_chat_template = lambda msgs, **kw: ids  # reuse run_prompt with this exact prompt (thinking on)
        r = e.run_prompt(tok, model, head, p)
        tok.apply_chat_template = orig
        rounds += r["rounds"]
        print(f"tau(cap 2) {np.mean([min(a, 2) + 1 for a, _ in r['rounds']]):.2f}  {r['response'][:70]!r}", flush=True)
    print(f"\nALL: rounds {len(rounds)}, tau(cap 2 drafts) {np.mean([min(a, 2) + 1 for a, _ in rounds]):.2f} "
          f"(AngelSlim reports 2.13-2.2), tau(depth 7) {np.mean([a + 1 for a, _ in rounds]):.2f}, "
          f"first-token accept {np.mean([a >= 1 for a, _ in rounds]):.2f}")


if __name__ == "__main__":
    main()
