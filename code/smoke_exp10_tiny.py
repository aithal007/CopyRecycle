"""End-to-end CPU smoke test for exp10 with a tiny target (Qwen3-0.6B) and a toy EAGLE-3 head.

This exercises main(): prompt construction, target-answer generation/caching, fixed-vocabulary selection, all four
training conditions, replay/diagnostics, JSONL resume, and analysis. It is not a scientific run.

Run: python specdec_paper/code/smoke_exp10_tiny.py
"""
import os
import sys

import torch
from torch import nn

TMP = os.path.join(os.environ.get("TEMP", "/tmp"), "exp10_smoke")
os.environ["SPEC_RES"] = TMP
os.environ["SPEC_TRAIN_PER_LANG"] = "1"
os.environ["SPEC_MAX_LEN"] = "192"
os.environ["SPEC_MAX_NEW"] = "24"
os.environ["SPEC_STARTS"] = "2"
os.environ["SPEC_TT_DEPTH"] = "2"
os.environ["SPEC_EPOCHS"] = "1"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_eagle3_languages as e  # noqa: E402
import exp3_train_draft_head as e3  # noqa: E402
import exp10_train_time_test as x  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def toy_load_target(c):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32)
    return tok, model.eval()


def toy_load_head(repo, embed):
    h = embed.weight.shape[1]
    cfg = {"hidden_size": h, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": h // 16,
           "intermediate_size": h, "target_hidden_size": h, "draft_vocab_size": 2000,
           "vocab_size": embed.num_embeddings, "rms_norm_eps": 1e-6, "rope_theta": 10000.0}
    torch.manual_seed(0)
    head = e.Eagle3Head(cfg, embed).eval()
    with torch.no_grad():
        head.d2t.zero_()
        head.t2d.zero_()
        head.t2d[: cfg["draft_vocab_size"]] = True
    return head, cfg


def main():
    os.makedirs(TMP, exist_ok=True)
    x.e.load_target = toy_load_target
    x.e.load_head = toy_load_head
    x.e.CONFIGS[0] = {"name": "tiny", "target": "Qwen/Qwen3-0.6B", "head": "toy", "quant": None}
    x.e.N_PROMPTS = 1
    x.e.NEW_TOKENS = 24
    x.TRAIN_PER_LANG, x.MAX_LEN, x.MAX_NEW, x.N_STARTS, x.TT_DEPTH = 1, 192, 24, 2, 2
    x.EPOCHS, x.BATCH_GEN, x.TRIAL = 1, 1, False
    e3.MAX_LEN = 192
    x.main()


if __name__ == "__main__":
    main()
