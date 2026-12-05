"""Experiment 34: standard benchmarks for the method. ours_g (no corpus) vs the OFFICIAL Goose code, PLD and
Token Recycling, on Spec-Bench (all 13 categories), HumanEval, GSM8K and MGSM (11 languages), 256 new tokens, greedy.

Models: Qwen3-4B, Qwen3-1.7B (one T4 per shard), Qwen3-8B and Llama-3.1-8B-Instruct (unsloth mirror; two T4s).
Variants (each with its own draft state; no shared matrices):
  goose_off       official Goose (github.com/2kinto/GOOSE_Speculative_Decoding @ c5c8bb3), default GooseConfig,
                  fresh draft sources per request (as released).
  goose_off_keep  same, adjacency table kept across requests.
  pld             prompt lookup (one chain, as exp18).
  tr              Token Recycling (our implementation: top-8 adjacency, best-first 64-node tree; small models only).
  ours_g_nc       ours_g without a corpus (exp31 make([], ...)), 64 nodes.
Data (raw files, no gated sets): Spec-Bench question.jsonl (first turn; small models all 480, 8B models 20 per category
of 80 and all 10 of each MT-bench category), HumanEval (164 / 60), GSM8K test (first 100 / 50), MGSM bn de en es fr ja
ru sw te th zh (first 30 / 15 each). Prompts are split into shards by whole benchmark keys (SPEC_SHARD=k/N).

Pass/fail rules (fixed 2026-11-22 before any exp34 run), per model, over all shards merged; best_off = per-key
max of goose_off and goose_off_keep:
  SPEC-BENCH   geomean over the 13 categories: ours_g_nc >= best_off (strict).
  CODE         HumanEval: ours_g_nc >= 0.95 x best_off (Goose's home ground; parity bar).
  MATH         GSM8K: ours_g_nc >= 0.98 x best_off.
  MGSM         ours_g_nc >= 0.98 x best_off in >= n-1 of the 10 non-English languages.
  BEATS PLD/TR geomean over every key: ours_g_nc > pld and > tr.
  FLOOR        every variant >= 0.97x plain in every key.  EXACT  >= 90% of differing outputs at fp16 near-ties.
Run:     SPEC_MODEL=qwen3-4b|qwen3-1.7b|qwen3-8b|llama3.1-8b SPEC_SHARD=k/N python -u code/exp34_bench.py [trial]
Analyse: python code/exp34_bench.py analyze <result folder> [<folder> ...]
"""
import gzip
import io
import json
import os
import sys
import time
import urllib.request

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("GOOSE_PATH"):
    sys.path.insert(0, os.environ["GOOSE_PATH"])

import exp1_eagle3_languages as e  # noqa: E402
import exp13_adaptive_baselines as x13  # noqa: E402
import exp18_ood_pld as x18  # noqa: E402
import exp23_fertility_tree as x23  # noqa: E402
import exp25_war as x25  # noqa: E402
import exp29_goose as x29  # noqa: E402
import exp3_train_draft_head as x3  # noqa: E402
import exp4_routed_wallclock as w  # noqa: E402

ANALYZE = len(sys.argv) > 1 and sys.argv[1] == "analyze"
if not ANALYZE:
    import exp30_scale as x30  # noqa: E402  (device-aware keep_positions for two-GPU models)
    import exp31_oursg as x31  # noqa: E402
    import exp33_official_goose as x33  # noqa: E402  (OfficialGoose + x13.run routing)

DEVICE = e.DEVICE
TRIAL = "trial" in sys.argv[1:]
MODEL = os.environ.get("SPEC_MODEL", "qwen3-4b")
BIG = MODEL in ("qwen3-8b", "llama3.1-8b", "mistral-nemo-12b")
SHARD = os.environ.get("SPEC_SHARD", "0/1")
GEN = int(os.environ.get("SPEC_GEN", 256))
VARS = ["goose_off", "goose_off_keep", "pld"] + ([] if BIG else ["tr"]) + ["ours_g_nc"]
OFF = ("goose_off", "goose_off_keep")
SB_URL = "https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl"
HE_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
GSM_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
MGSM_URL = "https://raw.githubusercontent.com/google-research/url-nlp/main/mgsm/mgsm_{}.tsv"
MGSM_LANGS = ["bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh"]
LLAMA8 = "unsloth/Meta-Llama-3.1-8B-Instruct"
NEMO = "unsloth/Mistral-Nemo-Instruct-2407"  # ungated copy of mistralai/Mistral-Nemo-Instruct-2407


def fetch(url):
    raw = urllib.request.urlopen(url, timeout=120).read()
    return gzip.decompress(raw).decode("utf-8") if url.endswith(".gz") else raw.decode("utf-8")


def prompts():
    """{key: [prompt text, ...]} for every benchmark key; sizes depend on the model size."""
    n_cat, n_he, n_gsm, n_mg = (20, 60, 50, 15) if BIG else (80, 164, 100, 30)
    if TRIAL:
        n_cat, n_he, n_gsm, n_mg = 1, 1, 1, 1
    P = {}
    for line in fetch(SB_URL).splitlines():
        if line.strip():
            r = json.loads(line)
            k = f"SB|{r['category']}"
            if len(P.setdefault(k, [])) < n_cat:
                P[k].append(r["turns"][0])
    he = [json.loads(l) for l in fetch(HE_URL).splitlines() if l.strip()][:n_he]
    P["HumanEval"] = ["Complete the following Python function. Reply with the code only.\n\n```python\n" + r["prompt"] + "```"
                      for r in he]
    gsm = [json.loads(l) for l in fetch(GSM_URL).splitlines() if l.strip()][:n_gsm]
    P["GSM8K"] = ["Solve the problem step by step, then give the final answer.\n\n" + r["question"] for r in gsm]
    for lg in MGSM_LANGS:
        try:
            rows = [l.split("\t")[0] for l in fetch(MGSM_URL.format(lg)).splitlines() if l.strip()]
            P[f"MGSM|{lg}"] = rows[:n_mg]
        except Exception as ex:  # noqa: BLE001
            print("MGSM download failed", lg, ex, flush=True)
    if TRIAL:
        keep = ["SB|writing", "HumanEval", "MGSM|te"]
        P = {k: v for k, v in P.items() if k in keep}
    return P


def shard(P):
    """Whole keys to shards, greedy by size (largest first), deterministic."""
    k, n = map(int, SHARD.split("/"))
    load, own = [0] * n, {}
    for key in sorted(P, key=lambda x: (-len(P[x]), x)):
        j = min(range(n), key=lambda i: (load[i], i))
        own[key] = j
        load[j] += len(P[key])
    return {key: P[key] for key in P if own[key] == k}


def load_model():
    if MODEL == "qwen3-8b":
        return x30.load_8b()
    if MODEL == "mistral-nemo-12b":   # 24.5 GB fp16 over two T4s; 12.5 GiB of weights per GPU leaves room for the cache
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(NEMO)
        mm = {i: "12.5GiB" for i in range(torch.cuda.device_count())}
        model = AutoModelForCausalLM.from_pretrained(NEMO, dtype=torch.float16, device_map="auto", max_memory=mm,
                                                     attn_implementation="sdpa")
        print("12B device map:", sorted(set(str(v) for v in model.hf_device_map.values())), flush=True)
        return tok, model.eval()
    if MODEL == "llama3.1-8b":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(LLAMA8)
        mm = {i: "13GiB" for i in range(torch.cuda.device_count())}
        model = AutoModelForCausalLM.from_pretrained(LLAMA8, dtype=torch.float16, device_map="auto", max_memory=mm,
                                                     attn_implementation="sdpa")
        return tok, model.eval()
    return e.load_target(next(x for x in e.CONFIGS if x["name"] == MODEL))


def drafters_for(tok, model):
    vocab, V = x25.Vocab(), model.get_output_embeddings().weight.shape[0]
    d = {"goose_off": x33.OfficialGoose(tok, model), "goose_off_keep": x33.OfficialGoose(tok, model, keep=True),
         "pld": x18.PLDDraft()}
    if not BIG:
        d["tr"] = x29.TRDraft(x29.Adjacency(V))
    d["ours_g_nc"] = x31.make([], vocab, x29.Adjacency(V))
    return d


# ------------------------------------------------------------------------------------------------------------ analysis
def analyze(folders, model_name):
    rows = []
    for f in folders:
        p = os.path.join(f, "bench.jsonl")
        if os.path.exists(p):
            rows += [r for r in x18.load_merged(p) if "time" in r]
    keys = []
    for r in rows:
        if r["lang"] not in keys:
            keys.append(r["lang"])
    vars_ = [v for v in VARS if any(v in r.get("time", {}) for r in rows)]
    e.LANGS = {k: None for k in keys}
    S = x18.speeds(rows, vars_)
    L = [f"Exp34 {model_name}: standard benchmarks, {GEN} new tokens, greedy; official Goose c5c8bb3 vs ours_g_nc; "
         f"shards {folders}", ""]
    L += x18.table(rows, vars_, [("ours_g_nc", "goose_off"), ("ours_g_nc", "goose_off_keep"), ("ours_g_nc", "pld")], "bench")
    L.append("")

    def s(k, v):
        return S[k, v][0]

    def best(k):
        return max(s(k, v) for v in OFF)

    def gm(xs):
        return float(np.exp(np.mean(np.log(xs)))) if len(xs) else float("nan")

    sb = [k for k in keys if k.startswith("SB|")]
    if sb:
        a, b = gm([s(k, "ours_g_nc") for k in sb]), gm([best(k) for k in sb])
        L.append(f"SPEC-BENCH ({len(sb)} categories): ours_g_nc {a:.3f}x >= best_off {b:.3f}x -> {'PASS' if a >= b else 'FAIL'}")
    for k, f, name in (("HumanEval", 0.95, "CODE"), ("GSM8K", 0.98, "MATH")):
        if k in keys:
            a, b = s(k, "ours_g_nc"), best(k)
            L.append(f"{name} ({k}): ours_g_nc {a:.3f}x >= {f} x best_off {b:.3f}x -> {'PASS' if a >= f * b else 'FAIL'}")
    mg = [k for k in keys if k.startswith("MGSM|") and k != "MGSM|en"]
    if mg:
        good = [k for k in mg if s(k, "ours_g_nc") >= 0.98 * best(k)]
        L.append(f"MGSM: {good} ({len(good)} of {len(mg)}, need {len(mg) - 1}) -> {'PASS' if len(good) >= len(mg) - 1 else 'FAIL'}")
    allk = [k for k in keys if all((k, v) in S for v in vars_)]
    g = {v: gm([s(k, v) for k in allk]) for v in vars_}
    others = [v for v in ("pld", "tr") if v in g]
    L.append(f"BEATS PLD/TR (geomean over {len(allk)} keys): " + ", ".join(f"{v} {g[v]:.3f}x" for v in vars_) + " -> "
             + ("PASS" if all(g["ours_g_nc"] > g[v] for v in others) else "FAIL"))
    fl = [f"{k} {v}" for (k, v), sp in S.items() if sp[0] < 0.97]
    L.append(f"FLOOR: below 0.97x in {fl or 'none'} -> {'PASS' if not fl else 'FAIL'}")
    divs = [d for r in rows for d in r.get("div", {}).values() if d[1] is not None]
    tie = [d for d in divs if d[1] < 0.1 and d[2]]
    L.append(f"EXACT: {len(tie)}/{len(divs)} differing outputs first differ at a near-tie -> "
             f"{'PASS' if len(tie) >= 0.9 * len(divs) else 'FAIL'}")
    for grp, ks in (("Spec-Bench", sb), ("MGSM non-English", mg), ("all keys", allk)):
        if ks:
            L.append(f"GEOMEAN {grp}: " + ", ".join(f"{v} {gm([s(k, v) for k in ks]):.3f}x" for v in vars_)
                     + f", best_off {gm([best(k) for k in ks]):.3f}x")
    text = "\n".join(L)
    print(text)
    return text


# ------------------------------------------------------------------------------------------------------------ main
def main():
    e.NEW_TOKENS = 32 if TRIAL else GEN
    k, n = SHARD.split("/")
    folder = os.path.join(e.RES, f"exp34_{MODEL}_s{k}of{n}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = load_model()
    for p in model.parameters():
        p.requires_grad_(False)
    print("attention implementation:", getattr(model.config, "_attn_implementation", None), flush=True)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)    # byte-level BPE word-start markers; the same for Qwen3 and Llama-3
    drafters = drafters_for(tok, model)
    P = shard(prompts())
    e.LANGS = {key: None for key in P}
    print(f"[{MODEL} shard {SHARD}] keys {[(key, len(v)) for key, v in P.items()]}; variants {VARS}; "
          f"{e.NEW_TOKENS} new tokens ({time.time() - t0:.0f}s)", flush=True)
    warm = w.prompt_ids(tok, "Hello")
    ref = w.plain(model, warm, stop)
    for v, d in drafters.items():
        resp, _ = x13.run(model, d, warm, stop, 0.0, False, "English")
        print(f"warm-up {v}: identical to plain {resp == ref}", flush=True)
    for d in drafters.values():
        for part in getattr(d, "parts", [d]):
            if hasattr(part, "last"):
                part.last = None
    sets = lambda key: {v: (v, 0.0, False) for v in VARS}  # noqa: E731
    path, missing = os.path.join(folder, "bench.jsonl"), []
    x18.run_phase(model, tok, stop, P, drafters, sets, path, "bench", missing)
    text = analyze([folder], MODEL)
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, f"{MODEL}_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if ANALYZE:
        analyze(sys.argv[2:], MODEL)
    else:
        main()
