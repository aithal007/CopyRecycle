# CopyRecycle

Training-free speculative decoding that works well beyond English.

Many languages spend several tokens on one word, and plain decoding pays one forward pass per token. CopyRecycle
drafts without any extra model or training. It builds one draft tree of at most 64 nodes from three sources:

- a **copy spine** taken from the prompt and the reply so far,
- **retrieval chains** (word-aligned and n-gram),
- **recycled branches** from the target model's own recent top-8 predictions.

A **match-length router** moves the tree budget between copying and recycling in every round.

## Results

CopyRecycle compared with the fastest of prompt lookup, Goose (released code) and Token Recycling, greedy decoding,
batch size 1, NVIDIA T4 (the 8B and 12B models split over two).

| Model | News, 11 languages | Chat, 12 languages | Code and math |
|---|---|---|---|
| Qwen3-4B | +13% | +12% | +19% |
| Qwen3-1.7B | +7% | +3% | +17% |
| Llama-3.2-3B | +16% | +12% | +20% |
| Qwen3-8B | +13% | +14% | +20% |
| Mistral-Nemo-12B | +16% | +9% | +10% |

Speedup of CopyRecycle over plain decoding on the same groups:

| Model | News, 11 languages | Chat, 12 languages | Code and math |
|---|---|---|---|
| Qwen3-4B | 3.61x | 2.45x | 3.15x |
| Qwen3-1.7B | 4.44x | 2.86x | 3.26x |
| Llama-3.2-3B | 2.91x | 2.15x | 2.88x |
| Qwen3-8B | 3.21x | 2.34x | 2.83x |
| Mistral-Nemo-12B | 2.24x | 1.52x | 1.97x |

On news it is also the fastest of these methods in 23 to 27 of 28 non-English languages, depending on the model.

## Layout

| Folder | Contents |
|---|---|
| `code/` | drafters, experiment scripts, analysis and figure scripts, tests |
| `results/` | raw per-prompt timings, outputs and analysis summaries of the runs |
| `kaggle/` | notebook builders and kernel settings used for the GPU runs |
| `colab/` | early Colab notebooks |

Experiments are numbered in the order they were run. Later numbers replace earlier ones. The main benchmark is
`exp46` (three smaller models), `exp50` (Qwen3-8B) and `exp52` (Mistral-Nemo-12B); `exp49` and `exp52` cover the
further languages; `exp51` and `exp52` cover sampling.

## Running

Needs a GPU, Python, PyTorch, Transformers, NumPy and SciPy. The Goose baseline uses its authors' released code;
point `GOOSE_PATH` at a checkout of it.

```bash
SPEC_MODEL=qwen3-4b SPEC_SCALE=2 SPEC_SHARD=0/2 GOOSE_PATH=/path/to/goose python -u code/exp46_final.py
python code/exp46_final.py analyze <result folders>
python code/analysis_vsbest.py <result folders>
```

In `kaggle/`, replace `kaggle-user` with your own Kaggle user name.

Some older result folders and trained draft-head weights are not included. A few figure scripts therefore need
their inputs regenerated.

## Data

Prompts and model outputs derive from public datasets, including XL-Sum, Aya, FLORES-200, Spec-Bench, HumanEval,
GSM8K and MGSM. Each keeps its own license; XL-Sum is for non-commercial use (CC BY-NC-SA 4.0).
