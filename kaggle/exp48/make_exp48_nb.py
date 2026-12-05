"""Build kaggle/exp48_<model>_<tag>/exp48_kaggle.ipynb: accepted-token sources of CopyRecycle (code/exp48_sources.py).
`python make_exp48_nb.py <model> <account> <tag>`, e.g. `qwen3-4b kaggle-user a`. One T4, no dataset inputs."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL, ACC, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
SHARDS, GPU, SCALE = ["0/1"], "T4", "2"
BIG = MODEL in ("qwen3-8b", "llama3.1-8b")
NAME = f"exp48_{MODEL.replace('.', '')}_{TAG}"
OUT = HERE.parent / NAME
OUT.mkdir(exist_ok=True)
CODE = HERE.parent.parent / "code"
FILES = ["exp1_eagle3_languages.py", "exp2_vocab_fix_notrain.py", "exp3_train_draft_head.py", "exp4_routed_wallclock.py",
         "exp10_train_time_test.py", "test_exp10_tt.py", "exp11_lora_margin.py", "exp12_wallclock_ablate.py",
         "exp13_adaptive_baselines.py", "test_exp13.py", "exp14_data_perlang_hybrid.py", "exp16_repair_vs_retrain.py",
         "exp18_ood_pld.py", "exp19_mix.py", "exp20_final.py", "exp21_tree.py", "exp22_compare.py",
         "exp23_fertility_tree.py", "exp24_fair.py", "exp25_war.py", "exp26_sweep.py", "exp27_sample_family.py",
         "exp29_goose.py", "exp30_scale.py", "exp31_oursg.py", "exp33_official_goose.py", "test_exp33.py",
         "exp34_bench.py", "test_exp34.py", "exp36_calib.py", "test_exp36.py", "exp37_fair.py", "test_exp37.py", "exp38_hybrid.py", "test_exp38.py", "exp39_ladder.py", "test_exp39.py", "exp42_trace.py", "exp43_ccr.py", "exp44_cap.py", "exp46_final.py", "test_exp46.py", "exp48_sources.py", "test_exp48.py"]
GOOSE = "git+https://github.com/2kinto/GOOSE_Speculative_Decoding@c5c8bb370a6a949d2c694a778de938a8324b371e"


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(True)}


cells = [
    {"cell_type": "markdown", "metadata": {}, "source": [f"# Experiment 48: accepted-token sources, {MODEL} (account {ACC})\n"]},
    code_cell(
        'import subprocess as _sp, sys as _sys\n'
        '_a = _sp.run([_sys.executable, "-c", "import torch; print(torch.cuda.get_arch_list(), torch.__version__)"], capture_output=True, text=True).stdout\n'
        'print("torch arch list:", _a)\n'
        + ('if "sm_60" not in _a:  # P100 (sm_60) is not in newer wheels: install the last cu126 build that has it\n'
           '    _r = _sp.run([_sys.executable, "-m", "pip", "install", "-q", "torch==2.7.1", "torchvision==0.22.1", "torchaudio==2.7.1", "--index-url", "https://download.pytorch.org/whl/cu126"], capture_output=True, text=True)\n'
           '    print("torch reinstall exit", _r.returncode, _r.stderr[-1500:])\n' if GPU == "P100" else '')),
    code_cell(
        f'%pip install -q -U "transformers>=4.56" "datasets>=2.19" accelerate unidecode "{GOOSE}"\n'
        'import os, glob, torch, time\n'
        'NB_START = time.time()  # Kaggle kills the session at 12 h: stop cleanly at 11.25 h, hard-stop at 11.6 h\n'
        'assert torch.cuda.is_available(), "No GPU"\n'
        'print(torch.cuda.device_count(), "GPU(s):", torch.cuda.get_device_name(0))\n'
        'os.environ["SPEC_RES"] = "/kaggle/working/specdec_results"\n'
        'os.makedirs(os.environ["SPEC_RES"], exist_ok=True)\n'),
]
for name in FILES:
    text = (CODE / name).read_text(encoding="utf-8")
    assert "'''" not in text, name
    cells.append(code_cell(f"code = r'''{text}'''\nwith open(\"{name}\", \"w\", encoding=\"utf-8\") as f:\n    f.write(code)\nprint(\"{name} written\")\n"))
cells.append(code_cell(
    "import subprocess, os, glob\n"
    'base = dict(os.environ, PYTHONUNBUFFERED="1", SPEC_RES="/kaggle/working/specdec_results", SPEC_JOB="indic",\n'
    f'            SPEC_LANGSET="indic", SPEC_MODEL="{MODEL}", SPEC_SCALE="{SCALE}", SPEC_SHARD="0/1", CUDA_VISIBLE_DEVICES="0")\n'
    'subprocess.run(["python", "-u", "test_exp48.py"], check=True, env=base)\n'
    'r = subprocess.run(["python", "-u", "exp48_sources.py"], env=base, capture_output=True, text=True)\n'
    'print("exit", r.returncode); print(r.stdout[-20000:]); print(r.stderr[-4000:])\n'))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(OUT / "exp48_kaggle.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
slug = NAME.replace("_", "-")
meta = {"id": f"{ACC}/specdec-{slug}", "title": f"specdec {slug}", "code_file": "exp48_kaggle.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "machine_shape": "NvidiaTesla" + GPU, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print("wrote", OUT.name, len(cells), "cells", meta["id"])
