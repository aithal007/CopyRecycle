"""Build kaggle/exp49_<model>_<tag>/exp49_kaggle.ipynb: low-resource world languages (code/exp49_lowres.py).
`python make_exp49_nb.py <model> <shard,shard> <account> <tag> <T4|P100> <scale>`, e.g. `qwen3-4b 0/2,1/2 kaggle-user a T4 1.0`.
T4: two shards in parallel, one per T4. P100: one GPU, shards one after another. No dataset inputs."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL, SHARDS, ACC, TAG = sys.argv[1], sys.argv[2].split(","), sys.argv[3], sys.argv[4]
GPU, SCALE = sys.argv[5], sys.argv[6]
BIG = MODEL in ("qwen3-8b", "llama3.1-8b", "mistral-nemo-12b")
NAME = f"exp49_{MODEL.replace('.', '')}_{TAG}"
OUT = HERE.parent / NAME
OUT.mkdir(exist_ok=True)
CODE = HERE.parent.parent / "code"
FILES = ["exp1_eagle3_languages.py", "exp2_vocab_fix_notrain.py", "exp3_train_draft_head.py", "exp4_routed_wallclock.py",
         "exp10_train_time_test.py", "test_exp10_tt.py", "exp11_lora_margin.py", "exp12_wallclock_ablate.py",
         "exp13_adaptive_baselines.py", "test_exp13.py", "exp14_data_perlang_hybrid.py", "exp16_repair_vs_retrain.py",
         "exp18_ood_pld.py", "exp19_mix.py", "exp20_final.py", "exp21_tree.py", "exp22_compare.py",
         "exp23_fertility_tree.py", "exp24_fair.py", "exp25_war.py", "exp26_sweep.py", "exp27_sample_family.py",
         "exp29_goose.py", "exp30_scale.py", "exp31_oursg.py", "exp33_official_goose.py", "test_exp33.py",
         "exp34_bench.py", "test_exp34.py", "exp36_calib.py", "test_exp36.py", "exp37_fair.py", "test_exp37.py", "exp38_hybrid.py", "test_exp38.py", "exp39_ladder.py", "test_exp39.py", "exp42_trace.py", "exp43_ccr.py", "exp44_cap.py", "exp46_final.py", "test_exp46.py", "exp49_lowres.py"]
GOOSE = "git+https://github.com/2kinto/GOOSE_Speculative_Decoding@c5c8bb370a6a949d2c694a778de938a8324b371e"


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(True)}


cells = [
    {"cell_type": "markdown", "metadata": {}, "source": [f"# Experiment 49: low-resource world languages, {MODEL}, shards {SHARDS}, {GPU}, scale {SCALE} (account {ACC})\n"]},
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
    "import subprocess, time, os, glob, torch\n"
    'base = dict(os.environ, PYTHONUNBUFFERED="1", SPEC_RES="/kaggle/working/specdec_results", SPEC_JOB="indic",\n'
    f'            SPEC_LANGSET="indic", SPEC_MODEL="{MODEL}", SPEC_SCALE="{SCALE}", SPEC_DEADLINE=str(NB_START + 11.25 * 3600))\n'
    'for t in ("test_exp46.py",):\n'
    '    subprocess.run(["python", "-u", t], check=True)\n'
    f'SHARDS = {SHARDS!r}\n'
    f'BIG = {BIG}\n'
    'gpus = {s: ("0,1" if BIG else str(i % max(1, torch.cuda.device_count()))) for i, s in enumerate(SHARDS)}\n'
    'r = subprocess.run(["python", "-u", "exp49_lowres.py", "trial"], env=dict(base, SPEC_SHARD="0/1", CUDA_VISIBLE_DEVICES=gpus[SHARDS[0]]),\n'
    '                   capture_output=True, text=True)\n'
    'print("trial exit", r.returncode); print(r.stdout[-4000:]); print(r.stderr[-4000:])\n'
    'assert r.returncode == 0, "trial failed"\n'
    'procs = {}\n'
    'def launch(s):\n'
    '    log = open(f"exp49_{s.replace(chr(47), chr(95))}.log", "w", encoding="utf-8")\n'
    '    return subprocess.Popen(["python", "-u", "exp49_lowres.py"], stdout=log, stderr=subprocess.STDOUT,\n'
    '                            env=dict(base, SPEC_SHARD=s, CUDA_VISIBLE_DEVICES=gpus[s]))\n'
    'def busy(g):  # one process per GPU at a time (two on one T4 would corrupt the timing)\n'
    '    return any(gpus[x] == g and p.poll() is None for x, p in procs.items())\n'
    'for s in SHARDS:\n'
    '    if not busy(gpus[s]):\n'
    '        procs[s] = launch(s)\n'
    'seen = {s: 0 for s in SHARDS}\n'
    'while True:\n'
    '    time.sleep(60)\n'
    '    if time.time() > NB_START + 11.6 * 3600:\n'
    '        print("hard stop at 11.6 h", flush=True)\n'
    '        for p in procs.values():\n'
    '            p.terminate()\n'
    '        time.sleep(20)\n'
    '        break\n'
    '    for s in list(procs):\n'
    '        lines = open(f"exp49_{s.replace(chr(47), chr(95))}.log", encoding="utf-8", errors="ignore").read().splitlines()\n'
    '        for ln in lines[seen[s]:]:\n'
    '            if not any(x in ln for x in ("max_length", "clean_up_tokenization", "it/s]", "B/s]", "generated ")):\n'
    '                print(f"[{s}]", ln, flush=True)\n'
    '        seen[s] = len(lines)\n'
    '    started = False\n'
    '    for s in [x for x in SHARDS if x not in procs]:\n'
    '        if not busy(gpus[s]):\n'
    '            procs[s] = launch(s)\n'
    '            started = True\n'
    '    if started:\n'
    '        continue\n'
    '    if len(procs) == len(SHARDS) and all(p.poll() is not None for p in procs.values()):\n'
    '        break\n'
    'for s, p in procs.items():\n'
    '    print(s, "exit code", p.returncode)\n'
    'for a in glob.glob("/kaggle/working/specdec_results/exp49_*/exp49_analysis.txt"):\n'
    '    print(a); print(open(a, encoding="utf-8").read())\n'))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(OUT / "exp49_kaggle.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
slug = NAME.replace("_", "-")
meta = {"id": f"{ACC}/specdec-{slug}", "title": f"specdec {slug}", "code_file": "exp49_kaggle.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "machine_shape": "NvidiaTesla" + GPU, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print("wrote", OUT.name, len(cells), "cells", meta["id"])
