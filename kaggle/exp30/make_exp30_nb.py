"""Build kaggle/exp30_<mode>/exp30_kaggle.ipynb: unit tests -> trial -> run. No dataset inputs (no corpus).
mode 8b:    Qwen3-8B across both T4s (one job).
mode sweep: verify-cost curve + draft-budget sweep; Qwen3-4B on GPU 0 and Qwen3-1.7B on GPU 1 in parallel.
`python make_exp30_nb.py 8b|sweep <account>`."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODE, ACC = sys.argv[1], sys.argv[2]
OUT = HERE.parent / f"exp30_{MODE}"
OUT.mkdir(exist_ok=True)
CODE = HERE.parent.parent / "code"
FILES = ["exp1_eagle3_languages.py", "exp2_vocab_fix_notrain.py", "exp3_train_draft_head.py", "exp4_routed_wallclock.py",
         "exp10_train_time_test.py", "test_exp10_tt.py", "exp11_lora_margin.py", "exp12_wallclock_ablate.py",
         "exp13_adaptive_baselines.py", "test_exp13.py", "exp14_data_perlang_hybrid.py", "exp16_repair_vs_retrain.py",
         "exp18_ood_pld.py", "exp19_mix.py", "exp20_final.py", "exp21_tree.py", "exp22_compare.py",
         "exp23_fertility_tree.py", "exp24_fair.py", "exp25_war.py", "test_exp25.py", "exp26_sweep.py", "exp29_goose.py",
         "test_exp29.py", "exp30_scale.py", "test_exp30.py"]


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(True)}


cells = [
    {"cell_type": "markdown", "metadata": {}, "source": [f"# Experiment 30 ({MODE}): scale and draft budget (account {ACC})\n"]},
    code_cell(
        '%pip install -q -U "transformers>=4.56" "datasets>=2.19" accelerate unidecode\n'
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
    '            SPEC_LANGSET="indic", SPEC_N_OOD="20", SPEC_DEADLINE=str(NB_START + 11.25 * 3600))\n'
    'for t in ("test_exp25.py", "test_exp29.py", "test_exp30.py"):\n'
    '    subprocess.run(["python", "-u", t], check=True)\n'
    f'MODE = "{MODE}"\n'
    'jobs = {"8b": {"8b": dict(SPEC_MODE="8b", SPEC_CONFIG="qwen3-4b")}}.get(MODE) or \\\n'
    '       {"4b": dict(SPEC_MODE="sweep", SPEC_CONFIG="qwen3-4b"), "17b": dict(SPEC_MODE="sweep", SPEC_CONFIG="qwen3-1.7b")}\n'
    'gpus = {"8b": "0,1"} if MODE == "8b" else {"4b": "0", "17b": "1" if torch.cuda.device_count() > 1 else "0"}\n'
    'j0 = next(iter(jobs))\n'
    'r = subprocess.run(["python", "-u", "exp30_scale.py", "trial"], env=dict(base, **jobs[j0], CUDA_VISIBLE_DEVICES=gpus[j0]),\n'
    '                   capture_output=True, text=True)\n'
    'print("trial exit", r.returncode); print(r.stdout[-4000:]); print(r.stderr[-4000:])\n'
    'assert r.returncode == 0, "trial failed"\n'
    'procs = {}\n'
    'def launch(j):\n'
    '    log = open(f"exp30_{j}.log", "w", encoding="utf-8")\n'
    '    return subprocess.Popen(["python", "-u", "exp30_scale.py"], stdout=log, stderr=subprocess.STDOUT,\n'
    '                            env=dict(base, **jobs[j], CUDA_VISIBLE_DEVICES=gpus[j]))\n'
    'order = list(jobs)\n'
    'parallel = MODE != "8b" and torch.cuda.device_count() > 1\n'
    'for j in (order if parallel else order[:1]):\n'
    '    procs[j] = launch(j)\n'
    'seen = {j: 0 for j in jobs}\n'
    'while True:\n'
    '    time.sleep(60)\n'
    '    if time.time() > NB_START + 11.6 * 3600:\n'
    '        print("hard stop at 11.6 h", flush=True)\n'
    '        for p in procs.values():\n'
    '            p.terminate()\n'
    '        time.sleep(20)\n'
    '        break\n'
    '    for j in list(procs):\n'
    '        lines = open(f"exp30_{j}.log", encoding="utf-8", errors="ignore").read().splitlines()\n'
    '        for ln in lines[seen[j]:]:\n'
    '            if not any(s in ln for s in ("max_length", "clean_up_tokenization", "it/s]", "B/s]", "generated ")):\n'
    '                print(f"[{j}]", ln, flush=True)\n'
    '        seen[j] = len(lines)\n'
    '    nxt = [j for j in order if j not in procs]\n'
    '    if nxt and all(p.poll() is not None for p in procs.values()):\n'
    '        procs[nxt[0]] = launch(nxt[0])\n'
    '        continue\n'
    '    if len(procs) == len(jobs) and all(p.poll() is not None for p in procs.values()):\n'
    '        break\n'
    'for j, p in procs.items():\n'
    '    print(j, "exit code", p.returncode)\n'
    'for a in glob.glob("/kaggle/working/specdec_results/exp30_*/*_analysis.txt"):\n'
    '    print(a); print(open(a, encoding="utf-8").read())\n'))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(OUT / "exp30_kaggle.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
meta = {"id": f"{ACC}/specdec-exp30-{MODE}", "title": f"specdec exp30 {MODE}", "code_file": "exp30_kaggle.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print("wrote notebook", len(cells), "cells")
