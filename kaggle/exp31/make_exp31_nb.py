"""Build kaggle/exp29_<model>/exp29_kaggle.ipynb (python make_exp29_nb.py 4b|17b <account>): unit tests -> trials -> indic and world jobs (two GPUs in parallel).
Account kaggle-user. Input = private dataset kaggle-user/specdec-heads: <model>/<exp17|exp16>_<job>/ (heads_exp12.pt,
target_answers.jsonl, choices.json; copied from the kaggle-user exp17 / kaggle-user exp16 outputs) and
exp19_<model>/exp19_<job>/ (exp19 result files, for the REPLICATE rule).
`python make_exp29_nb.py 4b|17b <account>` (the dataset <account>/specdec-heads must exist)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
import sys
MODEL = sys.argv[1]
CFG = {"4b": ("qwen3-4b", "exp17", "400"), "17b": ("qwen3-1.7b", "exp16", "600")}[MODEL]
OUT = HERE.parent / f"exp31_{MODEL}"
ACC = sys.argv[2]
OUT.mkdir(exist_ok=True)
CODE = HERE.parent.parent / "code"
FILES = ["exp1_eagle3_languages.py", "exp2_vocab_fix_notrain.py", "exp3_train_draft_head.py", "exp4_routed_wallclock.py",
         "exp10_train_time_test.py", "test_exp10_tt.py", "exp11_lora_margin.py", "exp12_wallclock_ablate.py",
         "exp13_adaptive_baselines.py", "test_exp13.py", "exp14_data_perlang_hybrid.py", "exp16_repair_vs_retrain.py", "exp18_ood_pld.py", "test_exp18.py", "exp19_mix.py", "test_exp19.py", "exp20_final.py", "test_exp20.py", "exp21_tree.py", "test_exp21.py", "exp22_compare.py", "test_exp22.py", "exp23_fertility_tree.py", "test_exp23.py", "exp24_fair.py", "test_exp24.py", "exp25_war.py", "test_exp25.py", "exp26_sweep.py", "exp29_goose.py", "test_exp29.py", "exp31_oursg.py", "test_exp31.py"]


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(True)}


cells = [
    {"cell_type": "markdown", "metadata": {}, "source": [f"# Experiment 31: ours + TR branches every round (ours_g) vs Goose-style ({CFG[0]}, account {ACC})\n"]},
    code_cell(
        '%pip install -q -U "transformers>=4.56" "datasets>=2.19" accelerate unidecode\n'
        'import os, glob, torch, time\n'
        'NB_START = time.time()  # Kaggle kills the session at 12 h: stop cleanly at 11.25 h, hard-stop at 11.6 h\n'
        'assert torch.cuda.is_available(), "No GPU"\n'
        'print(torch.cuda.device_count(), "GPU(s):", torch.cuda.get_device_name(0))\n'
        'os.environ["SPEC_RES"] = "/kaggle/working/specdec_results"\n'
        'os.makedirs(os.environ["SPEC_RES"], exist_ok=True)\n'
        'def one(pat):\n'
        '    f = sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True))\n'
        '    print(pat, "->", f)\n'
        '    assert f, "missing input " + pat\n'
        '    return f[0]\n'
        f'IN = {{j: os.path.dirname(one(f"{MODEL}/{CFG[1]}_{{j}}/heads_exp12.pt")) for j in ("indic", "world")}}\n'
        f'E19 = {{j: os.path.dirname(one(f"exp19_{MODEL}/exp19_{{j}}/indomain.jsonl")) for j in ("indic", "world")}}\n'
        'for j, d in IN.items():\n'
        '    for f in ("target_answers.jsonl", "choices.json"):\n'
        '        assert os.path.exists(os.path.join(d, f)), (j, f)\n'),
]
for name in FILES:
    text = (CODE / name).read_text(encoding="utf-8")
    assert "'''" not in text, name
    cells.append(code_cell(f"code = r'''{text}'''\nwith open(\"{name}\", \"w\", encoding=\"utf-8\") as f:\n    f.write(code)\nprint(\"{name} written\")\n"))
cells.append(code_cell(
    "import subprocess, time, os, glob, torch\n"
    'base = dict(os.environ, PYTHONUNBUFFERED="1", SPEC_RES="/kaggle/working/specdec_results")\n'
    'base["SPEC_DEADLINE"] = str(NB_START + 11.25 * 3600)\n'
    'subprocess.run(["python", "-u", "test_exp19.py"], check=True)\n'
    'subprocess.run(["python", "-u", "test_exp21.py"], check=True)\n'
    'subprocess.run(["python", "-u", "test_exp22.py"], check=True)\n'
    'subprocess.run(["python", "-u", "test_exp23.py"], check=True)\n'
    'subprocess.run(["python", "-u", "test_exp24.py"], check=True)\n'
    'subprocess.run(["python", "-u", "test_exp25.py"], check=True)\n'
    'subprocess.run(["python", "-u", "test_exp31.py"], check=True)\n'
    'common = dict(SPEC_TRAIN_PER_LANG="300", SPEC_MAX_LEN="512", SPEC_MAX_NEW="192", SPEC_STARTS="32", SPEC_TT_DEPTH="3",\n'
    '              SPEC_EPOCHS="2", SPEC_BATCH_GEN="8", SPEC_EXTRA="716", SPEC_N="40", SPEC_N_DEV="16",\n'
    f'              SPEC_N_TRAIN="{CFG[2]}", SPEC_CONFIG="{CFG[0]}", SPEC_N_OOD="40")\n'
    'jobs = {"indic": dict(SPEC_JOB="indic", SPEC_LANGSET="indic", SPEC_PREV=IN["indic"], SPEC_EXP19=E19["indic"]),\n'
    '        "world": dict(SPEC_JOB="world", SPEC_LANGSET="world", SPEC_VOCAB_MODE="perlang", SPEC_PER_LANG_CAP="2000",\n'
    '                      SPEC_PREV=IN["world"], SPEC_EXP19=E19["world"])}\n'
    'for j, extra in jobs.items():  # quick end-to-end trial of each job first\n'
    '    r = subprocess.run(["python", "-u", "exp31_oursg.py", "trial"],\n'
    '                       env=dict(base, **common, **extra, CUDA_VISIBLE_DEVICES="0"), capture_output=True, text=True)\n'
    '    print(j, "trial exit", r.returncode); print(r.stdout[-3000:]); print(r.stderr[-3000:])\n'
    '    assert r.returncode == 0, j + " trial failed"\n'
    'ngpu = torch.cuda.device_count()\n'
    'procs = {}\n'
    'def launch(j, gpu):\n'
    '    env = dict(base, **common, **jobs[j], CUDA_VISIBLE_DEVICES=str(gpu))\n'
    '    log = open(f"exp31_{j}.log", "w", encoding="utf-8")\n'
    '    return subprocess.Popen(["python", "-u", "exp31_oursg.py"], stdout=log, stderr=subprocess.STDOUT, env=env)\n'
    'order = list(jobs)\n'
    'if ngpu >= 2:\n'
    '    for g, j in enumerate(order):\n'
    '        procs[j] = launch(j, g)\n'
    'else:\n'
    '    procs[order[0]] = launch(order[0], 0)\n'
    'seen = {j: 0 for j in jobs}\n'
    'while True:\n'
    '    time.sleep(60)\n'
    '    if time.time() > NB_START + 11.6 * 3600:\n'
    '        print("hard stop at 11.6 h: ending the jobs so Kaggle saves the outputs", flush=True)\n'
    '        for p in procs.values():\n'
    '            p.terminate()\n'
    '        time.sleep(20)\n'
    '        break\n'
    '    for j in list(procs):\n'
    '        lines = open(f"exp31_{j}.log", encoding="utf-8", errors="ignore").read().splitlines()\n'
    '        for ln in lines[seen[j]:]:\n'
    '            if not any(s in ln for s in ("max_length", "clean_up_tokenization", "it/s]", "B/s]", "generated ")):\n'
    '                print(f"[{j}]", ln, flush=True)\n'
    '        seen[j] = len(lines)\n'
    '    if ngpu < 2 and procs[order[0]].poll() is not None and order[1] not in procs:\n'
    '        procs[order[1]] = launch(order[1], 0)\n'
    '    if len(procs) == len(jobs) and all(p.poll() is not None for p in procs.values()):\n'
    '        break\n'
    'for j, p in procs.items():\n'
    '    print(j, "exit code", p.returncode)\n'
    '    for a in glob.glob(f"/kaggle/working/specdec_results/exp31_{j}/*_analysis.txt"):\n'
    '        print(open(a, encoding="utf-8").read())\n'))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(OUT / "exp31_kaggle.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote notebook", len(cells), "cells")
