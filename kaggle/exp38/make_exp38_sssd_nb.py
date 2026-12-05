"""Build kaggle/exp35_<mode>[_<model>]/exp33_kaggle.ipynb: official Goose (pinned commit) vs ours_g; unit tests -> trial -> run.
`python make_exp35_nb.py qwen 4b|17b <account>`  (dataset <account>/specdec-heads, as exp29/exp31)
`python make_exp35_nb.py 8b|llama - <account>`   (no dataset)"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODE, MODEL, ACC = sys.argv[1], sys.argv[2], sys.argv[3]
CFG = {"4b": ("qwen3-4b", "exp17", "400"), "17b": ("qwen3-1.7b", "exp16", "600"), "-": ("qwen3-4b", "", "400")}[MODEL]
NAME = f"exp38_lang_sssd_{MODEL}"
OUT = HERE.parent / NAME
OUT.mkdir(exist_ok=True)
CODE = HERE.parent.parent / "code"
FILES = ["exp1_eagle3_languages.py", "exp2_vocab_fix_notrain.py", "exp3_train_draft_head.py", "exp4_routed_wallclock.py",
         "exp10_train_time_test.py", "test_exp10_tt.py", "exp11_lora_margin.py", "exp12_wallclock_ablate.py",
         "exp13_adaptive_baselines.py", "test_exp13.py", "exp14_data_perlang_hybrid.py", "exp16_repair_vs_retrain.py",
         "exp18_ood_pld.py", "exp19_mix.py", "exp20_final.py", "exp21_tree.py", "exp22_compare.py",
         "exp23_fertility_tree.py", "exp24_fair.py", "exp25_war.py", "test_exp25.py", "exp26_sweep.py",
         "exp27_sample_family.py", "exp29_goose.py", "test_exp29.py", "exp30_scale.py", "exp31_oursg.py", "test_exp31.py",
         "exp32_confirm.py", "exp35_ablate.py", "test_exp35.py", "exp33_official_goose.py", "test_exp33.py", "exp34_bench.py", "exp36_calib.py", "test_exp36.py", "exp37_fair.py", "test_exp37.py", "exp38_hybrid.py", "test_exp38.py"]
if MODE == "qwen":
    find_in = 'IN = {j: os.path.dirname(one(f"exp17_{j}/target_answers.jsonl")) for j in ("indic", "world")}\n'
elif MODE == "sample":
    find_in = 'IN = {j: os.path.dirname(one(f"exp17_{j}/target_answers.jsonl")) for j in ("indic", "world")}\n'
else:
    find_in = 'IN = {"indic": "", "world": ""}\n'
if MODE == "8b":
    jobs = '{"indic": dict(SPEC_JOB="indic", SPEC_LANGSET="indic", SPEC_PREV="")}'
    gpus = '{"indic": "0,1"}'
else:
    jobs = '{j: dict(SPEC_JOB=j, SPEC_LANGSET=j, SPEC_PREV=IN[j]) for j in ("indic", "world")}'
    gpus = '{"indic": "0", "world": "1" if torch.cuda.device_count() > 1 else "0"}'


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(True)}


cells = [
    {"cell_type": "markdown", "metadata": {}, "source": [f"# Experiment 38 (lang {MODEL}): calibrated tree, account {ACC}\n"]},
    code_cell(
        '%pip install -q -U "transformers>=4.56" "datasets>=2.19" accelerate unidecode "git+https://github.com/2kinto/GOOSE_Speculative_Decoding@c5c8bb370a6a949d2c694a778de938a8324b371e"\n'
        'import subprocess as _sp, sys as _sys, pathlib as _pl\n'
        '# official SSSD @ cafa179: its CMake accepts Python 3.9-3.12 only; Kaggle runs 3.13, so add a 3.13 check\n'
        '_sp.run(["git", "clone", "-q", "https://github.com/huawei-csl/sssd_speculator.git", "/kaggle/working/sssd_src"], check=True)\n'
        '_sp.run(["git", "-C", "/kaggle/working/sssd_src", "checkout", "-q", "cafa17938c1970c280d4dac57e527c02601c067b"], check=True)\n'
        '_cm = _pl.Path("/kaggle/working/sssd_src/sssd_speculator/CMakeLists.txt")\n'
        '_t = _cm.read_text()\n'
        '_a = "if (NOT Python_FOUND)\\n  message(FATAL_ERROR"\n'
        'assert _a in _t, "CMakeLists layout changed"\n'
        '_cm.write_text(_t.replace(_a, "if (NOT Python_FOUND)\\n  find_package(Python 3.13 EXACT COMPONENTS Interpreter Development QUIET)\\nendif()\\n" + _a))\n'
        '_r = _sp.run([_sys.executable, "-m", "pip", "install", "-q", "/kaggle/working/sssd_src"], capture_output=True, text=True)\n'
        'print("SSSD install exit", _r.returncode, _r.stdout[-2000:], _r.stderr[-3000:])\n'
        '_r = _sp.run([_sys.executable, "-c", "import sssd_speculator as S, os; w = S.Writer(index_file_path=\'/tmp/d.idx\', vocab_size=128); w.add_entry([9, 10, 11, 12]); w.finalize(); r = S.Reader(index_file_path=\'/tmp/d.idx\', vocab_size=128); print(\'SSSD smoke\', r.get_candidates(prefixes=[[9, 10]], decoding_lengths=[8], branch_lengths=[3], seq_ids=[0])[0])"], capture_output=True, text=True)\n'
        'print(_r.stdout, _r.stderr[-1500:])\n'
        'assert "SSSD smoke" in _r.stdout, "official SSSD did not build: stop here"\n'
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
        '    return f[0]\n' + find_in),
]
for name in FILES:
    text = (CODE / name).read_text(encoding="utf-8")
    assert "'''" not in text, name
    cells.append(code_cell(f"code = r'''{text}'''\nwith open(\"{name}\", \"w\", encoding=\"utf-8\") as f:\n    f.write(code)\nprint(\"{name} written\")\n"))
cells.append(code_cell(
    "import subprocess, time, os, glob, torch\n"
    'base = dict(os.environ, PYTHONUNBUFFERED="1", SPEC_RES="/kaggle/working/specdec_results")\n'
    'base["SPEC_DEADLINE"] = str(NB_START + 11.25 * 3600)\n'
    'for t in ("test_exp25.py", "test_exp29.py", "test_exp31.py", "test_exp33.py", "test_exp36.py", "test_exp37.py", "test_exp38.py"):\n'
    '    subprocess.run(["python", "-u", t], check=True)\n'
    'common = dict(SPEC_TRAIN_PER_LANG="300", SPEC_MAX_LEN="512", SPEC_MAX_NEW="192", SPEC_STARTS="32", SPEC_TT_DEPTH="3",\n'
    '              SPEC_EPOCHS="2", SPEC_BATCH_GEN="8", SPEC_EXTRA="716", SPEC_N="40", SPEC_N_DEV="16",\n'
    f'              SPEC_N_TRAIN="{CFG[2]}", SPEC_CONFIG="{CFG[0]}", SPEC_N_OOD="40", SPEC_MODE="lang")\n'
    f'jobs = {jobs}\n'
    f'gpus = {gpus}\n'
    'for j, extra in jobs.items():  # quick end-to-end trial of each job first\n'
    '    r = subprocess.run(["python", "-u", "exp38_hybrid.py", "trial"],\n'
    '                       env=dict(base, **common, **extra, CUDA_VISIBLE_DEVICES=gpus[j]), capture_output=True, text=True)\n'
    '    print(j, "trial exit", r.returncode); print(r.stdout[-3000:]); print(r.stderr[-3000:])\n'
    '    assert r.returncode == 0, j + " trial failed"\n'
    'procs = {}\n'
    'def launch(j):\n'
    '    log = open(f"exp38_{j}.log", "w", encoding="utf-8")\n'
    '    return subprocess.Popen(["python", "-u", "exp38_hybrid.py"], stdout=log, stderr=subprocess.STDOUT,\n'
    '                            env=dict(base, **common, **jobs[j], CUDA_VISIBLE_DEVICES=gpus[j]))\n'
    'order = list(jobs)\n'
    'parallel = len(order) > 1 and torch.cuda.device_count() > 1\n'
    'for j in (order if parallel else order[:1]):\n'
    '    procs[j] = launch(j)\n'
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
    '        lines = open(f"exp38_{j}.log", encoding="utf-8", errors="ignore").read().splitlines()\n'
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
    'for a in glob.glob("/kaggle/working/specdec_results/exp38_*/*_analysis.txt"):\n'
    '    print(a); print(open(a, encoding="utf-8").read())\n'))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(OUT / "exp38_kaggle.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
ds = [f"{ACC}/specdec-heads-4b"]
slug = NAME.replace("_", "-")
meta = {"id": f"{ACC}/specdec-{slug}", "title": f"specdec {slug}", "code_file": "exp38_kaggle.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": ds, "competition_sources": [], "kernel_sources": []}
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print("wrote", OUT.name, len(cells), "cells", meta["id"])
