"""Build kaggle/exp11/exp11_kaggle.ipynb: unit test -> trial smoke -> full run, all in one kernel."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent.parent / "code"
FILES = ["exp1_eagle3_languages.py", "exp2_vocab_fix_notrain.py", "exp3_train_draft_head.py",
         "exp10_train_time_test.py", "test_exp10_tt.py", "exp11_lora_margin.py", "test_exp11.py"]


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(True)}


cells = [
    {"cell_type": "markdown", "metadata": {}, "source": (
        "# Experiment 11: LoRA on the EAGLE-3 body + margin loss, fixed support\n\n"
        "Recipe from exp10 (training-time test on target-generated answers) at larger scale, plus LoRA and a top-1 margin loss.\n"
        "Fixed in advance: margin passes if >= +0.03 step-2 conditional acceptance over `tt` in >= 3 of 5 Indic languages;\n"
        "LoRA passes if >= +0.05 in >= 3 languages or in both Hindi and Marathi.").splitlines(True)},
    code_cell(
        '%pip install -q -U "transformers>=4.56" "datasets>=2.19" accelerate\n'
        'import os, torch\n'
        'assert torch.cuda.is_available(), "No GPU"\n'
        'print(torch.cuda.get_device_name(0))\n'
        'os.environ["SPEC_RES"] = "/kaggle/working/specdec_results"\n'
        'os.makedirs(os.environ["SPEC_RES"], exist_ok=True)\n'),
]
for name in FILES:
    text = (CODE / name).read_text(encoding="utf-8")
    assert "'''" not in text, name
    cells.append(code_cell(f"code = r'''{text}'''\nwith open(\"{name}\", \"w\", encoding=\"utf-8\") as f:\n    f.write(code)\nprint(\"{name} written\")\n"))
cells.append(code_cell(
    "import subprocess, time, os\n"
    'base = dict(os.environ, PYTHONUNBUFFERED="1", SPEC_RES="/kaggle/working/specdec_results")\n'
    'subprocess.run(["python", "-u", "test_exp10_tt.py"], check=True)\n'
    'subprocess.run(["python", "-u", "test_exp11.py"], check=True)\n'
    'r = subprocess.run(["python", "-u", "exp11_lora_margin.py", "trial"], env=base, capture_output=True, text=True)\n'
    'print(r.stdout[-3000:]); print(r.stderr[-2000:])\n'
    'assert r.returncode == 0, "trial failed"\n'
    'env = dict(base, SPEC_TRAIN_PER_LANG="300", SPEC_MAX_LEN="512", SPEC_MAX_NEW="192", SPEC_STARTS="32", SPEC_TT_DEPTH="3",\n'
    '           SPEC_EPOCHS="2", SPEC_BATCH_GEN="8", SPEC_EXTRA="716", SPEC_N="40")\n'
    'logpath = "exp11_full.log"\n'
    'log = open(logpath, "w", encoding="utf-8")\n'
    'p = subprocess.Popen(["python", "-u", "exp11_lora_margin.py"], stdout=log, stderr=subprocess.STDOUT, env=env)\n'
    'seen = 0\n'
    'while p.poll() is None:\n'
    '    time.sleep(30)\n'
    '    lines = open(logpath, encoding="utf-8", errors="ignore").read().splitlines()\n'
    '    for ln in lines[seen:]:\n'
    '        if not any(w in ln for w in ("max_length", "clean_up_tokenization", "it/s]", "B/s]", "generated ")):\n'
    '            print(ln, flush=True)\n'
    '    seen = len(lines)\n'
    'lines = open(logpath, encoding="utf-8", errors="ignore").read().splitlines()\n'
    'for ln in lines[seen:]:\n'
    '    print(ln, flush=True)\n'
    'print("exit code:", p.returncode, flush=True)\n'
    'ana = os.path.join(os.environ["SPEC_RES"], "exp11", "exp11_analysis.txt")\n'
    'print(open(ana, encoding="utf-8").read() if os.path.exists(ana) else "no analysis file")\n'))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(HERE / "exp11_kaggle.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote notebook", len(cells), "cells")
