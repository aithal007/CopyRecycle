"""Build specdec_paper/kaggle/exp10/exp10_kaggle.ipynb from the current source files.

Usage: python specdec_paper/kaggle/exp10/make_exp10_nb.py [--full]
  default notebook runs the trial smoke test; --full runs the real 2x2.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent.parent / "code"
FULL = "--full" in sys.argv
FILES = ["exp1_eagle3_languages.py", "exp2_vocab_fix_notrain.py", "exp3_train_draft_head.py",
         "exp10_train_time_test.py", "test_exp10_tt.py"]


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(True)}


cells = [
    {"cell_type": "markdown", "metadata": {}, "source": (
        "# Experiment 10: fixed-support 2x2 (data x objective)\n\n"
        "Does EAGLE-3's training-time test improve conditional acceptance at fixed draft-vocabulary support?\n\n"
        "All trained variants share the `union_frozen` rows (published 32k rows frozen, new Indic rows trained), so\n"
        "vocabulary support is fixed and only conditional acceptance can change.\n\n"
        "2x2: data (Aya human answers vs target-generated answers) x objective (teacher-forced vs training-time test).\n\n"
        "Pass/fail rule: `tt_target` passes if step-2 conditional acceptance rises by >= 0.05 absolute over\n"
        "`tf_aya` in >= 3 of the 5 Indic languages and English tau drops by <= 2% relative.\n\n"
        f"Notebook mode: **{'full' if FULL else 'trial'}**."
    ).splitlines(True)},
    code_cell(
        '%pip install -q -U "transformers>=4.56" "datasets>=2.19" accelerate\n'
        'import os, torch\n'
        'assert torch.cuda.is_available(), "No GPU: kernel-metadata.json must set enable_gpu"\n'
        'print(torch.cuda.get_device_name(0))\n'
        'os.environ["SPEC_RES"] = "/kaggle/working/specdec_results"\n'
        'os.makedirs(os.environ["SPEC_RES"], exist_ok=True)\n'
        'print("saving to", os.environ["SPEC_RES"])\n'
    ),
]

for name in FILES:
    text = (CODE / name).read_text(encoding="utf-8")
    assert "'''" not in text, f"{name} contains a triple single quote"
    cells.append(code_cell(
        f"code = r'''{text}'''\n"
        f'with open("{name}", "w", encoding="utf-8") as f:\n'
        f"    f.write(code)\n"
        f'print("{name} written")\n'
    ))

run_mode = "full" if FULL else "trial"
cells.append(code_cell(
    "import subprocess, time, os\n"
    f'RUN = "{run_mode}"\n'
    'env = dict(os.environ, PYTHONUNBUFFERED="1", SPEC_RES="/kaggle/working/specdec_results")\n'
    'if RUN == "full":\n'
    '    env.update(SPEC_TRAIN_PER_LANG="200", SPEC_MAX_LEN="512", SPEC_MAX_NEW="192",\n'
    '               SPEC_STARTS="32", SPEC_TT_DEPTH="3", SPEC_EPOCHS="1", SPEC_BATCH_GEN="8", SPEC_EXTRA="716")\n'
    'args = ["python", "-u", "test_exp10_tt.py"]\n'
    'subprocess.run(args, check=True)\n'
    'args = ["python", "-u", "exp10_train_time_test.py"] + (["trial"] if RUN == "trial" else [])\n'
    'logpath = f"exp10_{RUN}.log"\n'
    'log = open(logpath, "w", encoding="utf-8")\n'
    'p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env)\n'
    'seen = 0\n'
    'while p.poll() is None:\n'
    '    time.sleep(30)\n'
    '    lines = open(logpath, encoding="utf-8", errors="ignore").read().splitlines()\n'
    '    for ln in lines[seen:]:\n'
    '        if not any(w in ln for w in ("max_length", "clean_up_tokenization", "it/s]", "B/s]")):\n'
    '            print(ln, flush=True)\n'
    '    seen = len(lines)\n'
    'lines = open(logpath, encoding="utf-8", errors="ignore").read().splitlines()\n'
    'for ln in lines[seen:]:\n'
    '    print(ln, flush=True)\n'
    'print("exit code:", p.returncode, flush=True)\n'
    'sub = "exp10_trial" if RUN == "trial" else "exp10"\n'
    'ana = os.path.join(os.environ["SPEC_RES"], sub, "exp10_analysis.txt")\n'
    'print(open(ana, encoding="utf-8").read() if os.path.exists(ana) else "no analysis file")'
))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "exp10_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, len(cells), "cells")
