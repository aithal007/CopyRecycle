import os
import sys

os.environ["SPEC_RES"] = os.path.join(os.environ.get("TEMP", "/tmp"), "exp10_smoke")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp10_train_time_test as x  # noqa: E402

p = os.path.join(os.environ["SPEC_RES"], "exp10", "qwen3-1.7b.jsonl")
assert os.path.exists(p), p
x.analyze(p, {v: 2077 for v in x.VARIANTS})
print("standalone analyze ok")
