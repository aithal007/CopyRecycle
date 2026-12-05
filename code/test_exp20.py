"""Unit tests for exp20: per-language choice rule and the `final` alias (no model needed).

Run:  python -u code/test_exp20.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp20_final as p  # noqa: E402


def row(lang, i, speeds):
    """One evaluate()-style row: plain 1 s for 100 tokens; variant v takes 1/speed s for 100 tokens."""
    r = {"lang": lang, "i": i, "tokens": 100, "time": {"plain": 1.0}, "rounds": {}, "same": {}, "ntok": {}}
    for v, s in speeds.items():
        r["time"][v], r["rounds"][v], r["same"][v], r["ntok"][v] = 1.0 / s, [[3, 2]], True, 100
    return r


def main():
    langs = list(p.e.LANGS)[:3]
    d = tempfile.mkdtemp()
    dev = os.path.join(d, "dev.jsonl")
    with open(dev, "w", encoding="utf-8") as f:
        for i in range(4):
            # lang0: head 2% better than mix@1 -> keep mix@1; lang1: head 10% better -> head; lang2: mix@3 best by 5% -> mix@3
            for l, s in zip(langs, ({"head": 1.02, "mix@1": 1.0, "mix@2": 0.9, "mix@3": 0.9},
                                    {"head": 1.10, "mix@1": 1.0, "mix@2": 1.05, "mix@3": 0.9},
                                    {"head": 0.80, "mix@1": 1.0, "mix@2": 1.01, "mix@3": 1.05})):
                f.write(json.dumps(row(l, i, s)) + "\n")
    ch, lines = p.choose(dev)
    assert ch == {langs[0]: "mix@1", langs[1]: "head", langs[2]: "mix@3"}, ch
    print("\n".join(lines))
    print("choose ok", flush=True)

    rows = [row(langs[0], 0, {"pld": 1.1, "big_pl": 1.2, "mix": 1.3}),
            row(langs[1], 0, {"pld": 1.1, "big_pl": 1.2, "mix": 1.3}),
            row(langs[2], 0, {"pld": 1.1, "big_pl": 1.2, "mix": 1.3, "final": 1.4})]
    rows[1]["div"] = {"big_pl": [5, 0.01, True]}
    p.with_final(rows, ch)
    assert rows[0]["time"]["final"] == rows[0]["time"]["mix"]
    assert rows[1]["time"]["final"] == rows[1]["time"]["big_pl"] and rows[1]["div"]["final"] == [5, 0.01, True]
    assert abs(rows[2]["time"]["final"] - 1 / 1.4) < 1e-12
    # a language missing from the choice falls back to mix@1
    r = [row(list(p.e.LANGS)[3], 0, {"pld": 1.1, "big_pl": 1.2, "mix": 1.3})]
    p.with_final(r, ch)
    assert r[0]["time"]["final"] == r[0]["time"]["mix"]
    print("with_final ok", flush=True)
    print("ALL EXP20 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
