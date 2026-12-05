"""Generate LaTeX for draft-5 figures from exp46 data (descriptive, no new runs).
  figures/heat_lang.tex   per-language heat table: CopyRecycle / best baseline on news and chat, three models
  figures/forest.tex      forest plot: CopyRecycle vs best baseline, other world vs Indic, news and chat, 95% CI
Run: python code/make_figs_d5.py
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "analyze"]
import exp46_final as t  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
GEN = os.path.join(ROOT, "figures")
MODELS = [("qwen3-4b", "kaggle_exp46_qwen3_4b_a", "Qwen3-4B"), ("qwen3-1.7b", "kaggle_exp46_qwen3_17b_a", "Qwen3-1.7B"),
          ("llama3.2-3b", "kaggle_exp46_llama32_3b_a_r2", "Llama-3.2-3B")]
TAX = json.load(open(os.path.join(RES, "theory_v2_features.json")))["TAX"]
LANGS = sorted([l for l in TAX if l != "English"], key=lambda l: TAX[l]) + ["Hinglish"]


def per_key():
    R = {}
    for m, d, _ in MODELS:
        folders = sorted(glob.glob(os.path.join(RES, d, "specdec_results", "exp46_*_s?of2")))
        rows = t.x43.load_rows(folders)
        t.e.LANGS = {k: None for k in sorted({r["lang"] for r in rows})}
        S = t.x18.speeds(rows, t.VARS)
        for (k, v), s in S.items():
            R[m, k, v] = s[0]
    return R


def cell(x):
    """Colour: green above 1, red below, intensity by distance (capped at 25%)."""
    d = min(abs(x - 1) / 0.25, 1)
    col = "copyc" if x >= 1 else "badc"
    return f"\\cellcolor{{{col}!{int(8 + 52 * d)}}}{x:.2f}"


def heat(R):
    L = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\columnwidth}{!}{%",
         r"\begin{tabular}{lc" + "cc" * len(MODELS) + "}", r"\toprule",
         r" & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, _, n in MODELS) + r" \\",
         "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(MODELS))),
         r"Language & Tax & " + " & ".join("News & Chat" for _ in MODELS) + r" \\", r"\midrule"]
    wins = tot = 0
    for l in LANGS:
        cells = []
        for m, _, _ in MODELS:
            for task in ("NEWS", "CHAT"):
                k = f"{task}|{l}"
                if (m, k, "L4cap") not in R:
                    cells.append("--")
                    continue
                r = R[m, k, "L4cap"] / max(R[m, k, b] for b in t.BASES)
                wins += r >= 1
                tot += 1
                cells.append(cell(r))
        tax = f"{TAX[l]:.1f}" if l in TAX else "--"
        L.append(f"{l} & {tax} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\caption{\textbf{Per-language gains.} \ours{} divided by the fastest of PLD, Goose and Token Recycling for "
          r"every language, task and model (blue: faster, red: slower; darker = larger gap). Languages are ordered by "
          r"their token tax (FLORES token ratio to English; Hinglish has no FLORES text). \ours{} is the fastest method in "
          + f"{wins} of {tot}" + r" cells.}", r"\label{tab:heat}", r"\end{table}"]
    return "\n".join(L), wins, tot


def forest():
    W = json.load(open(os.path.join(RES, "world_exp46.json")))
    cats = [("NEWS-Other", "News, other world"), ("NEWS-Indic", "News, Indic"),
            ("CHAT-Other", "Chat, other world"), ("CHAT-Indic", "Chat, Indic")]
    marks = [("copyc", "*"), ("recc", "square*"), ("retc", "triangle*")]
    L = [r"\begin{figure}[t]", r"\centering", r"\begin{tikzpicture}", r"\begin{axis}[",
         r"  width=0.86\columnwidth, height=4.4cm, xmin=0.96, xmax=1.22, ymin=0.4, ymax=4.6,",
         r"  ytick={1,2,3,4}, yticklabels={" + ",".join("{" + c[1] + "}" for c in reversed(cats)) + "},",
         r"  xlabel={\ours{} / best baseline (95\% CI)}, tick label style={font=\scriptsize}, label style={font=\footnotesize},",
         r"  legend style={font=\scriptsize, at={(0.5,1.03)}, anchor=south, draw=none, legend columns=3,",
         r"                /tikz/every even column/.append style={column sep=6pt}},",
         r"  grid=major, grid style={gray!15}]",
         r"\addplot[dashed, black!60, forget plot] coordinates {(1,0.4) (1,4.6)};"]
    for j, (m, _, name) in enumerate(MODELS):
        col, mk = marks[j]
        pts = []
        for i, (c, _) in enumerate(reversed(cats)):
            s = W[m]["split"][c]
            y = i + 1 + (0.22 - 0.22 * j)
            lo, hi = s["ci"]
            pts.append(f"({s['ratio']:.4f},{y:.2f}) -= ({s['ratio'] - lo:.4f},0) += ({hi - s['ratio']:.4f},0)")
        L.append(f"\\addplot[only marks, mark={mk}, mark size=1.8pt, color={col}, error bars/.cd, x dir=both, x explicit] "
                 "coordinates {" + " ".join(pts) + "};")
        L.append(f"\\addlegendentry{{{name}}}")
    L += [r"\end{axis}", r"\end{tikzpicture}",
          r"\caption{\textbf{Gains hold across the world's languages.} \ours{} over the best baseline (Goose in every "
          r"case) for six other world languages (Russian, Arabic, Thai, Japanese, Korean, Vietnamese) and six Indic ones "
          r"(Hindi, Bengali, Marathi, Tamil, Telugu, Hinglish), with 95\% bootstrap intervals.}",
          r"\label{fig:forest}", r"\end{figure}"]
    return "\n".join(L)


def main():
    os.makedirs(GEN, exist_ok=True)
    R = per_key()
    h, wins, tot = heat(R)
    open(os.path.join(GEN, "heat_lang.tex"), "w", encoding="utf-8").write(h + "\n")
    open(os.path.join(GEN, "forest.tex"), "w", encoding="utf-8").write(forest() + "\n")
    print(f"heat table: CopyRecycle fastest in {wins}/{tot} language-task-model cells")


if __name__ == "__main__":
    main()
