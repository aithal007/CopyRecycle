"""Exp48 analysis and figures: where CopyRecycle's accepted tokens come from.
Inputs: results/kaggle_exp48_<model>/specdec_results/exp48_<model>/rounds.jsonl
Outputs:
  results/exp48_sources.json      per key: tokens per round by source (C copy, R retrieval, M recycled, B bonus),
                                  share of rounds by match length, identical-to-plain count
  figures/sources.tex           figure: (a) accepted tokens per round by source, news, languages ordered by tax;
                                  (b) share of rounds handled by each router case
  figures/fig_case.pdf + gen/case.tex  colored-token case study (rendered by Edge so that Indic scripts are shaped)
Run: python code/analysis_exp48.py
"""
import glob
import html
import json
import os
import subprocess
import sys
import unicodedata

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
GEN = os.path.join(ROOT, "figures")
TAX = json.load(open(os.path.join(RES, "theory_v2_features.json")))["TAX"]
MODELS = {"qwen3-4b": ("Qwen/Qwen3-4B", "Qwen3-4B"), "llama3.2-3b": ("unsloth/Llama-3.1-8B-Instruct", "Llama-3.2-3B")}
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
COL = {"C": ("#cfe3f4", "#1f77b4"), "R": ("#d5efd5", "#2ca02c"), "M": ("#ffe2c6", "#ff7f0e"), "B": ("#eeeeee", "#9a9a9a")}


def load(m):
    fs = glob.glob(os.path.join(RES, f"kaggle_exp48_{m.replace('.', '')}*", "**", "rounds.jsonl"), recursive=True)
    return [json.loads(line) for f in fs for line in open(f, encoding="utf-8")]


def stats(recs):
    out = {}
    for r in recs:
        s = out.setdefault(r["key"], {"rounds": 0, "C": 0, "R": 0, "M": 0, "B": 0, "n0": 0, "n1": 0, "n2": 0,
                                      "same": 0, "prompts": 0})
        s["prompts"] += 1
        s["same"] += r["plain_same"]
        for nm, src in r["rounds"]:
            s["rounds"] += 1
            s["B"] += 1
            for c in src:
                s[c] += 1
            s["n0" if nm == 0 else "n1" if nm == 1 else "n2"] += 1
    for s in out.values():
        R = max(1, s["rounds"])
        s.update({f"{k}_pr": s[k] / R for k in "CRMB"}, **{f"{k}_share": s[k] / R for k in ("n0", "n1", "n2")})
        s["tau"] = s["C_pr"] + s["R_pr"] + s["M_pr"] + s["B_pr"]
    return out


def fig_sources(S, task="NEWS"):
    langs = sorted([k.split("|")[1] for k in S["qwen3-4b"] if k.startswith(task + "|") and k.split("|")[1] in TAX],
                   key=lambda l: TAX[l])

    def bars(m, field, col, label, first):
        st = S[m]
        co = " ".join(f"({l},{st[f'{task}|{l}'][field]:.3f})" for l in langs)
        return (f"\\addplot[fill={col}, draw=none] coordinates {{{co}}};" + (f"\\addlegendentry{{{label}}}" if first else ""))
    L = [r"\begin{figure*}[t]", r"\centering", r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.25cm}, width=0.343\textwidth, height=4.3cm,",
         r"  symbolic x coords={" + ",".join(langs) + "}, xtick=data,",
         r"  x tick label style={font=\scriptsize, rotate=40, anchor=north east}, tick label style={font=\scriptsize},",
         r"  label style={font=\footnotesize}, title style={font=\footnotesize, yshift=-1pt}, enlarge x limits=0.05, grid=major,",
         r"  grid style={gray!15}]"]
    for gi, (m, (_, name)) in enumerate(MODELS.items()):
        L.append(r"\nextgroupplot[ybar stacked, bar width=6pt, ymin=0, title={(" + "ab"[gi] + f") Tokens per round, {name}" + "},"
                 + (r" ylabel={Accepted tokens per round}," if gi == 0 else "")
                 + (r" legend style={font=\scriptsize, at={(0,1.27)}, anchor=south west, draw=none, legend columns=4, /tikz/every even column/.append style={column sep=5pt}}," if gi == 0 else "")
                 + "]")
        L.append(bars(m, "C_pr", "copyc", "copy spine", gi == 0))
        L.append(bars(m, "R_pr", "retc", "retrieval", gi == 0))
        L.append(bars(m, "M_pr", "recc", "recycled", gi == 0))
        L.append(bars(m, "B_pr", "grayc!50", "bonus (target)", gi == 0))
    L.append(r"\nextgroupplot[ybar stacked, bar width=6pt, ymin=0, ymax=1, title={(c) Router case per round, Qwen3-4B},"
             r" ylabel={Share of rounds}, legend style={font=\scriptsize, at={(0.5,1.27)}, anchor=south, draw=none, legend columns=3, /tikz/every even column/.append style={column sep=4pt}}]")
    L.append(bars("qwen3-4b", "n2_share", "copyc", "$n{\\ge}2$", True))
    L.append(bars("qwen3-4b", "n1_share", "copyc!40", "$n{=}1$", True))
    L.append(bars("qwen3-4b", "n0_share", "recc!70", "$n{=}0$", True))
    L += [r"\end{groupplot}", r"\end{tikzpicture}",
          r"\caption{\textbf{Where the accepted tokens come from} (news, T4; languages ordered by token tax). (a, b) Mean "
          r"accepted tokens per verification round, split by the source that drafted them; the bonus token is the "
          r"target's own. As the tax grows, the copy spine supplies more and more of each round, while recycled "
          r"predictions supply a roughly constant amount. (c) Share of rounds handled by each case of the match-length "
          r"router ($n$ = tokens matched; $n{\ge}2$: full spine, $n{=}1$: short spine plus recycling, $n{=}0$: recycling "
          r"only).}", r"\label{fig:sources}", r"\end{figure*}"]
    return "\n".join(L)


def pieces(tok, ids):
    """Text piece of every token (byte-level tokens that split a character are merged into the next one)."""
    out, prev = [], ""
    for k in range(len(ids)):
        cur = tok.decode(ids[:k + 1], skip_special_tokens=True)
        clean = cur.rstrip("\ufffd")
        out.append(clean[len(prev):] if clean.startswith(prev) else "")
        prev = clean if clean.startswith(prev) else prev
    # keep each akshara inside one span: a boundary may not fall before a combining mark or after a virama,
    # otherwise the browser cannot shape the cluster (the earlier token keeps the moved characters)
    for k in range(len(out) - 1):
        j = k + 1
        while j < len(out) and not out[j]:
            j += 1
        while j < len(out) and out[j] and (unicodedata.category(out[j][0]).startswith("M") or
                                            (out[k] and "VIRAMA" in unicodedata.name(out[k][-1], ""))):
            out[k] += out[j][0]
            out[j] = out[j][1:]
    return out


def case_html(examples):
    """examples: list of (label, [(piece, src) per token], rounds as list of index lists)."""
    css = ("@page{size:7.0in 1.8in;margin:0} body{font-family:'Nirmala UI','Segoe UI',sans-serif;font-size:10.5px;"
           "margin:6px 8px;line-height:1.95} .row{margin-bottom:3px;display:flex} .lab{font-weight:bold;font-size:10px;"
           "flex:0 0 66px;line-height:1.3;padding-top:3px} .lab small{font-weight:normal;color:#555} .txt{flex:1} "
           ".rd{border:1px solid #555;border-radius:3px;padding:0 1px;margin-right:2px;white-space:nowrap} "
           ".t{border-radius:2px} "
           ".key{font-size:9.5px;margin-top:2px} .sw{display:inline-block;width:10px;height:9px;border-radius:2px;"
           "margin:0 3px 0 10px;vertical-align:middle}")
    H = [f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>"]
    for label, toks, rounds in examples:
        name, sub = label.split(" ", 1)
        H.append(f"<div class='row'><span class='lab'>{html.escape(name)}<br><small>{html.escape(sub)}</small></span><span class='txt'>")
        for idx in rounds:
            H.append("<span class='rd'>" + "".join(
                f"<span class='t' style='background:{COL[toks[i][1]][0]};border-bottom:2px solid {COL[toks[i][1]][1]}'>"
                f"{html.escape(toks[i][0]).replace(' ', '&nbsp;')}</span>" for i in idx if toks[i][0]) + "</span> ")
        H.append("</span></div>")
    H.append("<div class='key'>" + "".join(f"<span class='sw' style='background:{COL[k][0]};border:1px solid {COL[k][1]}'></span>{n}"
                                           for k, n in (("C", "copy spine"), ("R", "retrieval chain"), ("M", "recycled prediction"),
                                                        ("B", "bonus token (target)")))
             + "&nbsp;&nbsp;&nbsp;one framed group = one verification round</div></body></html>")
    return "\n".join(H)


def case(recs_by_model, n_tok=34):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS["qwen3-4b"][0], local_files_only=True)
    recs = recs_by_model["qwen3-4b"]
    ex = []
    for lang in ("English", "Russian", "Hindi", "Telugu"):
        rs = [r for r in recs if r["key"] == f"NEWS|{lang}" and r["plain_same"]]
        if not rs:
            continue
        def build(r):
            src = []
            for _, s in r["rounds"]:
                src += list(s) + ["B"]
            toks = list(zip(pieces(tok, r["out"]), src))
            rounds, i = [], 0
            for _, s in r["rounds"]:
                k = len(s) + 1
                rounds.append(list(range(i, min(i + k, len(toks)))))
                i += k
                if i >= n_tok:
                    break
            # a round that starts inside a word splits it across frames; prefer examples where none does
            txt = ["".join(toks[j][0] for j in rd) for rd in rounds]
            def word(c):     # letters, digits and combining marks (Indic vowel signs, virama) continue a word
                return c.isalnum() or unicodedata.category(c).startswith("M")
            clean = all(not a or not b or not word(a[-1]) or not word(b[0]) for a, b in zip(txt, txt[1:]))
            return toks, rounds, clean
        best = None
        for r in sorted(rs, key=lambda r: -len(r["out"]) / max(1, len(r["rounds"]))):     # clearest example first
            toks, rounds, clean = build(r)
            if best is None:
                best = (r, toks, rounds)
            if clean:
                best = (r, toks, rounds)
                break
        r, toks, rounds = best
        tau = len(r["out"]) / max(1, len(r["rounds"]))
        ex.append((f"{lang} {tau:.1f} tok/round", toks, rounds))
    page = case_html(ex)
    hp = os.path.join(GEN, "case.html")
    open(hp, "w", encoding="utf-8").write(page)
    pdf = os.path.abspath(os.path.join(ROOT, "figures", "fig_case.pdf"))
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    "file:///" + os.path.abspath(hp).replace("\\", "/")], check=True, capture_output=True)
    tex = (r"\begin{figure*}[t]" "\n" r"\centering" "\n" r"\includegraphics[width=\textwidth]{fig_case.pdf}" "\n"
           r"\caption{\textbf{\ours{} at work} (Qwen3-4B, news summaries; the beginning of one reply per language, "
           r"identical to plain greedy decoding). Each framed group is one verification round; colours mark which "
           r"source drafted each accepted token. In high-fertility scripts a copied word is many tokens long, so one "
           r"round accepts far more tokens than in English: the token tax is refunded.}" "\n"
           r"\label{fig:case}" "\n" r"\end{figure*}" "\n")
    open(os.path.join(GEN, "case.tex"), "w", encoding="utf-8").write(tex)
    return [(e[0], len(e[2])) for e in ex]


def main():
    os.makedirs(GEN, exist_ok=True)
    R = {m: load(m) for m in MODELS}
    S = {m: stats(r) for m, r in R.items() if r}
    for m, s in S.items():
        same = sum(v["same"] for v in s.values())
        tot = sum(v["prompts"] for v in s.values())
        print(f"== {m}: identical to plain {same}/{tot}")
        for k in sorted(s, key=lambda k: (k.split("|")[0], TAX.get(k.split("|")[-1], 0))):
            v = s[k]
            print(f"  {k:16s} tau {v['tau']:.2f} | C {v['C_pr']:.2f} R {v['R_pr']:.2f} M {v['M_pr']:.2f} | "
                  f"n>=2 {v['n2_share']:.2f} n=1 {v['n1_share']:.2f} n=0 {v['n0_share']:.2f}")
    json.dump(S, open(os.path.join(RES, "exp48_sources.json"), "w"), indent=1)
    if len(S) == 2:
        open(os.path.join(GEN, "sources.tex"), "w", encoding="utf-8").write(fig_sources(S) + "\n")
        print("case study rows:", case(R))


if __name__ == "__main__":
    main()
