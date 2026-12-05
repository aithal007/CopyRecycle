"""Experiment 49: CopyRecycle on 17 further world languages, mostly low-resource (fixed in advance 2026-11-28 in
the experiment log, before any run).

Same methods, harness, budget and prompt counts as exp46 (pld, goose_off, tr, L4 = CopyRecycle without the router,
L4cap = CopyRecycle), text keys only (128 new tokens), SPEC_SCALE=2 (24 prompts per key):
  NEWS|<lang>   XL-Sum test article + summarisation instruction (as exp18/exp43)
  CHAT|<lang>   Aya dataset prompt in the language (as exp1/exp43)
  TRANS|<lang>  English FLORES-200 devtest paragraph -> <lang> (as exp42/exp43)
plus NEWS|English and CHAT|English as same-session controls.
Every method's reply and the plain reply are written to outputs.jsonl for every key (quality and degeneration checks).
Run:     SPEC_MODEL=qwen3-4b|qwen3-1.7b|llama3.2-3b SPEC_SCALE=2 SPEC_SHARD=k/N GOOSE_PATH=... python -u code/exp49_lowres.py
Analyse: python code/exp46_final.py analyze <folders...>
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp46_final as t  # noqa: E402

e, x18, x43, x39 = t.e, t.x18, t.x43, t.x39
TRIAL = t.TRIAL
# language: (XL-Sum file name, Aya language code, FLORES-200 code)
LR = {"Swahili": ("swahili", "swh", "swh_Latn"), "Amharic": ("amharic", "amh", "amh_Ethi"),
      "Yoruba": ("yoruba", "yor", "yor_Latn"), "Hausa": ("hausa", "hau", "hau_Latn"),
      "Somali": ("somali", "som", "som_Latn"), "Igbo": ("igbo", "ibo", "ibo_Latn"),
      "Persian": ("persian", "pes", "pes_Arab"), "Urdu": ("urdu", "urd", "urd_Arab"),
      "Pashto": ("pashto", "pbt", "pbt_Arab"), "Turkish": ("turkish", "tur", "tur_Latn"),
      "Kyrgyz": ("kyrgyz", "kir", "kir_Cyrl"), "Ukrainian": ("ukrainian", "ukr", "ukr_Cyrl"),
      "Serbian": ("serbian_cyrillic", "srp", "srp_Cyrl"), "Burmese": ("burmese", "mya", "mya_Mymr"),
      "Indonesian": ("indonesian", "ind", "ind_Latn"), "Nepali": ("nepali", "npi", "npi_Deva"),
      "Sinhala": ("sinhala", "sin", "sin_Sinh")}


def prompts(tok):
    import exp42_trace as x42
    n = x39.n_of(12)
    langs = ["Amharic"] if TRIAL else list(LR)
    for l in langs:
        x18.XLSUM[l] = LR[l][0]
    T = {}
    for l, v in x18.ood_prompts(tok, ([] if TRIAL else ["English"]) + langs, n).items():
        T[f"NEWS|{l}"] = v
    e.LANGS = {"English": "eng", **{l: LR[l][1] for l in LR}}      # fixed order: the shared rng depends on it
    for l, v in e.prompts(n).items():
        if not TRIAL or l in langs:
            T[f"CHAT|{l}"] = v[:n]
    x42.FLORES = {l: LR[l][2] for l in langs}
    try:
        T.update({k: v[:n] for k, v in x42.flores_prompts(n).items()})
    except Exception as ex:  # noqa: BLE001
        print("FLORES unavailable:", ex, flush=True)
    return {}, T


def main():
    x34, x3, x25, x23, w, x13 = x39.x34, x39.x3, x39.x25, x39.x23, x39.w, x39.x13
    k, nsh = x34.SHARD.split("/")
    folder = os.path.join(e.RES, f"exp49_{x34.MODEL}_s{k}of{nsh}" + ("_trial" if TRIAL else ""))
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    tok, model = t.load_model(x34)
    for p in model.parameters():
        p.requires_grad_(False)
    stop = set(x3.end_ids(tok))
    x25.WS = x23.word_starts(tok)
    drafters = t.drafters_for(tok, model)
    rec = t.Recorder(x13, w)
    rec.drafters = drafters
    _, T = prompts(tok)
    T = x34.shard(T)
    e.LANGS = {k_: None for k_ in T}
    print(f"[exp49] {x34.MODEL} variants {t.VARS}; keys {[(k_, len(v)) for k_, v in T.items()]} "
          f"({time.time() - t0:.0f}s)", flush=True)
    e.NEW_TOKENS = 32
    warm = w.prompt_ids(tok, "Hello")
    ref = w.plain(model, warm, stop)
    for v, d in drafters.items():
        resp, _ = x13.run(model, d, warm, stop, 0.0, False, "English")
        print(f"warm-up {v}: identical to plain {resp == ref}", flush=True)
    sets = lambda key: {v: (v, 0.0, False) for v in t.VARS}  # noqa: E731
    missing = []
    e.NEW_TOKENS = 32 if TRIAL else 128
    rec.out = {}
    x18.run_phase(model, tok, stop, T, drafters, sets, os.path.join(folder, "text.jsonl"), "text", missing)
    with open(os.path.join(folder, "outputs.jsonl"), "a", encoding="utf-8") as f:
        for key, ts in T.items():
            for i, text in enumerate(ts):
                o = rec.out.get(tuple(w.prompt_ids(tok, text)[0].tolist()))
                if o:
                    f.write(json.dumps({"lang": key, "i": i, **o}) + "\n")
    text = t.analyze([folder])
    if missing:
        text += f"\nPARTIAL: not run {missing}"
    with open(os.path.join(folder, "exp49_analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
