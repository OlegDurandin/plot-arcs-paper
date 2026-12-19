"""Этап 3s, точка отсчёта для сопоставления тем (2026-12-19, решение пользователя по воротам проверки 11, п. 7.5).

Вопрос: сходство лучших пар тем субтитров и прозы (1 − JSD) — 0,26–0,47. Много это или мало? Точка отсчёта —
сходство тем двух LDA одного корпуса, обученных на тех же кусках с другим seed. Если межкорпусные пары не дотягивают
даже до плохо воспроизводимых тем одного корпуса, общих тем у корпусов нет.

Шаги:
  train    вторая модель каждого корпуса для каждого K: те же куски, словарь и гиперпараметры, что в v2, seed = seed_ref
  compare  сходство тем: seed 42 против seed_ref внутри корпуса, и субтитры против прозы (как в v2); отчёт

Основная мера внутри корпуса считается на том же общем словаре двух корпусов, что и межкорпусная (иначе меры
несравнимы); на полном словаре корпуса — для справки.

Запуск: .venv/bin/python src/s03s_seedref.py configs/s03s_seedref.yaml {train,compare} [--sample]
Выход:  models/s03s_seedref/, data/processed/s03s_seedref/, reports/03s_seedref[_sample].md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config  # noqa: E402
from s03s_arceology import match_topics  # noqa: E402
from s04_nulls import md as mdtab  # noqa: E402


def dirs(cfg, base, sample):
    sub = "sample" if sample else "full"
    return (ROOT / base["out_dir"] / sub, ROOT / base["models_dir"] / sub,
            ROOT / cfg["models_dir"] / sub, ROOT / cfg["out_dir"] / sub)


def Ks_of(base, sample):
    return base["train"]["sample_K"] if sample else base["train"]["K"]


def cmd_train(cfg, base, sample):
    import tomotopy as tp
    tc = base["train"]
    od, _, md, xd = dirs(cfg, base, sample)
    md.mkdir(parents=True, exist_ok=True)
    xd.mkdir(parents=True, exist_ok=True)
    iters = tc["sample_iterations"] if sample else tc["iterations"]
    for corp in ["subs", "prose"]:
        d = pd.read_parquet(od / corp / "train_docs.parquet")
        vocab = set(json.loads((od / corp / "vocab.json").read_text())["vocab"])
        for K in Ks_of(base, sample):
            f = md / f"lda_{corp}_K{K}_seed{cfg['seed_ref']}.bin"
            if f.exists():
                print("уже есть:", f)
                continue
            mdl = tp.LDAModel(k=K, alpha=tc["alpha"], eta=tc["eta"], seed=cfg["seed_ref"])
            for toks in d["tokens"]:
                w = [t for t in toks.split() if t in vocab]
                if w:
                    mdl.add_doc(w)
            mdl.burn_in = tc["burn_in"]
            mdl.optim_interval = tc["optim_interval"]
            t0 = time.time()
            for i in range(0, iters, 50):
                mdl.train(50, workers=tc["workers"])
                print(f"{corp} K={K} seed={cfg['seed_ref']} iter {i + 50}: ll/слово {mdl.ll_per_word:.4f} "
                      f"({time.time() - t0:.0f} с)", flush=True)
            mdl.save(str(f))
            tops = {str(k): [w for w, _ in mdl.get_topic_words(k, top_n=10)] for k in range(K)}
            (xd / f"topics_{corp}_K{K}_seed{cfg['seed_ref']}.json").write_text(
                json.dumps({"ll_per_word": mdl.ll_per_word, "top_words": tops}, ensure_ascii=False), encoding="utf-8")


def sim(ma, mb, vocab=None):
    """1 − JSD между темами двух моделей; vocab — ограничить общим словарём (иначе — пересечение словарей моделей)."""
    if vocab is None:
        return match_topics(ma, mb)[0]
    va, vb = list(ma.used_vocabs), list(mb.used_vocabs)
    ia = {w: i for i, w in enumerate(va)}
    ib = {w: i for i, w in enumerate(vb)}
    A = np.array([np.asarray(ma.get_topic_word_dist(k))[[ia[w] for w in vocab]] for k in range(ma.k)])
    B = np.array([np.asarray(mb.get_topic_word_dist(k))[[ib[w] for w in vocab]] for k in range(mb.k)])
    A /= A.sum(1, keepdims=True)
    B /= B.sum(1, keepdims=True)
    S = np.zeros((len(A), len(B)))
    for i in range(len(A)):
        M = 0.5 * (A[i] + B)
        with np.errstate(divide="ignore", invalid="ignore"):
            kl1 = np.nansum(np.where(A[i] > 0, A[i] * np.log2(A[i] / M), 0), 1)
            kl2 = np.nansum(np.where(B > 0, B * np.log2(B / M), 0), 1)
        S[i] = 1 - np.sqrt(np.clip(0.5 * (kl1 + kl2), 0, 1))
    return S


def mutual_best(S):
    b = S.argmax(1)
    return np.array([S[i, b[i]] for i in range(len(S)) if S[:, b[i]].argmax() == i])


def q(x):
    x = np.asarray(x)
    return {"n": len(x), "мин": x.min(), "10 %": np.percentile(x, 10), "медиана": np.median(x),
            "90 %": np.percentile(x, 90), "макс": x.max()}


def cmd_compare(cfg, base, sample):
    import tomotopy as tp
    _, bmd, md, xd = dirs(cfg, base, sample)
    xd.mkdir(parents=True, exist_ok=True)
    pct = cfg["threshold_percentile"]
    L = [f"# Этап 3s — точка отсчёта для сопоставления тем{' (выборочный прогон)' if sample else ''}\n",
         f"Две LDA одного корпуса: seed {base['seed']} (модели v2) и seed {cfg['seed_ref']} — те же куски, словарь и "
         "гиперпараметры. Сходство тем — 1 − расстояние Йенсена–Шеннона (log2). Основная мера внутри корпуса — на общем "
         "словаре двух корпусов, как у межкорпусного сопоставления (распределения слов перенормированы на этом "
         "словаре). Для каждой темы — сходство с ближайшей темой другой модели; «взаимные пары» — темы, ближайшие друг "
         "к другу в обе стороны.\n",
         f"Правило задано до просмотра: межкорпусная пара считается общей темой, если её сходство не ниже {pct}-го "
         "перцентиля сходства взаимных пар seed-против-seed менее устойчивого из двух корпусов.\n"]
    rows, summ = [], []
    for K in Ks_of(base, sample):
        m = {(c, s): tp.LDAModel.load(str((bmd if s == base["seed"] else md) /
                                          (f"lda_{c}_K{K}.bin" if s == base["seed"] else f"lda_{c}_K{K}_seed{s}.bin")))
             for c in ["subs", "prose"] for s in [base["seed"], cfg["seed_ref"]]}
        common = sorted(set(m["subs", base["seed"]].used_vocabs) & set(m["prose", base["seed"]].used_vocabs))
        X = sim(m["subs", base["seed"]], m["prose", base["seed"]], common)
        res = {"межкорпусное (субтитры × проза)": X}
        for c, nm in [("subs", "субтитры"), ("prose", "проза + фанфики")]:
            res[f"{nm}: seed × seed, общий словарь"] = sim(m[c, base["seed"]], m[c, cfg["seed_ref"]], common)
            res[f"{nm}: seed × seed, полный словарь"] = sim(m[c, base["seed"]], m[c, cfg["seed_ref"]])
        np.savez(xd / f"sim_K{K}.npz", **{f"s{i}": v for i, v in enumerate(res.values())}, names=list(res))
        for nm, S in res.items():
            for kind, v in [("ближайшая тема", S.max(1)), ("взаимные пары", mutual_best(S))]:
                rows.append({"K": K, "сравнение": nm, "что": kind, **q(v)})
        thr = min(np.percentile(mutual_best(res[f"{nm}: seed × seed, общий словарь"]), pct)
                  for nm in ["субтитры", "проза + фанфики"])
        xm = mutual_best(X)
        summ.append({"K": K, "порог": thr, "межкорпусных взаимных пар": len(xm), "из них ≥ порога": int((xm >= thr).sum()),
                     "лучшая межкорпусная пара": xm.max(), "общий словарь, лемм": len(common)})
    t = pd.DataFrame(rows)
    t.to_csv(xd / "seedref_summary.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(xd / "seedref_threshold.csv", index=False)
    for c in ["мин", "10 %", "медиана", "90 %", "макс"]:
        t[c] = t[c].map(lambda v: f"{v:.2f}")
    for c in ["порог", "лучшая межкорпусная пара"]:
        s[c] = s[c].map(lambda v: f"{v:.2f}")
    L.append("## Распределения сходства\n")
    L.append(mdtab(t) + "\n")
    L.append(f"## Межкорпусные пары против порога ({pct}-й перцентиль взаимных пар seed × seed, общий словарь)\n")
    L.append(mdtab(s) + "\n")
    rep = ROOT / "reports" / f"03s_seedref{'_sample' if sample else ''}.md"
    rep.write_text("\n".join(L), encoding="utf-8")
    print("отчёт:", rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("step", choices=["train", "compare"])
    ap.add_argument("--sample", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    base = load_config(ROOT / cfg["base_config"])
    {"train": cmd_train, "compare": cmd_compare}[a.step](cfg, base, a.sample)


if __name__ == "__main__":
    main()
