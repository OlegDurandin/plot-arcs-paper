"""Этап 11 — пересчёты по итогам проверки кода и выводов (reports/11_audit.md).

Только готовые parquet этапов 2–6: моделей и запросов к API нет. Разделы отчёта:
  A. Спектр SVD без сглаживания: настоящие против перемешанных; устойчивость мод (split-half); lag-1 автокорреляция.
  B. Центроиды Уорда: точка отсчёта «настоящие против настоящих» (половины выборки) для r «настоящие против перемешанных».
  C. Доля текстов со структурой: доля обнаружений (lag1_p < 0,05), оценка Стори 1 − π0, число прошедших BH.
  D. Три сигнала на одних и тех же текстах (выборка LLM-дуг): p против перемешанных, контрасты начала и концовки,
     разница «форма − рассказ».
  E. Позиционная ошибка без эффекта ослабления: наблюдаемый контраст лексического сигнала против ожидаемого
     при одном ослаблении (наклон сигнала на LLM по позициям 1–19, z внутри текста).
  F. Паратекст в последнем сегменте прозы: доля и контраст «сказка − рассказ» без помеченных текстов.
  G. Различие дуг «сказка Афанасьева − форма»: перестановка меток по текстам и по кластерам (сюжет, сборник, автор).
  H. Что LLM ставит каноническим формулам: «мёд-пиво пил» против «жить-поживать».
  I. Счёт: тексты и запросы LLM, табл. 1 на одном наборе, незавершённые тексты.

Запуск: .venv/bin/python src/s11_audit.py configs/s11_audit.yaml
Выход:  reports/11_audit_numbers.md, data/processed/s11/*.parquet
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config  # noqa: E402
from s03_report import FORM_RU  # noqa: E402
from s04_nulls import ORDER, md, zscore  # noqa: E402
from s04_archetype_null import match, paa, prep, svd_modes, ward  # noqa: E402
from s05_ending import ci_auth, diff_ci, idx, llm_arcs  # noqa: E402
from s05_mean_arcs import LLM_RU, author_sums, shuffle_band  # noqa: E402
import s02_validate as V  # noqa: E402

REPORT = ROOT / "reports" / "11_audit_numbers.md"
OUT = ROOT / "data" / "processed" / "s11"


def f3(m, lo, hi):
    return f"{m:+.2f} [{lo:+.2f}; {hi:+.2f}]"


def rng_for(seed, k):
    return np.random.default_rng([seed, k])


def lag1(Z):
    a, b = Z[:, :-1], Z[:, 1:]
    return ((a - a.mean(1, keepdims=True)) * (b - b.mean(1, keepdims=True))).sum(1) / (Z.shape[1] - 1)


def shuffled(X, rng):
    return np.take_along_axis(X, np.argsort(rng.random(X.shape), 1), 1)


# ---------------------------------------------------------------- A
def sec_svd(cfg, arcs, L):
    sc = cfg["svd"]
    rng = rng_for(cfg["seed"], 1)
    L.append("## A. Спектр SVD без сглаживания (полный корпус, тексты ≤ 20 на автора, N = 20)\n")
    L.append("Доля дисперсии первых мод после вычитания средней дуги; перемешанные — те же тексты, сегменты переставлены "
             f"(1 повтор). Устойчивость — |r| формы моды между двумя случайными половинами текстов ({sc['split_halves']} "
             "разбиений, моды сопоставлены по |r|; среднее [мин]). lag 1 — средняя автокорреляция соседних сегментов "
             "z-дуги (на z внутри текста это ковариация соседних позиций).\n")
    rows, store = [], []
    for s_ in sc["signals"]:
        X = np.vstack(arcs[s_].to_numpy()).astype(np.float64)
        X = X[X.std(1) > 0]
        Z = zscore(X)
        Zs = zscore(shuffled(X, rng))
        k = sc["modes"]
        vr, Vr, _ = svd_modes(Z, k)
        vs, Vs, _ = svd_modes(Zs, k)
        sh = []
        for _ in range(sc["split_halves"]):
            p = rng.permutation(len(Z))
            _, Va, _ = svd_modes(Z[p[: len(p) // 2]], k)
            _, Vb, _ = svd_modes(Z[p[len(p) // 2:]], k)
            r_, _ = match(Va, Vb)
            sh.append(np.abs(r_))
        sh = np.array(sh)
        shs = []
        for _ in range(5):
            p = rng.permutation(len(Zs))
            _, Va, _ = svd_modes(Zs[p[: len(p) // 2]], k)
            _, Vb, _ = svd_modes(Zs[p[len(p) // 2:]], k)
            r_, _ = match(Va, Vb)
            shs.append(np.abs(r_))
        shs = np.array(shs)
        l1, l1s = lag1(Z).mean(), lag1(Zs).mean()
        for i in range(k):
            rows.append({"сигнал": s_, "мода": i + 1, "доля дисперсии: настоящие": f"{vr[i]:.3f}",
                         "перемешанные": f"{vs[i]:.3f}",
                         "split-half |r|: настоящие": f"{sh[:, i].mean():.3f} [{sh[:, i].min():.3f}]",
                         "split-half |r|: перемешанные": f"{shs[:, i].mean():.2f} [{shs[:, i].min():.2f}]"})
            store.append(dict(signal=s_, mode=i + 1, var_real=vr[i], var_shuf=vs[i], sh_real=sh[:, i].mean(),
                              sh_shuf=shs[:, i].mean(), lag1_real=l1, lag1_shuf=l1s, n=len(Z)))
        rows.append({"сигнал": s_, "мода": "lag 1", "доля дисперсии: настоящие": f"{l1:+.3f}",
                     "перемешанные": f"{l1s:+.3f}", "split-half |r|: настоящие": f"текстов {len(Z)}",
                     "split-half |r|: перемешанные": ""})
    L.append(md(pd.DataFrame(rows)) + "\n")
    L.append("У перемешанных z-дуг спектр плоский (≈ 1/19 на моду: z внутри текста оставляет 19 степеней свободы), "
             "моды не воспроизводятся между половинами. У настоящих первые моды выше плоского уровня и воспроизводятся.\n")
    return pd.DataFrame(store)


# ---------------------------------------------------------------- B
def sec_ward(cfg, arcs, ncfg, L):
    wc = cfg["ward_ref"]
    rng = rng_for(cfg["seed"], 2)
    frac = ncfg["arc"]["ma_frac"]
    widx = np.concatenate([g.sample(min(len(g), wc["per_form"]), random_state=cfg["seed"]).index.to_numpy()
                           for _, g in arcs.groupby("fk")])
    L.append("## B. Центроиды Уорда: точка отсчёта «настоящие против настоящих»\n")
    L.append(f"Та же подвыборка, что в этапе 4 (до {wc['per_form']} текстов на форму), скользящее среднее {frac} длины, "
             f"PAA {wc['paa_points']} точек, k = {wc['k']}. Подвыборка {wc['splits']} раз делится пополам; центроиды "
             "половин сопоставляются по r (венгерский алгоритм). Так же для двух половин перемешанных дуг и для пары "
             "«половина настоящих — половина перемешанных».\n")
    rows = []
    for s_ in ["clf"]:
        X = np.vstack(arcs.loc[widx, s_].to_numpy()).astype(np.float64)
        X = X[X.std(1) > 0]
        Pr = paa(prep(X, "ma", frac), wc["paa_points"])
        Ps = paa(prep(shuffled(X, rng), "ma", frac), wc["paa_points"])
        rr, ss, rs = [], [], []
        for _ in range(wc["splits"]):
            p = rng.permutation(len(Pr))
            a, b = p[: len(p) // 2], p[len(p) // 2:]
            _, ca, _, _, _ = ward(Pr[a], [2, 10], wc["k"])
            _, cb, _, _, _ = ward(Pr[b], [2, 10], wc["k"])
            _, sa, _, _, _ = ward(Ps[a], [2, 10], wc["k"])
            _, sb, _, _, _ = ward(Ps[b], [2, 10], wc["k"])
            rr.append(match(ca, cb)[0]); ss.append(match(sa, sb)[0]); rs.append(match(ca, sb)[0])
        for nm, v in [("настоящие − настоящие", rr), ("перемешанные − перемешанные", ss), ("настоящие − перемешанные", rs)]:
            v = np.array(v)
            rows.append({"сигнал": s_, "пара половин": nm, "r центроидов, среднее": f"{v.mean():.2f}",
                         "мин–макс по кластерам и разбиениям": f"{v.min():.2f}–{v.max():.2f}"})
    L.append(md(pd.DataFrame(rows)) + "\n")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C
def sec_storey(cfg, arcs, ncfg, L):
    lam = cfg["storey_lambda"]
    met = pd.read_parquet(ROOT / ncfg["out_dir"] / "full" / "metrics_N20.parquet",
                          columns=["doc_id", "clf_lag1_p", "rsl_lag1_p"])
    d = arcs[["doc_id", "fk"]].merge(met, on="doc_id")
    nperm = ncfg["perm_null"]["n_perm"]
    L.append("## C. Доля текстов со структурой: обнаружения против оценки Стори\n")
    L.append(f"Тест связности — lag 1 против {nperm} перестановок сегментов (этап 4), p ≥ 1/{nperm + 1}. "
             f"«Обнаружено» — p < 0,05. 1 − π0 — оценка Стори доли текстов, для которых нулевая гипотеза неверна "
             f"(λ = {lam}): π0 = #(p > λ) / ((1 − λ)·m). BH — число текстов, прошедших поправку Бенджамини — Хохберга "
             "на уровне 0,05 внутри формы.\n")
    rows = []
    for s_ in ["clf", "rsl"]:
        for f in [f for f in ORDER if (d["fk"] == f).any()]:
            p = d.loc[d["fk"] == f, f"{s_}_lag1_p"].dropna().to_numpy()
            m = len(p)
            pi0 = min(1.0, (p > lam).sum() / ((1 - lam) * m))
            ps = np.sort(p)
            bh = np.nonzero(ps <= 0.05 * np.arange(1, m + 1) / m)[0]
            rows.append({"сигнал": s_, "форма": FORM_RU[f], "текстов": m, "обнаружено (p < 0,05)": f"{(p < 0.05).mean():.0%}",
                         "1 − π0 (Стори)": f"{1 - pi0:.0%}", "прошли BH": int(bh.max() + 1) if len(bh) else 0})
    L.append(md(pd.DataFrame(rows)) + "\n")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- общая подготовка выборки LLM-дуг
def llm_sample(cfg, acfg, arcs_all):
    docs, T = llm_arcs(acfg)
    lex = arcs_all.set_index("doc_id")
    Zl = zscore(T)
    Zc = zscore(np.vstack(lex.loc[docs["doc_id"], "clf"].to_numpy()).astype(np.float64))
    Zr = zscore(np.vstack(lex.loc[docs["doc_id"], "rsl"].to_numpy()).astype(np.float64))
    ok = ~(np.isnan(Zl).any(1) | np.isnan(Zc).any(1) | np.isnan(Zr).any(1))
    ok &= docs["stratum"].isin(cfg["llm_groups"]).to_numpy()
    return docs[ok].reset_index(drop=True), {"llm": Zl[ok], "clf": Zc[ok], "rsl": Zr[ok]}, docs, T


# ---------------------------------------------------------------- D
def sec_three(cfg, docs, Z, L):
    rng = rng_for(cfg["seed"], 4)
    zc = cfg["zones"]
    B, R = cfg["bootstrap"], cfg["n_shuffle"]
    mid = idx(zc["middle"])
    zones = {"начало z(1–2)": idx(zc["begin"]), "z(18–19)": idx(zc["end_wo_last"]), "z(20)": idx(zc["end_last"])}
    au = docs["author_id"].astype(str).to_numpy()
    st = (docs["stratum"] == "story").to_numpy()
    L.append("## D. Три сигнала на одних и тех же текстах (выборка LLM-дуг)\n")
    L.append("Тексты, у которых есть все три дуги (LLM, классификатор, RuSentiLex) по тем же 20 сегментам; повести и "
             "романы исключены (LLM видела отрывки). Контраст — среднее z(зона) − среднее z(3–17). p — средняя дуга против "
             f"{R} средних дуг тех же текстов с переставленными сегментами (статистика — сумма квадратов). ДИ — "
             f"пуассоновский бутстрэп по авторам/сюжетам (B = {B}); «− рассказ» — независимые группы.\n")
    rows, store = [], []
    sig_ru = {"llm": "LLM", "clf": "классификатор", "rsl": "RuSentiLex"}
    for g in cfg["llm_groups"]:
        m_ = (docs["stratum"] == g).to_numpy()
        for s_, nm in sig_ru.items():
            Zg = Z[s_][m_]
            S, n = author_sums(Zg, au[m_])
            mean = S.sum(0) / n.sum()
            band = shuffle_band(Zg, rng, R)
            p = (np.sum((band ** 2).sum(1) >= (mean ** 2).sum()) + 1) / (R + 1)
            row = {"группа": LLM_RU[g], "текстов": int(m_.sum()), "сигнал": nm, "p против перемешанных": f"{p:.3f}"}
            for zn, ii in zones.items():
                c = Z[s_][:, ii].mean(1) - Z[s_][:, mid].mean(1)
                row[zn + " − середина"] = f3(*ci_auth(c[m_], au[m_], rng, B))
                if g != "story":
                    dd = diff_ci(c[m_], au[m_], c[st], au[st], rng, B)
                    row[zn + ": − рассказ"] = f3(*dd)
                    store.append(dict(group=g, signal=s_, zone=zn, minus_story=dd[0], lo=dd[1], hi=dd[2], p=p))
            rows.append(row)
    L.append(md(pd.DataFrame(rows).fillna("")) + "\n")
    return pd.DataFrame(store)


# ---------------------------------------------------------------- E
def sec_atten(cfg, docs, Z, L):
    rng = rng_for(cfg["seed"], 5)
    zc = cfg["zones"]
    B = cfg["bootstrap"]
    mid = idx(zc["middle"])
    fit = idx(cfg["attenuation"]["fit_positions"])
    L.append("## E. Позиционная ошибка сверх ослабления\n")
    L.append("Слабый измеритель сжимает любой контраст в β раз (β — наклон z-сигнала на z-LLM внутри текста). Поэтому "
             "остаток «LLM − откалиброванный сигнал» растёт там, где растёт сама LLM-дуга, даже без позиционной ошибки. "
             f"Проверка: β оценивается на позициях {cfg['attenuation']['fit_positions'][0]}–"
             f"{cfg['attenuation']['fit_positions'][1]} (без последнего сегмента) по всем текстам группы; ожидаемый "
             "контраст сигнала = β · контраст LLM. Разница «наблюдается − ожидается» < 0 означает, что сигнал занижает "
             "зону сильнее, чем объясняет общая слабость. ДИ — пуассоновский бутстрэп по авторам/сюжетам с переоценкой β.\n")
    au = docs["author_id"].astype(str).to_numpy()
    rows, store = [], []
    for g in cfg["llm_groups"]:
        m_ = (docs["stratum"] == g).to_numpy()
        a_, inv = np.unique(au[m_], return_inverse=True)
        zl = Z["llm"][m_]
        for s_ in ["clf", "rsl"]:
            zs = Z[s_][m_]
            # суммы по кластерам для наклона и контрастов
            sxy = np.bincount(inv, (zs[:, fit] * zl[:, fit]).sum(1), len(a_))
            sxx = np.bincount(inv, (zl[:, fit] ** 2).sum(1), len(a_))
            for zn, ii in [("z(20)", idx(zc["end_last"])), ("z(18–19)", idx(zc["end_wo_last"])), ("начало z(1–2)", idx(zc["begin"]))]:
                cl = zl[:, ii].mean(1) - zl[:, mid].mean(1)
                cs = zs[:, ii].mean(1) - zs[:, mid].mean(1)
                Sl, Ss, n = (np.bincount(inv, v, len(a_)) for v in (cl, cs, np.ones(len(cl))))
                beta = sxy.sum() / sxx.sum()
                obs, exp = Ss.sum() / n.sum(), beta * Sl.sum() / n.sum()
                W = rng.poisson(1.0, (B, len(a_))).astype(float)
                bb = (W @ sxy) / (W @ sxx)
                bo, bl = (W @ Ss) / (W @ n), (W @ Sl) / (W @ n)
                bd = bo - bb * bl
                rows.append({"группа": LLM_RU[g], "текстов": int(m_.sum()), "сигнал": s_, "зона − середина": zn,
                             "β": f"{beta:.2f} [{np.percentile(bb, 2.5):.2f}; {np.percentile(bb, 97.5):.2f}]",
                             "контраст LLM": f"{Sl.sum() / n.sum():+.2f}",
                             "наблюдается": f3(obs, np.percentile(bo, 2.5), np.percentile(bo, 97.5)),
                             "ожидается при ослаблении": f"{exp:+.2f}",
                             "разница": f3(obs - exp, np.percentile(bd, 2.5), np.percentile(bd, 97.5))})
                store.append(dict(group=g, signal=s_, zone=zn, beta=beta, obs=obs, exp=exp, diff=obs - exp,
                                  lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5)))
    L.append(md(pd.DataFrame(rows)) + "\n")
    return pd.DataFrame(store)


# ---------------------------------------------------------------- F
def sec_paratext(cfg, acfg, docs, Z, L):
    rng = rng_for(cfg["seed"], 6)
    pc = cfg["paratext"]
    zc = cfg["zones"]
    mid, last = idx(zc["middle"]), idx(zc["end_last"])
    key = pd.read_parquet(ROOT / acfg["out_dir"] / "arcs_key.parquet", columns=["doc_id", "seg", "text"])
    tail = key[key["seg"] == 19].set_index("doc_id")["text"].str.slice(-pc["tail_chars"])
    pats = [re.compile(p) for p in pc["patterns"]]
    flag = tail.apply(lambda t: any(p.search(t) for p in pats))
    docs = docs.assign(para=flag.reindex(docs["doc_id"]).fillna(False).to_numpy())
    au = docs["author_id"].astype(str).to_numpy()
    c = Z["llm"][:, last].mean(1) - Z["llm"][:, mid].mean(1)
    L.append("## F. Паратекст в последнем сегменте (выборка LLM-дуг)\n")
    L.append(f"Последние {pc['tail_chars']} знаков последнего сегмента проверяются шаблонами из configs/s11_audit.yaml "
             "(дата, год, «продолжение следует», хэштег, фото/иллюстрация, ссылка, копирайт, «из цикла», примечание). "
             "Шаблоны грубые: часть срабатываний — дата внутри сюжета.\n")
    rows = []
    for g in cfg["llm_groups"]:
        m_ = (docs["stratum"] == g).to_numpy()
        rows.append({"группа": LLM_RU[g], "текстов": int(m_.sum()), "помечено": int(docs.loc[m_, "para"].sum()),
                     "доля": f"{docs.loc[m_, 'para'].mean():.1%}"})
    L.append(md(pd.DataFrame(rows)) + "\n")
    ta = (docs["stratum"] == "afanasyev").to_numpy()
    rows = []
    for nm, keep in [("все рассказы", np.ones(len(docs), bool)), ("без помеченных", ~docs["para"].to_numpy())]:
        sm = (docs["stratum"] == "story").to_numpy() & keep
        rows.append({"рассказы": nm, "текстов": int(sm.sum()),
                     "z(20) − середина: сказка − рассказ (LLM)": f3(*diff_ci(c[ta], au[ta], c[sm], au[sm], rng, cfg["bootstrap"]))})
    L.append(md(pd.DataFrame(rows)) + "\n")
    ex = docs[docs["para"] & docs["stratum"].isin(["story", "novella", "fanfic"])].head(8)
    L.append("Примеры помеченных концовок (последние 120 знаков):\n")
    for _, r in ex.iterrows():
        L.append(f"- {r['stratum']}: …{tail[r['doc_id']][-120:].replace(chr(10), ' ').replace('|', '/')}")
    L.append("")
    return docs[["doc_id", "stratum", "para"]]


# ---------------------------------------------------------------- G
def sec_clusterperm(cfg, docs, Z, L):
    rng = rng_for(cfg["seed"], 7)
    P = cfg["n_perm"]
    zl = Z["llm"]
    L.append("## G. Различие дуг «сказка Афанасьева − форма»: перестановка по текстам и по кластерам\n")
    L.append("Статистика — квадрат евклидова расстояния между средними LLM-дугами групп (по всем 20 позициям и без "
             "позиции 20). По текстам — переставляются метки текстов; по кластерам — метки сюжетов (сказки Афанасьева), "
             f"сборников (fairytalez) и авторов (проза) целиком, число кластеров в группах сохраняется. {P} перестановок.\n")
    rows = []
    ta = (docs["stratum"] == "afanasyev").to_numpy()
    for g in [g for g in cfg["llm_groups"] if g != "afanasyev"]:
        m_ = ta | (docs["stratum"] == g).to_numpy()
        X = zl[m_]
        lab = ta[m_]
        cl = docs.loc[m_, "author_id"].astype(str).to_numpy()
        cu, inv = np.unique(cl, return_inverse=True)
        clab = np.zeros(len(cu), bool)
        clab[inv[lab]] = True
        for cols, cname in [(np.arange(20), "все 20"), (np.arange(19), "без 20")]:
            Xc = X[:, cols]

            def stat(lb):
                return ((Xc[lb].mean(0) - Xc[~lb].mean(0)) ** 2).sum()
            s0 = stat(lab)
            pt = np.array([stat(rng.permutation(lab)) for _ in range(P)])
            pc_ = np.array([stat(rng.permutation(clab)[inv]) for _ in range(P)])
            rows.append({"пара": f"сказка Афанасьева − {LLM_RU[g]}", "позиции": cname, "кластеров": f"{clab.sum()} / {(~clab).sum()}",
                         "D²": f"{s0:.3f}", "p, по текстам": f"{(np.sum(pt >= s0) + 1) / (P + 1):.4f}",
                         "p, по кластерам": f"{(np.sum(pc_ >= s0) + 1) / (P + 1):.4f}"})
    L.append(md(pd.DataFrame(rows)) + "\n")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- H
def sec_formula(cfg, ecfg, L):
    fp = cfg["formula_probe"]
    out = ROOT / ecfg["out_dir"]
    x = pd.read_parquet(out / "sent_key.parquet").merge(V.read_ann(out / f"sent__{ecfg['models']['main']}.csv"), on="uid")
    x = x[(x["kind"] == "sentence") & (x["skip"] == 0) & ~x["is_editorial"] & (x["group"] == "tale") & x["in_block_strict"]]
    feast, live = re.compile(fp["feast"], re.I), re.compile(fp["live"], re.I)
    x = x.assign(kind2=np.where(x["text"].str.contains(feast), "«мёд-пиво пил», «по усам текло»",
                                np.where(x["text"].str.contains(live), "«жить-поживать», «добра наживать»", "прочие формулы")))
    L.append("## H. Тональность канонических формул по LLM (предложения формульного блока, строгий список)\n")
    L.append("Если бы LLM ставила плюс за жанровый маркер, формула «мёд-пиво пил» (маркер конца сказки без события) "
             "получала бы столько же, сколько «жить-поживать» (описание благополучия).\n")
    rows = []
    for k, g in x.groupby("kind2"):
        rows.append({"формула": k, "предложений": len(g), "средняя оценка": f"{g['tone'].mean():+.2f}",
                     "доля 0": f"{(g['tone'] == 0).mean():.0%}", "доля ≥ +1": f"{(g['tone'] >= 1).mean():.0%}",
                     "доля +2": f"{(g['tone'] == 2).mean():.0%}"})
    L.append(md(pd.DataFrame(rows)) + "\n")
    L.append("Примеры «мёд-пиво пил»:\n")
    for _, r in x[x["kind2"].str.startswith("«мёд")].head(6).iterrows():
        L.append(f"- ({r['tone']:+d}) {r['text'][:140].replace('|', '/')}")
    L.append("")


# ---------------------------------------------------------------- I
def sec_counts(cfg, acfg, ecfg, arcs_all, docs_all, T_all, L):
    L.append("## I. Счёт\n")
    ao = ROOT / acfg["out_dir"]
    key = pd.read_parquet(ao / "arcs_key.parquet", columns=["uid", "doc_id", "stratum"])
    an = V.read_ann(ao / f"arcs__{acfg['models']['main']}.csv")
    k2 = key.merge(an, on="uid", how="left")
    Zl = zscore(T_all)
    flat = np.isnan(Zl).any(1)
    rows = []
    for g, gk in k2.groupby("stratum"):
        nd = gk["doc_id"].nunique()
        nskip_docs = gk.groupby("doc_id")["skip"].sum().gt(0).sum()
        dm = (docs_all["stratum"] == g).to_numpy()
        rows.append({"группа": LLM_RU[g], "текстов размечено": nd, "запросов": len(gk), "текстов с отказом модели": int(nskip_docs),
                     "дуга постоянна": int(flat[dm].sum()), "в анализе": int((dm & ~flat).sum())})
    df = pd.DataFrame(rows)
    tot = {"группа": "всего", **{c: int(df[c].sum()) for c in df.columns if c != "группа"}}
    L.append("### Выборка LLM-дуг\n")
    L.append(md(pd.concat([df, pd.DataFrame([tot])])) + "\n")
    eo = ROOT / ecfg["out_dir"]
    sk = pd.read_parquet(eo / "sent_key.parquet", columns=["uid", "kind"])
    sa = V.read_ann(eo / f"sent__{ecfg['models']['main']}.csv")
    s2 = sk.merge(sa, on="uid", how="left")
    L.append(f"Разметка концовок по предложениям: ключ {len(sk)} единиц, ответов {len(sa)}, skip {int((s2['skip'] == 1).sum())}; "
             "по видам: " + ", ".join(f"{k} {v}" for k, v in s2["kind"].value_counts().items()) + ".\n")
    L.append("### Табл. 1 на одном наборе (тексты ≤ 20 на автора)\n")
    cap = arcs_all[arcs_all["within_author_cap"]]
    rows = []
    for f in [f for f in ORDER if (arcs_all["fk"] == f).any()]:
        a, c = arcs_all[arcs_all["fk"] == f], cap[cap["fk"] == f]
        rows.append({"форма": FORM_RU[f], "текстов (≤ 20 на автора)": len(c), "авторов": c["author_id"].nunique(),
                     "медиана слов (≤ 20)": f"{c['n_words'].median():.0f}", "текстов (все)": len(a),
                     "медиана слов (все)": f"{a['n_words'].median():.0f}",
                     "незавершённых (false)": f"{(c['is_complete'] == 'false').mean():.1%}",
                     "конец не установлен (unknown)": f"{(c['is_complete'] == 'unknown').mean():.1%}",
                     "конец предполагается (assumed)": f"{(c['is_complete'] == 'assumed').mean():.1%}"})
    L.append(md(pd.DataFrame(rows)) + "\n")
    ic = arcs_all.set_index("doc_id")["is_complete"]
    k3 = docs_all.assign(ic=ic.reindex(docs_all["doc_id"]).to_numpy())
    L.append("В выборке LLM-дуг помечены незавершёнными (false): " + ", ".join(
        f"{LLM_RU[g]} {int((gk['ic'] == 'false').sum())}" for g, gk in k3.groupby("stratum")) + ".\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--only", default="ABCDEFGHI")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ncfg = load_config(ROOT / cfg["nulls_config"])
    acfg = load_config(ROOT / cfg["arcs_config"])
    ecfg = load_config(ROOT / cfg["ending_config"])
    OUT.mkdir(parents=True, exist_ok=True)
    arcs_all = pd.read_parquet(ROOT / ncfg["out_dir"] / "full" / "arcs_N20.parquet")
    arcs = arcs_all[arcs_all["within_author_cap"]].reset_index(drop=True)
    L = ["# Этап 11. Пересчёты по итогам проверки\n",
         "Конфигурация configs/s11_audit.yaml; код src/s11_audit.py. Только готовые данные этапов 2–6, без моделей и "
         "запросов. Проверка и её выводы — reports/11_audit.md.\n"]
    if "A" in a.only:
        sec_svd(cfg, arcs, L).to_parquet(OUT / "svd.parquet", index=False); print("A", flush=True)
    if "B" in a.only:
        sec_ward(cfg, arcs, ncfg, L); print("B", flush=True)
    if "C" in a.only:
        sec_storey(cfg, arcs, ncfg, L).to_parquet(OUT / "storey.parquet", index=False); print("C", flush=True)
    docs, Z, docs_all, T_all = llm_sample(cfg, acfg, arcs_all)
    if "D" in a.only:
        sec_three(cfg, docs, Z, L).to_parquet(OUT / "three_signals.parquet", index=False); print("D", flush=True)
    if "E" in a.only:
        sec_atten(cfg, docs, Z, L).to_parquet(OUT / "attenuation.parquet", index=False); print("E", flush=True)
    if "F" in a.only:
        sec_paratext(cfg, acfg, docs, Z, L).to_parquet(OUT / "paratext.parquet", index=False); print("F", flush=True)
    if "G" in a.only:
        sec_clusterperm(cfg, docs, Z, L).to_parquet(OUT / "cluster_perm.parquet", index=False); print("G", flush=True)
    if "H" in a.only:
        sec_formula(cfg, ecfg, L); print("H", flush=True)
    if "I" in a.only:
        sec_counts(cfg, acfg, ecfg, arcs_all, docs_all, T_all, L); print("I", flush=True)
    suffix = "" if a.only == "ABCDEFGHI" else f"_{a.only}"
    rep = REPORT.with_name(REPORT.stem + suffix + ".md")
    rep.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
