"""Этап 12. Исключение текстов из базы после выборок (2026-12-19: сказка Афанасьева № 569, ATU 780).

Разметка типа меняется в configs/s00_inventory.yaml (afanasyev_types), после чего s00d_select.py пересобирает
analysis_set. Но часть промежуточных файлов хранит принадлежность к группе на момент выборки (stratum / fk) или
содержит дорогие результаты (ответы LLM, бутстрэп шума), которые нельзя или незачем пересчитывать:
выборки LLM-дуг и предложений концовок были вытянуты с базой из 179 сказок — перевытянуть их значит получить другие
тексты и заново оплатить запросы. Поэтому:

  filter  — из перечисленных файлов удаляются строки исключённых текстов (оригинал сохраняется рядом в pre_s12/,
            если копии ещё нет); прочие строки не меняются;
  clean   — удаляются кэши сводных шагов, которые нужно пересчитать (они читают analysis_set или ключи заново).

Без флага --apply только печатает, что будет сделано.

Запуск: .venv/bin/python src/s12_exclude.py configs/s12_exclude.yaml {filter,clean} [--apply]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config  # noqa: E402


def cmd_filter(cfg, apply):
    ex = set(cfg["exclude_docs"])
    for rel in cfg["filter_files"]:
        f = ROOT / rel
        if not f.exists():
            print("нет файла:", rel)
            continue
        d = pd.read_parquet(f)
        m = d["doc_id"].isin(ex)
        print(f"{rel}: строк {len(d)}, исключаемых {int(m.sum())}")
        if apply and m.any():
            bk = f.parent / "pre_s12" / f.name
            bk.parent.mkdir(exist_ok=True)
            if not bk.exists():
                shutil.copy2(f, bk)
            d[~m].to_parquet(f, index=False)


def cmd_clean(cfg, apply):
    for rel in cfg["clean"]:
        for f in sorted(ROOT.glob(rel)):
            print("удалить:", f.relative_to(ROOT))
            if apply:
                shutil.rmtree(f) if f.is_dir() else f.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("step", choices=["filter", "clean"])
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"filter": cmd_filter, "clean": cmd_clean}[a.step](cfg, a.apply)


if __name__ == "__main__":
    main()
