"""Воспроизвести компактную выборку для экрана группы 21 из архива курса."""
import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

GROUP = 21
THRESHOLD = 0.0193
OUTPUT = Path(__file__).resolve().parents[1] / "artifacts/shap_group_21.json"
PACK = "IAVD_3.7_ML_team/course_pack/"


def extract(archive):
    with ZipFile(archive) as source:
        def table(name):
            with source.open(PACK + name) as stream:
                return pd.read_csv(stream, sep=";", encoding="utf-8-sig").set_index("EntityId")

        practice = table("cards_practice.csv")
        group = practice[practice.team.eq(GROUP)].sort_values("rank_in_team")
        shap = table("shap_cards.csv").loc[group.index]
        raw = pd.read_parquet(BytesIO(source.read(PACK + "cards_raw.parquet")))
        raw["EntityId"] = pd.to_numeric(raw["EntityId"])
        raw = raw.set_index("EntityId").loc[group.index]
    values = shap.drop(columns=["y_true", "proba", "outcome", "base"])
    if values.shape != (8, 73) or not group.index.is_unique or len(raw) != 8:
        raise ValueError("Нарушена размерность набора группы 21")
    scores = 1 / (1 + np.exp(-(shap.base + values.sum(axis=1))))
    actual = raw["Вердикт"].map({"Решён": 1, "False Positive": 0})
    expected = np.where(shap.proba >= THRESHOLD,
                        np.where(actual == 1, "TP", "FP"), np.where(actual == 1, "FN", "TN"))
    if (not np.isfinite(values).all().all() or not np.allclose(scores, shap.proba, rtol=0, atol=1e-6)
            or not shap[["outcome", "proba", "y_true"]].equals(group[["outcome", "proba", "y_true"]])
            or not actual.eq(shap.y_true).all() or not (expected == shap.outcome).all()):
        raise ValueError("Оценка, вердикт или вклады расходятся между файлами курса")

    fields = list(dict.fromkeys(["Наименование", "Вердикт", "Критичность", "Алерт", "Команда",
                                 "Время первого события", "Время последнего события",
                                 "Значение Инцидента (группировка)",
                                 *(name for name in values if name in raw)]))
    records = []
    for entity_id in group.index:
        row = shap.loc[entity_id]
        records.append(dict(id=str(entity_id), outcome=row.outcome, proba=float(row.proba),
                            base=float(row.base), shap=values.loc[entity_id].to_dict(),
                            fields=json.loads(raw.loc[entity_id, fields].to_json(date_format="iso"))))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    records = extract(parser.parse_args().archive)
    OUTPUT.write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
