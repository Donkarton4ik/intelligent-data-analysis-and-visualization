"""Собрать карточки группы 21 и важность признаков по практикуму из архива курса."""
import argparse
import json
import re
from collections import Counter
from io import BytesIO
from math import log2
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

GROUP = 21
THRESHOLD = 0.0193
OUTPUT = Path(__file__).resolve().parents[1] / "artifacts/shap_group_21.json"
IMPORTANCE_OUTPUT = OUTPUT.with_name("shap_practice_importance.json")
PACK = "IAVD_3.7_ML_team/course_pack/"
FREQUENCIES = "IAVD_3.7_ML_team/models/lgbm_gate1__v001/freq_maps.json"
IPV4 = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
PRIVATE_IPV4 = re.compile(r"^(10\.|127\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)")
MIN_EVENT_DATE = pd.Timestamp("2024-04-12", tz="UTC")


def list_items(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    text = str(value).strip()
    if text.startswith("["):
        try:
            return [str(item) for item in json.loads(text)]
        except ValueError:
            pass
    return [text] if text else []


def feature_values(fields, rule_frequencies):
    # Повторяем подготовку признаков для lgbm_gate1__v001 из course_ml/data.py.
    created, first, last = pd.to_datetime([
        fields["Создан"], fields["Время первого события"], fields["Время последнего события"],
    ], format="ISO8601", utc=True)
    if first < MIN_EVENT_DATE:
        first = last = pd.NaT
    command = " ; ".join(list_items(fields["CMDLINE"]))
    rule_items = list_items(fields["Наименование"])
    rule = " ; ".join(rule_items) if rule_items else "None"
    source_ips = IPV4.findall(" ; ".join(list_items(fields["src"])))
    target_ips = IPV4.findall(" ; ".join(list_items(fields["dst"])))
    values = {
        "create_lag_s": (created - last).total_seconds(),
        "event_duration_s": (last - first).total_seconds(),
        "event_age_days": (created - first).total_seconds() / 86400,
        "cmd_entropy": -sum((count / len(command)) * log2(count / len(command))
                            for count in Counter(command).values()),
        "cmd_flags": sum(token.startswith(("-", "/")) for token in command.split()),
        "src_is_private": (sum(bool(PRIVATE_IPV4.match(ip)) for ip in source_ips) / len(source_ips)
                           if source_ips else None),
        "dst_external_count": sum(not PRIVATE_IPV4.match(ip) for ip in target_ips),
        "freq_Наименование": rule_frequencies.get(rule, 0.0),
        "len_Значение Инцидента (группировка)": len(list_items(fields["Значение Инцидента (группировка)"])),
    }
    return {name: value if pd.notna(value) else None for name, value in values.items()}


def extract(archive):
    with ZipFile(archive) as source:
        def table(name):
            with source.open(PACK + name) as stream:
                return pd.read_csv(stream, sep=";", encoding="utf-8-sig").set_index("EntityId")

        practice = table("cards_practice.csv")
        group = practice[practice.team.eq(GROUP)].sort_values("rank_in_team")
        all_shap = table("shap_cards.csv")
        all_values = all_shap.drop(columns=["y_true", "proba", "outcome", "base"])
        if (all_values.shape != (320, 73) or not all_values.index.is_unique or not practice.index.is_unique
                or set(all_values.index) != set(practice.index) or not np.isfinite(all_values).all().all()):
            raise ValueError("Вклады не соответствуют 320 карточкам практикума")
        shap = all_shap.loc[group.index]
        values = all_values.loc[group.index]
        raw = pd.read_parquet(BytesIO(source.read(PACK + "cards_raw.parquet")))
        raw["EntityId"] = pd.to_numeric(raw["EntityId"])
        raw = raw.set_index("EntityId").loc[group.index]
        rule_frequencies = json.loads(source.read(FREQUENCIES))["Наименование"]
    if len(group) != 8 or len(raw) != 8:
        raise ValueError("Нарушена размерность набора группы 21")
    scores = 1 / (1 + np.exp(-(shap.base + values.sum(axis=1))))
    actual = raw["Вердикт"].map({"Решён": 1, "False Positive": 0})
    expected = np.where(shap.proba >= THRESHOLD,
                        np.where(actual == 1, "TP", "FP"), np.where(actual == 1, "FN", "TN"))
    if (not np.allclose(scores, shap.proba, rtol=0, atol=1e-6)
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
        raw_fields = json.loads(raw.loc[entity_id, fields].to_json(date_format="iso"))
        records.append(dict(id=str(entity_id), outcome=row.outcome, proba=float(row.proba),
                            base=float(row.base), shap=values.loc[entity_id].to_dict(),
                            fields=raw_fields, engineered=feature_values(raw_fields, rule_frequencies)))
    importance = {"count": len(all_values), "mean_abs_shap": all_values.abs().mean().nlargest(5).to_dict()}
    return records, importance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    records, importance = extract(parser.parse_args().archive)
    OUTPUT.write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    IMPORTANCE_OUTPUT.write_text(json.dumps(importance, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")
