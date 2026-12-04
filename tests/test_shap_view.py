import math
from collections import Counter

import pytest

from soc_dashboard import shap_view


def test_group_21_scores_and_sources():
    assert list(shap_view.CARDS) == ["519966", "519915", "524703", "522976",
                                     "528069", "519512", "521942", "521159"]
    assert Counter(row["outcome"] for row in shap_view.CARDS.values()) == {
        "TP": 2, "FP": 2, "FN": 2, "TN": 2,
    }
    for key, row in shap_view.CARDS.items():
        assert len(row["shap"]) == 73
        score = math.fsum([row["base"], *row["shap"].values()])
        assert 1 / (1 + math.exp(-score)) == pytest.approx(row["proba"], abs=1e-6)
        result = shap_view.selected(key)
        steps = result["shap_waterfall"].data[0]
        assert math.fsum(steps.x[:-1]) == pytest.approx(score)
        assert len(result["shap_local"].data[0].x) == 10
        for sources in result["shap_evidence"]["Исходные поля"]:
            assert set(sources.split(", ")) <= row["fields"].keys()
        assert (result["shap_decision"] == "Инцидент") == (row["outcome"] in ("TP", "FP"))
        assert (row["fields"]["Вердикт"] == "Решён") == (row["outcome"] in ("TP", "FN"))


def test_engineered_values_show_units_and_distinguish_zero_from_missing():
    fn = shap_view.selected("519966")["shap_evidence"].set_index("Признак")
    fp = shap_view.selected("522976")["shap_evidence"].set_index("Признак")
    assert fn.loc["Задержка создания", "Значение признака"] == "4 с"
    assert fn.loc["Задержка создания", "Исходные поля"] == "Создан, Время последнего события"
    assert fn.loc["Доля частных IP источника", "Значение признака"] == "Нет данных"
    assert fp.loc["Доля частных IP источника", "Значение признака"] == "0 %"
    assert fp.loc["Задержка создания", "Значение признака"] == "-42 с"


def test_importance_compares_group_and_practice_on_the_same_scale():
    group, practice = shap_view.importance()
    group_bars, = group.data
    practice_bars, = practice.data
    assert len(group_bars.x) == len(practice_bars.x) == 5
    assert group_bars.y[-1] == "Доля частных IP источника"
    assert shap_view.PRACTICE_IMPORTANCE["count"] == 320
    assert practice_bars.y[-1] == "Хост источника"
    assert practice_bars.x[-1] == pytest.approx(1.0514077247391582)
    assert group.layout.xaxis.range == practice.layout.xaxis.range
