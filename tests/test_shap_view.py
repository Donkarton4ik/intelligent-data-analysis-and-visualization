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
        assert set(result["shap_evidence"]["Исходное поле"]) <= row["fields"].keys()
        assert (result["shap_decision"] == "Инцидент") == (row["outcome"] in ("TP", "FP"))
        assert (row["fields"]["Вердикт"] == "Решён") == (row["outcome"] in ("TP", "FN"))
