"""Вклады учебной модели LightGBM для восьми карточек группы 21."""
import json
from math import exp, fsum, log
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from .charts import GRAY, TEAL, horizontal, style
from .ui import intro, kpi, panel, readonly_columns

THRESHOLD = 0.0193
DATA = Path(__file__).resolve().parents[1] / "artifacts/shap_group_21.json"
CARDS = {row["id"]: row for row in json.loads(DATA.read_text(encoding="utf-8"))}
PRACTICE_IMPORTANCE = json.loads(DATA.with_name("shap_practice_importance.json").read_text(encoding="utf-8"))
OUTCOMES = {"FN": "Пропуск", "FP": "Ложная тревога", "TP": "Инцидент найден", "TN": "Верно отсеяна"}
LABELS = {
    "src_is_private": "Доля частных IP источника", "dst": "Адрес цели",
    "Hostname Цели": "Хост цели", "Hostname атакующего": "Хост источника",
    "Создан": "Время создания", "freq_Наименование": "Частота правила",
    "cmd_flags": "Число флагов команды", "cmd_entropy": "Энтропия командной строки", "create_lag_s": "Задержка создания",
    "event_age_days": "Возраст события", "event_duration_s": "Длительность события",
    "dst_external_count": "Число внешних IP цели", "objectLinks": "Связи объекта",
    "categoryHigh": "Категория верхнего уровня", "object.name": "Имя объекта",
    "len_Значение Инцидента (группировка)": "Размер группы инцидента",
}
SOURCES = {
    "src_is_private": ("src",), "dst_external_count": ("dst",),
    "cmd_flags": ("CMDLINE",), "cmd_entropy": ("CMDLINE",),
    "create_lag_s": ("Создан", "Время последнего события"),
    "event_age_days": ("Создан", "Время первого события"),
    "event_duration_s": ("Время первого события", "Время последнего события"),
    "freq_Наименование": ("Наименование",),
}
CASE_NOTES = {
    "519966": "Сомнительный пропуск. Алерт указывает на AS-REP Roasting, но его вклад +0,34 мал относительно низкой базы. Путь родительского процесса снижает оценку на 0,72. Аналитик подтвердил инцидент.",
    "519915": "Алерт сообщает о подозрительном запуске Python. Командная строка отсутствует. Путь родителя снизил оценку, и подтверждённый инцидент остался ниже порога.",
    "524703": "Хост, адрес цели и алерт пусты. Их положительные вклады показывают реакцию модели на представление пропусков. Аналитик закрыл тревогу как ложную.",
    "522976": "Ложная тревога. Наибольший вес у хоста источника, доли частных IP и хоста цели. В карточке зафиксирована повторная передача TCP. Аналитик закрыл тревогу как ложную.",
    "528069": "В поле CMDLINE указан запрос версии службы лицензирования. Алерт снизил оценку на 0,80. Решение совпало с вердиктом аналитика.",
    "519512": "Алерт о скрытом окне снизил оценку на 0,93, а поле команды повысило её на 0,54. Итог остался ниже порога. Аналитик закрыл карточку как ложную тревогу.",
    "521942": "Объяснение подтверждается карточкой. Внешний источник и внутренний узел видны в полях src и dst. Сигнатура возможного подбора пароля SMTP и вердикт аналитика поддерживают передачу на разбор.",
    "521159": "IDS зафиксировала события от нескольких источников на одном узле. Хост источника и признак частных IP дали два главных положительных вклада. Аналитик подтвердил инцидент.",
}
OPTIONS = [(key, f"№{key} · {OUTCOMES[row['outcome']]}") for key, row in CARDS.items()]


def label(name):
    return LABELS.get(name, name)


def number(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def ranked(contributions):
    return sorted(contributions, key=lambda name: -abs(contributions[name]))


def importance():
    group = pd.DataFrame([row["shap"] for row in CARDS.values()]).abs().mean().nlargest(5).to_dict()
    practice = PRACTICE_IMPORTANCE["mean_abs_shap"]
    axis_max = 1.25 * max(max(group.values()), max(practice.values()))
    figures = []
    for stats in (group, practice):
        fig = horizontal([label(name) for name in stats], list(stats.values()), "", "Средний модуль SHAP")
        fig.update_xaxes(range=[0, axis_max])
        fig.update_traces(text=[number(value, 3) for value in reversed(stats.values())],
                          hovertemplate="%{y}<br>Средний модуль SHAP %{text}<extra></extra>")
        figures.append(fig)
    return tuple(figures)


def waterfall(row, ordered):
    top = ordered[:4]
    names = ["База", *map(label, top), "Остальные 69", "Итог"]
    values = [row["base"], *(row["shap"][name] for name in top),
              fsum(row["shap"][name] for name in ordered[4:]), 0]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=names, x=values, measure=["absolute", *(["relative"] * 5), "total"],
        increasing_marker_color=TEAL, decreasing_marker_color=GRAY, totals_marker_color="#444444",
        connector_line_color="#aaaaaa", hovertemplate="%{y}<br>%{x:.4f}<extra></extra>",
    ))
    style(fig, "", "Логарифм шансов")
    fig.update_yaxes(autorange="reversed")
    fig.add_vline(x=log(THRESHOLD / (1 - THRESHOLD)), line_dash="dot", line_color="#555555",
                  annotation_text="Порог", annotation_position="top")
    return fig


def local_bars(row, ordered):
    names = ordered[:10][::-1]
    values = [row["shap"][name] for name in names]
    fig = go.Figure(go.Bar(
        x=values, y=[label(name) for name in names], orientation="h",
        marker_color=[TEAL if value > 0 else GRAY for value in values],
        customdata=names, hovertemplate="%{customdata}<br>SHAP %{x:+.4f}<extra></extra>",
    ))
    style(fig, "", "Вклад в логарифм шансов")
    fig.update_xaxes(zeroline=True, zerolinecolor="#555555")
    return fig


def display(value):
    if value is None or value == "":
        return "Не заполнено"
    if isinstance(value, str) and value.startswith("["):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    if isinstance(value, list):
        return " · ".join(map(str, value)) or "Пустой список"
    return str(value)


def display_engineered(name, value):
    if value is None:
        return "Нет данных"
    if name in ("src_is_private", "freq_Наименование"):
        return number(100 * value, 4).rstrip("0").rstrip(",") + " %"
    if name in ("create_lag_s", "event_duration_s"):
        return number(value, 3).rstrip("0").rstrip(",") + " с"
    if name == "event_age_days":
        return number(value, 6).rstrip("0").rstrip(",") + " сут."
    return number(value, 3).rstrip("0").rstrip(",")


def selected(entity_id):
    row = CARDS[entity_id]
    ordered = ranked(row["shap"])
    fields = row["fields"]
    engineered = row.get("engineered", {})
    evidence = []
    for name in ordered[:10]:
        sources = SOURCES.get(name, (name.removeprefix("len_"),))
        value = display(fields[name]) if name in fields else display_engineered(name, engineered.get(name))
        evidence.append({
            "Признак": label(name), "SHAP": f"{row['shap'][name]:+.3f}".replace(".", ","),
            "Тип": "Поле карточки" if name in fields else "Расчётный",
            "Значение признака": value, "Исходные поля": ", ".join(sources),
        })
    raw_score = fsum([row["base"], *row["shap"].values()])
    reconstructed = 1 / (1 + exp(-raw_score))
    return dict(
        shap_id=entity_id, shap_probability=number(100 * row["proba"], 4) + " %",
        shap_decision="Инцидент" if row["proba"] >= THRESHOLD else "Отсеять",
        shap_actual="Инцидент" if row["outcome"] in ("TP", "FN") else "Ложная тревога",
        shap_note=CASE_NOTES[entity_id], shap_result=row["outcome"], shap_rule=display(fields["Наименование"]),
        shap_check=(f"База {number(row['base'], 4)}  +  сумма вкладов "
                    f"{number(fsum(row['shap'].values()), 4)}  =  {number(raw_score, 4)}. "
                    f"После сигмоиды {number(reconstructed, 7)}. В выгрузке {number(row['proba'], 6)}."),
        shap_waterfall=waterfall(row, ordered), shap_local=local_bars(row, ordered),
        shap_evidence=pd.DataFrame(evidence),
        shap_fields=pd.DataFrame([(name, display(value)) for name, value in fields.items()],
                                 columns=["Поле", "Значение"]),
    )


PAGE = "<|part|class_name=shap-screen|\n" + intro(
    "Набор №21", "",
    "<|{shap_id}|selector|lov={shap_options}|value_by_id=True|dropdown|label=Карточка|on_change=on_shap_card|>",
    "shap-toolbar",
) + "<|part|class_name=kpi-row|\n" + (
    kpi("Оценка LightGBM", "shap_probability")
    + kpi("Решение при пороге 1,93 %", "shap_decision")
    + kpi("Вердикт аналитика", "shap_actual")
    + kpi("Исход сравнения", "shap_result")
) + """|>

<|{shap_rule}|text|class_name=panel-title|>

<|part|class_name=shap-charts|
""" + (
    panel("Как сложилась оценка", "shap_waterfall")
    + panel("Десять главных вкладов карточки", "shap_local")
) + """|>

<|{shap_check}|text|>

<|{shap_note}|text|class_name=decision-note|>

<|Сверка вкладов с полями карточки|text|class_name=panel-title|>

<|{shap_evidence}|table|page_size=10|""" + readonly_columns("Признак;SHAP;Тип;Значение признака;Исходные поля") + """|>

<|expandable|title=Исходные поля выбранной карточки|expanded=False|
<|{shap_fields}|table|page_size=8|""" + readonly_columns("Поле;Значение") + """|>
|>

<|Топ-5 признаков по двум выборкам|text|class_name=panel-title|>

<|part|class_name=shap-charts shap-comparison|
""" + (
    panel(f"Набор №21 · {len(CARDS)} карточек", "shap_group")
    + panel(f"Весь практикум · {PRACTICE_IMPORTANCE['count']} карточек", "shap_practice")
) + """|>
|>
"""
