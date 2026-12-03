"""Нечеткая система Мамдани: прогноз вероятности осадков (Вариант №1)."""
import numpy as np


# ---------- 1. Функции принадлежности ----------
def trimf(x, a, b, c):
    """Треугольная ФП с вершиной в b."""
    x = np.asarray(x, dtype=float)
    left = (x - a) / (b - a) if b > a else np.where(x >= b, 1.0, 0.0)
    right = (c - x) / (c - b) if c > b else np.where(x <= b, 1.0, 0.0)
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def trapmf(x, a, b, c, d):
    """Трапециевидная ФП: подъём a->b, плато b..c, спад c->d."""
    x = np.asarray(x, dtype=float)
    left = (x - a) / (b - a) if b > a else np.where(x >= b, 1.0, 0.0)
    right = (d - x) / (d - c) if d > c else np.where(x <= c, 1.0, 0.0)
    return np.clip(np.minimum(np.minimum(left, 1.0), right), 0.0, 1.0)


# ---------- 2. Лингвистические переменные ----------
# Для каждой переменной: диапазон (min, max) и термы {имя: (тип, параметры)}
VARIABLES = {
    "temperature": {
        "label": "Температура, °C",
        "range": (-30.0, 45.0),
        "terms": {
            "низкая": ("trap", (-30, -30, 0, 12)),
            "умеренная": ("tri", (5, 16, 27)),
            "высокая": ("trap", (20, 30, 45, 45)),
        },
    },
    "humidity": {
        "label": "Влажность, %",
        "range": (0.0, 100.0),
        "terms": {
            "низкая": ("trap", (0, 0, 20, 45)),
            "средняя": ("tri", (30, 50, 70)),
            "высокая": ("trap", (55, 80, 100, 100)),
        },
    },
    "pressure": {
        "label": "Давление, гПа",
        "range": (960.0, 1060.0),
        "terms": {
            "низкое": ("trap", (960, 960, 985, 1005)),
            "среднее": ("tri", (995, 1013, 1031)),
            "высокое": ("trap", (1020, 1040, 1060, 1060)),
        },
    },
    "precipitation": {  # выходная переменная
        "label": "Вероятность осадков, %",
        "range": (0.0, 100.0),
        "terms": {
            "низкая": ("trap", (0, 0, 15, 40)),
            "средняя": ("tri", (25, 50, 75)),
            "высокая": ("trap", (60, 85, 100, 100)),
        },
    },
}


def membership(var, term, x):
    """Степень принадлежности значения x терму term переменной var."""
    kind, params = VARIABLES[var]["terms"][term]
    return trimf(x, *params) if kind == "tri" else trapmf(x, *params)


# ---------- 3. База правил ----------
# (условия [(переменная, терм), ...], терм выхода). Все условия соединены через AND.
RULES = [
    ([("temperature", "низкая"), ("humidity", "высокая")], "высокая"),
    ([("temperature", "умеренная"), ("humidity", "высокая")], "высокая"),
    ([("temperature", "высокая"), ("pressure", "высокое")], "низкая"),
    ([("temperature", "высокая"), ("humidity", "низкая")], "низкая"),
    ([("pressure", "низкое"), ("humidity", "высокая")], "высокая"),
    ([("pressure", "среднее"), ("humidity", "средняя")], "средняя"),
    ([("temperature", "низкая"), ("pressure", "низкое")], "высокая"),
    ([("temperature", "умеренная"), ("pressure", "высокое")], "низкая"),
    ([("temperature", "высокая"), ("humidity", "средняя")], "средняя"),
]


def rule_text(rule):
    conds, out = rule
    left = " И ".join(f"{VARIABLES[v]['label'].split(',')[0].lower()} {t}" for v, t in conds)
    return f"ЕСЛИ {left}, ТО вероятность осадков {out}"


# ---------- 4. Валидация ----------
def validate(inputs):
    """Возвращает список ошибок (пустой, если все в порядке)."""
    errors = []
    for var in ("temperature", "humidity", "pressure"):
        name = VARIABLES[var]["label"]
        lo, hi = VARIABLES[var]["range"]
        value = inputs.get(var)
        if value is None:
            errors.append(f"Не задано значение: {name}")
        elif not isinstance(value, (int, float)) or np.isnan(value):
            errors.append(f"Некорректное значение: {name}")
        elif not (lo <= value <= hi):
            errors.append(f"{name}: значение должно быть в диапазоне [{lo:g}; {hi:g}]")
    return errors


# ---------- 5. Нечеткий вывод ----------
def infer(inputs, resolution=1001):
    """Полный цикл Мамдани. Возвращает словарь с промежуточными и итоговыми данными."""
    # Этап 1. Фаззификация
    fuzz = {
        var: {t: float(membership(var, t, inputs[var])) for t in VARIABLES[var]["terms"]}
        for var in ("temperature", "humidity", "pressure")
    }

    # Этап 2. Активация правил: AND = min, затем усечение выходного терма
    lo, hi = VARIABLES["precipitation"]["range"]
    x = np.linspace(lo, hi, resolution)
    activations, clipped = [], []
    for conds, out_term in RULES:
        strength = min(fuzz[v][t] for v, t in conds)
        activations.append(strength)
        clipped.append(np.minimum(strength, membership("precipitation", out_term, x)))

    # Этап 3. Агрегация: OR = max по усеченным множествам
    aggregated = np.max(clipped, axis=0)

    # Этап 4. Дефаззификация методом центроида
    area = np.sum(aggregated)
    result = float(np.sum(x * aggregated) / area) if area > 1e-12 else None

    return {
        "fuzzified": fuzz, "activations": activations, "clipped": clipped,
        "x": x, "aggregated": aggregated, "result": result,
    }


def interpret(p):
    """Текстовый прогноз по числовому значению."""
    if p is None:
        return "Ни одно правило не сработало: для таких значений база правил не даёт прогноза."
    if p < 33:
        return f"Осадки маловероятны ({p:.1f}%). Категория: НИЗКАЯ вероятность."
    if p < 67:
        return f"Возможны кратковременные осадки ({p:.1f}%). Категория: СРЕДНЯЯ вероятность."
    return f"Осадки весьма вероятны ({p:.1f}%). Категория: ВЫСОКАЯ вероятность, возьмите зонт."
