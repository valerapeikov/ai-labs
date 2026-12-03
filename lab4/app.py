"""Интерфейс (Streamlit). Запуск: streamlit run app.py"""
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from fuzzy_core import VARIABLES, RULES, membership, rule_text, validate, infer, interpret

st.set_page_config(page_title="Прогноз осадков (Мамдани)", layout="wide")
st.title("Нечеткая система прогноза вероятности осадков")
st.caption("Алгоритм Мамдани, дефаззификация методом центроида")

# ---------- Ввод данных ----------
# value=None -> поле изначально пустое, так можно поймать «неполный ввод»
col1, col2, col3 = st.columns(3)
temp = col1.number_input("Температура, °C", value=None, step=0.5, placeholder="от -30 до 45")
hum = col2.number_input("Влажность, %", value=None, step=1.0, placeholder="от 0 до 100")
pres = col3.number_input("Давление, гПа", value=None, step=1.0, placeholder="от 960 до 1060")

calc = st.button("Рассчитать", type="primary")  # повторный расчёт: просто менять значения и жать снова


def plot_variable(var, value=None):
    """Рисует все термы переменной; если задано value — отмечает его вертикальной линией."""
    lo, hi = VARIABLES[var]["range"]
    x = np.linspace(lo, hi, 500)
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for term in VARIABLES[var]["terms"]:
        ax.plot(x, membership(var, term, x), label=term, linewidth=2)
    if value is not None:
        ax.axvline(value, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel(VARIABLES[var]["label"])
    ax.set_ylabel("μ")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------- Расчёт ----------
if calc:
    inputs = {"temperature": temp, "humidity": hum, "pressure": pres}
    errors = validate(inputs)
    if errors:
        for e in errors:
            st.error(e)
        st.stop()  # дальше код не выполняется — расчёт на плохих данных не запускается

    res = infer(inputs)

    st.subheader("Результат")
    if res["result"] is None:
        st.warning(interpret(None))
    else:
        m1, m2 = st.columns([1, 2])
        m1.metric("Вероятность осадков", f"{res['result']:.1f} %")
        m2.info(interpret(res["result"]))

    st.subheader("Фаззификация и активированные правила")
    left, right = st.columns(2)
    with left:
        for var, terms in res["fuzzified"].items():
            st.markdown(f"**{VARIABLES[var]['label']}**: " +
                        ", ".join(f"{t} = {v:.2f}" for t, v in terms.items()))
    with right:
        for i, (rule, a) in enumerate(zip(RULES, res["activations"]), 1):
            if a > 0:
                st.write(f"Правило {i} (сила {a:.2f}): {rule_text(rule)}")

    st.subheader("Агрегированное множество и центроид")
    fig, ax = plt.subplots(figsize=(9, 3))
    for (conds, out_term), c in zip(RULES, res["clipped"]):
        ax.fill_between(res["x"], c, alpha=0.25)
    ax.plot(res["x"], res["aggregated"], "k", linewidth=2, label="агрегация")
    if res["result"] is not None:
        ax.axvline(res["result"], color="r", linestyle="--", label=f"центроид = {res['result']:.1f}")
    ax.set_xlabel("Вероятность осадков, %")
    ax.set_ylabel("μ")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)  # освобождаем память: иначе фигуры копятся при каждом расчёте

# ---------- Графики ФП (показываются всегда) ----------
st.subheader("Функции принадлежности")
cols = st.columns(4)
values = {"temperature": temp, "humidity": hum, "pressure": pres, "precipitation": None}
for c, var in zip(cols, VARIABLES):
    fig_v = plot_variable(var, values[var] if calc else None)
    c.pyplot(fig_v)
    plt.close(fig_v)

with st.expander("Таблица правил"):
    for i, r in enumerate(RULES, 1):
        st.write(f"{i}. {rule_text(r)}")
