import math
import os
import random
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

L = 4                      # длина хромосомы (фиксирована)
MAX_B = 2 ** L - 1         # 15


def f(x):
    """Целевая функция (вариант 1). Для другого варианта меняем только её."""
    return x * math.sin(6 * math.pi * x) + 0.5 * math.cos(4 * math.pi * x) + 1


def decode(ch):
    """'0101' -> (b, x), x = b / (2^L - 1)."""
    b = int(ch, 2)
    return b, b / MAX_B


# Глобальный максимум на всей сетке из 16 точек (для оценки качества)
GLOBAL_B = max(range(MAX_B + 1), key=lambda b: f(b / MAX_B))
GLOBAL_F = f(GLOBAL_B / MAX_B)


def run_ga(N, pc, pm, G, seed, verbose=True):
    rng = random.Random(seed)                  # свой генератор -> воспроизводимость
    log, evo_rows, stats = [], [], []
    best = {"f": -1e9}                         # лучшая особь за всё время
    first_hit = None                           # поколение, где найден глобальный максимум

    def w(line=""):
        if verbose:
            log.append(line)

    pop = ["".join(rng.choice("01") for _ in range(L)) for _ in range(N)]

    for gen in range(1, G + 1):
        decoded = [decode(c) for c in pop]
        fits = [f(x) for _, x in decoded]

        w(f"Поколение: {gen}")
        w("Популяция:")
        for i, (c, (b, x), fi) in enumerate(zip(pop, decoded, fits), 1):
            w(f"{i}. Хромосома: {c} | Десятичное значение: {b} | x: {x:.4f} | fitness: {fi:.4f}")
            evo_rows.append([gen, i, c, b, round(x, 4), round(fi, 4)])
            if fi > best["f"]:
                best = {"f": fi, "ch": c, "b": b, "x": x, "gen": gen}
            if b == GLOBAL_B and first_hit is None:
                first_hit = gen

        mx, mn, avg = max(fits), min(fits), sum(fits) / N
        stats.append((gen, mn, avg, mx))

        if gen == G:                           # последнее поколение — без размножения
            w("Статистика поколения:")
            w(f"- Максимальный fitness: {mx:.4f}")
            w(f"- Минимальный fitness: {mn:.4f}")
            w(f"- Средний fitness: {avg:.4f}")
            w()
            break

        # Рулеточная селекция; сдвиг делает все веса положительными
        weights = [fi - mn + 1e-6 for fi in fits]
        new_pop = []
        w("Селекция, кроссовер, мутация:")
        while len(new_pop) < N:
            i1 = rng.choices(range(N), weights)[0]
            i2 = rng.choices(range(N), weights)[0]
            if N > 1:
                while i2 == i1:                # родители должны быть разными особями
                    i2 = rng.choices(range(N), weights)[0]
            p1, p2 = pop[i1], pop[i2]
            w(f"- Родители: особь №{i1 + 1} ({p1}) и особь №{i2 + 1} ({p2})")

            if rng.random() < pc:
                point = rng.randint(1, L - 1)
                c1, c2 = p1[:point] + p2[point:], p2[:point] + p1[point:]
                w(f"  Кроссовер выполнен: да, точка {point}, потомки: {c1} и {c2}")
            else:
                c1, c2 = p1, p2
                w("  Кроссовер выполнен: нет (потомки копируют родителей)")

            children = [c1, c2][: N - len(new_pop)]   # при нечётном N лишний потомок отбрасывается
            for child in children:
                bits = list(child)
                num = len(new_pop) + 1
                for k in range(L):
                    if rng.random() < pm:
                        old = bits[k]
                        bits[k] = "1" if old == "0" else "0"
                        w(f"  Мутация в особи №{num}, бит {k + 1} изменен с {old} на {bits[k]}")
                new_pop.append("".join(bits))

        w("Статистика поколения:")
        w(f"- Максимальный fitness: {mx:.4f}")
        w(f"- Минимальный fitness: {mn:.4f}")
        w(f"- Средний fitness: {avg:.4f}")
        w()
        pop = new_pop

    return {"best": best, "stats": stats, "evo": evo_rows, "log": log, "first_hit": first_hit}


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    SEED, G = 42, 30
    experiments = [          # (N, pc, pm)
        (4, 0.8, 0.05),
        (4, 0.4, 0.01),
        (4, 0.9, 0.15),
        (16, 0.8, 0.05),
    ]
    print(f"Глобальный максимум на сетке: b={GLOBAL_B}, x={GLOBAL_B / MAX_B:.4f}, f={GLOBAL_F:.4f}\n")

    for n, (N, pc, pm) in enumerate(experiments, 1):
        r = run_ga(N, pc, pm, G, SEED)
        with open(f"out/log_exp{n}.txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(r["log"]))
        with open(f"out/evolution_exp{n}.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["gen", "idx", "chromosome", "b", "x", "f"])
            wr.writerows(r["evo"])

        gens = [s[0] for s in r["stats"]]
        plt.figure(figsize=(7, 4))
        plt.plot(gens, [s[3] for s in r["stats"]], "o-", label="max")
        plt.plot(gens, [s[2] for s in r["stats"]], "s--", label="avg")
        plt.plot(gens, [s[1] for s in r["stats"]], "^:", label="min")
        plt.axhline(GLOBAL_F, color="gray", ls="--", lw=0.8)
        plt.title(f"Эксперимент {n}: N={N}, pc={pc}, pm={pm}")
        plt.xlabel("Поколение"); plt.ylabel("fitness"); plt.legend(); plt.grid(alpha=0.3)
        plt.tight_layout(); plt.savefig(f"out/plot_exp{n}.png", dpi=120); plt.close()

        b = r["best"]
        print(f"Эксперимент {n}: N={N}, pc={pc}, pm={pm} | лучшая {b['ch']} (b={b['b']}), "
              f"x*={b['x']:.4f}, f(x*)={b['f']:.4f}, найдена в поколении {b['gen']}, "
              f"глобальный максимум впервые: {r['first_hit']}")
        print(md_table(["Поколение", "Min", "Avg", "Max"],
                       [[s[0], f"{s[1]:.4f}", f"{s[2]:.4f}", f"{s[3]:.4f}"] for s in r["stats"]]))
        print()

    # Усреднение по 300 запускам с разными seed (логи отключены)
    print("Усреднение по 300 запускам")
    rows = []
    for (N, pc, pm) in experiments:
        succ, hits, finals, avgs = 0, [], [], []
        for s in range(300):
            r = run_ga(N, pc, pm, G, s, verbose=False)
            succ += r["best"]["b"] == GLOBAL_B
            if r["first_hit"]:
                hits.append(r["first_hit"])
            finals.append(r["best"]["f"])
            avgs.append(r["stats"][-1][2])
        rows.append([N, pc, pm, f"{100 * succ / 300:.1f}%",
                     f"{sum(hits) / len(hits):.1f}" if hits else "—",
                     f"{sum(finals) / 300:.4f}", f"{sum(avgs) / 300:.4f}"])
    print(md_table(["N", "pc", "pm", "Нашли глоб. максимум", "Ср. поколение первого попадания",
                    "Ср. лучший f", "Ср. fitness последнего поколения"], rows))