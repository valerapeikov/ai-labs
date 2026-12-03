import heapq
import itertools
import os
import random
import time
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)           # 0 — пустая клетка
START = (8, 1, 3, 4, 0, 2, 7, 6, 5)
MOVES = [("вверх", -3), ("вниз", 3), ("влево", -1), ("вправо", 1)]
INF = float("inf")


# ---------- 1. Модель пространства состояний ----------
def neighbors(s):
    """Все допустимые переходы: [(название хода, новое состояние), ...]."""
    z = s.index(0)
    r, c = divmod(z, 3)
    res = []
    for name, d in MOVES:
        if (name == "вверх" and r == 0) or (name == "вниз" and r == 2):
            continue
        if (name == "влево" and c == 0) or (name == "вправо" and c == 2):
            continue
        t = list(s)
        t[z], t[z + d] = t[z + d], t[z]
        res.append((name, tuple(t)))
    return res


def is_solvable(s):
    """Достижимость цели: чётность числа инверсий (без учёта нуля)."""
    a = [x for x in s if x != 0]
    inv = sum(1 for i in range(8) for j in range(i + 1, 8) if a[i] > a[j])
    return inv % 2 == 0


def h_misplaced(s):
    """Эвристика 1: число плиток не на своих местах."""
    return sum(1 for i in range(9) if s[i] != 0 and s[i] != GOAL[i])


def h_manhattan(s):
    """Эвристика 2: сумма манхэттенских расстояний плиток до целевых клеток."""
    d = 0
    for i, v in enumerate(s):
        if v:
            gi = v - 1
            d += abs(i // 3 - gi // 3) + abs(i % 3 - gi % 3)
    return d


def check_path(path):
    """Проверка корректности: каждый шаг — допустимый переход, состояния не повторяются."""
    ok_steps = all(path[i + 1] in [t for _, t in neighbors(path[i])] for i in range(len(path) - 1))
    return ok_steps and len(set(path)) == len(path)


def restore(parent, s):
    path = []
    while s is not None:
        path.append(s)
        s = parent[s]
    return path[::-1]


# ---------- 2. Стратегии поиска ----------
def bfs(start, goal=GOAL):
    t0 = time.perf_counter()
    parent = {start: None}                    # parent одновременно служит множеством посещённых
    q = deque([start])
    expanded, peak = 0, 1
    while q:
        s = q.popleft()
        expanded += 1
        if s == goal:
            return dict(path=restore(parent, s), expanded=expanded, mem=peak,
                        time=time.perf_counter() - t0, parent=parent)
        for _, t in neighbors(s):
            if t not in parent:
                parent[t] = s
                q.append(t)
        peak = max(peak, len(q) + len(parent))
    return None


def dfs(start, goal=GOAL):
    """DFS с множеством посещённых (защита от зацикливания), без ограничения глубины."""
    t0 = time.perf_counter()
    parent = {start: None}
    stack = [start]
    expanded, peak = 0, 1
    while stack:
        s = stack.pop()
        expanded += 1
        if s == goal:
            return dict(path=restore(parent, s), expanded=expanded, mem=peak,
                        time=time.perf_counter() - t0, parent=parent)
        for _, t in neighbors(s):
            if t not in parent:
                parent[t] = s
                stack.append(t)
        peak = max(peak, len(stack) + len(parent))
    return None


def best_first(start, is_goal, h, use_g=True):
    """use_g=True -> A* (f=g+h); use_g=False -> жадный поиск (f=h)."""
    t0 = time.perf_counter()
    cnt = itertools.count()                   # разрешает ничьи в куче
    g = {start: 0}
    parent = {start: None}
    open_ = [(h(start), next(cnt), start)]
    closed = set()
    expanded, peak = 0, 1
    while open_:
        _, _, s = heapq.heappop(open_)
        if s in closed:
            continue
        closed.add(s)
        expanded += 1
        if is_goal(s):
            return dict(path=restore(parent, s), expanded=expanded, mem=peak,
                        time=time.perf_counter() - t0, parent=parent, closed=closed)
        for _, t in neighbors(s):
            ng = g[s] + 1
            better = ng < g.get(t, INF) if use_g else t not in parent
            if better:
                g[t] = ng
                parent[t] = s
                closed.discard(t)             # переоткрытие вершины при лучшем пути
                heapq.heappush(open_, ((ng if use_g else 0) + h(t), next(cnt), t))
        peak = max(peak, len(open_) + len(closed))
    return None


def astar(start, h):
    return best_first(start, lambda s: s == GOAL, h, True)


def greedy(start, h):
    return best_first(start, lambda s: s == GOAL, h, False)


# ---------- 3. Обратный поиск и двунаправленный поиск ----------
def backward_bfs(start):
    """Поиск от цели к источнику. Ходы обратимы, поэтому обратный путь = развёрнутый прямой."""
    r = bfs(GOAL, start)
    r["path"] = r["path"][::-1]
    return r


def bidirectional(start, goal=GOAL):
    t0 = time.perf_counter()
    pf, pb = {start: None}, {goal: None}
    ff, fb = deque([start]), deque([goal])
    expanded = 0
    meet = start if start == goal else None
    while meet is None and ff and fb:
        # раскрываем меньшую границу целиком (один уровень)
        front, par, other = (ff, pf, pb) if len(ff) <= len(fb) else (fb, pb, pf)
        for _ in range(len(front)):
            s = front.popleft()
            expanded += 1
            for _, t in neighbors(s):
                if t not in par:
                    par[t] = s
                    front.append(t)
                    if t in other:
                        meet = t
                        break
            if meet is not None:
                break
    path = restore(pf, meet) + restore(pb, meet)[::-1][1:]
    return dict(path=path, expanded=expanded, mem=len(pf) + len(pb),
                time=time.perf_counter() - t0)


# ---------- 4. Смешанная стратегия: декомпозиция на подзадачи ----------
def mixed(start):
    """Этап 1: A* до подцели «верхний ряд = 1 2 3» (подпространство), этап 2: A* до полной цели."""
    t0 = time.perf_counter()

    def h_sub(s):                             # манхэттен только для плиток 1, 2, 3
        d = 0
        for i, v in enumerate(s):
            if v in (1, 2, 3):
                gi = v - 1
                d += abs(i // 3 - gi // 3) + abs(i % 3 - gi % 3)
        return d

    r1 = best_first(start, lambda s: s[:3] == (1, 2, 3), h_sub, True)
    mid = r1["path"][-1]
    r2 = best_first(mid, lambda s: s == GOAL, h_manhattan, True)
    return dict(path=r1["path"] + r2["path"][1:], expanded=r1["expanded"] + r2["expanded"],
                mem=max(r1["mem"], r2["mem"]), time=time.perf_counter() - t0,
                stage1=len(r1["path"]) - 1, stage2=len(r2["path"]) - 1)


# ---------- 5. Вывод и визуализация ----------
def fmt(s):
    return "\n".join(" ".join(str(x) if x else "_" for x in s[i:i + 3]) for i in (0, 3, 6))


def move_names(path):
    res = []
    for a, b in zip(path, path[1:]):
        res.append(next(n for n, t in neighbors(a) if t == b))
    return res


def label(s):
    return "\n".join("".join(str(x) if x else "_" for x in s[i:i + 3]) for i in (0, 3, 6))


def draw_depth_graph(start, depth, fname):
    """Граф переходов: все состояния на расстоянии <= depth от начального."""
    level = {start: 0}
    q = deque([start])
    while q:
        s = q.popleft()
        if level[s] == depth:
            continue
        for _, t in neighbors(s):
            if t not in level:
                level[t] = level[s] + 1
                q.append(t)
    layers = {}
    for s, d in level.items():
        layers.setdefault(d, []).append(s)
    pos = {}
    for d, lst in layers.items():
        for i, s in enumerate(lst):
            pos[s] = (d * 3, (i - (len(lst) - 1) / 2) * 1.7)
    fig, ax = plt.subplots(figsize=(11, 9))
    for s in level:
        for _, t in neighbors(s):
            if t in level and s < t:
                ax.plot([pos[s][0], pos[t][0]], [pos[s][1], pos[t][1]], color="#999", lw=0.8, zorder=1)
    for s, (x, y) in pos.items():
        ax.text(x, y, label(s), ha="center", va="center", fontsize=7, family="monospace",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ffd9d9" if s == start else "#e8f0ff", ec="#456"), zorder=2)
    ax.set_title(f"Граф переходов: состояния на расстоянии ≤ {depth} от начального ({len(level)} вершин)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(fname, dpi=120)
    plt.close()


def draw_search_tree(res, fname, title):
    """Дерево поиска A*: раскрытые вершины по глубине, решение выделено красным."""
    parent, closed, path = res["parent"], res["closed"], set(res["path"])
    depth = {}
    for s in closed:
        d, x = 0, s
        while parent[x] is not None:
            x = parent[x]
            d += 1
        depth[s] = d
    layers = {}
    for s, d in depth.items():
        layers.setdefault(d, []).append(s)
    pos = {}
    for d, lst in layers.items():
        lst.sort(key=lambda s: s not in path)
        for i, s in enumerate(lst):
            pos[s] = (d, i - (len(lst) - 1) / 2)
    fig, ax = plt.subplots(figsize=(11, 6))
    for s in closed:
        p = parent[s]
        if p is not None and p in pos:
            c = "red" if (s in path and p in path) else "#bbb"
            ax.plot([pos[p][0], pos[s][0]], [pos[p][1], pos[s][1]], color=c, lw=1.6 if c == "red" else 0.5)
    ax.scatter([pos[s][0] for s in pos], [pos[s][1] for s in pos],
               c=["red" if s in path else "#456" for s in pos], s=10, zorder=3)
    ax.set_title(title)
    ax.set_xlabel("Глубина (g)")
    ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(fname, dpi=120)
    plt.close()


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    assert is_solvable(START), "Состояние недостижимо"
    print("Начальное:\n" + fmt(START) + "\n\nЦелевое:\n" + fmt(GOAL) + "\n")

    methods = [
        ("BFS", lambda s: bfs(s)),
        ("DFS", lambda s: dfs(s)),
        ("Обратный BFS (цель→старт)", lambda s: backward_bfs(s)),
        ("Двунаправленный BFS", lambda s: bidirectional(s)),
        ("Жадный, h1 (неверные плитки)", lambda s: greedy(s, h_misplaced)),
        ("Жадный, h2 (манхэттен)", lambda s: greedy(s, h_manhattan)),
        ("A*, h1 (неверные плитки)", lambda s: astar(s, h_misplaced)),
        ("A*, h2 (манхэттен)", lambda s: astar(s, h_manhattan)),
        ("Смешанная (подцель + A*)", lambda s: mixed(s)),
    ]

    # --- Один запуск на заданном START ---
    rows, results = [], {}
    for name, fn in methods:
        r = fn(START)
        results[name] = r
        rows.append([name, len(r["path"]) - 1, r["expanded"], r["mem"], f"{r['time'] * 1000:.1f}",
                     "да" if check_path(r["path"]) else "НЕТ"])
    print(md_table(["Метод", "Шагов", "Раскрыто", "Память (вершин)", "Время, мс", "Путь корректен"], rows))

    m = results["Смешанная (подцель + A*)"]
    print(f"\nСмешанная стратегия: этап 1 — {m['stage1']} шагов, этап 2 — {m['stage2']} шагов")

    best = results["A*, h2 (манхэттен)"]["path"]
    print("\nРешение A* (h2):", " → ".join(move_names(best)))
    print("\nПоследовательность состояний A* (h2):")
    for i, s in enumerate(best):
        print(f"Шаг {i}:\n{fmt(s)}\n")

    draw_depth_graph(START, 3, "out/graph_depth3.png")
    draw_search_tree(results["A*, h2 (манхэттен)"], "out/astar_tree.png",
                     "Дерево поиска A* (h2): раскрытые вершины, решение — красным")

    # --- Усреднение по случайным задачам ---
    rng = random.Random(1)
    tasks = []
    while len(tasks) < 30:
        p = list(range(9))
        rng.shuffle(p)
        p = tuple(p)
        if is_solvable(p) and p != GOAL:
            tasks.append(p)
    print("\nУсреднение по 30 случайным задачам")
    agg = []
    for name, fn in methods:
        L_, E_, T_, M_, opt = [], [], [], [], 0
        for p in tasks:
            r = fn(p)
            opt_len = len(bfs(p)["path"]) - 1
            L_.append(len(r["path"]) - 1)
            E_.append(r["expanded"])
            T_.append(r["time"])
            M_.append(r["mem"])
            opt += (len(r["path"]) - 1 == opt_len)
        n = len(tasks)
        agg.append([name, f"{sum(L_) / n:.1f}", f"{sum(E_) / n:.0f}", f"{sum(M_) / n:.0f}",
                    f"{sum(T_) / n * 1000:.1f}", f"{100 * opt / n:.0f}%"])
    print(md_table(["Метод", "Ср. шагов", "Ср. раскрыто", "Ср. память", "Ср. время, мс", "Оптимальных"], agg))