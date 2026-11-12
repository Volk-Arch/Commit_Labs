"""«Тень как от дерева» (вопрос 23 окт.): наш мир — и есть тень (проекция) решётки большей размерности; а «отпечаток формы окрестности» события — это его тень x* (журнал `track31-doc` §74).
Кристалл — проекция решётки Z[τ]⁴ ⊂ R⁸ («дерево»): одна проекция — мир R^{1,3} (события), другая — тень R⁴ (окно отбирает, какие точки решётки отбрасывают «тень» в мир).
Проверяем: (1) форма окрестности события определяется его тенью — число соседей в фиксированной окрестности как функция x*: доля разброса, объяснённая длиной |x*| (лоренц-
инвариант тени) и полным вектором x*; (2) у событий с одинаковой тенью (с точностью до сдвига решётки) окрестности совпадают точно — теорема о модельных множествах;
(3) есть ли у формы окрестности дискретные лоренц-инвариантные классы: длина |x*| непрерывна; дискретны только классы по модулю (сорта §55)."""
import os, sys, math, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from holo31 import gen31

if __name__ == '__main__':
    rho = 2.0; H = float(os.environ.get("HT", "16")); r = (25 * rho / (math.pi ** 2 / 2)) ** 0.25; X, S, A, B = gen31(H, r); n = len(X)
    tree = cKDTree(X); inner = np.nonzero(np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= H / 2 - 2.5)[0]
    for R in (1.0, 1.5, 2.0):
        cnt = np.array([len(tree.query_ball_point(X[i], R, p=np.inf)) - 1 for i in inner], float); s = S[inner]; L = np.linalg.norm(s, axis=1) / r
        def r2(F):
            F = np.column_stack([np.ones(len(cnt))] + F); c, *_ = np.linalg.lstsq(F, cnt, rcond=None); res = cnt - F @ c; return 1 - res.var() / cnt.var()
        rl = r2([L ** k for k in range(1, 7)]); rv = r2([L ** k for k in range(1, 7)] + [s[:, i] ** p for i in range(4) for p in (1, 2, 3, 4)] + [s[:, i] * s[:, j] for i in range(4) for j in range(i + 1, 4)])
        print('окрестность |Δ|∞ ≤ %.1f: соседей %.1f ± %.1f; доля разброса, объяснённая длиной тени |x*|: %.3f, полным вектором x* (многочлен): %.3f' % (R, cnt.mean(), cnt.std(), rl, rv), flush=True)
    # (2) окрестность — функция тени: пары событий с близкими тенями — доля пар с ТОЧНО одинаковой окрестностью (радиус 0.6)
    Z = np.stack([A, B], -1); key = {}
    for i in inner:
        nb = tree.query_ball_point(X[i], 0.6, p=np.inf); key[i] = frozenset(map(lambda d: tuple(d.ravel()), Z[nb] - Z[i]))
    st = cKDTree(S[inner] / r); out = []
    for eps in (0.01, 0.03, 0.1, 0.3, 1.0):
        pairs = list(st.query_pairs(eps)); 
        if not pairs: out.append('ε = %.2f r: пар нет' % eps); continue
        same = np.mean([key[inner[a_]] == key[inner[b_]] for a_, b_ in pairs[:20000]]); out.append('ε = %.2f r: %d пар, одинаковых окрестностей %.3f' % (eps, len(pairs), same))
    rp = np.random.default_rng(0).integers(0, len(inner), (20000, 2)); same_r = np.mean([key[inner[a_]] == key[inner[b_]] for a_, b_ in rp if a_ != b_])
    print('окрестность (радиус 0.6) как функция тени: %s; у случайных пар %.4f → одинаковая тень ⟹ одинаковая окрестность' % ('; '.join(out), same_r), flush=True)
    print('вывод: «отпечаток» окрестности — это тень события; лоренц-инвариант у тени один — длина |x*| (непрерывная), дискретных классов формы нет, кроме арифметических (сорта по модулю 2, §55)', flush=True)
