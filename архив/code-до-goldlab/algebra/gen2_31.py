"""К7б: три оболочки алфавита и Z₃ из «умножения на τ по модулю 2» (журнал `track31-doc` §132).
Арифметика: Z[τ]/2 = F₄ = {0, 1, τ, τ²}; умножение на τ переставляет ненулевые классы по кругу (τ³ ≡ 1 mod 2) — точная Z₃, и у вектора F₄ⁿ \ {0} все орбиты ровно из 3.
Три ненулевые величины золотого алфавита тонкой оси попадают ровно в три ненулевых класса: ±1 → 1, ±τ → τ, ±τ⁻¹ → τ² (= τ⁻¹ + 2). Гипотеза «поколения — Z₃-образы одного
состояния на трёх оболочках» требует, чтобы у тонкого Дирака в M* были группы того же состава, сидящие на оболочках 1 и τ⁻¹. Проверка — k = 4 (точно): доли групп на оболочках."""
import os, sys, math, time, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10k_util import dense_dirac
from b3_31 import numbers
from k7a_31 import groups
TAU = (1 + 5 ** 0.5) / 2
if __name__ == '__main__':
    T0 = time.time(); r = 1.7654; c, cp = numbers(-r, r, -r, r); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c)
    b = np.rint((c - cp) / (TAU + 1 / TAU)).astype(int); a = np.rint(c - b * TAU).astype(int)
    cls = {(0, 0): '0', (1, 0): '1', (0, 1): 'τ', (1, 1): 'τ²'}; lab = [cls[(x % 2, y % 2)] for x, y in zip(a, b)]
    # Z₃: (a + bτ)·τ = b + (a + b)τ
    z3 = {'1': cls[(0, 1)], 'τ': cls[(1, 1)], 'τ²': cls[(1, 0)]}
    print('К7б. алфавит тонкой оси и классы по модулю 2: %s; умножение на τ: 1 → %s → %s → %s (порядок 3)'
          % (', '.join('%.3f:%s' % (x, l) for x, l in zip(c, lab)), z3['1'], z3[z3['1']], z3[z3[z3['1']]]), flush=True)
    w1 = lambda y: (r * r - y * y) ** 2
    print('К7б. вес окна тени на оболочку (одна ось, |y′|): 0 → %.2f, 1 → %.2f, τ → %.2f (тень τ⁻¹), τ⁻¹ → %.3f (тень τ — у края окна)' % (w1(0) / w1(0), w1(1) / w1(0), w1(1 / TAU) / w1(0), w1(TAU) / w1(0)), flush=True)
    k, Ms = 4, 3.227714
    I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; w = (r * r - Q[ok]) ** 2; w = w / w.sum()
    H0, G, d = dense_dirac(c, I, w, k, 1.0); ev, V = la.eigh(H0 - Ms * G); A = np.abs(ev); oo = np.argsort(A); A, V = A[oo], V[:, oo]
    mag = np.abs(c[I]); P = (np.abs(V) ** 2).reshape(len(I), d, -1).sum(1); i = 0; rows = []
    for val, mult in groups(A)[:12]:
        Pg = P[:, i:i + mult].sum(1) / mult; rows.append((val, mult, [float((Pg[:, None] * np.isclose(mag, s)).sum() / k) for s in (0, 1 / TAU, 1, TAU)])); i += mult
    print('К7б. k = 4, M* = %.4f: группы и доли на оболочках 0 / τ⁻¹ / 1 / τ: %s' % (Ms, '; '.join('%.3f×%d: %s' % (v, n, '/'.join('%.2f' % p for p in pr)) for v, n, pr in rows)), flush=True)
    d4 = [(v, pr) for v, n, pr in rows if n == d]
    print('К7б-итог. Все группы (и лёгкая, и d-кратные 0.61, 0.87, 1.07) сидят на оболочке τ (%.0f–%.0f %%), на τ⁻¹ — %.1f %%: оболочки неравноправны (окно тени даёт τ⁻¹ вес %.3f) ⇒ Z₃-образов поколения на других оболочках нет   %.0f с'
          % (100 * min(pr[3] for v, pr in d4), 100 * max(pr[3] for v, pr in d4), 100 * max(pr[1] for v, n, pr in rows), w1(TAU) / w1(0), time.time() - T0), flush=True)
