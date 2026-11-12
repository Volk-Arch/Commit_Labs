"""К2д: откуда масса доменной стенки — два кандидата без новых чисел (журнал `track31-doc` §118).
А. M(y) = m·W_loc(y): W_loc — диагональ того же члена Вильсона на метке (Σ рёбер κ/h²/w — его задают те же рёбра и веса окна); m — безразмерное. Если лучшее m не зависит от числа
   тонких осей — масса стенки есть часть той же кинетики (как M ≈ r у стандартной стенки), а не новое число.
Б. M(y) = κ·R_y, R_y = √(r² − |y′|²): метка y — 4D-кристалл с окном радиуса R_y, его шаг ∝ 1/R_y ⇒ «масса = обратный локальный шаг»; проверяем, одно ли κ на всех размерностях.
Критерий: ровно d лёгких мод (< 0.1) со щелью > 3; лучшее значение и окно — для k = 2 и 4 (точно)."""
import os, sys, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10k_util import dense_dirac
from b3_31 import numbers
from k10b_31 import edges

def wloc(c, I, w):
    E = edges(c, I); out = np.zeros(len(I))
    for i, j, ax, h in E:
        kap = 0.5 * (w[i] + w[j]) / h ** 2; out[i] += kap / w[i]; out[j] += kap / w[j]
    return out

def scan(H0, Gk, d, prof, grid):
    rows = []
    P = np.kron(np.diag(prof), np.eye(d)) @ Gk
    for x in grid:
        a = np.sort(np.abs(la.eigvalsh(H0 - x * P))); rows.append((x, a[d - 1], a[d]))
    win = [z for z in rows if z[1] < 0.1 and z[2] / z[1] > 3]; best = max(win, key=lambda z: z[2] / z[1]) if win else min(rows, key=lambda z: z[1])   # лучшее — по щели среди лёгких
    return rows, win, best

if __name__ == '__main__':
    r = 1.765; c, cp = numbers(-r, r, -r, r); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c); res = {}
    for k in (2, 4):
        I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; Qk = Q[ok]; w = (r * r - Qk) ** 2; w = w / w.sum()
        H0, Gk, d = dense_dirac(c, I, w, k, 1.0); W = wloc(c, I, w); Ry = np.sqrt(r * r - Qk)
        for nm, prof, grid in (('А: m·W_loc', W, np.arange(0.02, 2.01, 0.04)), ('Б: κ·R_y', Ry, np.arange(0.25, 8.01, 0.25))):
            rows, win, best = scan(H0, Gk, d, prof, grid)
            wt = ('%.2f…%.2f (%d из %d)' % (min(z[0] for z in win), max(z[0] for z in win), len(win), len(rows))) if win else 'нет'
            res[(k, nm[0])] = best[0]; res[(k, nm[0], 'win')] = (min(z[0] for z in win), max(z[0] for z in win)) if win else None
            print('К2д. k = %d, %s: среднее W_loc = %.1f; окно с ровно %d лёгкими — %s; лучшее (по щели) %.2f: %.4f, щель ×%.0f' % (k, nm, W.mean(), d, wt, best[0], best[1], best[2] / best[1]), flush=True)
    for c_ in ('А', 'Б'):
        w2, w4 = res[(2, c_, 'win')], res[(4, c_, 'win')]
        ov = (max(w2[0], w4[0]), min(w2[1], w4[1])) if (w2 and w4) else None
        print('К2д-итог. %s: окно k = 2 %s, k = 4 %s ⇒ общее %s; лучшие по щели %.2f / %.2f' % (c_, '%.2f…%.2f' % w2 if w2 else 'нет', '%.2f…%.2f' % w4 if w4 else 'нет',
              ('%.2f…%.2f' % ov) if ov and ov[0] <= ov[1] else 'нет', res[(2, c_)], res[(4, c_)]), flush=True)
