"""К2в: масса доменной стенки из окна тени (журнал `track31-doc` §117).
Кандидат без новой формы: M(y) = μ·(1 − |y′|²/r²) — профиль самого окна тени (наибольшая в середине тонкого слоя, ноль на краю окна). Сравнение с постоянной массой (§116):
окно по μ, где ровно d лёгких мод (< 0.1), щель, доля у края; k = 2 и 4 тонких оси (r = 1.765, золотой алфавит). Вопрос: шире ли окно и есть ли в нём «естественное» μ."""
import os, sys, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10k_util import dense_dirac
from b3_31 import numbers
if __name__ == '__main__':
    r = 1.765; c, cp = numbers(-r, r, -r, r); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c)
    hs = np.diff(c); print('К2в-0. шаги тонкой оси (мир): %s; 1/h: %.2f…%.2f; Вильсон 2/h²: %.1f…%.1f' % (' '.join('%.3f' % h for h in hs), 1 / hs.max(), 1 / hs.min(), 2 / hs.max() ** 2, 2 / hs.min() ** 2), flush=True)
    for k in (2, 4):
        I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; Qk = Q[ok]; w = (r * r - Qk) ** 2; w = w / w.sum()
        H0, Gk, d = dense_dirac(c, I, w, k, 1.0); n = len(I); edge = np.array([np.any((v == 0) | (v == m - 1)) for v in I])
        prof = 1 - Qk / r ** 2; Pm = np.kron(np.diag(prof), np.eye(d)) @ Gk
        for nm, Mop, grid in (('постоянная', Gk, np.arange(0.0, 6.01, 0.25)), ('профиль окна', Pm, np.arange(0.0, 12.01, 0.5))):
            rows = []
            for mu in grid:
                ev, V = la.eigh(H0 - mu * Mop); aa = np.abs(ev); oo = np.argsort(aa); aa, V = aa[oo], V[:, oo]
                fe = float(((np.abs(V[:, :d]) ** 2).sum(1).reshape(n, d).sum(1) / d)[edge].sum()); rows.append((mu, aa[d - 1], aa[d], fe))
            win = [x for x in rows if x[1] < 0.1 and x[2] / x[1] > 3]; best = min(rows, key=lambda x: x[1])
            wtxt = ('%.2f…%.2f (%d точек из %d)' % (min(x[0] for x in win), max(x[0] for x in win), len(win), len(rows))) if win else 'нет'
            print('К2в. k = %d, масса — %s: окно μ с ровно %d лёгкими (< 0.1, щель > 3) — %s; лучшее μ = %.2f: %.4f, щель ×%.0f, у края %.0f %%'
                  % (k, nm, d, wtxt, best[0], best[1], best[2] / best[1], 100 * best[3]), flush=True)
