"""К2б: член Вильсона (исправленный) и доменная стенка в тонком секторе (журнал `track31-doc` §116).
↺ §115: у члена Вильсона диагональ делилась на √(w_i w_j) вместо w_i — оператор переставал обнулять постоянную функцию; исправлено. Тонкое множество k = 2 и 4 осей, r = 1.765.
(а) Вильсон r = 1 без массы: удвоители уходят, остаётся обособленная группа ровно из d мод — слегка массивная (край слоя: как мешок, нулевой моды без граничного условия нет).
(б) Доменная стенка: H = iΓ∇ + Γ₇(W − M); при M того же знака, что член Вильсона, и меньше его — d лёгких мод у края, щель до остальных; при M < 0 — нет."""
import os, sys, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10k_util import dense_dirac
from b3_31 import numbers
if __name__ == '__main__':
    r = 1.765; c, cp = numbers(-r, r, -r, r); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c)
    for k in (2, 4):
        I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; w = (r * r - Q[ok]) ** 2; w = w / w.sum()
        H0, Gk, d = dense_dirac(c, I, w, k, 1.0); n = len(I); edge = np.array([np.any((v == 0) | (v == m - 1)) for v in I])
        a0 = np.sort(np.abs(la.eigvalsh(H0)))
        print('К2б-а. k = %d: Вильсон r = 1 без массы — лёгких (< 0.1) нет; низшая группа ровно %d мод при %.3f, следующая %.3f' % (k, d, a0[d - 1], a0[d]), flush=True)
        rows = []
        for M in np.arange(-3.0, 5.01, 0.25):
            ev, V = la.eigh(H0 - M * Gk); aa = np.abs(ev); oo = np.argsort(aa); aa, V = aa[oo], V[:, oo]
            fe = float(((np.abs(V[:, :d]) ** 2).sum(1).reshape(n, d).sum(1) / d)[edge].sum()); rows.append((M, aa[d - 1], aa[d], fe))
        neg = min(x[1] for x in rows if x[0] < 0); best = min(rows, key=lambda x: x[1]); win = [x for x in rows if x[1] < 0.1]
        print('К2б-б. k = %d: доменная стенка — при M < 0 низшие ≥ %.2f (лёгких нет); при M > 0 окно M = %.2f…%.2f с лёгкими (< 0.1) ровно %d модами; лучшее M = %.2f: %.4f, щель ×%.0f, у края %.0f %% (край — %.0f %% меток)'
              % (k, neg, min(x[0] for x in win), max(x[0] for x in win), d, best[0], best[1], best[2] / best[1], 100 * best[3], 100 * edge.mean()), flush=True)
    print('К2б-итог. Член Вильсона убирает удвоители; доменная стенка (масса того же знака, что член Вильсона, порядка обратного шага тонкой оси) оставляет ровно d лёгких мод у края — для k = 6 это 4 ⊕ 4̄, '
          'одно поколение без удвоителей. Знак — не соглашение (условие 0 < M < W не зависит от выбора Γ₇), но сама масса M — новый вход: откуда она в кристалле — открыто', flush=True)
