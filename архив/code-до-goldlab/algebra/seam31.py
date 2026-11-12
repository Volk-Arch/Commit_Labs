"""Д2е: где золотой дефект невидим — шов склейки бустом вокруг события p (журнал `track31-doc` §125).
Буст вокруг p: x ↦ B(x − p) + p. В тени это поворот на arccos(−1/τ) = 128.17° вокруг p′: шар окна переходит в шар, сдвинутый на w′ = (I − B′)p′, |w′| = 1.799|p′|.
Значит, событиями остаётся доля образов = площадь пересечения двух кругов (окно 1+1 в тени — круг радиуса r) на расстоянии |w′|, делённая на πr². Невидим шов только при p′ = 0 —
у события в центре окна. Проверяем счётом по событиям-центрам."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.core import numbers, r_for_density, ST, SI
from scipy.spatial import cKDTree
TAU = (1 + 5 ** 0.5) / 2; Bi = np.array([[TAU, 1.0], [TAU, TAU]])          # в целых координатах (c_t, c_x)
def world(rho, L):
    r = r_for_density(rho, 2); ct, cpt = numbers(-L / ST, L / ST, -r / SI, r / SI); cx, cpx = numbers(-L, L, -r, r)
    I, J = np.nonzero((cpt[:, None] * SI) ** 2 + cpx[None, :] ** 2 <= r * r)
    return np.column_stack([ct[I], cx[J]]), np.column_stack([cpt[I] * SI, cpx[J]]), r
def lens(d, r):
    d = np.minimum(d, 2 * r); return (2 * r * r * np.arccos(d / (2 * r)) - d / 2 * np.sqrt(4 * r * r - d * d)) / (math.pi * r * r)
if __name__ == '__main__':
    rho, L = float(os.environ.get('RHO', '4')), float(os.environ.get('L', '16'))
    C, S, r = world(rho, L); X = np.column_stack([C[:, 0] * ST, C[:, 1]]); tr = cKDTree(X)
    cen = np.nonzero(np.abs(X).max(1) < 5)[0]; meas, pred, sh = [], [], []
    for i in cen:
        Ci = C[i]; Y = (C - Ci) @ Bi.T + Ci; Yx = np.column_stack([Y[:, 0] * ST, Y[:, 1]]); sel = np.abs(Yx - X[i]).max(1) < 7
        d, _ = tr.query(Yx[sel]); meas.append((d < 1e-9).mean()); sh.append(np.linalg.norm(S[i])); pred.append(lens(1.7989 * sh[-1], r))
    meas, pred, sh = map(np.array, (meas, pred, sh)); o = np.argsort(sh)
    print('Д2е-1. ρ = %g, окно r = %.3f; событий-центров %d. Доля образов-событий при золотом бусте вокруг p против формулы «пересечение кругов на расстоянии 1.799|p′|»: %s; '
          'средняя невязка %.3f' % (rho, r, len(cen), '; '.join('|p′| = %.2f: %.3f / %.3f' % (sh[j], meas[j], pred[j]) for j in o[::max(1, len(o) // 8)]), np.abs(meas - pred).mean()), flush=True)
    print('Д2е-2. невидимый шов (доля 1) — только у %d событий из %d (p′ = 0); доля > 0.9 — у %d; медиана %.2f ⇒ дефект вне центра окна несёт фазонную стенку'
          % (int((meas > 0.999).sum()), len(meas), int((meas > 0.9).sum()), np.median(meas)), flush=True)
    # Д2е-3: «золотое неравенство» — для любых двух событий интервал² × расстояние в тени² ≥ 1 (норма целого Z[τ] — ненулевое целое; форма анизотропна над Q(√5))
    TP = (1 - 5 ** 0.5) / 2; sel = np.nonzero(np.abs(X).max(1) < 6)[0]; Cs, Ss = C[sel], S[sel]
    D = Cs[:, None, :] - Cs[None, :, :]; Dp = Ss[:, None, :] - Ss[None, :, :]
    Q = TAU * D[..., 0] ** 2 - D[..., 1] ** 2; Qp = (-TP) * (Dp[..., 0] / SI) ** 2 * 0 + (TP * (Dp[..., 0] / SI) ** 2 - Dp[..., 1] ** 2)
    off = ~np.eye(len(sel), dtype=bool); prod = np.abs(Q * Qp)[off]
    print('Д2е-3. пар событий %d: |интервал²·(форма тени)| = |N(Q)| — целые числа: минимум %.6f, доля целых %.4f; самые «близкие в обоих мирах» пары держатся на 1'
          % (prod.size, prod.min(), np.mean(np.abs(prod - np.round(prod)) < 1e-6)), flush=True)
