"""Ш2е: точная дискретная группа Лоренца кристалла (журнал `track31-doc` §120).
(1) Буст в плоскости (t, x) с ch η = τ (η₀ = arccosh τ = 1.0613; это единица a = τ, b = 1 уравнения a² − τb² = 1 над Z[τ]; её сопряжение — поворот, сохраняющий шар тени)
переводит мир (сдвиг 0) в себя точно — проверяем по событиям. (2) Следствие: статистика связей вдоль оси x — периодическая функция быстроты с периодом η₀ (а не постоянная, как у посева)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.core import crystal, r_for_density
from scipy.spatial import cKDTree
TAU = (1 + 5 ** 0.5) / 2

def boost(eta, ax=1):
    B = np.eye(4); B[0, 0] = B[ax, ax] = math.cosh(eta); B[0, ax] = B[ax, 0] = math.sinh(eta); return B

if __name__ == '__main__':
    T0 = time.time(); r = r_for_density(1.0, 4); X = crystal([(-9, 9)] * 4, r); tr = cKDTree(X); e0 = math.acosh(TAU)
    for nm, B in (('η₀ вдоль x', boost(e0, 1)), ('η₀ вдоль z', boost(e0, 3)), ('2η₀', boost(2 * e0, 1)), ('η = 0.5 (не из группы)', boost(0.5, 1))):
        Y = X @ B.T; Y = Y[np.abs(Y).max(1) < 6]; d, _ = tr.query(Y)
        print('Ш2е-1. %s: образов в ящике %d, совпали с событиями %d (невязка %.0e)' % (nm, len(Y), int((d < 1e-9).sum()), np.sort(d)[len(d) // 2]), flush=True)
    # (2) связи вдоль оси x по быстроте; якоря — события у начала
    Tc = 1.4 * math.cosh(2.4); R0 = Tc + 3; X = crystal([(-R0, 1.5)] + [(-R0, R0)] * 3, r); A = np.nonzero((np.abs(X[:, 0]) < 1.2) & (np.sqrt((X[:, 1:] ** 2).sum(1)) < 1.2))[0]
    etas = []
    for a in A:
        d = X[a] - X; dt = d[:, 0]; s2 = dt ** 2 - (d[:, 1:] ** 2).sum(1); cone = np.nonzero((dt > 0) & (s2 > 1e-12) & (dt <= Tc))[0]
        Z = X[cone]; dz = Z[None, :, :] - Z[:, None, :]; P = (dz[..., 0] > 0) & (dz[..., 0] ** 2 - (dz[..., 1:] ** 2).sum(-1) > 1e-12); lk = P.sum(1) == 0
        dd = d[cone]; tau = np.sqrt(s2[cone]); n = dd[:, 1:] / np.linalg.norm(dd[:, 1:], axis=1, keepdims=True).clip(1e-12)
        along = np.abs(n[:, 0]) > 0.9; sel = lk & along & (tau < 1.4)
        etas.append(np.arccosh(np.clip(dt[cone][sel] / tau[sel], 1, None)))
    etas = np.concatenate(etas); edges = np.arange(0, 2.41, 0.15); h, _ = np.histogram(etas, edges)
    # объём полосы в конусе |n_x| > 0.9 ∝ ∫ sinh²η dη
    vol = np.array([(math.sinh(2 * b) / 4 - b / 2) - (math.sinh(2 * a) / 4 - a / 2) for a, b in zip(edges[:-1], edges[1:])]); dens = h / vol; dens /= dens[vol > 0].mean()
    print('Ш2е-2. связи вдоль оси x (якорей %d, связей %d): плотность на гиперболический объём по быстроте (средняя = 1): %s; период группы η₀ = %.3f   %.0f с'
          % (len(A), len(etas), ' '.join('%.2f:%.2f' % (a, z) for a, z in zip(edges[:-1], dens)), e0, time.time() - T0), flush=True)
