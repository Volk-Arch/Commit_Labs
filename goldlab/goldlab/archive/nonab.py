#!/usr/bin/env python3
"""НЕАБЕЛЕВО ПОЛЕ ИЗ ФОРМЫ СРЕЗА (шаг к сильному взаимодействию).
Срез 1+1 в R^{1,1} ⊕ R⁴ (тень кубического кристалла — 4 направления, `slice-doc` §7): y(T, x) = (T, x, h(T, x)), h ∈ R⁴.
Нормальная рамка N₁…N₄ (Грам–Шмидт в метрике diag(+, −, −, −, −, −)); связность A_μ^{ab} = ⟨N_a, ∂_μN_b⟩ ∈ so(4);
кривизна F = ∂_T A_x − ∂_x A_T + [A_T, A_x]; уравнение Риччи: F^{ab} = g^{λσ}(K^a_{Tλ}K^b_{xσ} − K^a_{xλ}K^b_{Tσ}).
Неабелевость: [F(p), F(q)] ≠ 0 и обходы двух петель в разном порядке дают разные повороты (U_A U_B ≠ U_B U_A).
Контроль: изгиб только в одной плоскости (абелево, SO(2) внутри SO(4)) — коммутаторы 0."""
import numpy as np
from scipy.linalg import expm
eta = np.diag([1.0, -1, -1, -1, -1, -1])
def make_h(kind, k=0.15, l=0.12, a=1.5):
    if kind == 'abelian':
        return lambda T, x: np.array([k * (T * T + x * x) / 2, k * T * x, 0.0, 0.0])
    # две «закрутки» в разных плоскостях нормалей, центры разнесены: (e1, e2) у начала, (e2, e3) в точке (a, 0), (e3, e4) по x
    return lambda T, x: np.array([k * (T * T + x * x) / 2, k * T * x + l * ((T - a) ** 2 + x * x) / 2, l * (T - a) * x + k * ((T) ** 2 + (x - a) ** 2) / 2, k * T * (x - a)])
def embed(h, T, x): return np.r_[T, x, h(T, x)]
def frame(h, T, x, d=1e-5):
    eT = (embed(h, T + d, x) - embed(h, T - d, x)) / (2 * d); ex = (embed(h, T, x + d) - embed(h, T, x - d)) / (2 * d)
    ip = lambda u, v: u @ eta @ v; tang = [eT, ex]; G = np.array([[ip(u, v) for v in tang] for u in tang]); Gi = np.linalg.inv(G)
    proj = lambda v: v - sum(c * e for c, e in zip(Gi @ np.array([ip(u, v) for u in tang]), tang))
    N = []
    for k in range(4):
        v = proj(np.eye(6)[2 + k])
        for w in N: v = v - (ip(v, w) / ip(w, w)) * w
        N.append(v / np.sqrt(-ip(v, v)))
    return np.array(N), G, eT, ex
def conn(h, T, x, d=1e-4):
    N, _, _, _ = frame(h, T, x); ip = lambda u, v: -(u @ eta @ v)
    Np, Nm = frame(h, T + d, x)[0], frame(h, T - d, x)[0]; dNT = (Np - Nm) / (2 * d)
    Np, Nm = frame(h, T, x + d)[0], frame(h, T, x - d)[0]; dNx = (Np - Nm) / (2 * d)
    AT = np.array([[ip(N[a], dNT[b]) for b in range(4)] for a in range(4)]); Ax = np.array([[ip(N[a], dNx[b]) for b in range(4)] for a in range(4)])
    return AT, Ax
def curvature(h, T, x, d=1e-3):
    AT, Ax = conn(h, T, x)
    dAx_dT = (conn(h, T + d, x)[1] - conn(h, T - d, x)[1]) / (2 * d); dAT_dx = (conn(h, T, x + d)[0] - conn(h, T, x - d)[0]) / (2 * d)
    return dAx_dT - dAT_dx + (AT @ Ax - Ax @ AT)
def ricci(h, T, x, d=1e-4):
    N, G, eT, ex = frame(h, T, x); Gi = np.linalg.inv(G); ip = lambda u, v: u @ eta @ v
    yy = lambda T_, x_: embed(h, T_, x_)
    dTT = (yy(T + d, x) - 2 * yy(T, x) + yy(T - d, x)) / d ** 2; dxx = (yy(T, x + d) - 2 * yy(T, x) + yy(T, x - d)) / d ** 2
    dTx = (yy(T + d, x + d) - yy(T + d, x - d) - yy(T - d, x + d) + yy(T - d, x - d)) / (4 * d * d)
    K = np.array([[[-ip(D, N[a]) for D in row] for row in ((dTT, dTx), (dTx, dxx))] for a in range(4)])   # K[a, μ, ν]
    return np.array([[np.einsum('ls,l,s->', Gi, K[a, 0], K[b, 1]) - np.einsum('ls,l,s->', Gi, K[a, 1], K[b, 0]) for b in range(4)] for a in range(4)])
def holonomy(h, path, nsteps=400):
    U = np.eye(4)
    for (T0, x0), (T1, x1) in zip(path[:-1], path[1:]):
        for s in range(nsteps):
            Tm = T0 + (s + 0.5) / nsteps * (T1 - T0); xm = x0 + (s + 0.5) / nsteps * (x1 - x0)
            AT, Ax = conn(h, Tm, xm); U = expm(-(AT * (T1 - T0) + Ax * (x1 - x0)) / nsteps) @ U
    return U
if __name__ == "__main__":
  for kind in ("abelian", "nonabelian"):
      h = make_h(kind); pts = [(0.0, 0.0), (1.5, 0.0), (0.0, 1.5), (0.7, 0.7)]
      Fs = [curvature(h, *p) for p in pts]; Rs = [ricci(h, *p) for p in pts]
      err = max(np.abs(F - R).max() / max(np.abs(R).max(), 1e-12) for F, R in zip(Fs, Rs))
      comm = max(np.abs(Fs[i] @ Fs[j] - Fs[j] @ Fs[i]).max() for i in range(4) for j in range(i + 1, 4)) / max(np.abs(F).max() for F in Fs) ** 2
      loopA = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]; loopB = [(0, 0), (0, 1), (-1, 1), (-1, 0), (0, 0)]
      UA, UB = holonomy(h, loopA), holonomy(h, loopB)
      nc = np.abs(UA @ UB - UB @ UA).max(); rot = np.abs(UA - np.eye(4)).max()
      print(f'{kind:11s}: Риччи F = [K, K] — отн. расхождение {err:.1e}; [F(p), F(q)]/|F|² до {comm:.2e}; петля поворачивает рамку на {rot:.3f}; |U_A U_B − U_B U_A| = {nc:.2e}')
      if kind == 'nonabelian':
          print('   F в начале координат (so(4), верхний треугольник):', ' '.join(f'{Fs[0][a, b]:+.4f}' for a in range(4) for b in range(a + 1, 4)))

  print('--- уточнение ---')
  h = make_h('nonabelian')
  for p in ((0.0, 0.0), (1.5, 0.0), (0.7, 0.7)):
      F, R = curvature(h, *p), ricci(h, *p)
      print(f'точка {p}: |F + R|/|R| = {np.abs(F + R).max() / np.abs(R).max():.1e}  (F = −R: знак — соглашение об ориентации K)')
  def lasso(c, r=0.6, base=(0.0, 0.0), n=24):
      ring = [(c[0] + r * np.cos(2 * np.pi * k / n), c[1] + r * np.sin(2 * np.pi * k / n)) for k in range(n + 1)]
      return [base, ring[0]] + ring[1:] + [base]
  UA = holonomy(h, lasso((1.5, 0.0)), nsteps=60); UB = holonomy(h, lasso((0.0, 1.5)), nsteps=60)
  print(f'лассо вокруг двух центров закрутки: повороты {np.abs(UA - np.eye(4)).max():.3f} и {np.abs(UB - np.eye(4)).max():.3f}; |U_A U_B − U_B U_A| = {np.abs(UA @ UB - UB @ UA).max():.2e}')
  ha = make_h('abelian'); UA = holonomy(ha, lasso((1.5, 0.0)), nsteps=60); UB = holonomy(ha, lasso((0.0, 1.5)), nsteps=60)
  print(f'контроль (одна плоскость): |U_A U_B − U_B U_A| = {np.abs(UA @ UB - UB @ UA).max():.2e}')
