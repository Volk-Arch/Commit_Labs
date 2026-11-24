"""НЕАБЕЛЕВО ПОЛЕ ИЗ ФОРМЫ СРЕЗА (восстановлено из архива gauge-doc §740; обобщено на p нормалей §744, A6/C3).
Лист мира размерности d в R^{1,D} (D+1 = d+p): y(pt) = (pt, h(pt)), h ∈ R^p — изгиб в теневые (нормальные) направления.
Нормальная рамка N₁…N_p (Грам–Шмидт в метрике diag(+,−,…,−)); связность A_μ^{ab} = ⟨N_a, ∂_μN_b⟩ ∈ so(p);
кривизна F_{μν} = ∂_μA_ν − ∂_νA_μ + [A_μ, A_ν]; уравнение Риччи: F^{ab} = g^{λσ}(K^a_{μλ}K^b_{νσ} − K^a_{νλ}K^b_{μσ}).
Неабелевость: обходы двух петель в разном порядке дают разные повороты (U_A U_B ≠ U_B U_A); контроль — изгиб в одной плоскости (абелево).
Группа = SO(p) нормального расслоения (gauge-doc: окно-шар ⇒ максимальная группа, Шустер–Яффе).
  d=2, p=4 (срез 1+1 в R⁶, архивная проверка gauge-doc) → so(4) = su(2)⊕su(2);
  d=4, p=6 (лист 3+1 в кристалле R^{1,9}, 10=4 толстых+6 тонких) → so(6) ≅ su(4) — ЦВЕТНАЯ группа из геометрии (§97 «SU(4)⊂SO(6)»),
  выбор комплексной структуры (лептонное направление) ломает su(4)→su(3) (§79/k6_31/k4_31). Группа не названа руками — ранг расслоения = число тонких осей.
Самодействие поля (динамика YM) — physics/ym.py; связь β с геометрией — §97 (1/g² = ⟨|K|²⟩/16πG, ◐ абсолютная связь)."""
import numpy as np
from scipy.linalg import expm


def _eta(D):
    return np.diag([1.0] + [-1.0] * (D - 1))


def _embed(h, pt):
    return np.concatenate([np.asarray(pt, float), np.asarray(h(*pt), float)])


def frame_n(h, pt, p, d=1e-5):
    """Нормальная рамка p нормалей листа d-мерного в R^{1,d+p-1}. Возвращает (N, G, касательные)."""
    pt = np.asarray(pt, float); dd = len(pt); D = dd + p; eta = _eta(D)
    ip = lambda u, v: u @ eta @ v
    tang = []
    for mu in range(dd):
        a = pt.copy(); b = pt.copy(); a[mu] += d; b[mu] -= d
        tang.append((_embed(h, a) - _embed(h, b)) / (2 * d))
    G = np.array([[ip(u, v) for v in tang] for u in tang]); Gi = np.linalg.inv(G)
    proj = lambda v: v - sum(c * e for c, e in zip(Gi @ np.array([ip(u, v) for u in tang]), tang))
    N = []
    for k in range(p):
        v = proj(np.eye(D)[dd + k])
        for w in N: v = v - (ip(v, w) / ip(w, w)) * w
        N.append(v / np.sqrt(-ip(v, v)))
    return np.array(N), G, tang


def conn_n(h, pt, p, d=1e-4):
    """Связность нормального расслоения: список d матриц A_μ ∈ so(p)."""
    pt = np.asarray(pt, float); dd = len(pt); D = dd + p; eta = _eta(D)
    N = frame_n(h, pt, p)[0]; ip = lambda u, v: -(u @ eta @ v)
    A = []
    for mu in range(dd):
        a = pt.copy(); b = pt.copy(); a[mu] += d; b[mu] -= d
        dN = (frame_n(h, a, p)[0] - frame_n(h, b, p)[0]) / (2 * d)
        A.append(np.array([[ip(N[x], dN[y]) for y in range(p)] for x in range(p)]))
    return A


def curv_n(h, pt, p, mu, nu, d=1e-3):
    pt = np.asarray(pt, float)
    a = pt.copy(); b = pt.copy(); a[mu] += d; b[mu] -= d
    dA_nu = (conn_n(h, a, p)[nu] - conn_n(h, b, p)[nu]) / (2 * d)
    a = pt.copy(); b = pt.copy(); a[nu] += d; b[nu] -= d
    dA_mu = (conn_n(h, a, p)[mu] - conn_n(h, b, p)[mu]) / (2 * d)
    A = conn_n(h, pt, p)
    return dA_nu - dA_mu + (A[mu] @ A[nu] - A[nu] @ A[mu])


def holonomy_n(h, path, p, nsteps=400):
    """Упорядоченная экспонента U = P exp(−∫A) вдоль пути в параметрах листа; U ∈ SO(p)."""
    path = [np.asarray(q, float) for q in path]; dd = len(path[0]); U = np.eye(p)
    for q0, q1 in zip(path[:-1], path[1:]):
        dq = q1 - q0
        for s in range(nsteps):
            qm = q0 + (s + 0.5) / nsteps * dq
            A = conn_n(h, qm, p)
            U = expm(-sum(A[mu] * dq[mu] for mu in range(dd)) / nsteps) @ U
    return U


# --- частный случай gauge-doc: срез 1+1 (d=2) в R^{1,1}⊕R⁴ (p=4), API архива сохранён ---
eta = _eta(6)


def make_h(kind, k=0.15, l=0.12, a=1.5):
    if kind == 'abelian':
        return lambda T, x: np.array([k * (T * T + x * x) / 2, k * T * x, 0.0, 0.0])
    # две «закрутки» в разных плоскостях нормалей, центры разнесены: (e1, e2) у начала, (e2, e3) в точке (a, 0), (e3, e4) по x
    return lambda T, x: np.array([k * (T * T + x * x) / 2, k * T * x + l * ((T - a) ** 2 + x * x) / 2, l * (T - a) * x + k * ((T) ** 2 + (x - a) ** 2) / 2, k * T * (x - a)])


def make_h6(k=0.15, l=0.12, a=1.5):
    """Лист 3+1 (T,x,y,z) в кристалле R^{1,9}: изгиб в 6 тонких нормалей, плоскости изгиба поворачиваются от места к месту.
    Петли считаем в плоскости (T,x) при y=z=0; рамка полная 4D (касательные ∂_T,∂_x,∂_y,∂_z)."""
    def h(T, x, y=0.0, z=0.0):
        return np.array([k * (T * T + x * x) / 2,
                         k * T * x + l * ((T - a) ** 2 + x * x) / 2,
                         l * (T - a) * x + k * (T * T + (x - a) ** 2) / 2,
                         k * T * (x - a),
                         l * (T * y + x * z) + k * (T * T + y * y) / 2,
                         k * (y * y + z * z) / 2 + l * T * z])
    return h


def embed(h, T, x): return np.r_[T, x, h(T, x)]


def frame(h, T, x, d=1e-5):
    N, G, tang = frame_n(h, (T, x), 4, d); return N, G, tang[0], tang[1]


def conn(h, T, x, d=1e-4):
    A = conn_n(h, (T, x), 4, d); return A[0], A[1]


def curvature(h, T, x, d=1e-3): return curv_n(h, (T, x), 4, 0, 1, d)


def ricci(h, T, x, d=1e-4):
    N, G, eT, ex = frame(h, T, x); Gi = np.linalg.inv(G); ip = lambda u, v: u @ eta @ v
    yy = lambda T_, x_: embed(h, T_, x_)
    dTT = (yy(T + d, x) - 2 * yy(T, x) + yy(T - d, x)) / d ** 2; dxx = (yy(T, x + d) - 2 * yy(T, x) + yy(T, x - d)) / d ** 2
    dTx = (yy(T + d, x + d) - yy(T + d, x - d) - yy(T - d, x + d) + yy(T - d, x - d)) / (4 * d * d)
    K = np.array([[[-ip(D, N[a]) for D in row] for row in ((dTT, dTx), (dTx, dxx))] for a in range(4)])   # K[a, μ, ν]
    return np.array([[np.einsum('ls,l,s->', Gi, K[a, 0], K[b, 1]) - np.einsum('ls,l,s->', Gi, K[a, 1], K[b, 0]) for b in range(4)] for a in range(4)])


def holonomy(h, path, nsteps=400): return holonomy_n(h, path, 4, nsteps)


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
