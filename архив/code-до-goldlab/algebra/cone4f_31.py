"""Д2и: множитель «конус против закона площади» для дираковского фермиона (Вильсон, r = 1) на полностью дискретной 4D-решётке (журнал `track31-doc` §128).
Как `cone4_31`, но поле — спинор. Конус из k четвертей квадратной решётки (вершина в центре клетки) в (x, y), оси (z, τ) — решёточные импульсы. Копии четверти соединены поворотом на 90°
со спинорным множителем S = cos(π/4) + sin(π/4)γ_xγ_y; на одном шве — ещё −1, чтобы обход вершины давал поворот спинора на дефицит (α − 2π), а не на α: при k = 4 это совпадает с плоской
решёткой (проверка). F = −Σ_p ln|det D(p)|, ΔF(k) = F_k − (k/4)F_4, 1/(8πG) = −ΔF/δ (линейная часть). Сравнение — с запутанностью Дирака — Вильсона (§92): 1/G = 4s_D, s_D = 0.2207."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cone31 import points, quadrant

s1 = np.array([[0, 1], [1, 0]], complex); s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.diag([1, -1]).astype(complex); I2 = np.eye(2)
G = [np.kron(s1, s1), np.kron(s1, s2), np.kron(s1, s3), np.kron(s2, I2)]          # евклидовы γ_x, γ_y, γ_z, γ_τ: {γ_μ, γ_ν} = 2δ
assert all(np.allclose(G[a] @ G[b] + G[b] @ G[a], 2 * (a == b) * np.eye(4)) for a in range(4) for b in range(4))
S = math.cos(math.pi / 4) * np.eye(4) - math.sin(math.pi / 4) * G[0] @ G[1]; Si = np.linalg.inv(S)          # S⁻¹γ_y S = γ_x: кадр копии повёрнут на −90°

def build(P, inner, k, m, w, sz, st, r=1.0):
    q = quadrant(P); idx = {tuple(np.round(p, 9)): i for i, p in enumerate(P)}; Q1 = np.nonzero((q == 0) & inner)[0]; pos = {s: n for n, s in enumerate(Q1)}; n1 = len(Q1)
    N = 4 * k * n1; D = np.zeros((N, N), complex); diag = (2 * r + m + w) * np.eye(4) + 1j * sz * G[2] + 1j * st * G[3]
    for a in range(k):
        for s in Q1: i = 4 * (a * n1 + pos[s]); D[i:i + 4, i:i + 4] += diag
    def T(e):                                                                        # (Dψ)_i ∋ T(e) ψ_{i+e}
        mu = 0 if abs(e[0]) > 0.5 else 1; sg = np.sign(e[mu]); return 0.5 * (sg * G[mu] - r * np.eye(4))
    rot_inv = lambda p: np.array([p[1], -p[0]])
    for s in Q1:
        for e in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pj = P[s] + np.array(e, float); j = idx.get(tuple(np.round(pj, 9)))
            if j is None or not inner[j]: continue                                   # Дирихле снаружи
            if q[j] == 0:
                for a in range(k):
                    I = 4 * (a * n1 + pos[s]); J = 4 * (a * n1 + pos[j]); D[I:I + 4, J:J + 4] += T(e)
            elif q[j] == 1:
                t = idx[tuple(np.round(rot_inv(pj), 9))]
                for a in range(k):
                    sgn = -1.0 if a == k - 1 else 1.0; I = 4 * (a * n1 + pos[s]); J = 4 * (((a + 1) % k) * n1 + pos[t])
                    D[I:I + 4, J:J + 4] += sgn * T(e) @ S                            # строка копии a, столбец копии a+1
                    D[J:J + 4, I:I + 4] += sgn * Si @ T(-np.array(e, float))         # обратное ребро в кадре копии a+1
    return D

def F(P, inner, k, m, Np):
    p = 2 * np.pi * (np.arange(Np) + 0.5) / Np; tot = 0.0
    for a in range(Np):
        for b in range(a, Np):
            mult = 1 if a == b else 2
            Dm = build(P, inner, k, m, (1 - math.cos(p[a])) + (1 - math.cos(p[b])), math.sin(p[a]), math.sin(p[b]))
            tot += mult * np.linalg.slogdet(Dm)[1]
    return -tot / Np ** 2

if __name__ == '__main__':
    T0 = time.time(); m = float(os.environ.get('MASS', '0.1')); Np = int(os.environ.get('NP', '12')); res = []
    for R in [float(x) for x in os.environ.get('RS', '5,7,9').split(',')]:
        P = points('square_c', R + 2); inner = np.hypot(P[:, 0], P[:, 1]) <= R
        F4 = F(P, inner, 4, m, Np)
        # проверка k = 4 против плоской решётки без копий: та же функция при k = 4 строит круг целиком из четвертей; независимая проверка — свободная энергия круга с глобальным кадром
        dF = {k: F(P, inner, k, m, Np) - k / 4 * F4 for k in (3, 5)}
        lin = -(dF[3] - dF[5]) / math.pi; Ginv = 8 * math.pi * lin; res.append(Ginv)
        print('Д2и. R = %g (узлов сечения %d), m = %.2f, сетка %d²: ΔF(k = 3 / 5) = %+.5f / %+.5f; 1/G = %.4f на дираковский фермион; запутанность 4s_D = 0.883 ⇒ отношение %.2f   %.0f с'
              % (R, int(inner.sum()), m, Np, dF[3], dF[5], Ginv, Ginv / 0.883, time.time() - T0), flush=True)
    print('Д2и-итог. Фермион: 1/G_нав = %.4f, отношение к запутанности %.2f (скаляр — 0.55, §127)' % (res[-1], res[-1] / 0.883), flush=True)
