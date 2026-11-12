#!/usr/bin/env python3
"""РАСПАД МАССИВНОГО → ДВА КВАНТА СВЕТА. Накачка — массивное поле Джонстона φ (частота ≈ m) вместо кванта полярной системы.
Пара рождается в событиях среды с амплитудой φ(s) (бозонная вершина), дальше кванты летят по полярной системе (тень-сток,
без скрытых ног) и ловятся в зеркальных четвёрках (A₁, A₂ | P(A₁), P(A₂)), как в pairsym.py.
Вопрос: как интенсивность распада и запутанность пары зависят от m? У квантов полярной системы нет своей частоты
(амплитуды вещественны) ⇒ быстрые колебания φ должны гасить распад (нет «энергии», с которой согласовать m)."""
import sys, math, os, numpy as np
os.environ['MATCH'] = 'нет'
_a = sys.argv; sys.argv = sys.argv[:1]
from closedsym import ClosedSym, CH
sys.argv = _a
S = ClosedSym(); X = S.X; n = S.n; w = S.w
K2 = 2
H, Hs = CH.P @ np.linalg.matrix_power(CH.G, K2), CH.P @ np.linalg.matrix_power(CH.Gs, K2)
Xa = CH.axis_frame(X, -K2 * CH.ETA0 / 2)
quads = []
for A1 in [k for k in range(n) if 1.0 <= Xa[k, 0] <= 5.0 and 0.2 <= Xa[k, 1] <= 3.5]:
    A2 = CH.img(w, A1, H, Hs)
    if A2 >= 0: quads.append((A1, A2, int(S.Pimg[A1]), int(S.Pimg[A2])))
rec = sorted({k for q in quads for k in q}); beta, emit, col = S.backward(rec)
d = X[None, :, :] - X[:, None, :]; C = (d[..., 0] > np.abs(d[..., 1]) + 1e-12).astype(float)
src = np.nonzero((np.abs(X[:, 0] + 12) < 0.45) & (np.abs(X[:, 1]) < 4))[0]
f = np.zeros(n); f[src] = 1.0
medium = np.nonzero((X[:, 0] > -11) & (X[:, 0] < -3) & (np.abs(X[:, 1]) < 4))[0]
base = None
for m in (0.0, 0.5, 1.0, 2.0, 3.0):
    Phi = 0.5 * C; b = -m * m / 4.0
    K = np.linalg.solve(np.eye(n) - b * Phi.T, Phi.T).T; phi = K.T @ f
    tot = 0.0; Cs = []
    for q in quads:
        iA = [col[q[0]], col[q[1]]]; iB = [col[q[2]], col[q[3]]]; M = np.zeros((2, 2))
        for s in medium:
            lo = S.legs[s][1]
            if len(lo) < 2: continue
            bA, bB = beta[lo][:, iA], beta[lo][:, iB]; u, v = bA.sum(0), bB.sum(0)
            M += phi[s] * (np.outer(u, v) - bA.T @ bB)
        nm = np.linalg.norm(M); tot += nm ** 2
        if nm > 0: Cs.append(2 * abs(np.linalg.det(M)) / nm ** 2)
    norm_phi = (phi[medium] ** 2).sum()
    rate = tot / norm_phi
    base = base or rate
    print(f'm = {m}: поле в среде Σφ² {norm_phi:.2e}; рождение пар в четвёрки / Σφ² = {rate:.3e} (относительно m = 0: {rate / base:.3f}); '
          f'запутанность C медиана {np.median(Cs):.3f}, макс {max(Cs):.3f}')
    sys.stdout.flush()
