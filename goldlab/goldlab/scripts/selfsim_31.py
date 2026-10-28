"""Самоподобие конденсата (журнал `track31-doc` §252): как глубоко доходит конденсат, заданный на ободе окна (там, где мир события сшит с соседями)?
Отклик моря второго порядка χ (Намбу, 64 сектора, 19 типов меток; `gap2_31`, каналы 10 и 15 нормированные): наведённая пара на метке типа t от источника на ободе (|y′|² = 3.0):
  Δ_t = (1/n_t)·[(1 − g·χ̂)⁻¹ χ̂ s]_t, χ̂ = N⁻¹χ, g — доля порога (0 — первый порядок, 0.5, 0.9).
Профиль по глубине (оболочки |y′|²) — степень? Наклон log Δ против log |y′|² ⇒ p; шаг полки τ^{−2p}. Затем массы трёх поколений от этого профиля (как `famrank_31`)."""
import os, sys, numpy as np, scipy.linalg as la, itertools
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24); R2 = R0 * R0; W = os.path.join(_D, '..', '..', 'work')
bs = np.load(os.path.join(W, 'bitshelf.npz')); yt = bs['ytype']; TY = [tuple(int(x) for x in t) for t in bs['types']]
g2 = np.load(os.path.join(W, 'gap2.npz')); chi, cnt = g2['chi'], g2['cnt']; T = len(cnt)
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); n = len(I); yy = (cp[I] ** 2).sum(1)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a.conj() @ M.conj().T, eps * a) for a in G): return M
U = Umat(1); J = sum(1j * G[2 * j] @ G[2 * j + 1] / 2 for j in range(3)); CH = {'10': U / np.sqrt(8), '15': U @ J / np.sqrt(6)}
av = np.abs(c[I]); lev = [0.0, 1 / TAU, 1.0, TAU]; typ = [tuple(int((np.abs(av[l] - v) < 1e-9).sum()) for v in lev) for l in range(n)]; tix = np.array([TY.index(t) for t in typ])
Z = np.concatenate([np.load(os.path.join(W, 'transport_w%02d_N1.npz' % i))['P'].reshape(n * d, -1) for i in (17, 4, 1)], 1)
def masses(f, M):
    Zc = Z.conj().reshape(n, d, -1); Y = Z.conj().T @ (f[:, None, None] * np.einsum('ab,lbm->lam', M, Zc)).reshape(n * d, -1); sv = la.svdvals(Y); vals = []
    for v in sv:
        if not any(abs(v - w) <= 1e-6 * sv.max() + 1e-4 * v for w in vals): vals.append(v)
    return sorted(vals, reverse=True)
shells = sorted(set(np.round(yt, 3)))
rim = np.abs(yt - yt.max()) < 1e-6
for ci, nm in ((0, '10'), (1, '15')):
    ch = chi[ci * T:(ci + 1) * T, ci * T:(ci + 1) * T]; Ch = np.diag(1 / cnt) @ ch; mu = la.eigvals(Ch).real.max()
    print('канал %s: наибольшее собственное χ̂ = %.4f (порог при g = 1/%.4f)' % (nm, mu, mu))
    s = rim.astype(float) * cnt
    for gfrac in (0.0, 0.5, 0.9):
        g = gfrac / mu; D = la.solve(np.eye(T) - g * Ch, Ch @ (rim.astype(float))); Dsh = {sh: np.mean(np.abs(D[np.abs(yt - sh) < 1e-3])) for sh in shells}
        xs_ = np.array([sh for sh in shells if 0 < sh < yt.max() - 1e-6]); ys_ = np.array([Dsh[sh] for sh in xs_])
        p = np.polyfit(np.log(xs_), np.log(ys_ + 1e-300), 1)[0]
        f = D[tix]; m = masses(f, CH[nm])
        print('   g = %.1f порога: |Δ| по оболочкам (|y′|²: значение): %s' % (gfrac, ' '.join('%.3f:%.2e' % (sh, Dsh[sh]) for sh in shells)))
        print('      наклон log|Δ| по log|y′|² (без центра и обода): p = %.2f ⇒ шаг полки τ^{−2p} = %.3f; массы поколений 1 : %.2e : %.2e' % (p, TAU ** (-2 * p), m[1] / m[0], m[2] / m[0]), flush=True)
print('самоподобие конденсата: готово')
