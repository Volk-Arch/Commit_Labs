"""Одетый вакуум 1+1 (dirac-doc §64–68, `gap_chain.py`) на тонком срезе (журнал `track31-doc` §210): срез — тонкий куб на одном времени; кварк — оператор из порядка (§192:
координата — счёт вдоль нити, синк-производная, без Вильсона и M); море — знак h; h = h₀ + Σ, Σ = −(σ/2)·V ⊙ Π — тот же закон, что в 1+1: обмен (большое N), закон поля
без нулевой моды (двойное центрирование). Закон поля: LAW=lin — |y − y′| (счёт событий источника в прошлом конусе модели 1 + K линеен по тонкому расстоянию, как в 1+1),
LAW=coul — (−Δ)⁻¹ среза из того же оператора (Δ = −Σ D_a²), без нулевой моды. Массовая структура — Γ_{K+1} (антикоммутирует со всеми Γ_a, как σ_x в 1+1); «конденсат»
c = −(1/n)·½ tr(Γ_{K+1} Π) на метку. Вопрос: даёт ли взаимодействие семейству массу само (κ = 0, §68), и при какой σ."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; K = int(os.environ.get('K', '2')); R0 = r_of_rho(0.24)
_, c, cp, I, w = thin_set_r(float(os.environ.get('RTHIN', R0)), k=K, rax=R0); Y = c[I]; n = len(I); ab = np.abs(Y)
G, _ = gammas(K); G = [np.array(g, complex) for g in G]; d = G[0].shape[0]
g5 = np.eye(d, dtype=complex)
for g in G: g5 = g5 @ g
g5 = g5 / np.sqrt((g5 @ g5)[0, 0]); g5 = (g5 + g5.conj().T) / 2
key = {tuple(v): i for i, v in enumerate(I)}; Ds = []
for a in range(K):
    Dm = np.zeros((n, n)); seen = set()
    for i, v in enumerate(I):
        if i in seen: continue
        ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
        ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
        for x, p in enumerate(ch):
            for z, q in enumerate(ch):
                if x != z: Dm[p, q] = (-1) ** (x - z) / (x - z)
    Ds.append(Dm)
H0 = sum(np.kron(1j * Ds[a], G[a]) for a in range(K)); H0 = (H0 + H0.conj().T) / 2
M5 = np.kron(np.eye(n), g5)
e0 = la.eigvalsh(H0); nz = int((np.abs(e0) < 1e-8).sum())
LAW = os.environ.get('LAW', 'lin')
J = np.eye(n) - np.ones((n, n)) / n                                          # двойное центрирование (метки — равные ячейки)
if LAW == 'lin':
    V = J @ np.sqrt(((Y[:, None, :] - Y[None, :, :]) ** 2).sum(2)) @ J
else:
    L = sum(Dm.T @ Dm for Dm in Ds); V = -2 * J @ np.linalg.pinv(L, hermitian=True) @ J   # в 1D: −2·(−∂²)⁻¹ = |x − y| + const
Vk = np.kron(V, np.ones((d, d)))
print('K = %d, меток %d, состояний %d; нулей h₀ %d; следующий |λ| %.3f; закон поля %s   %.0f с' % (K, n, n * d, nz, np.sort(np.abs(e0))[nz], LAW, time.time() - T0), flush=True)
def sign_h(H):
    e, U = la.eigh(H); return (U * np.sign(e)) @ U.conj().T, e
def solve(sig, seed=0.3, it=400, mix=0.5, tol=1e-7, Pi=None):
    Pi = sign_h(H0 + seed * M5)[0] if Pi is None else Pi; res = 1
    for k in range(it):
        H = H0 - 0.5 * sig * Vk * Pi; Pn, e = sign_h(H); res = np.abs(Pn - Pi).max(); Pi = mix * Pn + (1 - mix) * Pi
        if res < tol: break
    H = H0 - 0.5 * sig * Vk * Pi; Pi, e = sign_h(H); return Pi, H, e, res, k
def cond(Pi): return -0.5 * np.real(np.trace(M5 @ Pi)) / n
SIGS = [float(x) for x in os.environ.get('SIGS', '0.03,0.1,0.3,1,3').split(',')]
for seed in [float(x) for x in os.environ.get('SEEDS', '0.3').split(',')]:
    Pi = None
    for sig in SIGS:
        Pi, H, e, res, k = solve(sig, seed=seed, Pi=None)
        ae = np.sort(np.abs(e)); c_ = cond(Pi)
        print('σ = %-5g затравка %.2f: итераций %d (невязка %.1e); конденсат c = %+.4f; щель (наим. |λ|) %.4f, 8 наим.: %s   %.0f с'
              % (sig, seed, k + 1, res, c_, ae[0], ' '.join('%.3f' % x for x in ae[:8]), time.time() - T0), flush=True)
print('щель на тонком срезе: готово   %.0f с' % (time.time() - T0))
