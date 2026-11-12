#!/usr/bin/env python3
"""МАССА И ВОДОРОД В 3+1 НА ЗОЛОТОМ КРИСТАЛЛЕ (пропагатор Джонстона по связям).
K = Φ(I − bΦ)⁻¹, Φ = (√ρ/(2π√6))·L∘U, b = −m²/ρ; U — фаза Вильсона ∫U dt по прямой связи (связь — тонкий ромб, поток мал).
Область — только события между облаком-источником (t₀, радиус R_s) и осью наблюдения: |x| ≤ R_s + min(t − t₀, t₁ − t).
Связи: C(i,j) и (C·C)(i,j) = 0, блочно. (1) Часы без поля: частота отклика в центре = m? (2) Кулон U = −α/√(r² + a²),
источник формы 1s: частота опускается до уровня 1s; сравнение — радиальное уравнение КГ с тем же U (s-волна)."""
import os, sys, math, time, numpy as np
from scipy.optimize import curve_fit, brentq
from scipy.integrate import solve_ivp
sys.argv = sys.argv[:1]
from gold4 import points_in_box, r_for_density
rho = float(os.environ.get('RHO', 1.0)); H = float(os.environ.get('H', 12)); Rs = float(os.environ.get('RS', 2.5))
m = float(os.environ.get('M', 1.0)); al = float(os.environ.get('AL', 0.45)); a = float(os.environ.get('A', 0.5))
t0, t1 = 0.0, H; S = Rs + H / 2 + 0.5
P = points_in_box([(t0 - 0.6, t1 + 0.1), (-S, S), (-S, S), (-S, S)], r_for_density(rho))
r = np.linalg.norm(P[:, 1:], axis=1)
keep = r <= Rs + np.minimum(np.maximum(P[:, 0] - t0, 0) + 0.6, t1 - P[:, 0]); P = P[keep]; P = P[np.argsort(P[:, 0])]; n = len(P)
T0 = time.time()
C = np.zeros((n, n), np.float32)
for s in range(0, n, 2000):
    d = P[None, :, :] - P[s:s + 2000, None, :]; C[s:s + 2000] = ((d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12))
I_, J_ = [], []
for s in range(0, n, 1500):
    B = C @ C[:, s:s + 1500]; li, lj = np.nonzero((C[:, s:s + 1500] > 0) & (B == 0)); I_.append(li); J_.append(lj + s)
del C
I_, J_ = np.concatenate(I_), np.concatenate(J_)
print(f'ρ = {rho}, H = {H}, R_s = {Rs}: событий {n}; связей {len(I_)} ({len(I_) / n:.0f} на событие); счёт {time.time() - T0:.0f} с'); sys.stdout.flush()
order = np.argsort(J_, kind='stable'); I_, J_ = I_[order], J_[order]; starts = np.searchsorted(J_, np.arange(n + 1))
coef = math.sqrt(rho) / (2 * math.pi * math.sqrt(6)); b = -m * m / rho
def wilson(Ufun):
    gx = np.array([-0.861136, -0.339981, 0.339981, 0.861136]); gw = np.array([0.347855, 0.652145, 0.652145, 0.347855])
    A, Bp = P[I_], P[J_]; tot = np.zeros(len(I_))
    for xg, wg in zip(gx, gw):
        s = 0.5 * (xg + 1); Q = A + s[None] * (Bp - A) if False else A + (0.5 * (xg + 1)) * (Bp - A)
        tot += 0.5 * wg * Ufun(np.linalg.norm(Q[:, 1:], axis=1))
    return np.exp(1j * tot * (Bp[:, 0] - A[:, 0]))
def respond(f, Uph):
    phi = np.zeros(n, complex); src = f.astype(complex).copy(); w = coef * Uph
    for j in range(n):
        s0, s1 = starts[j], starts[j + 1]
        if s1 > s0: phi[j] = (w[s0:s1] * src[I_[s0:s1]]).sum()
        src[j] = f[j] + b * phi[j]
    return phi
def clock(phi):
    """спектр ветви частицы (e^{+iEt}) с весом формы 1s по всем событиям; пик — уровень."""
    sel = (P[:, 0] > t0 + 1.5) & (P[:, 0] < t1 - 0.3); tt = P[sel, 0]; g = np.exp(-np.linalg.norm(P[sel, 1:], axis=1) / (1 / (m * al)))
    u = (tt - tt.min()) / np.ptp(tt); win = np.sin(np.pi * u) ** 2; y = win * g * phi[sel]
    ws = np.linspace(0.3, 2.0, 1701); z = np.array([abs((y * np.exp(-1j * w * tt)).sum()) for w in ws])
    i = int(np.argmax(z)); a_, b_, c_ = z[i - 1], z[i], z[i + 1]
    return ws[i] + 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) * (ws[1] - ws[0]), sel.sum()
a0 = 1 / (m * al)
src_band = P[:, 0] < t0 + 0.45
f1s = np.where(src_band, np.exp(-np.linalg.norm(P[:, 1:], axis=1) / a0), 0)
w0, na = clock(respond(f1s, np.ones(len(I_))))
print(f'(1) без поля: частота (ветвь частицы) {w0:.3f} (m = {m}); событий в сигнале {na}'); sys.stdout.flush()
Uc = lambda rr: -al / np.sqrt(rr * rr + a * a)
w1, _ = clock(respond(f1s, wilson(Uc)))
Ur = lambda rr: +al / np.sqrt(rr * rr + a * a)
w2, _ = clock(respond(f1s, wilson(Ur)))
def kg_s(al, a, m):      # радиальное КГ для s-волны: u'' + ((E − U)² − m²)u = 0, u(0) = 0
    U = lambda s: -al / math.sqrt(s * s + a * a)
    def tail(E):
        sol = solve_ivp(lambda s, y: [y[1], (m * m - (E - U(s)) ** 2) * y[0]], (0, 60), [0.0, 1.0], rtol=1e-10, atol=1e-14)
        return sol.y[0, -1] / (abs(sol.y[0]).max() + 1e-300)
    Es = np.linspace(0.5 * m, 0.9995 * m, 600); v = [tail(e) for e in Es]
    return [brentq(tail, Es[i], Es[i + 1]) for i in range(len(Es) - 1) if np.sign(v[i]) != np.sign(v[i + 1])]
kg = kg_s(al, a, m)
print(f'(2) Кулон притягивающий (α = {al}, a = {a}): частота {w1:.3f}; сдвиг {w1 - w0:+.3f} | КГ 1s: {kg[0]:.3f} (сдвиг от m {kg[0] - m:+.3f}), 2s: {kg[1] if len(kg) > 1 else float("nan"):.3f}')
print(f'    отталкивающий (контроль): частота {w2:.3f}; сдвиг {w2 - w0:+.3f} (связанного уровня нет — ждём рост частоты/размытие)')
