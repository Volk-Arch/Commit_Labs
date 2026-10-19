#!/usr/bin/env python3
"""«ВОДОРОД» (s-состояния) НА ЗОЛОТОМ КРИСТАЛЛЕ 1+1.
s-волна в 3+1: u = r·R(r), u(0) = 0, u'' + [(E − V)² − m² ]u = 0 — ровно нечётный сектор одномерной задачи с V = −α/|x|.
Потенциал (сглажен у ядра): V = −α/√(x² + a²); фаза прыжка — точный интеграл ∫V dt вдоль прямой (асинус).
Спектроскопия толчком: нечётный источник у ядра, запаздывающий пропагатор Джонстона, спектр отклика.
Сравнение: Клейн–Гордон с тем же V (стрельба), формула Зоммерфельда для s-уровней KG с чистым 1/r:
E_n = m/√(1 + α²/(n − δ)²), δ = ½ − √(¼ − α²), и Бор: E_n = m(1 − α²/2n²)."""
import os, sys, math, numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
sys.argv = _a
rho, Lw, m = 4.0, float(os.environ.get('LW', 44)), 1.0
al, a = float(os.environ.get('AL', 0.45)), float(os.environ.get('A', 0.3)); ts = -Lw + 8
X = CH.sym_world(rho, Lw).X; X = X[np.argsort(X[:, 0])]; n = len(X); t, x = X[:, 0], X[:, 1]
print(f'ромб {Lw}: событий {n}; α = {al}, сглаживание a = {a}, m = {m}; толчок при t = {ts}')
def respond(g):
    f = np.where(np.abs(t - ts) < 0.45, g(x), 0).astype(complex); phi = np.zeros(n, complex); src = f.copy(); b = -m * m / rho
    for j in range(n):
        idx = np.nonzero(t[j] - t[:j] > np.abs(x[j] - x[:j]) + 1e-12)[0]
        if len(idx):
            xi, xj, dT = x[idx], x[j], t[j] - t[idx]; dx = xj - xi
            with np.errstate(divide='ignore', invalid='ignore'):
                I = np.where(np.abs(dx) > 1e-9, dT / dx * (np.arcsinh(xj / a) - np.arcsinh(xi / a)), dT / np.sqrt(xj * xj + a * a))
            phi[j] = 0.5 * (np.exp(1j * (-al) * I) * src[idx]).sum()
        src[j] = f[j] + b * phi[j]
    return phi
om = np.linspace(0.6, 1.3, 1401)
def spectrum(phi, g):
    sel = (t > ts + 1.5) & (t < Lw - 8) & (np.abs(x) < 8)
    tt, s = t[sel], g(x[sel]) * phi[sel]; T0, T1 = tt.min(), tt.max(); u = (tt - T0) / (T1 - T0)
    win = np.where(u < 0.15, np.sin(np.pi * u / 0.3) ** 2, np.where(u > 0.85, np.sin(np.pi * (1 - u) / 0.3) ** 2, 1.0))
    return np.array([abs((win * s * np.exp(-1j * w_ * tt)).sum()) ** 2 for w_ in om]), T1 - T0
def peaks(P):
    out = []
    for i in range(1, len(om) - 1):
        if P[i] > P[i - 1] and P[i] > P[i + 1] and P[i] > 0.05 * P.max():
            A_, B_, C_ = P[i - 1], P[i], P[i + 1]; out.append((om[i] + 0.5 * (A_ - C_) / (A_ - 2 * B_ + C_) * (om[1] - om[0]), P[i] / P.max()))
    return out
def kg_odd(Emin, Emax):
    V = lambda s: -al / math.sqrt(s * s + a * a)
    def tail(E):
        sol = solve_ivp(lambda s, y: [y[1], (m * m - (E - V(s)) ** 2) * y[0]], (0, 60), [0.0, 1.0], rtol=1e-10, atol=1e-14)
        return sol.y[0, -1] / (abs(sol.y[0]).max() + 1e-300)
    Es = np.linspace(Emin, Emax, 800); v = [tail(e) for e in Es]
    return [brentq(tail, Es[i], Es[i + 1]) for i in range(len(Es) - 1) if np.sign(v[i]) != np.sign(v[i + 1])]
kg = kg_odd(0.6, 0.9995)
dl = 0.5 - math.sqrt(max(0.25 - al * al, 0))
som = [m / math.sqrt(1 + al * al / (k - dl) ** 2) for k in (1, 2, 3, 4)]
bohr = [m * (1 - al * al / (2 * k * k)) for k in (1, 2, 3, 4)]
for sig in (1.5, 4.0):
    g = lambda s, sg=sig: s * np.exp(-s * s / (2 * sg * sg))
    P, T = spectrum(respond(g), g)
    low = om < 0.995; Pl = np.where(low, P, 0)
    pk_low = [(e, h * P.max() / Pl.max()) for e, h in peaks(Pl)] if Pl.max() > 0 else []
    print(f'   ниже m (нормировано на макс. ниже m; доля макс. ниже m от общего {Pl.max() / P.max():.3f}): ' + ' '.join(f'{e:.4f}({h:.2f})' for e, h in pk_low))
    print(f'нечётный толчок σ = {sig}: окно {T:.0f} (разрешение ~{2 * math.pi / T:.3f}); пики E: ' + ' '.join(f'{e:.4f}({h:.2f})' for e, h in peaks(P))); sys.stdout.flush()
print('Клейн–Гордон (тот же сглаженный V): ' + ' '.join(f'{e:.4f}' for e in kg[:5]))
print('Зоммерфельд, KG s-уровни (чистый 1/r): ' + ' '.join(f'{e:.4f}' for e in som))
print('Бор (нерелятивистски): ' + ' '.join(f'{e:.4f}' for e in bohr))
