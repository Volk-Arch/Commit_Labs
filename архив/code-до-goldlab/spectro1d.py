#!/usr/bin/env python3
"""СПЕКТР «АТОМА» 1+1 НА ЗОЛОТОМ КРИСТАЛЛЕ — спектроскопия толчком.
Ядро Q = +1 (полоса событий), поле по кристаллу; чистая калибровочная часть c·t вычтена ⇒ статический потенциал.
Пробный заряд q (разноимённый): потенциальная энергия U = F|x|. Толчок-источник у ядра (чётный g = e^{−x²/2} или нечётный
x·e^{−x²/2}) в момент t_s; отклик — запаздывающий пропагатор Джонстона с фазами минимальной связи, считается прямой
подстановкой по времени: φ_j = Σ_{i≺j} Φ_ij (f_i + b φ_i), Φ_ij = ½ e^{iqĀ(t_j − t_i)}, b = −m²/ρ. Сигнал s(t) = Σ g(x)φ на срезе;
его спектр |Σ w(t) s e^{−iωt}|² должен дать острые пики на уровнях E_n = m + ε_n (у нас частица вращается как e^{+iEt}).
Предсказание: Клейн–Гордон (E − F|x|)² = −∂² + m², чётные/нечётные уровни; нерелятивистски ε_n = (F²/2m)^{1/3}·z_n (Эйри)."""
import os, sys, math, numpy as np
from scipy.special import ai_zeros
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
sys.argv = _a
rho, Lw, m = 4.0, float(os.environ.get('LW', 30)), 1.0
q = float(os.environ.get('Q', -0.5)); Qn = 1.0; w = 0.6; ts = -Lw + 10
X = CH.sym_world(rho, Lw).X; o = np.argsort(X[:, 0]); X = X[o]; n = len(X); t, x = X[:, 0], X[:, 1]
tube = np.nonzero(np.abs(x) < w)[0]
A0 = np.zeros(n)
for j in range(n):
    dt = t[j] - t[tube]; A0[j] = 0.5 * ((dt > np.abs(x[j] - x[tube]) + 1e-12).sum()) * Qn / (rho * 2 * w)
R = (np.abs(x) > 0.8) & (np.abs(x) < 7) & (t > ts) & (t < Lw - 7)
c = np.linalg.lstsq(np.c_[t[R], np.abs(x[R]), np.ones(R.sum())], A0[R], rcond=None)[0]
E = -c[1]; A = A0 - c[0] * t - c[2]                     # статический потенциал A ≈ −E|x|
F = abs(q * Qn) * E
print(f'ромб {Lw}: событий {n}; поле ядра E = {E:.4f} (континуум 0.5); q = {q}: F = {F:.4f}; толчок при t = {ts}')
def respond(g):
    f = np.where(np.abs(t - ts) < 0.45, g(x), 0).astype(complex); phi = np.zeros(n, complex); b = -m * m / rho
    src = f.copy()
    for j in range(n):
        d0 = t[j] - t[:j]; past = d0 > np.abs(x[j] - x[:j]) + 1e-12
        if past.any():
            idx = np.nonzero(past)[0]
            if EXACT:                               # точный интеграл −E|x| вдоль прямого прыжка (важно для прыжков через ядро)
                ui, uj = x[idx], x[j]; same = ui * uj >= 0
                with np.errstate(divide='ignore', invalid='ignore'):
                    mabs = np.where(same, 0.5 * np.abs(ui + uj), (ui ** 2 + uj ** 2) / (2 * np.abs(uj - ui)))
                ph = np.exp(1j * q * (-E * mabs) * (t[j] - t[idx]))
            else:
                ph = np.exp(1j * q * 0.5 * (A[idx] + A[j]) * (t[j] - t[idx]))
            phi[j] = 0.5 * (ph * (src[idx])).sum()
        src[j] = f[j] + b * phi[j]
    return phi
def spectrum(phi, g, om):
    sel = (t > ts + 1.5) & (t < Lw - 6) & (np.abs(x) < 6)
    tt, s = t[sel], g(x[sel]) * phi[sel]
    T0, T1 = tt.min(), tt.max(); u = (tt - T0) / (T1 - T0); win = np.where(u < 0.15, np.sin(np.pi * u / 0.3) ** 2, np.where(u > 0.85, np.sin(np.pi * (1 - u) / 0.3) ** 2, 1.0))   # окно Тьюки: разрешение лучше Ханна
    return np.array([abs((win * s * np.exp(-1j * w_ * tt)).sum()) ** 2 for w_ in om]), T1 - T0
def kg_levels(F, parity, Emax):
    def tail(Ev):
        x1 = (Ev - m) / F; x2 = (Ev + m) / F; xm = 0.5 * (x1 + x2) if Ev > m else (Ev + m) / F * 0.5 + 6
        xm = min(xm, x1 + 8 / math.sqrt(max(F, 1e-9)) ** 0.0 + 6)
        y0 = [1.0, 0.0] if parity == 0 else [0.0, 1.0]
        sol = solve_ivp(lambda xx, y: [y[1], (m * m - (Ev - F * xx) ** 2) * y[0]], (0, xm), y0, rtol=1e-10, atol=1e-12)
        return sol.y[0, -1]
    Es = np.linspace(m + 1e-4, Emax, 1500); v = [tail(e) for e in Es]; out = []
    for i in range(len(Es) - 1):
        if np.sign(v[i]) != np.sign(v[i + 1]): out.append(brentq(tail, Es[i], Es[i + 1]))
    return out
om = np.linspace(0.5, 2.6, 2101)
def peaks(P):
    out = []
    for i in range(1, len(om) - 1):
        if P[i] > P[i - 1] and P[i] > P[i + 1] and P[i] > 0.05 * P.max():
            a, b_, c_ = P[i - 1], P[i], P[i + 1]; dlt = 0.5 * (a - c_) / (a - 2 * b_ + c_)
            out.append((om[i] + dlt * (om[1] - om[0]), P[i] / P.max()))
    return out
EXACT = bool(os.environ.get('EXACT'))
if os.environ.get('SMOOTH') or EXACT:
    A = -E * np.abs(x); print('ПОТЕНЦИАЛ ГЛАДКИЙ: A = −E|x|' + (', фаза прыжка — ТОЧНЫЙ интеграл' if EXACT else ', фаза по трапеции'))
P0, T = spectrum(respond(lambda s: np.exp(-s * s / 2)), lambda s: np.exp(-s * s / 2), om) if False else (None, None)
for name, par, sig in (('чётные', 0, 1.0), ('чётные', 0, 2.5), ('нечётные', 1, 1.0), ('нечётные', 1, 2.5)):
    g = (lambda s, sg=sig: np.exp(-s * s / (2 * sg * sg))) if par == 0 else (lambda s, sg=sig: s * np.exp(-s * s / (2 * sg * sg)))
    P, T = spectrum(respond(g), g, om)
    print(f'{name}, σ = {sig}: пики E (высота): ' + ' '.join(f'{e:.3f}({h:.2f})' for e, h in peaks(P))); sys.stdout.flush()
az, azp, _, _ = ai_zeros(5)
for par, name in ((0, 'чётные'), (1, 'нечётные')):
    kg = kg_levels(F, par, 2.6)
    print(f'{name}: Клейн–Гордон E = ' + ' '.join(f'{e:.3f}' for e in kg[:5]))
