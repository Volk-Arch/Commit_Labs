"""РОЖДЕНИЕ ПАР В 3+1 СЧЁТОМ ПО ПАРАМ — РЕЗКИЙ ПОРОГ 2m = ω (журнал track31-doc §591, D1 §900). Без моря, без среза, без конуса.
Пара — вершина: событие забирает квант источника и выпускает две ноги (§509): N_пар = ∫_{2m} dM·2M·ρ₂(M)·N₁(M),
ρ₂(M) = √(1 − 4m²/M²)/(16π²).
D1 §900: массово-согласованная Паули–Вилларс регуляризация 3-го порядка (`emission.pv_weight`: Σc_i=−1, Σc_i m_i^{2k}=−M^{2k},
k=1,2 → вес = O(τ⁴) на световом конусе для ЛЮБОЙ массы M, устраняет шумовой пол §591 от остатка −M²/2 при τ→0) +
GPU-гистограмма по τ² (`emission.pair_spectrum_pv`): долгий источник (T=7, ω=0.6) на густом мире (ρ=4, ~10⁹ пар за секунды).
Запуск: python pairs31_count.py [ρ] [число миров]."""
import os, sys, math, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from goldlab.world.core import crystal, r_for_density
from goldlab.instruments import emission as Em

SIG = float(os.environ.get('SIG', '1.4'))
T = float(os.environ.get('T', '7.0'))
OM = float(os.environ.get('OM', '0.6'))
CUT = float(os.environ.get('CUT', '3.2'))
COMBOS = ((1.4, 2.0, 2.8), (1.6, 2.3, 3.2))


def cont(M):
    """непрерывное N₁(M): ∫ d³k/((2π)³2E)·|j̃(E, k)|², E = √(k² + M²)."""
    k = np.linspace(1e-6, 8 / SIG + 8, 200001); E = np.sqrt(k * k + M * M)
    return float(np.trapezoid(4 * math.pi * k * k / ((2 * math.pi) ** 3 * 2 * E) * (2 * math.pi) ** 3 * SIG ** 6 * np.exp(-k * k * SIG ** 2) * 2 * math.pi * T * T * np.exp(-(E - OM) ** 2 * T * T), k))


def run(rho0=4.0, nw=2, Ms=None):
    Ms = np.linspace(0.0, 1.2, 49) if Ms is None else np.asarray(Ms, float)
    ts, xs = CUT * T, CUT * SIG
    box_s = [(-ts, ts), (-xs, xs), (-xs, xs), (-xs, xs)]
    vol_sph = (2 * ts) * (4 / 3 * math.pi * xs ** 3)
    r_win = r_for_density(rho0, 4)
    N1s = []; npairs = 0
    for w in range(nw):
        sh = np.random.default_rng(50 + w).uniform(-0.5, 0.5, 4)
        X_s = crystal(box_s, r_win, shift=sh)
        X_s = X_s[np.linalg.norm(X_s[:, 1:], axis=1) < xs]
        rho_s = len(X_s) / vol_sph
        jv = np.exp(-(X_s[:, 1:] ** 2).sum(1) / (2 * SIG * SIG) - X_s[:, 0] ** 2 / (2 * T * T) - 1j * OM * X_s[:, 0])
        n1_w, np_w = Em.pair_spectrum_pv(X_s, rho_s, jv, Ms, combos=COMBOS)
        N1s.append(n1_w); npairs += np_w
    N1 = np.mean(N1s, axis=0)
    Nc = np.array([cont(M) for M in Ms])
    return Ms, N1, Nc, npairs // max(nw, 1)


def pairs(Ms, N, m):
    """N_пар = ∫ dM·2M·ρ₂(M)·N₁(M) по сетке M ≥ 2m (трапеции)."""
    rho2 = np.where(Ms > 2 * m, np.sqrt(np.clip(1 - 4 * m * m / np.maximum(Ms, 1e-9) ** 2, 0, 1)) / (16 * math.pi ** 2), 0.0)
    return float(np.trapezoid(2 * Ms * rho2 * N, Ms))


if __name__ == '__main__':
    rho0 = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t0 = time.time(); Ms, N1, Nc, npair = run(rho0, nw)
    print('рождение пар 3+1 PV-3 (ω=%.2f, T=%.1f, ρ=%g, %d миров): пар в опоре %.1fM' % (OM, T, rho0, nw, npair / 1e6))
    for M, a, b in zip(Ms[::4], N1[::4], Nc[::4]):
        print('  M = %.2f: счёт %.4e, непрерывно %.4e, отношение %s' % (M, a, b, '%.4f' % (a / b) if b > 1e-4 * Nc.max() else '(хвост)'))
    for m in (0.05, 0.15, 0.25, 0.30, 0.35, 0.45):
        pc, pn = pairs(Ms, N1, m), pairs(Ms, Nc, m)
        print('  пары массы m = %.2f (порог 2m = %.2f %s ω): счёт %.3e, непрерывно %.3e, отношение %.4f' % (m, 2 * m, '<' if 2 * m < OM else '≥', pc, pn, pc / pn if pn > 0 else float('nan')))
    print('  резкость порога N(0.15)/N(0.45) = %.0f×   %.1f с' % (pairs(Ms, N1, 0.15) / max(pairs(Ms, N1, 0.45), 1e-12), time.time() - t0))
