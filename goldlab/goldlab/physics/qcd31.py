"""КХД 3+1 ИЗ КРИСТАЛЛА — ОДИН МОДУЛЬ (§751, как world/mir.py для 1+1): собирает куски в одну сборку для интеграции в движок.
Куски (все уже выведены/посчитаны отдельно):
  • струна: Корнелл V(R) = −C_F·α/R + σR − e/R — σ из динамики YM (ym31 L=12, σa²=0.169), α из геометрии тени (§746/§748), e Люшер;
  • киральная динамика ✓ (gap11/chiral11, dirac-doc §64/§68): уравнение щели даёт динамическую («конституентную») массу кварка
    M(k)=k·ctg φ(k) ≈ 0.72g (Барс—Грин), конденсат ⟨ψ̄ψ⟩≈−0.44 (−1/√6), голдстоун-пион ≈ 0 — масса НЕ вход, а из щели;
  • разрыв струны морем: V(D*) = 2E₁, E₁ — статическо-лёгкий мезон (3D Сальпетер √(p²+M²)+V);
  • рождение пар: Швингер w = (gE)²/(4π³)·exp(−πM²/(gE)) (pairs31_order ✓ 3+1 на решётке счёта).
Здесь динамическая масса берётся ИЗ УРАВНЕНИЯ ЩЕЛИ (gap11), не сканируется руками. Запуск: python qcd31_31.py."""
import os, math
import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator
from goldlab.physics import gap11 as G

CF = 4.0 / 3
SIGMA_A2 = float(os.environ.get('SIGMA', '0.1692'))   # σa², ym31 L=12 (§747)
ALPHA = float(os.environ.get('ALPHA', '0.0838'))      # α на масштабе чтения (§746/§748)
E_LUS = float(os.environ.get('ELUS', '0.253'))


def cornell(R, sigma=SIGMA_A2, alpha=ALPHA, e=E_LUS):
    R = np.maximum(np.asarray(R, float), 1e-6)
    return -CF * alpha / R + sigma * R - e / R


def dynamical_mass(n=64, a=0.29, sig=0.46):
    """динамическая масса кварка ИЗ УРАВНЕНИЯ ЩЕЛИ (gap11, m=0): щель одетого гамильтониана + конденсат.
    Киральная динамика выведена (gap11/chiral11): масса от взаимодействия, не вход."""
    x = G.chain('FIB', n, a)
    Pi, H, e, res, it = G.gap(x, 0.0, sig, 'bond')
    cond = G.condensate(x, Pi)
    M = float(np.abs(e).min())                          # щель одетого спектра = динамическая масса
    return M, float(cond), res


def E1_static_light(mq, Ng=40, Lb=22.0, sigma=SIGMA_A2, alpha=ALPHA, e=E_LUS):
    """основное состояние 3D Сальпетера √(p²+m_q²)+V(r) (s-волна), кинетика — FFT-оператор."""
    n = Ng ** 3
    x = (np.arange(Ng) - Ng / 2 + 0.5) * (Lb / Ng)
    Xg = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1); r = np.linalg.norm(Xg, axis=-1).ravel()
    p = 2 * np.pi * np.fft.fftfreq(Ng, Lb / Ng)
    P2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2
    Ek = np.sqrt(P2 + mq * mq); Ur = cornell(r, sigma, alpha, e)
    def mv(v):
        return np.fft.ifftn(Ek * np.fft.fftn(v.reshape(Ng, Ng, Ng))).real.ravel() + Ur * v
    H = LinearOperator((n, n), matvec=mv, dtype=float)
    ev = eigsh(H, k=3, which='SA', tol=1e-7, return_eigenvectors=False)
    return float(np.sort(ev)[0])


def string_break(mq, sigma=SIGMA_A2, alpha=ALPHA, e=E_LUS):
    """порог разрыва D*: V(D*) = 2E₁ (бисекция)."""
    ep = E1_static_light(mq, sigma=sigma, alpha=alpha, e=e); target = 2 * ep
    lo, hi = 0.3, 80.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if cornell(mid, sigma, alpha, e) < target: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi), ep


def schwinger_rate(Efield, m, g=1.0):
    """рождение пар Швингера 3+1: w = (gE)²/(4π³)·exp(−π m²/(gE)) (pairs31_order ✓)."""
    gE = g * Efield
    return (gE ** 2 / (4 * math.pi ** 3)) * math.exp(-math.pi * m * m / gE) if gE > 0 else 0.0
