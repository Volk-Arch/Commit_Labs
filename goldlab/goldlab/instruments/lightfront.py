"""ФРОНТ СВЕТА И ОТДАЧА КРИСТАЛЛУ — два чтения порядка (журнал track31-doc §521).
  1. front(): фронт света от события в мире на изогнутом срезе (world.bent): какие события z в порядке мира после S. Для каждого — запас u = t_z − t_S − t_метрики(S → z),
     t_метрики — время света по метрике среза вдоль прямой (Ферма: поправка второго порядка) — то есть с задержкой Шапиро. Доля событий в порядке по бинам u
     и положение фронта (50 %).
  2. bragg(): отклик кристалла S(q) = Σ e^{iq·x} на оси — передача импульса самому кристаллу (третий закон нарушается только так). Пики — фурье-модуль
     q = 2π(n − mτ′)/√5 (тень q* = 2π(mτ − n)/√5), интенсивность |8J₂(rq*)/(rq*)²|² (окно — 4-шар радиуса r); между пиками S = 0."""
import math
import numpy as np
from scipy.special import jv
from goldlab.world.core import TAU, TAU_, S5

def t_metric(P, Q, f, h, k=200):
    """время света P → Q (точки среза, места x, y, z) по метрике f dt² − h dr² − r²dΩ² вдоль прямой. Q — массив."""
    s = np.linspace(0, 1, k)[:, None, None]; dd = Q - P; Pt = P[None, None, :] + s * dd[None]; r = np.linalg.norm(Pt, axis=2); rd = (Pt * dd[None]).sum(2) / np.maximum(r, 1e-12)
    return np.trapezoid(np.sqrt(((dd * dd).sum(1)[None] - rd ** 2 + h(r) * rd ** 2) / f(r)), s[:, 0, 0], axis=0)

def front(Y, f, h, src, far, bins=np.arange(-2.5, 3.01, 0.25)):
    """Y — мир на срезе с порядком (world.bent.Ordered, по времени); src — номера источников, far — номера приёмников."""
    X = np.asarray(Y)[:, :4]; nb_ = len(bins) - 1; acc = dict(n=np.zeros(nb_), w=np.zeros(nb_))
    for k in src:
        wo = ((Y.bits[far, k >> 3] >> (k & 7)) & 1).astype(float); u = X[far, 0] - X[k, 0] - t_metric(X[k, 1:], X[far, 1:], f, h)
        ib = np.digitize(u, bins) - 1; ok = (ib >= 0) & (ib < nb_); np.add.at(acc['n'], ib[ok], 1); np.add.at(acc['w'], ib[ok], wo[ok])
    return acc

def half(fr, bins):
    """положение фронта: где доля впервые переходит ½ (линейно между бинами)."""
    c = 0.5 * (bins[1:] + bins[:-1]); i = np.nonzero(fr >= 0.5)[0]
    if len(i) == 0 or i[0] == 0: return float('nan')
    j = i[0]; return float(c[j - 1] + (0.5 - fr[j - 1]) * (c[j] - c[j - 1]) / max(fr[j] - fr[j - 1], 1e-9))

def ball(kap, r):
    x = r * abs(kap); return 1.0 if x < 1e-9 else 8 * jv(2, x) / x ** 2

def peaks(r, qmax=2.2, scale=1.0, scale_s=1.0, M=6, N=12):
    """пики фурье-модуля на оси: [(амплитуда, m, n, q, q*)] по убыванию амплитуды; scale — масштаб оси в мире (время: √τ), scale_s — в тени (√|τ′|)."""
    out = []
    for m in range(-M, M + 1):
        for n in range(-N, N + 1):
            q = 2 * math.pi * (n - m * TAU_) / S5 / scale; qs = 2 * math.pi * (m * TAU - n) / S5 / scale_s
            if 0.05 < q < qmax: out.append((abs(ball(qs, r)), m, n, q, qs))
    return sorted(out, reverse=True)

def transfer_weight(r, Q, M=400, N=700):
    """Σ интенсивностей пиков с 0 < |q| < Q на одной оси — доля передач импульса кристаллу."""
    tot = 0.0
    for m in range(-M, M + 1):
        n = np.arange(-N, N + 1); q = 2 * math.pi * (n - m * TAU_) / S5; ok = (np.abs(q) > 1e-9) & (np.abs(q) < Q)
        for qs in 2 * math.pi * (m * TAU - n[ok]) / S5: tot += ball(qs, r) ** 2
    return tot

def S_axis(X, q, ax, sig=(12.0, 12.0, 1.33, 1.33)):
    """|Σ w·e^{iq·x_ax}| / Σ w с гладким весом w (гауссов по осям — без краёв куска)."""
    w = np.exp(-sum(X[:, k] ** 2 / (2 * sig[k] ** 2) for k in range(4))); return float(abs((w * np.exp(1j * q * X[:, ax])).sum()) / w.sum())
