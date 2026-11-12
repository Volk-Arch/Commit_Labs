"""ПРОПАГАТОР ДЖОНСТОНА 1+1 — известная физика каузальных множеств: сумма по цепочкам (½ на шаг), масса вставляется руками (−m²/ρ на остановке);
световой «уголок» с полем. Это закон движения, принесённый готовым, а не выведенный из мира."""
import math
import numpy as np
from scipy.linalg import eigh
from goldlab.world.order import causal

def corner_phase_general(Ufun, ty, xy, tx, xx, side=1, k=6):
    """∫U dt вдоль светового уголка y → c → x для U(t, x) общего вида (Гаусс–Лежандр по k точек на каждом луче).
    side = 1: c = (u_x, v_y) — сначала влево; side = −1: c = (u_y, v_x)."""
    if side == 1: tc = 0.5 * ((ty + xy) + (tx - xx)); xc = 0.5 * ((ty + xy) - (tx - xx))
    else: tc = 0.5 * ((tx + xx) + (ty - xy)); xc = 0.5 * ((tx + xx) - (ty - xy))
    gx, gw = np.polynomial.legendre.leggauss(k); tot = 0.0
    for (a0, b0, a1, b1) in ((ty, xy, tc, xc), (tc, xc, tx, xx)):
        for g, wg in zip(gx, gw):
            q = 0.5 * (g + 1); tot = tot + 0.5 * wg * Ufun(a0 + q * (a1 - a0), b0 + q * (b1 - b0)) * (a1 - a0)
    return tot

def corner_respond_general(X, Ufun, dUev, m, rho, f, side=1, ins=1.0, k=6):
    """как corner_respond, но поле U(t, x) любое (вектор-функция), вставка −i·ins·U′ по значениям dUev в событиях."""
    t, x = X[:, 0], X[:, 1]; n = len(X); phi = np.zeros(n, complex); src = np.asarray(f, complex).copy()
    B = -(m * m - 1j * ins * np.asarray(dUev)) / rho
    for j in range(n):
        idx = np.nonzero(t[j] - t[:j] > np.abs(x[j] - x[:j]) + 1e-12)[0]
        if len(idx): phi[j] = 0.5 * (np.exp(1j * corner_phase_general(Ufun, t[idx], x[idx], t[j], x[j], side, k)) * src[idx]).sum()
        src[j] = src[j] + B[j] * phi[j]
    return phi
