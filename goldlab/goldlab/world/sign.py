"""ЗНАК СОБЫТИЯ ДЛЯ Λ — детерминированная кошка по тени, явно названный вход.
Никакого RNG у знака: координаты и тень события фиксированы, seed — начальные данные.
Локальная S/V — способ оценить одну постоянную Λ, а не меняющееся во времени поле.
В существование, причинный порядок, фазы звеньев, массы и места поворотов знак не входит.
Поддерживает как 1+1 (2D-кошка по (t', x')), так и 3+1 (4D-симплектическая спаренная кошка по всем 4 теневым осям, §914).
"""
import math
import numpy as np

M = 1 << 52
PHI = 0.6180339887498949
PHI2 = 0.3819660112501051
PHI3 = 0.2360679774997897
PHI4 = 0.14589803375031546


def signs(S, r, seed, k=16, eps=0.02):
    """Знак ±1 (в единицах ħ) по теням S: нелинейная кошка Арнольда в целой арифметике.
    eps = 0 — запрещённый линейный предел (для контроля), k ≤ 30 — без потери целой точности.
    Для 2 осей — 2D-кошка (§600); для ≥4 осей — 4D-симплектически спаренная кошка по всем 4 теням (§914)."""
    if not 0 <= k <= 30: raise ValueError('кошка по тени: требуется 0 ≤ k ≤ 30')
    S = np.asarray(S)
    if S.ndim != 2 or S.shape[1] < 2: raise ValueError('нужны тени событий формы (n, ≥2)')
    if S.shape[1] >= 4:
        return signs4d(S[:, :4], r, seed, k=k, eps=eps)
    X0 = (((S[:, 0] / (2 * r) + 0.5) % 1.0) * M).astype(np.int64)
    Y0 = (((S[:, 1] / (2 * r) + 0.5) % 1.0) * M).astype(np.int64)
    sd = (seed * PHI) % 1.0
    x = (X0 + np.int64(sd * M)) % M
    y = (Y0 + np.int64(((sd * PHI2) % 1.0) * M)) % M
    amp = eps * M / (2 * math.pi)
    for _ in range(k):
        g = np.rint(amp * np.sin(2 * math.pi * (x / M))).astype(np.int64)
        x, y = (2 * x + y + g) % M, (x + y + g) % M
    return np.where(x < M // 2, 1, -1)


def signs4d(S, r, seed, k=16, eps=0.02):
    """4D-симплектическая нелинейная кошка по всем 4 осям тени 3+1 (§914):
    связывает пары (s0, s1) и (s2, s3) через нелинейный перекрёстный сдвиг sin,
    устраняя корреляцию на (y, z)-слоях (даёт ν = Var(S)/N ≈ 1 в 3+1, α = 1/(4π²) = 0.0253)."""
    if not 0 <= k <= 30: raise ValueError('кошка по тени: требуется 0 ≤ k ≤ 30')
    S = np.asarray(S)
    if S.ndim != 2 or S.shape[1] < 4: raise ValueError('нужны 4D-тени событий формы (n, ≥4)')
    sd = (seed * PHI) % 1.0
    sh = [np.int64(((sd * p) % 1.0) * M) for p in (1.0, PHI2, PHI3, PHI4)]
    x0, y0, x1, y1 = [((((S[:, j] / (2 * r) + 0.5) % 1.0) * M).astype(np.int64) + sh[j]) % M for j in range(4)]
    amp = eps * M / (2 * math.pi)
    for _ in range(k):
        g0 = np.rint(amp * np.sin(2 * math.pi * (((x0 + x1) % M) / M))).astype(np.int64)
        g1 = np.rint(amp * np.sin(2 * math.pi * (((x1 + y0) % M) / M))).astype(np.int64)
        nx0 = (2 * x0 + y0 + g0) % M
        ny0 = (x0 + y0 + g0) % M
        nx1 = (2 * x1 + y1 + g1) % M
        ny1 = (x1 + y1 + g1) % M
        x0, y0, x1, y1 = nx0, ny0, nx1, ny1
    return np.where(((x0 < M // 2) ^ (x1 < M // 2)), 1, -1)


def action_sum(signs, mask):
    """S/ħ по событиям области, заданной булевой маской; Λ оценивается как (ħ·S/ħ)/V."""
    return float(np.asarray(signs)[np.asarray(mask, dtype=bool)].sum())
