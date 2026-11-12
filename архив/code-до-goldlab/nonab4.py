#!/usr/bin/env python3
"""Неабелевость нормальной связности — калибровочно-честно (голономия петель-лассо от одной базы).
Срез, где плоскости изгиба поворачиваются в тени от места к месту:
h = κ[(T² + x²)/2·(cos x e₁ + sin x e₃) + Tx·(cos T e₂ + sin T e₄)]. Контроль — повороты выключены (абелево)."""
import numpy as np
from scipy.linalg import logm
import nonab as NB, nonab2 as N2
k = 0.15
h_rot = lambda T, x: k * ((T * T + x * x) / 2 * np.array([np.cos(x), 0, np.sin(x), 0]) + T * x * np.array([0, np.cos(T), 0, np.sin(T)]))
h_fix = lambda T, x: k * ((T * T + x * x) / 2 * np.array([1.0, 0, 0, 0]) + T * x * np.array([0, 1.0, 0, 0]))
for name, h in (('плоскости поворачиваются', h_rot), ('контроль: плоскости неподвижны', h_fix)):
    F0 = NB.curvature(h, 0.0, 0.0); R0 = NB.ricci(h, 0.0, 0.0)
    out = []
    for cA, cB in (((1.5, 0.0), (-1.5, 0.0)), ((0.0, 1.5), (0.0, -1.5)), ((1.2, 1.2), (-1.2, -1.2))):
        UA = NB.holonomy(h, N2.lasso(cA, r=0.6), nsteps=40); UB = NB.holonomy(h, N2.lasso(cB, r=0.6), nsteps=40)
        LA, LB = np.real(logm(UA)), np.real(logm(UB)); c = np.abs(UA @ UB - UB @ UA).max()
        cos = (LA * LB).sum() / np.sqrt((LA * LA).sum() * (LB * LB).sum())
        out.append(f'|[U_A, U_B]| = {c:.1e} (поворот {np.abs(LA).max():.3f}/{np.abs(LB).max():.3f}, «угол» между log U: cos = {cos:+.2f})')
    print(f'{name}: Риччи |F + R|/|R| = {np.abs(F0 + R0).max() / np.abs(R0).max():.1e}')
    for o in out: print('   ' + o)
