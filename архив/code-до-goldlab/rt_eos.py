#!/usr/bin/env python3
"""УРАВНЕНИЕ СОСТОЯНИЯ МАТЕРИИ ВЛОЖЕНИЯ — точная формула и проверка.
Вывод: в сферическом винтовом классе (n, e^{iωt}, ê_B) три вторые производные ∂tt, ∂rr, ∂θθ и касательная e_r лежат
в одном 3-мерном пространстве ⇒ после проекции на нормали — в 2-мерном ⇒ ровно одна свободная τ (ранг 2 всегда).
Из условия c₁∂tt + c₂∂rr + c₃∂θθ = λ e_r: p_t / p_r = −r B'' / (2 h B').  Шварцшильд вдали: B' ∝ r^{-1/2} ⇒ 1/4.
Сохранение: p_r' + 2(p_r − p_t)/r = 0 ⇒ при p_t/p_r = q: p_r ∝ r^{-2(1-q)}, M_доп ∝ r^{1+2q}; плоские кривые ⇔ q → 0 ⇔ B'' → 0."""
import numpy as np, sys
sys.path.insert(0, '/home/claude/code')
from rt_ode import geom, step_acc, schw, integrate
M, w = 1.0, 1.0
for dA in (0.01, 0.05):
    A, Ap, Bp, App, Bpp = schw(10.0, M, w); s = np.array([A * (1 + dA), Ap, Bp])
    acc, _ = step_acc(10.0, s, w, np.array([App, Bpp]))
    _, (eps, pr, pt, f, h, fp) = geom(10.0, s[0], s[1], s[2], acc[0], acc[1], w)
    print(f'δA = {dA}: p_t/p_r по уравнениям = {pt / pr:.5f}; по формуле −rB″/(2hB′) = {-10.0 * acc[1] / (2 * h * s[2]):.5f}')
