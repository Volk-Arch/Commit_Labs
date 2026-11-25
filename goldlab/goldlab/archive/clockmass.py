#!/usr/bin/env python3
"""МАССА КАК ЧАСЫ: правило «излом» + фаза действия свободной частицы e^{−i m τ} на каждой ноге (S = −m∫dτ).
Фаза на ноге — не калибровка (у разных путей разная сумма τ: излом «съедает» собственное время), лоренц-инвариантна и
зеркальна. Почти прямые пути (их выбирает «излом») набирают фазу ≈ m·τ(источник → точка) ⇒ часы по собственному времени.
Проверка: частота фазы амплитуды против τ и против t по полосам быстроты точки. Лоренц-инвариантная масса ⇔ частота по τ
одна во всех полосах (= m), а по t — разная (m / cosh). Плюс: норма, инерция по симметрии, две щели."""
import sys, math, numpy as np
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
from interact import Rule, clock
from momentum import poisson_world
sys.argv = _a
m0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
w = CH.sym_world(4.0, 24.0); XG = w.X
worlds = [('золото', XG), ('Пуассон', poisson_world(4.0, 24.0, np.random.default_rng(0)))]
for mass in (0.0, 0.5, 1.0, 2.0):
    for name, X in worlds:
        W = Rule(X, m0, 0.0, mass=mass)
        cand = [k for k in range(W.n) if abs(X[k, 1]) < 0.7 and -14 < X[k, 0] < -12]
        src = min(cand, key=lambda k: abs(X[k, 1]))
        res, allm, allt, bands = clock(W, src)
        print(f'm = {mass}, {name:7s}: частота по τ {allm[0]:+.3f} (согласие {allm[1]:.2f}), по t {allt[0]:+.3f} ({allt[1]:.2f}); полосы быстроты [m_τ (согл.) / m_t]: ' +
              ' '.join(f'[{a:+.1f},{b:+.1f}] {m1:+.2f}({c1:.2f})/{m2:+.2f}' for a, b, m1, c1, m2, c2 in bands))
        sys.stdout.flush()
