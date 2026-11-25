#!/usr/bin/env python3
"""Двухчастичный спектр с ветвью частицы — мир больше (ромб 26), знак вершины −1 (выбран физикой: запирающий потенциал
поднимает энергию, при +1 амплитуда растёт). Пары масс (1, 1) и (0.7, 1.4): приведённые массы 0.500 и 0.467."""
import os, sys
os.environ['LW'] = os.environ.get('LW', '26')
import twoprop2 as T2, twoprop as TP
from scipy.special import ai_zeros
az, azp, _, _ = ai_zeros(3)
F = 0.08
for m1, m2 in ((1.0, 1.0), (0.7, 1.4)):
    mu = m1 * m2 / (m1 + m2)
    for par in ('even', 'odd'):
        pk0, _ = T2.run(m1, m2, -1, par, 0.0); pk, am = T2.run(m1, m2, -1, par, F)
        sal = [e - m1 - m2 for e in TP.salpeter(m1, m2, par)]; nr = [(F * F / (2 * mu)) ** (1 / 3) * z for z in (-azp if par == 'even' else -az)]
        print(f'({m1}, {m2}) μ = {mu:.3f} {par}: F = 0: {T2.fmt(pk0)} | F = {F}: {T2.fmt(pk)} | Солпитер ' + ' '.join(f'{e:.3f}' for e in sal) + ' | Эйри(μ) ' + ' '.join(f'{e:.3f}' for e in nr))
        sys.stdout.flush()
