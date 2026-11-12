#!/usr/bin/env python3
"""ТРЕТИЙ ЗАКОН / ИНЕРТНАЯ МАССА В СИЛЕ (устойчивый вариант задачи двух тел): частица массы m в поле партнёра, стоящего на месте
(ранние времена), сила ±F; сдвиг = (x(+F) − x(−F))/2 по всему срезу. Для масс m и 2m сдвиги должны относиться как 2 : 1."""
import os, sys, numpy as np
os.environ['LW'] = '18'
import twobody as TB          # мир, связь «уголок», трекинг (запуск опыта twobody в импорте отключён ниже)
t, x, t0, steps = TB.t, TB.x, TB.t0, TB.steps
def centers(psi):
    out = []
    for s in steps:
        S = np.abs(t - (t0 + s)) < 0.5; p = np.abs(psi[S]) ** 2; out.append((p * x[S]).sum() / p.sum())
    return np.array(out)
def run(m, sgn, xs, Xp):
    TB.F = sgn * 0.08
    W = TB.W_for(m, lambda tt: np.full_like(np.asarray(tt, float), Xp))
    f = np.where(np.abs(t - t0) < 0.45, np.exp(-(x - xs) ** 2 / (2 * 1.2 ** 2)), 0).astype(complex)
    return centers(W.T @ f)
res = {}
for m, xs, Xp in ((0.7, 2.0, -2.0), (1.4, -2.0, 2.0)):
    d = (run(m, +1, xs, Xp) - run(m, -1, xs, Xp)) / 2           # +F: притяжение к партнёру
    res[m] = d * np.sign(Xp - xs)                                 # сдвиг в сторону партнёра
    print(f'm = {m}: сдвиг к партнёру ' + ' '.join(f'{v:+.3f}' for v in res[m]) + '   (НР: ' + ' '.join(f'{0.08 / m * s * s / 2:+.3f}' for s in steps) + ')'); sys.stdout.flush()
print('отношение лёгкая / тяжёлая: ' + ' '.join(f'{a / b:.2f}' for a, b in zip(res[0.7], res[1.4])) + '   (третий закон + инертная масса: 2.00)')
