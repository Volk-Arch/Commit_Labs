"""§441: откуда фазы смешивания кварков (90°, 0°). Переходы между соседними копиями нумеруются нижним номером копии k (0: копии 0–1, 1: копии 1–2). Низ: 3–2 — k = 0, 2–1 — k = 1;
верх (зеркало): 3–2 — k = 1, 2–1 — k = 0. Фаза перехода φ(сорт, k); в сборке §378 физична только разность верх − низ в каждой паре.
(а) Любое правило, где фаза зависит только от уровня k (одно для верха и низа), даёт разности (Δ, −Δ) — перебор Δ.
(б) Правило «четверть оборота на шаг итератора у одного сорта»: φ_низ(k) = 90°·k, φ_верх = 0 и наоборот."""
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.mixing import ckm, amps, EXP_CKM as EXP, fmt
a = amps('места', True)
def rel(phi_u, phi_d):
    return np.radians(phi_u(0) - phi_d(1)), np.radians(phi_u(1) - phi_d(0))     # пары (2–1, 3–2): верх k = 0 / низ k = 1; верх k = 1 / низ k = 0
ok = lambda r: abs(r['us'] / EXP['us'] - 1) < .1 and abs(r['cb'] / EXP['cb'] - 1) < .1
if __name__ == '__main__':
    best = None
    for D in np.arange(0, 360, 1.0):
        r = ckm(*a, np.radians(D), -np.radians(D)); err = abs(np.log(r['us'] / EXP['us'])) + abs(np.log(r['cb'] / EXP['cb']))
        if best is None or err < best[0]: best = (err, D, r)
    print('(а) фаза зависит только от уровня: разности (Δ, −Δ); лучшее Δ = %.0f°: %s; V_us и V_cb оба в 10 %%: %s' % (best[1], fmt(best[2]), 'да' if ok(best[2]) else 'нет'))
    for nm, fu, fd in (('четверть оборота на шаг у низа', lambda k: 0, lambda k: 90 * k), ('четверть оборота на шаг у верха', lambda k: 90 * k, lambda k: 0),
                       ('у обоих, верх считает от своего конца', lambda k: 90 * (1 - k), lambda k: 90 * k), ('у обоих, верх сопряжён', lambda k: -90 * k, lambda k: 90 * k)):
        p = rel(fu, fd); r = ckm(*a, *p)
        print('(б) %-40s разности (%4.0f°, %4.0f°): %s %s' % (nm, *np.degrees(p), fmt(r), '✓' if ok(r) else '✗'))
    print('фазы смешивания: готово')
