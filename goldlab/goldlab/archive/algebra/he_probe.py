"""Плотность электрона «по Хеллману — Фейнману»: отклик уровня на ступеньку потенциала δU·[r < r_c] = доля плотности заряда внутри r_c.
Сравнение с облаком из МНК по слоям. Мир — канон density31 (ρ = 1), заряд нормирован k."""
import sys, os, math, time, numpy as np
exec(open('he_hartree_canon.py').read().split("mJ = (t > 6)")[0])
E0, phi0 = fixed(Un, 0.31); w0, g0 = cloud(phi0, E0, Un); late = t > 6
dU = -0.04
for rc in (1.2, 2.5, 3.5, 5.0, 6.5, 99):
    st = np.where(r < rc, dU, 0.0); Ed, _ = fixed(Un + st, E0 + 0.5 * dU)
    print('r_c = %4.1f: отклик (ε − E0)/δU = %.3f; доля облака МНК (заряд КГ) = %.3f   %.0f с' % (rc, (Ed - E0) / dU, w0[late & (r < rc)].sum() / w0[late].sum(), time.time() - T0), flush=True)
