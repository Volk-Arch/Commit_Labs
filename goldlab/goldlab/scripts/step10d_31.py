"""§358: «вакуума нет — есть шаг на копию глубже во всём 10D окне» (мысль пользователя, 11 нояб.). Ступень 20 = 2 × 10 осей: окно копии ужато в τ по каждой из десяти осей.
Счёт: события 10D-окна копии k — метки подмира k × толстый 4-шар своей метки радиуса² R²τ⁻²ᵏ − |y′|²; шаг копии — log_τ отношения числа событий соседних копий (сплошной предел — 10).
Вопрос: даёт ли точный кристалл сдвиг около 0.45 шага (множитель 1.24 у бесцветных — заряженных лептонов и пары ν^cν^c)?"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.masses import Nt, t2, rk, R2, tau
lt = lambda x: np.log(x) / np.log(tau)
V = lambda k, R2x=R2: (Nt * (t2 < rk(k, R2x)) * np.clip(rk(k, R2x) - t2, 0, None) ** 2).sum()
N = lambda k, R2x=R2: (Nt * (t2 < rk(k, R2x))).sum()
for R2x in (3.0001, 3.07, 3.146):
    v = [V(k, R2x) for k in range(4)]; n = [N(k, R2x) for k in range(4)]
    print('R² = %.3f: шаг копии в 10D (события) %s; тонкая часть (метки) %s; сплошной предел 10 и 6' % (R2x, ', '.join('%.3f' % lt(v[k] / v[k + 1]) for k in range(3)), ', '.join('%.3f' % lt(n[k] / n[k + 1]) for k in range(3))))
print('нужный сдвиг бесцветных: log_τ 1.24 = %.3f шага; уровню первого поколения нужно пять шагов по 20 — в окне всего три-четыре копии' % lt(1.24))
print('шаг 10D: готово')
