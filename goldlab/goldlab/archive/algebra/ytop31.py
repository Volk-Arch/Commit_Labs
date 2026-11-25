"""Д3, первая проба: юкава верхнего кварка из геометрии тени (журнал `track31-doc` §108).
Гипотеза (без новых чисел): калибровочные поля — повороты кадра тени, поле Хиггса — положение тени x* (§70); это одна геометрия, поэтому на масштабе геометрической ломки
юкава бидублета равна калибровочной связи SU(2): y_t(M_ломки) = g₂(M_ломки) (как в схемах «калибровка-Хиггс»). Бег вниз — СМ, одна петля (g₁ в нормировке 5/3); m_t = y_t(m_t)·v/√2,
полюсная масса × (1 + 4α_s/3π). Проверяем и чувствительность (квазификсированная точка Пендлтона — Росса), и обратную сторону: один вещественный бидублет даёт y_b = y_t на шаге."""
import math, numpy as np
from scipy.integrate import solve_ivp

MZ, ainv, s2, a3 = 91.1876, 127.951, 0.23122, 0.1180; v = 246.22; Mb = 8.20e17
g0 = np.sqrt(4 * math.pi / np.array([0.6 * (1 - s2) * ainv, s2 * ainv, 1 / a3])); b = np.array([41 / 10, -19 / 6, -7])

def rge(t, y):
    g1, g2, g3, yt, yb = y; k = 1 / (16 * math.pi ** 2)
    dg = b * np.array([g1, g2, g3]) ** 3 * k
    dyt = yt * k * (4.5 * yt ** 2 + 1.5 * yb ** 2 - 17 / 20 * g1 ** 2 - 9 / 4 * g2 ** 2 - 8 * g3 ** 2)
    dyb = yb * k * (4.5 * yb ** 2 + 1.5 * yt ** 2 - 1 / 4 * g1 ** 2 - 9 / 4 * g2 ** 2 - 8 * g3 ** 2)
    return [*dg, dyt, dyb]

def gauge_at(M):
    return solve_ivp(lambda t, y: list(b * y ** 3 / (16 * math.pi ** 2)), (0, math.log(M / MZ)), list(g0), rtol=1e-10).y[:, -1]

def run_down(yt0, yb0):
    gB = gauge_at(Mb); sol = solve_ivp(rge, (math.log(Mb / MZ), 0), [*gB, yt0, yb0], rtol=1e-10, dense_output=True)
    mt = 165.0
    for _ in range(30):
        y = sol.sol(math.log(mt / MZ)); mt_new = y[3] * v / math.sqrt(2)
        if abs(mt_new - mt) < 1e-4: break
        mt = mt_new
    as_mt = y[2] ** 2 / (4 * math.pi); pole = mt * (1 + 4 * as_mt / (3 * math.pi))
    return gB, mt, pole, sol

if __name__ == '__main__':
    gB = gauge_at(Mb)
    print('Д3-1. на масштабе ломки %.1e ГэВ (СМ-бег): g₁ = %.3f, g₂ = %.3f, g₃ = %.3f' % (Mb, *gB), flush=True)
    _, mt, pole, sol = run_down(gB[1], 0.0)
    print('Д3-2. гипотеза y_t = g₂ на масштабе ломки (y_t = %.3f): m_t(m_t) = %.1f ГэВ, полюсная ≈ %.1f ГэВ (опыт: 162.5 / 172.6)' % (gB[1], mt, pole), flush=True)
    rows = []
    for y0 in (0.25, 0.5, 1.0, 2.0, 4.0):
        _, m1, p1, _ = run_down(y0, 0.0); rows.append('y_t(шаг) = %.2f ⇒ полюсная %.0f ГэВ' % (y0, p1))
    print('Д3-3. чувствительность (квазификсированная точка): ' + '; '.join(rows), flush=True)
    _, mt2, pole2, sol2 = run_down(gB[1], gB[1]); y = sol2.sol(math.log(4.18 / MZ))
    print('Д3-4. один вещественный бидублет (тень x*): y_b = y_t на шаге ⇒ при M_Z y_b/y_t = %.2f — m_b ≈ m_t (опыт m_b/m_t ≈ 1/41); и m_ν^D = m_u (§102) ⇒ ✗: нужна вторая структура масс' % (y[4] / y[3]), flush=True)
    print('Д3-итог. y_t = g₂ на масштабе ломки даёт m_t ≈ %.0f ГэВ (полюсная; опыт 172.6) — на 8 %% выше опыта (одна петля, СМ-бег и в эпоху Пати — Салама; чувствительность умеренная: y_t = 0.25 → 129, 0.5 → 184 ГэВ); '
          'тот же вещественный бидублет даёт m_b = m_t и m_ν^D = m_u — ✗. Итог ◐/✗: верхний кварк естественен, расщепление масс внутри поколения — нет' % pole, flush=True)
