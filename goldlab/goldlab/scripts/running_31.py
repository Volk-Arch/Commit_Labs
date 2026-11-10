"""Т4 / §299: бег масс до масштаба кристалла. Массы кристалл даёт на своей обрезке (6.5·10¹⁷ ГэВ, §205), а опыт — при M_Z; сравнивать надо на одном масштабе.
Одношаговые уравнения бега СМ (калибровочные связи + диагональные юкавы трёх поколений, смешивание не учтено); m(μ) = y(μ)·v/√2 при v = 246.22 ГэВ (общепринятое соглашение).
Проверка: при 2·10¹⁶ ГэВ — сверка с таблицей Син — Чжан — Чжоу (2012). Затем таблица девяти масс §295 (D = 2Z: верх 12, низ и лептоны 8; x_k — обода §291)
подгоняется одной шкалой κ′ на M_Z, 2·10¹⁶ и 6.5·10¹⁷ ГэВ."""
import numpy as np
from scipy.integrate import solve_ivp
v = 246.22; MZ = 91.1876
# бегущие массы при M_Z, ГэВ (Син, Чжан, Чжоу 2012)
m0 = {'u': 1.38e-3, 'c': 0.638, 't': 172.1, 'd': 2.82e-3, 's': 0.057, 'b': 2.86, 'e': 0.4866e-3, 'μ': 0.1027, 'τ': 1.746}
a1, a2, a3 = 1 / 59.0, 1 / 29.6, 0.1181          # α₁ (норма объединения 5/3), α₂, α_s при M_Z
g0 = [np.sqrt(4 * np.pi * a) for a in (a1, a2, a3)]
b = np.array([41 / 10, -19 / 6, -7.0])
U, D, E = ['u', 'c', 't'], ['d', 's', 'b'], ['e', 'μ', 'τ']
def rhs(t, y):
    g = y[:3]; yu, yd, ye = y[3:6], y[6:9], y[9:12]; k = 1 / (16 * np.pi ** 2)
    Y2 = 3 * (yu ** 2).sum() + 3 * (yd ** 2).sum() + (ye ** 2).sum()
    dg = k * b * g ** 3
    g1, g2, g3 = g
    dyu = k * yu * (1.5 * (yu ** 2 - yd ** 2) + Y2 - (17 / 20 * g1 ** 2 + 9 / 4 * g2 ** 2 + 8 * g3 ** 2))
    dyd = k * yd * (1.5 * (yd ** 2 - yu ** 2) + Y2 - (1 / 4 * g1 ** 2 + 9 / 4 * g2 ** 2 + 8 * g3 ** 2))
    dye = k * ye * (1.5 * ye ** 2 + Y2 - (9 / 4 * g1 ** 2 + 9 / 4 * g2 ** 2))
    return np.concatenate([dg, dyu, dyd, dye])
y0 = np.concatenate([g0, [np.sqrt(2) * m0[q] / v for q in U + D + E]])
def masses(mu):
    s = solve_ivp(rhs, (0, np.log(mu / MZ)), y0, rtol=1e-10, atol=1e-14); y = s.y[:, -1]
    return dict(zip(U + D + E, y[3:] * v / np.sqrt(2)))
ref16 = {'u': 0.48e-3, 'c': 0.235, 't': 74.0, 'd': 1.14e-3, 's': 0.0217, 'b': 0.99, 'e': 0.4696e-3, 'μ': 0.0991, 'τ': 1.685}   # ССЧ 2012, СМ при 2·10¹⁶
m16 = masses(2e16)
print('сверка при 2·10¹⁶ ГэВ (наш бег / таблица ССЧ):', '  '.join('%s %.2f' % (q, m16[q] / ref16[q]) for q in U + D + E))
tau = (1 + 5 ** .5) / 2; x = [-0.059, 0.523, -0.965]
def fit(m, Du=12.0, Dd=8.0):
    mod = {}
    for s_, Dk, c in ((U, Du, 0.0), (D, Dd, -0.5), (E, Dd, 1.5)):
        for k, q in enumerate(reversed(s_)): mod[q] = tau ** (Dk * (2 - k)) * abs(1 + c * x[k])
    lr = np.array([np.log(mod[q] / m[q]) for q in U + D + E]); kap = np.exp(-lr.mean()); lr += np.log(kap)
    return kap, np.exp(np.sqrt((lr ** 2).mean())), np.exp(np.abs(lr).max()), {q: np.exp(l) for q, l in zip(U + D + E, lr)}
print('\nмасштаб | κ′, МэВ | ск. отклонение | худшее | модель/опыт: u c t | d s b | e μ τ   (D = 12/8)')
for name, mu in (('M_Z', MZ), ('2·10¹⁶', 2e16), ('6.5·10¹⁷ (обрезка кристалла)', 6.5e17)):
    m = m0 if mu == MZ else masses(mu); kap, rms, worst, r = fit(m)
    print('%-28s | %.3g | ×%.2f | ×%.2f | %s | %s | %s' % (name, kap * 1e3, rms, worst, ' '.join('%.2f' % r[q] for q in U), ' '.join('%.2f' % r[q] for q in D), ' '.join('%.2f' % r[q] for q in E)))
    if mu > 1e17:
        print('   массы при обрезке, ГэВ:', '  '.join('%s %.3g' % (q, m[q]) for q in U + D + E))
        print('   лептон/низ: τ/b %.2f, μ/s %.2f, e/d %.2f   (Дж. — Я. 1, 3, 1/3; кристалл 0.885, 2.42, 0.30)' % (m['τ'] / m['b'], m['μ'] / m['s'], m['e'] / m['d']))
        for nm, s_ in (('верх', U), ('низ', D), ('лептоны', E)):
            st = [np.log(m[s_[2]] / m[s_[1]]) / np.log(tau), np.log(m[s_[1]] / m[s_[0]]) / np.log(tau)]
            print('   ступени %-7s (в шагах τ): 3→2 %.2f, 2→1 %.2f;  среднее %.2f' % (nm, st[0], st[1], np.mean(st)))
        best = min(((fit(m, du, dd)[1], du, dd) for du in np.arange(10, 15.01, 0.25) for dd in np.arange(5, 10.01, 0.25)))
        print('   наилучшие D при обрезке: верх %.2f, низ/лептоны %.2f (ск. ×%.2f) — правило пустых битов: 12 и 8' % (best[1], best[2], best[0]))
print('бег до обрезки: готово')
# §302: множитель лептонов. Нужен общий множитель f к амплитуде лептона (не добавка части 15): подгонка по лептон/низ и таблица девяти масс при M_R (ломка Пати — Салама:
# выше неё лептон и кварк — один мультиплет SU(4), отношение лептон/кварк не бежит) и при обрезке
from scipy.optimize import least_squares
xa = np.array(x)
for mu, nm in ((4.4e13, 'M_R = 4.4·10¹³'), (6.5e17, 'обрезка 6.5·10¹⁷')):
    m = masses(mu); r = np.array([m['τ'] / m['b'], m['μ'] / m['s'], m['e'] / m['d']])
    f = least_squares(lambda p: np.log(p[0] * np.abs(1 + 1.5 * xa) / np.abs(1 - 0.5 * xa) / r), [1.5]).x[0]
    x0 = min(((np.sqrt(np.mean(np.log(np.abs(1 + 1.5 * (xa + z)) / np.abs(1 - 0.5 * (xa + z)) / r) ** 2)), z) for z in np.arange(-0.5, 0.8, 0.001)))
    print('%s: лептон/низ %s; нужный общий множитель лептонов f = %.3f; общая добавка части 15 вместо него — ск. ×%.2f (хуже)' % (nm, np.round(r, 2), f, np.exp(x0[0])))
    for fl, fn in ((1.0, '1'), (1.5, '3/2'), (3 ** .5, '√3')):
        mm = {q: m[q] for q in U + D + E}; mm.update({q: m[q] / fl for q in E}); kap, rms, worst, rr = fit(mm)
        print('   множитель %-3s: девять масс ск. ×%.3f, худшее ×%.2f' % (fn, rms, worst))
print('множитель лептонов: готово')
# §305: где лептон/низ из кристалла (без множителя) совпадает с опытом — масштаб объединения лептона и кварка (ломка Пати — Салама), на котором отношение замерзает
cry = np.abs(1 + 1.5 * xa) / np.abs(1 - 0.5 * xa); scan = []
for lm in np.arange(2, 17.81, 0.05):
    mu = 10 ** lm; m = m0 if mu <= MZ else masses(mu); r = np.array([m['τ'] / m['b'], m['μ'] / m['s'], m['e'] / m['d']])
    scan.append((np.exp(np.sqrt(np.mean(np.log(r / cry) ** 2))), lm, np.exp(np.mean(np.log(r / cry)))))
best = min(scan); ok = [lm for v, lm, f in scan if v < 1.2]
print('лептон/низ кристалла без множителя: лучше всего при μ = 10^%.2f ГэВ (ск. ×%.3f, f = %.3f); в пределах ×1.2 — от 10^%.1f до 10^%.1f ГэВ' % (best[1], best[0], best[2], min(ok), max(ok)))
for lm in (6.3, 13.64):
    v, l_, f = min(scan, key=lambda t: abs(t[1] - lm)); print('   при 10^%.2f ГэВ: ск. ×%.3f, нужный f = %.3f' % (l_, v, f))
print('масштаб объединения: готово')
