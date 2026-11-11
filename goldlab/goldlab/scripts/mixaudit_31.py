"""§371 (М-г): смешивание тяжёлых поколений — аудит простых правил на массах и метках автомата (`rules_31`, §355), с честным учётом «сколько правил пробовали».
Каждое правило — одна фраза, без свободного числа; фаза там, где она есть, — четверть оборота (как у Кабиббо, §360). Проверяются ОБА тяжёлых угла сразу: V_cb и V_ub,
и тот же принцип обязан давать Кабиббо (V_us). Попадание — в пределах ×1.25. Затем — контроль случайности: сколько правил «из того же ящика» попадают в V_cb, если его
значение заменить любым числом того же порядка (0.02–0.08)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules_31 as R
from masses11_31 import C
u, d, e, _ = R.model()                                                   # k = 0, 1, 2 — третье, второе, первое поколение
LAB = np.array([5917., 245., 13.]); EXP = {'us': 0.2250, 'cb': 0.0410, 'ub': 0.00369}
P = {'us': (2, 1), 'cb': (1, 0), 'ub': (2, 0)}                            # (лёгкое, тяжёлое) в номерах k
gst = lambda i, j: abs(np.sqrt(d[i] / d[j]) - 1j * np.sqrt(u[i] / u[j]))
lam = gst(2, 1)
RULES = {
    'А. корень отношения масс, низ − i·верх (Кабиббо, §360) — на все пары': lambda i, j: gst(i, j),
    'Б. два поворота: отношение масс (без корня), низ − i·верх': lambda i, j: abs(d[i] / d[j] - 1j * u[i] / u[j]),
    'В. только низ: √(m_лёгк/m_тяж)': lambda i, j: np.sqrt(d[i] / d[j]),
    'Г. только верх: √(m_лёгк/m_тяж)': lambda i, j: np.sqrt(u[i] / u[j]),
    'Д. степени Кабиббо: λ, λ², λ³ (Вольфенштейн без A)': lambda i, j: lam ** {(2, 1): 1, (1, 0): 2, (2, 0): 3}[(i, j)],
    'Е. отношение меток копий (линейно)': lambda i, j: LAB[i] / LAB[j],
    'Ж. корень отношения меток копий': lambda i, j: np.sqrt(LAB[i] / LAB[j]),
    'З. отношение мест поворота C(k)': lambda i, j: C[i] / C[j],
    'И. корень отношения мест C(k)': lambda i, j: np.sqrt(C[i] / C[j]),
}
hit = lambda v, x: 1 / 1.25 <= v / x <= 1.25
if __name__ == '__main__':
    print('массы автомата на 10^13.6: низ d, s, b = %s; верх u, c, t = %s; λ (Кабиббо по А) = %.4f' % (', '.join('%.4g' % x for x in d[::-1]), ', '.join('%.4g' % x for x in u[::-1]), lam))
    allok = []; cbhits = 0
    for nm, f in RULES.items():
        v = {k: f(*P[k]) for k in P}; ok = {k: hit(v[k], EXP[k]) for k in P}; cbhits += ok['cb']; allok.append(all(ok.values()))
        print('   %-62s V_us %.4f (×%.2f %s)  V_cb %.4f (×%.2f %s)  V_ub %.5f (×%.2f %s)' % (nm, v['us'], v['us'] / EXP['us'], '✓' if ok['us'] else '✗', v['cb'], v['cb'] / EXP['cb'], '✓' if ok['cb'] else '✗', v['ub'], v['ub'] / EXP['ub'], '✓' if ok['ub'] else '✗'))
    print('правил: %d; все три угла сразу — %d; V_cb отдельно попадают %d' % (len(RULES), sum(allok), cbhits))
    vals = np.array([f(*P['cb']) for f in RULES.values()]); grid = np.exp(np.linspace(np.log(0.02), np.log(0.08), 61))
    rate = np.mean([sum(hit(x, g) for x in vals) for g in grid])
    print('контроль случайности: если бы V_cb был любым числом 0.02–0.08, из тех же правил в среднем попадало бы %.1f — попадания в V_cb ничего не доказывают' % rate)
    print('аудит смешивания: готово')
