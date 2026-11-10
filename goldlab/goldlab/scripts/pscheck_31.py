"""§306: Пати — Салам целиком — три независимых определения масштаба, где лептон и кварк расходятся (ломка SU(4)).
  1. Лептон/низ кристалла без множителя (§305, бег масс СМ): 10^3.9…10^7.3 ГэВ.
  2. Связи: sin²θ_W = 3/8 на окне, одна связь на M_G (К5/К5б, §80, §86). Одна ступень 422 → СМ и две ступени 422 →(M_R) 421 →(M_C) СМ, где SU(2)_R ломается первым,
     а SU(4) — низко (это единственный порядок, где SU(4) может ломаться ниже SU(2)_R). Две петли, без юкав, как `k5b_31`.
  3. Нейтрино: майорановская масса ν^c — от того же конденсата ν^cν^c (10,1,3), а он сам ломает B − L ⊂ SU(4) ⇒ M_νR ≲ M_C; дираковская масса ν₃ ≈ m_t (кристалл: ν как верх,
     множитель |1 + 3/2·x₃| = 0.91) ⇒ m_ν₃ ≳ m_D²/M_C."""
import os, sys, math, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from fractions import Fraction as Fr
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from k5b_31 import coeffs
src = open(os.path.join(_D, 'running_31.py'), encoding='utf-8').read(); g = {}; exec(src[:src.index('ref16 =')], g); masses, m0 = g['masses'], g['m0']
MZ, ainv, s2, a3 = 91.1876, 127.951, 0.23122, 0.1180; A0 = np.array([0.6 * (1 - s2) * ainv, s2 * ainv, 1 / a3])
bSM = np.array([41 / 10, -19 / 6, -7]); BSM = np.array([[199 / 50, 27 / 10, 44 / 5], [9 / 10, 35 / 6, 12], [11 / 10, 9 / 2, -26]])
def run(ai, t0, t1, b, B):
    if t1 <= t0: return np.array(ai, float)
    return solve_ivp(lambda t, a: -(b + B @ (1 / a) / (4 * math.pi)) / (2 * math.pi), (t0, t1), ai, rtol=1e-10, atol=1e-12).y[:, -1]
PS = [('SU', 4), ('SU', 2), ('SU', 2)]; G421 = [('SU', 4), ('SU', 2), ('U1', Fr(1))]
PSf = [(3, ['F', 'F', '1']), (3, ['F', '1', 'F'])]
f421 = [(3, ['F', 'F', Fr(0)]), (3, ['F', '1', Fr(1, 2)]), (3, ['F', '1', Fr(-1, 2)])]
H = (1, ['1', 'F', Fr(1, 2)])
var = {   # поле ломки: над M_R (Пати — Салам) / между M_C и M_R (421: лёгкая часть, которая потом ломает SU(4)); тройка (1,1,3) ломает SU(2)_R → U(1)_R
    '(10,1,3)': ([(1, ['1', 'F', 'F']), (1, ['S2', '1', 'A']), (0.5, ['1', '1', 'A'])], [H, (1, ['S2', '1', Fr(1)])]),
    '(4,1,2)': ([(1, ['1', 'F', 'F']), (1, ['F', '1', 'F']), (0.5, ['1', '1', 'A'])], [H, (1, ['F', '1', Fr(1, 2)])])}
one = {'(10,1,3)': [(1, ['1', 'F', 'F']), (1, ['S2', '1', 'A'])], '(4,1,2)': [(1, ['1', 'F', 'F']), (1, ['F', '1', 'F'])]}
def unify(x, tR, bP, BP):
    """от M_R (x = α4⁻¹, αL⁻¹, αR⁻¹) до встречи α4 = αL; вернуть (tG, αR⁻¹ − αL⁻¹ там)"""
    gap = lambda tG: (lambda y: y[0] - y[1])(run(x, tR, tG, bP, BP))
    hi = math.log(1.22e19 / MZ)
    if gap(tR + 1e-4) * gap(hi) > 0: return None, None
    tG = brentq(gap, tR + 1e-4, hi); y = run(x, tR, tG, bP, BP); return tG, y[2] - y[1]
def root(F, lo, hi, n=60):
    ts = np.linspace(lo, hi, n); vs = [F(t) for t in ts]
    for a, b, fa, fb in zip(ts[:-1], ts[1:], vs[:-1], vs[1:]):
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0: return brentq(F, a, b)
    return None
def fl(mu):                                                         # множитель лептонов, нужный при замерзании на μ (§305), и m_t(μ)
    xa = np.array([-0.059, 0.523, -0.965]); cry = np.abs(1 + 1.5 * xa) / np.abs(1 - 0.5 * xa); m = masses(mu)
    r = np.array([m['τ'] / m['b'], m['μ'] / m['s'], m['e'] / m['d']]); return np.exp(np.mean(np.log(r / cry))), m['t']
lg = lambda t: math.log10(MZ * math.exp(t))
print('1. одна ступень 422 → СМ (M_C = M_R): связи сходятся (две петли)')
for nm, sc in one.items():
    bP, BP = coeffs(PS, PSf, sc)
    def F(tR):
        a = run(A0, 0, tR, bSM, BSM); x = np.array([a[2], a[1], (a[0] - 0.4 * a[2]) / 0.6]); tG, d = unify(x, tR, bP, BP); return d if tG else float('nan')
    tR = root(F, 5, 38)
    a = run(A0, 0, tR, bSM, BSM); tG, _ = unify(np.array([a[2], a[1], (a[0] - 0.4 * a[2]) / 0.6]), tR, bP, BP); f, mt = fl(MZ * math.exp(tR))
    print('   поле %-9s M_PS = 10^%.2f, M_G = 10^%.2f ГэВ | нужный множитель лептонов f = %.2f | m_ν₃ ≈ (0.91·m_t)²/M_PS = %.2g эВ' % (nm, lg(tR), lg(tG), f, (0.91 * mt) ** 2 / (MZ * math.exp(tR)) * 1e9))
print('2. две ступени 422 →(M_R) 421 →(M_C) СМ: SU(4) ломается низко — сходятся ли связи?')
res = {}
for nm, (scP, sc4) in var.items():
    bP, BP = coeffs(PS, PSf, scP); b4, B4 = coeffs(G421, f421, sc4)
    if nm == '(10,1,3)': print('   коэффициенты 421 (SU(4), SU(2)_L, U(1)_R): b = %s; Пати — Салам: b = %s' % (np.round(b4, 3), np.round(bP, 3)))
    for lC in (4.0, 5.4, 6.3, 7.3, 9.0, 11.0, 13.0):
        tC = math.log(10 ** lC / MZ); a = run(A0, 0, tC, bSM, BSM); xC = np.array([a[2], a[1], (a[0] - 0.4 * a[2]) / 0.6])
        def F(tR):
            y = run(xC, tC, tR, b4, B4); tG, d = unify(np.array([y[0], y[1], y[2]]), tR, bP, BP); return d if tG else float('nan')
        tR = root(F, tC + 1e-3, math.log(1e19 / MZ))
        if tR is None:
            y = run(xC, tC, math.log(1e19 / MZ), b4, B4); print('   поле %-9s M_C = 10^%.1f: решения нет (α_R⁻¹ − α_L⁻¹ на 10¹⁹: %.1f)' % (nm, lC, y[2] - y[1])); res[(nm, lC)] = None; continue
        y = run(xC, tC, tR, b4, B4); tG, _ = unify(y, tR, bP, BP); res[(nm, lC)] = (lg(tR), lg(tG))
        f, mt = fl(10 ** lC)
        print('   поле %-9s M_C = 10^%.1f → M_R = 10^%.2f, M_G = 10^%.2f ГэВ | f = %.2f | m_ν₃ ≳ %.2g эВ' % (nm, lC, lg(tR), lg(tG), f, (0.91 * mt) ** 2 / 10 ** lC * 1e9))
print('3. нейтрино: m_ν₃ ≈ 0.05 эВ требует M_νR ≈ (0.91·m_t)²/0.05 эВ — при μ ~ 10¹³: %.1e ГэВ; конденсат ν^cν^c ломает SU(4) ⇒ M_C ≳ M_νR' % ((0.91 * fl(1e13)[1]) ** 2 / 0.05e-9))
print('Пати — Салам целиком: готово')
# §307: точный бег (Хуан и др. 2025, arXiv 2510.01312, СМ, MS-bar, юкавы при 10⁹, 10¹², 10¹⁶ ГэВ; ПДГ 2024) вместо нашего одношагового — множитель по поколениям в M_PS = 10^13.57
T = {9: (0.87e-5, 1.75e-4, 0.845e-2, 2.8520e-6, 6.0082e-4, 1.0206e-2), 12: (0.76e-5, 1.52e-4, 0.720e-2, 2.7996e-6, 5.8977e-4, 1.0017e-2), 16: (0.65e-5, 1.31e-4, 0.607e-2, 2.6952e-6, 5.6779e-4, 0.9644e-2)}
xa = np.array([-0.059, 0.523, -0.965]); cry = np.abs(1 + 1.5 * xa) / np.abs(1 - 0.5 * xa); R = {k: np.array([v[5] / v[2], v[4] / v[1], v[3] / v[0]]) for k, v in T.items()}
for k in (12, 16):
    m = masses(10 ** k); print('точный бег при 10^%d: τ/b, μ/s, e/d = %s (наш одношаговый %s)' % (k, np.round(R[k], 3), np.round([m['τ'] / m['b'], m['μ'] / m['s'], m['e'] / m['d']], 3)))
for lm in (13.07, 13.57, 14.07):
    w = (lm - 12) / 4; r = np.exp((1 - w) * np.log(R[12]) + w * np.log(R[16])); f = r / cry
    print('M_PS = 10^%.2f: нужный множитель лептонов по поколениям τ, μ, e = %.3f, %.3f, %.3f (среднее %.3f)' % (lm, *f, np.exp(np.mean(np.log(f)))))
    if lm == 13.57:
        fh = np.sqrt(f[0] * f[1]); q = r[2] / fh; xe = -(1 + q) / (1.5 - 0.5 * q)
        print('   тяжёлые два поколения сходятся на одном множителе %.3f (разница %.1f %%); электрону с ним нужен обод x₃ = %.3f вместо −0.965' % (fh, 100 * abs(f[0] / f[1] - 1), xe))
        print('   кандидаты: 3/2 → %+.1f %%, τ = 1.618 → %+.1f %%, 5/3 → %+.1f %%, √3 → %+.1f %%  (масштаб ±0.5 декады даёт ±1.7 %%)' % tuple(100 * (c / fh - 1) for c in (1.5, (1 + 5 ** .5) / 2, 5 / 3, 3 ** .5)))
print('точный бег: готово')
# §309: проверка «лептон на соседней копии» (множитель = τ) через нейтрино: масштаб M_PS, где f(τ, μ) = τ, против качелей (майорановская связь 1; дираковская ν₃ = 0.91·m_t, с f и без)
def fh(lm):
    w = (lm - 12) / 4; f = np.exp((1 - w) * np.log(R[12]) + w * np.log(R[16])) / cry; return np.sqrt(f[0] * f[1])
ls = np.arange(12.0, 15.51, 0.01); fs = np.array([fh(l) for l in ls]); lt = ls[np.argmin(abs(fs - (1 + 5 ** .5) / 2))]
mnu = lambda l, ff: (ff * 0.91 * masses(10 ** l)['t']) ** 2 / 10 ** l * 1e9
print('f = τ при M_PS = 10^%.2f: там m_ν₃ = %.1f эВ (без f на ν) / %.1f эВ (с f) — опыт 0.05 эВ' % (lt, mnu(lt, 1), mnu(lt, fh(lt))))
for nm, use in (('без f на ν', False), ('с f на ν', True)):
    l0 = brentq(lambda l: np.log(mnu(l, fh(l) if use else 1) / 0.05), 12, 15.5); print('   качели 0.05 эВ (%s): M_PS = 10^%.2f, там f = %.3f' % (nm, l0, fh(l0)))
print('копия: готово')
# §310: кандидаты множителя лептонов против качелей: при f = c — где M_PS (τ и μ хотят c), и какая майорановская связь y_M нужна для m_ν₃ = 0.05 эВ, если тот же множитель у ν
# (§310: множитель — длина поворота в тонких плоскостях: лептон и ν перебрасывают 3 цветовых бита, кварки — 1 ⇒ √3; верх и низ — одинаково)
for nm, c in (('3/2', 1.5), ('τ', (1 + 5 ** .5) / 2), ('5/3', 5 / 3), ('√3', 3 ** .5)):
    i = np.argmin(abs(fs - c)); l = ls[i]
    if abs(fs[i] - c) > 0.005: print('   %-3s: τ/μ не дают такого множителя в 10¹²–10^15.5' % nm); continue
    mD = c * 0.91 * masses(10 ** l)['t']; yM = mD ** 2 / 0.05e-9 / 10 ** l
    print('   f = %-3s (%.3f): M_PS = 10^%.2f; майорановская связь для 0.05 эВ y_M = %.2f%s' % (nm, c, l, yM, '' if yM <= 1.5 else ' ✗ (больше единицы)'))
print('кандидаты: готово')
# §311: проверка §310 — сколько цветовых битов перебрасывает поворот, если цвет сохранён (цвет j ↔ антицвет j; 16 SO(10): чётное число единиц; тройка — одна 1, антитройка — один 0)
def kind(c): n_ = c.count('1'); return 'L' if n_ in (0, 3) else (('c', c.index('1')) if n_ == 1 else ('a', c.index('0')))
for nm, a, b in (('низ (таблица §295)', '100', '110'), ('низ (цвет 1 ↔ антицвет 1)', '100', '011'), ('электрон', '111', '000')):
    ka, kb = kind(a), kind(b); ok = ka == kb == 'L' or (ka != 'L' and kb != 'L' and ka[1] == kb[1])
    print('   %-26s %s → %s: цвет сохранён — %s, цветовых битов %d' % (nm, a, b, 'да' if ok else 'нет', sum(x != y for x, y in zip(a, b))))
print('биты поворота: готово')
# §314: угол поворота с битами — какие плоскости переворачивает поворот (цвет сохранён: цвет j ↔ антицвет j). Окно симметрично к отражению каждой плоскости ⇒ счёт продолжений
# «повернуть : прямо» зависит только от набора переворачиваемых плоскостей, не от значений битов. И: цветные поля ниже M_PS (Δb₃ с 1 ТэВ) — в какую сторону сдвигают лептон/кварк
for nm, a, b in (('верх', '100|10', '011|00'), ('низ', '100|01', '011|11'), ('электрон', '111|01', '000|11'), ('ν', '000|00', '111|10')):
    print('   %-8s %s → %s: переворачиваются плоскости %s' % (nm, a, b, sorted(i for i, (x, y) in enumerate(zip(a.replace('|', ''), b.replace('|', ''))) if x != y)))
rhs0, y0g = g['rhs'], g['y0']
def runb(mu, db3, mx=1e3):
    def rr(t, y):
        r = rhs0(t, y)
        if t > np.log(mx / MZ): r[2] += db3 * y[2] ** 3 / (16 * np.pi ** 2)
        return r
    y = solve_ivp(rr, (0, np.log(mu / MZ)), y0g, rtol=1e-10, atol=1e-14).y[:, -1]; m = dict(zip(g['U'] + g['D'] + g['E'], y[3:]))
    return np.array([m['τ'] / m['b'], m['μ'] / m['s'], m['e'] / m['d']])
r0 = runb(10 ** 13.57, 0)
print('   цветные поля ниже M_PS: ' + '; '.join('Δb₃ = %+d — лептон/кварк ×%.3f' % (db, np.exp(np.mean(np.log(runb(10 ** 13.57, db) / r0)))) for db in (-2, 2, 4)))
print('угол и цвет: готово')
