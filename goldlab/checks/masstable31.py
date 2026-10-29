"""Попытка таблицы масс из простой модели (масса = κ × вес состояния k = 0 на глубоких 10D-точках) с двумя частями поворота и четырьмя вакуумными средними.
Лестницы первого порядка A_k для профиля поворота f(y) по оболочкам тонкой тени: A_k[f] = ∫ s ds Σ_y P_{w(s)}(y) f(y) 1[глубоко_k(s, y)] / (R⁴/2), s = |x′|² (мера ∝ s ds),
w(s) — тонкий мир события (метки |y′|² < R² − s), P_w — профиль семейства мира w (все 8 нулей; кэш work/worlds_prof.npz). Правило глубины: «шар» — s + y < r_k² (10D-шар,
самоподобно, §254) или «раздельно» — s < r_k² и y < r_k² (толстое и тонкое окно порознь, B⁴ × B⁶ для поворота). Профили: 10 — ровный (f = 1); 15 — ободы подкристаллов
(оболочки 3.000, 1.146, 0.382 — где у семейств глубоких миров 0.91 и 0.98 веса, §243) и, для сравнения, 15 на классе «обод» всего окна (|y′|² ≥ 2.618, типы 4101/5100, §239).
Массы (клебш B − L: лептон +3/2, кварк −1/2 от части 15 на том же профиле, texture2_31): m_u(k) = a_u A10_k − ½ b_u A15_k, m_d(k) = a_d A10_k − ½ b_d A15_k, m_l(k) = a_d A10_k + 3/2 b_d A15_k;
четыре числа (a_u, b_u, a_d, b_d, знаки свободны) подгоняются к девяти массам (MS-bar у M_Z, МэВ: u 1.3, c 620, t 170000; d 2.7, s 55, b 2860; e 0.49, μ 103, τ 1750) по логарифмам.
Печать: лестницы A10, A15 для обоих правил; подгонка: невязка, параметры, таблица масс модель/опыт. Запуск из goldlab: PYTHONUTF8=1 python checks/masstable31.py"""
import os, sys, time, itertools, numpy as np, scipy.optimize as opt
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, edges, R2, TAU, sh = g['n'], g['d'], g['y2'], g['edges'], g['R2'], g['TAU'], g['sh']
ys, cnt = np.unique(np.round(y2, 9), return_counts=True); NW = len(sh); rk2 = [R2 * TAU ** (-2 * k) for k in range(3)]
cache = os.path.join(_H, '..', 'work', 'worlds_prof.npz')
if os.path.exists(cache):
    Z_ = np.load(cache); PROF = Z_['prof']; print('профили семейств 18 миров из кэша %s' % cache, flush=True)
else:
    PROF = np.zeros((NW, len(ys)))
    for wi in range(NW):
        lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; Zw, gap = g['zeros_world'](ls); Zw = np.asarray(Zw, dtype=complex)
        pl = (np.abs(Zw) ** 2).reshape(n, d, -1).sum(axis=(1, 2)); pl /= pl.sum(); PROF[wi] = [pl[np.abs(y2 - y) < 1e-9].sum() for y in ys]
        print('мир %2d: %4d меток, нулей %d, щель %.3f; %.0f с' % (wi, len(ls), Zw.shape[1], gap, time.time() - t0), flush=True)
    np.savez(cache, prof=PROF, ys=ys); print('кэш записан', flush=True)
def world_of(s): return min(int(np.searchsorted(np.array(edges[1:]), R2 - s, side='left')), NW - 1)
S = np.linspace(0, R2, 20001)[:-1] + R2 / 40000; ds = R2 / 20000; W_S = np.array([world_of(s) for s in S])
rimsub = np.isin(np.round(ys, 3), [3.0, 1.146, 0.382]).astype(float); rimcls = (ys >= 2.6).astype(float); uni = np.ones(len(ys))
rim2 = np.isin(np.round(ys, 3), [1.146, 0.382]).astype(float); rim243 = np.isin(np.round(ys, 3), [1.0, 1.146, 0.382]).astype(float)
PROFILES = {'10 ровный': uni, '15 ободы подкристаллов (3.000, 1.146, 0.382)': rimsub, '15 класс обод окна (≥ 2.618)': rimcls, '15 ободы без внешнего (1.146, 0.382)': rim2, '15 по §243 (1.000, 1.146, 0.382)': rim243}
if os.environ.get('MASSES', 'MZ') == 'GUT': EXP0 = {'u': [85000, 300, 0.6], 'd': [1000, 20, 1.0], 'l': [1600, 95, 0.46]}   # грубо, без SUSY: t/c ≈ 280, c/u ≈ 500; b/s ≈ 50, s/d ≈ 20; τ/μ ≈ 17, μ/e ≈ 207
else: EXP0 = {'u': [170000, 620, 1.3], 'd': [2860, 55, 2.7], 'l': [1750, 103, 0.49]}
print('массы опыта: %s' % os.environ.get('MASSES', 'MZ'))
def ladder(f, rule):
    A = np.zeros(3)
    for k in range(3):
        if rule == 'шар': deep = (S[:, None] + ys[None, :]) < rk2[k]
        else: deep = ((S[:, None] < rk2[k]) & (ys[None, :] < rk2[k]))
        A[k] = np.sum(S[:, None] * ds * PROF[W_S] * f[None, :] * deep) / (R2 ** 2 / 2)
    return A
LAD = {}
for rule in ('шар', 'раздельно'):
    for nm, f in PROFILES.items():
        A = ladder(f, rule); LAD[(rule, nm)] = A
        print('правило %-9s профиль %-44s A = %.3e : %.3e : %.3e; ступени ×%.0f, ×%.0f' % (rule + ',', nm + ':', A[0], A[1], A[2], A[0] / max(A[1], 1e-300), A[1] / max(A[2], 1e-300)), flush=True)
print('опыт (ступени 3→2, 2→1): верх ×136, ×588; низ ×45, ×20; лептоны ×17, ×207; %.0f с' % (time.time() - t0))
# подгонка четырёх вакуумных средних к девяти массам
EXP = EXP0
def masses(x, A10, A15):
    au, bu, ad, bd = x; return {'u': au * A10 - 0.5 * bu * A15, 'd': ad * A10 - 0.5 * bd * A15, 'l': ad * A10 + 1.5 * bd * A15}
def loss(x, A10, A15, pos=False):
    if pos: x = np.abs(x)
    M = masses(x, A10, A15); return sum(((np.log(np.maximum(np.abs(M[s]), 1e-30)) - np.log(EXP[s])) ** 2).sum() for s in 'udl')
def cancel(x, A10, A15):
    """максимум по девяти массам отношения Σ|слагаемых| / |сумма| (мера сокращений)"""
    au, bu, ad, bd = x; out = []
    for k in range(3):
        for a_, c_, b_ in ((au, -0.5, bu), (ad, -0.5, bd), (ad, 1.5, bd)): t1, t2 = a_ * A10[k], c_ * b_ * A15[k]; out.append((abs(t1) + abs(t2)) / max(abs(t1 + t2), 1e-30))
    return max(out)
for rule in ('шар', 'раздельно'):
    for p15 in [k_ for k_ in PROFILES if k_.startswith('15')]:
        A10, A15 = LAD[(rule, '10 ровный')], LAD[(rule, p15)]; A10n, A15n = A10 / A10[0], A15 / A10[0]
        if A15n[1] == 0 and A15n[2] == 0 and rule == 'раздельно': continue
        for pos, tag in ((False, 'знаки свободны'), (True, 'a, b ≥ 0 (без сокращений)')):
            best = None
            for trial in range(40):
                x0 = np.random.default_rng(trial).normal(size=4) * np.array([1e5, 1e5, 3e3, 3e3]); r_ = opt.minimize(loss, x0, args=(A10n, A15n, pos), method='Nelder-Mead', options={'maxiter': 20000, 'xatol': 1e-8, 'fatol': 1e-12})
                if best is None or r_.fun < best.fun: best = r_
            x = np.abs(best.x) if pos else best.x; M = masses(x, A10n, A15n)
            print('подгонка [%s | %s | %s]: невязка %.3f (среднее |ln| = %.2f ⇒ ×%.1f); a_u, b_u, a_d, b_d = %s; b/a: верх %.2f, низ %.2f; сокращения до ×%.1f' % (
                rule, p15, tag, best.fun, np.sqrt(best.fun / 9), np.exp(np.sqrt(best.fun / 9)), ' '.join('%.3g' % v for v in x), x[1] / x[0], x[3] / x[2], cancel(x, A10n, A15n)), flush=True)
            for s_, nm in (('u', 'верх  '), ('d', 'низ   '), ('l', 'лептон')): print('    %s модель %s   опыт %s   отношение %s' % (nm, ' '.join('%9.3g' % abs(v) for v in M[s_]), ' '.join('%9.3g' % v for v in EXP[s_]), ' '.join('%6.2f' % (abs(v) / e_) for v, e_ in zip(M[s_], EXP[s_]))))
# для справки: одна лестница на всех (только часть 10): лучшее общее a на сорт
for rule in ('шар', 'раздельно'):
    A10n = LAD[(rule, '10 ровный')] / LAD[(rule, '10 ровный')][0]; tot = 0
    for s_ in 'udl':
        a = np.exp(np.mean(np.log(EXP[s_]) - np.log(A10n))); tot += ((np.log(a * A10n) - np.log(EXP[s_])) ** 2).sum()
    print('только часть 10 [%s]: невязка %.3f (среднее |ln| = %.2f ⇒ ×%.1f)' % (rule, tot, np.sqrt(tot / 9), np.exp(np.sqrt(tot / 9))))
print('готово, %.0f с' % (time.time() - t0), flush=True)
