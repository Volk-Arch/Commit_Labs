"""Знак Галуа у 15-части: ободы подкристаллов входят в 15-часть со знаком, чередующимся с шагом инфляции (τ′ = −1/τ ⇒ тень обода k перевёрнута относительно обода k−1):
f15 = +1 на 3.000, −1 на 1.146, +1 на 0.382 (общий знак в b). Машина — masstable2_31 (кэш профилей, правила «раздельно» и «шар», 10 ровная).
Печать: вклад каждого обода в A15 каждого окна; лестницы A10, A15±; безпараметрный прогноз лептон/низ при b = ±a (коэффициент 1); подгонки четырёх средних к девяти массам
(знаки свободны) со знакопеременной и с однознаковой 15-частью; нужные верх/низ по 10-части. Запуск из goldlab: PYTHONUTF8=1 python checks/masstable3_31.py   [MASSES=GUT|MZ]"""
import os, sys, time, numpy as np, scipy.optimize as opt
_H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'masstable2_31.py'), encoding='utf-8').read(); src = src[:src.index("for rule in ('раздельно', 'шар'):")]
g = {'__file__': os.path.join(_H, 'masstable2_31.py'), '__name__': 'mt'}; exec(compile(src, 'masstable2_31.py', 'exec'), g)
ys, ladder, masses, loss, cancel, EXP, THIN2, t0 = g['ys'], g['ladder'], g['masses'], g['loss'], g['cancel'], g['EXP'], g['THIN2'], g['t0']
SH = [3.0, 1.146, 0.382]; f10 = np.ones(len(ys)); fsh = [(np.abs(np.round(ys, 3) - s) < 1e-6).astype(float) for s in SH]
thin2 = THIN2['все (13 меток)']
def fit(A10, A15, tag):
    best = None
    for trial in range(60):
        x0 = np.random.default_rng(trial).normal(size=4) * np.array([1e5, 1e5, 3e3, 3e3]); r_ = opt.minimize(loss, x0, args=(A10, A15, False), method='Nelder-Mead', options={'maxiter': 20000, 'xatol': 1e-8, 'fatol': 1e-12})
        if best is None or r_.fun < best.fun: best = r_
    x = best.x; M = masses(x, A10, A15); rat = {s: [abs(v) / e_ for v, e_ in zip(M[s], EXP[s])] for s in 'udl'}
    print('  %-22s ошибка ×%.2f; модель/опыт: верх %s; низ %s; лептон %s; u/d %s; e/d %s; b/a: верх %+.2f низ %+.2f; сокращения ×%.1f' % (
        tag + ':', np.exp(np.sqrt(best.fun / 9)), ' '.join('%.2f' % v for v in rat['u']), ' '.join('%.2f' % v for v in rat['d']), ' '.join('%.2f' % v for v in rat['l']),
        ' '.join('%.2f' % (abs(M['u'][k]) / abs(M['d'][k])) for k in range(3)), ' '.join('%.2f' % (abs(M['l'][k]) / abs(M['d'][k])) for k in range(3)), x[1] / x[0], x[3] / x[2], cancel(x, A10, A15)), flush=True)
    return x
for rule in ('раздельно', 'шар'):
    A10 = ladder(f10, rule, thin2); C = np.array([ladder(f, rule, thin2) for f in fsh]) / A10[0]; A10n = A10 / A10[0]
    print('\n[%s] A10 = 1 : %.3e : %.3e (×%.0f, ×%.0f)' % (rule, A10n[1], A10n[2], 1 / A10n[1], A10n[1] / A10n[2]))
    for j, s in enumerate(SH): print('   обод %.3f: вклад в A15 окон k=0,1,2 (в долях A10 окна): %s' % (s, '  '.join('%.4f' % (C[j, k] / A10n[k]) for k in range(3))))
    for sgn, nm in ((np.array([1, 1, 1.]), 'один знак'), (np.array([1, -1, 1.]), 'знак Галуа (+,−,+)')):
        A15 = (sgn[:, None] * C).sum(0); x = A15 / A10n
        print(' 15-часть %s: A15/A10 по окнам = %s' % (nm, '  '.join('%+.3f' % v for v in x)))
        for b in (+1, -1):
            ml = 1 + 1.5 * b * x; md = 1 - 0.5 * b * x
            print('   b = %+d·a: лептон/низ по поколениям %s   (опыт %s: %s; Дж.—Я.: 1, 3, 1/3)' % (b, '  '.join('%.3f' % abs(v) for v in ml / md), os.environ.get('MASSES', 'GUT'), '  '.join('%.2f' % (l / d_) for l, d_ in zip(EXP['l'], EXP['d']))))
            print('      лестница низа a·A10·(1 − b·x/2): ×%.1f, ×%.1f (опыт ×%.1f, ×%.1f); лептонов: ×%.1f, ×%.1f (опыт ×%.1f, ×%.1f)' % (
                (A10n[0] * md[0]) / (A10n[1] * md[1]), (A10n[1] * md[1]) / (A10n[2] * abs(md[2])), EXP['d'][0] / EXP['d'][1], EXP['d'][1] / EXP['d'][2],
                (A10n[0] * abs(ml[0])) / (A10n[1] * abs(ml[1])), (A10n[1] * abs(ml[1])) / (A10n[2] * abs(ml[2])), EXP['l'][0] / EXP['l'][1], EXP['l'][1] / EXP['l'][2]))
        xf = fit(A10n, A15, 'подгонка, ' + nm)
    # что нужно верху: при той же 10-части и той же 15-части (b_u = b_d) u/d = a_u/a_d по поколениям
    print(' опыт: u/d по поколениям %s; разложение опыта на 10 и 15 (лептон = a + 3b/2, низ = a − b/2): a_d = %s (×%.1f, ×%.1f); b_d/a_d = %s' % (
        ' '.join('%.2f' % (u / d_) for u, d_ in zip(EXP['u'], EXP['d'])), ' '.join('%.1f' % ((3 * d_ + l) / 4) for d_, l in zip(EXP['d'], EXP['l'])),
        ((3 * EXP['d'][0] + EXP['l'][0]) / (3 * EXP['d'][1] + EXP['l'][1])), ((3 * EXP['d'][1] + EXP['l'][1]) / (3 * EXP['d'][2] + EXP['l'][2])), ' '.join('%+.3f' % ((l - d_) / 2 / ((3 * d_ + l) / 4)) for d_, l in zip(EXP['d'], EXP['l']))))
print('готово, %.0f с' % (time.time() - t0), flush=True)
