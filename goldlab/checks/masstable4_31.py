"""Связанные подгонки при знаке Галуа (ободы +,−,+): низ и лептоны без параметров формы (b_d = −a_d, коэффициент 1), 10-часть по правилу «раздельно».
Верх: (а) a_u свободен, b_u = b_d·a_u/a_d (та же 15-часть); (б) a_u и b_u свободны; (в) верх с другой лестницей 10-части: «шар», «только тонкое», «только толстое», тонкое·τ^(−pk).
Печать: ошибки по сортам, модель/опыт, нужные множители верх/низ по поколениям. Запуск из goldlab: PYTHONUTF8=1 python checks/masstable4_31.py [MASSES=GUT|MZ]"""
import os, sys, time, numpy as np, scipy.optimize as opt
_H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'masstable2_31.py'), encoding='utf-8').read(); src = src[:src.index("for rule in ('раздельно', 'шар'):")]
g = {'__file__': os.path.join(_H, 'masstable2_31.py'), '__name__': 'mt'}; exec(compile(src, 'masstable2_31.py', 'exec'), g)
ys, ladder, EXP, THIN2, t0, S, ds, PROF, W_S, R2, rk2, TAU = g['ys'], g['ladder'], g['EXP'], g['THIN2'], g['t0'], g['S'], g['ds'], g['PROF'], g['W_S'], g['R2'], g['rk2'], g['TAU']
SH = [3.0, 1.146, 0.382]; f10 = np.ones(len(ys)); fsh = [(np.abs(np.round(ys, 3) - s) < 1e-6).astype(float) for s in SH]; thin2 = THIN2['все (13 меток)']
A10 = ladder(f10, 'раздельно', thin2); C = np.array([ladder(f, 'раздельно', thin2) for f in fsh]) / A10[0]; A10n = A10 / A10[0]; A15 = (np.array([1, -1, 1.])[:, None] * C).sum(0)
def thin_only():
    A = np.zeros(3)
    for k in range(3):
        thin = (ys < rk2[k]) if k < 2 else thin2; A[k] = np.sum(S[:, None] * ds * PROF[W_S] * thin[None, :]) / (R2 ** 2 / 2)
    return A / A[0]
A10b = ladder(f10, 'шар', thin2); A10b /= A10b[0]; A10t = thin_only(); A10k = np.array([TAU ** (-4 * k) for k in range(3)])
md = A10n + 0.5 * A15; ml = A10n - 1.5 * A15          # b = −a; A15 — абсолютный вклад в единицах A10[0] (не доля окна)
def err(model, exp_): return np.exp(np.sqrt(np.mean((np.log(np.abs(model)) - np.log(exp_)) ** 2)))
kd = np.exp(np.mean(np.log(np.r_[EXP['d'], EXP['l']] / np.abs(np.r_[md, ml]))))   # общий κ низа+лептонов (лог-среднее)
print('массы: %s. Низ+лептоны без параметров формы (b = −a, Галуа): κ_d = %.0f; модель/опыт низ %s, лептон %s; ошибка низ+лептоны ×%.2f' % (
    os.environ.get('MASSES', 'GUT'), kd, ' '.join('%.2f' % v for v in kd * md / EXP['d']), ' '.join('%.2f' % v for v in kd * np.abs(ml) / EXP['l']), err(kd * np.r_[md, ml], np.r_[EXP['d'], EXP['l']])))
need = EXP['u'] / (kd * md); print('нужный верх/низ по 10-части (m_u / (κ_d·низ)): %s; относительно первого поколения: %s' % (' '.join('%.2f' % v for v in need), ' '.join('%.1f' % v for v in need / need[2])))
for nm, L in (('раздельно', A10n), ('шар', A10b), ('только тонкое', A10t), ('только толстое τ^(−4k)', A10k), ('тонкое·τ^(−2k)', A10t * TAU ** (-2 * np.arange(3))), ('тонкое·τ^(−6k)', A10t * TAU ** (-6 * np.arange(3))), ('тонкое·τ^(−7k)', A10t * TAU ** (-7 * np.arange(3)))):
    x15 = A15 if nm == 'раздельно' else A15 * 0
    for tag, (fix_b) in (('b_u = −a_u', True), ('b_u = 0', False)):
        mu = L + 0.5 * x15 if fix_b else L
        ku = np.exp(np.mean(np.log(EXP['u'] / np.abs(mu)))); print('  верх по «%s», %s: лестница %s (×%.0f, ×%.0f); модель/опыт верх %s; ошибка ×%.2f; κ_u/κ_d = %.1f' % (
            nm, tag, ' : '.join('%.3e' % v for v in np.abs(mu) / abs(mu[0])), abs(mu[0] / mu[1]), abs(mu[1] / mu[2]), ' '.join('%.2f' % v for v in ku * np.abs(mu) / EXP['u']), err(ku * mu, EXP['u']), ku / kd))
        if not fix_b: break
    if nm != 'раздельно': continue
print('лестницы опыта: верх ×%.0f, ×%.0f; низ ×%.0f, ×%.0f; лептоны ×%.0f, ×%.0f' % (EXP['u'][0] / EXP['u'][1], EXP['u'][1] / EXP['u'][2], EXP['d'][0] / EXP['d'][1], EXP['d'][1] / EXP['d'][2], EXP['l'][0] / EXP['l'][1], EXP['l'][1] / EXP['l'][2]))
print('лестницы модели: 10 раздельно %s; шар %s; только тонкое %s; низ (b=−a) ×%.0f, ×%.0f; лептоны ×%.0f, ×%.0f' % (
    '×%.0f, ×%.0f' % (1 / A10n[1], A10n[1] / A10n[2]), '×%.0f, ×%.0f' % (1 / A10b[1], A10b[1] / A10b[2]), '×%.1f, ×%.1f' % (1 / A10t[1], A10t[1] / A10t[2]), md[0] / md[1], md[1] / md[2], abs(ml[0] / ml[1]), abs(ml[1] / ml[2])))
print('готово, %.0f с' % (time.time() - t0), flush=True)
