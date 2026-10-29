"""Окно первого поколения: нормальное ли оно? Лестницы первого порядка (как masstable31, кэш профилей work/worlds_prof.npz) при трёх вариантах тонкого окна глубины 2:
«все» — 13 меток (центр + 12 на оболочке τ⁻² = 0.382), «центр» — только метка 0, «обод» — только 12 меток без центра; толстое условие глубины 2 без изменений.
Правила: «раздельно» (s < r_k², y в тонком окне) и «шар» (s + y < r_k², y в тонком окне). Части: 10 ровная, 15 на ободах подкристаллов (3.000, 1.146, 0.382).
Подгонка четырёх вакуумных средних к девяти массам (как masstable31; массы на масштабе объединения или M_Z по MASSES), знаки свободны и a, b ≥ 0.
Печать: лестницы A10, A15 и доля 15/10 по глубинам; для каждой подгонки — ошибка, модель/опыт по девяти массам, u/d и e/d по поколениям, сокращения.
Запуск из goldlab: PYTHONUTF8=1 python checks/masstable2_31.py   [MASSES=GUT|MZ]"""
import os, sys, time, numpy as np, scipy.optimize as opt
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, edges, R2, TAU, sh = g['n'], g['d'], g['y2'], g['edges'], g['R2'], g['TAU'], g['sh']
ys, cnt = np.unique(np.round(y2, 9), return_counts=True); NW = len(sh); rk2 = [R2 * TAU ** (-2 * k) for k in range(3)]
Z_ = np.load(os.path.join(_H, '..', 'work', 'worlds_prof.npz')); PROF = Z_['prof']; assert np.allclose(Z_['ys'], ys)
def world_of(s): return min(int(np.searchsorted(np.array(edges[1:]), R2 - s, side='left')), NW - 1)
S = np.linspace(0, R2, 20001)[:-1] + R2 / 40000; ds = R2 / 20000; W_S = np.array([world_of(s) for s in S])
f10 = np.ones(len(ys)); f15 = np.isin(np.round(ys, 3), [3.0, 1.146, 0.382]).astype(float)
THIN2 = {'все (13 меток)': ys < rk2[2], 'центр': ys < 0.1, 'обод (12 меток)': (ys > 0.1) & (ys < rk2[2])}
def ladder(f, rule, thin2):
    A = np.zeros(3)
    for k in range(3):
        thin = (ys < rk2[k]) if k < 2 else thin2
        deep = ((S[:, None] + ys[None, :]) < rk2[k]) if rule == 'шар' else (S[:, None] < rk2[k])
        deep = deep & thin[None, :]; A[k] = np.sum(S[:, None] * ds * PROF[W_S] * f[None, :] * deep) / (R2 ** 2 / 2)
    return A
EXP = {'u': [85000, 300, 0.6], 'd': [1000, 20, 1.0], 'l': [1600, 95, 0.46]} if os.environ.get('MASSES', 'GUT') == 'GUT' else {'u': [170000, 620, 1.3], 'd': [2860, 55, 2.7], 'l': [1750, 103, 0.49]}
print('массы опыта: %s; u/d по поколениям %s, e/d %s' % (os.environ.get('MASSES', 'GUT'), ' '.join('%.2f' % (u / d_) for u, d_ in zip(EXP['u'], EXP['d'])), ' '.join('%.2f' % (l / d_) for l, d_ in zip(EXP['l'], EXP['d']))))
def masses(x, A10, A15):
    au, bu, ad, bd = x; return {'u': au * A10 - 0.5 * bu * A15, 'd': ad * A10 - 0.5 * bd * A15, 'l': ad * A10 + 1.5 * bd * A15}
def loss(x, A10, A15, pos):
    if pos: x = np.abs(x)
    M = masses(x, A10, A15); return sum(((np.log(np.maximum(np.abs(M[s]), 1e-30)) - np.log(EXP[s])) ** 2).sum() for s in 'udl')
def cancel(x, A10, A15):
    au, bu, ad, bd = x; out = []
    for k in range(3):
        for a_, c_, b_ in ((au, -0.5, bu), (ad, -0.5, bd), (ad, 1.5, bd)): t1, t2 = a_ * A10[k], c_ * b_ * A15[k]; out.append((abs(t1) + abs(t2)) / max(abs(t1 + t2), 1e-30))
    return max(out)
for rule in ('раздельно', 'шар'):
    for nm2, thin2 in THIN2.items():
        A10 = ladder(f10, rule, thin2); A15 = ladder(f15, rule, thin2); A10n, A15n = A10 / A10[0], A15 / A10[0]
        print('\n[%s | глубина 2: %s] A10 = 1 : %.3e : %.3e (×%.0f, ×%.0f); A15 = %.3f : %.3e : %.3e; доля 15/10 по глубинам %s' % (
            rule, nm2, A10n[1], A10n[2], 1 / A10n[1], A10n[1] / max(A10n[2], 1e-300), A15n[0], A15n[1], A15n[2], ' '.join('%.2f' % (a / b) if b > 0 else '∞' for a, b in zip(A15n, A10n))), flush=True)
        for pos, tag in ((False, 'знаки свободны'), (True, 'a, b ≥ 0')):
            best = None
            for trial in range(40):
                x0 = np.random.default_rng(trial).normal(size=4) * np.array([1e5, 1e5, 3e3, 3e3]); r_ = opt.minimize(loss, x0, args=(A10n, A15n, pos), method='Nelder-Mead', options={'maxiter': 20000, 'xatol': 1e-8, 'fatol': 1e-12})
                if best is None or r_.fun < best.fun: best = r_
            x = np.abs(best.x) if pos else best.x; M = masses(x, A10n, A15n); rat = {s: [abs(v) / e_ for v, e_ in zip(M[s], EXP[s])] for s in 'udl'}
            print('  %-16s ошибка ×%.2f; модель/опыт: верх %s; низ %s; лептон %s; u/d %s; e/d %s; b/a: верх %.2f низ %.2f; сокращения ×%.1f' % (
                tag + ':', np.exp(np.sqrt(best.fun / 9)), ' '.join('%.2f' % v for v in rat['u']), ' '.join('%.2f' % v for v in rat['d']), ' '.join('%.2f' % v for v in rat['l']),
                ' '.join('%.2f' % (abs(M['u'][k]) / abs(M['d'][k])) for k in range(3)), ' '.join('%.2f' % (abs(M['l'][k]) / abs(M['d'][k])) for k in range(3)), x[1] / x[0], x[3] / x[2], cancel(x, A10n, A15n)), flush=True)
print('готово, %.0f с' % (time.time() - t0), flush=True)
