"""Сверка оценки первого порядка с ветвью 1 + 6 другой сессии (§256, §262) и лестница раздельного правила в 1 + 6.
Модель 1 + 6: толстая прямая, тень x′ равномерна на [−R, R]; мир события w(x′) — метки с |y′|² < R² − x′²; состояние k = 0 = семейство мира события (кэш профилей work/worlds_prof.npz).
Правила глубины k (единичный вес): «шар» — x′² + y < r_k²; «раздельно» — x′² < r_k² и y < r_k²; «только толстое» — x′² < r_k²; «только тонкое» — y < r_k².
A_k = ⟨Σ_y P_{w(x′)}(y)·1[правило]⟩_{x′}. Ветвь другой сессии (§256, единичный вес, 1 + 6): шар 1 : 4.4e-2 : 4.4e-4 : 2.5e-5; только тонкое 1 : 0.71 : 0.63 : 0.48; §262 только толстое 1 : 0.73 : 0.54 : 0.37.
Запуск из goldlab: PYTHONUTF8=1 python checks/ladder16_31.py"""
import os, numpy as np
_H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
y2, edges, R2, TAU, sh = g['y2'], g['edges'], g['R2'], g['TAU'], g['sh']; R0 = np.sqrt(R2)
ys, cnt = np.unique(np.round(y2, 9), return_counts=True); NW = len(sh); rk2 = [R2 * TAU ** (-2 * k) for k in range(4)]
Z_ = np.load(os.path.join(_H, '..', 'work', 'worlds_prof.npz')); PROF = Z_['prof']
def world_of(s): return min(int(np.searchsorted(np.array(edges[1:]), R2 - s, side='left')), NW - 1)
X = np.linspace(-R0, R0, 8001); S = X ** 2; W = np.array([world_of(s) for s in S])
RULES = {'шар (10D-точка)': lambda s, y, r: (s[:, None] + y[None, :]) < r, 'раздельно': lambda s, y, r: (s[:, None] < r) & (y[None, :] < r),
         'только толстое': lambda s, y, r: (s[:, None] < r) & (y[None, :] < R2), 'только тонкое': lambda s, y, r: (s[:, None] * 0 + y[None, :]) < r}
REF = {'шар (10D-точка)': '1 : 4.4e-02 : 4.4e-04 : 2.5e-05 (§256)', 'только тонкое': '1 : 0.71 : 0.63 : 0.48 (§256)', 'только толстое': '1 : 0.73 : 0.54 : 0.37 (§262)'}
for nm, rule in RULES.items():
    A = np.array([np.mean(np.sum(PROF[W] * rule(S, ys, r), axis=1)) for r in rk2])
    print('%-18s оценка 1 : %s   ступени ×%s   ветвь другой сессии: %s' % (nm + ':', ' : '.join('%.1e' % (a / A[0]) for a in A[1:]), ', '.join('%.0f' % (A[k] / A[k + 1]) for k in range(3)), REF.get(nm, '—')))
print('для справки: τ^{-k} = %s; τ^{-7k} = %s' % (' : '.join('%.2e' % TAU ** (-k) for k in range(1, 4)), ' : '.join('%.2e' % TAU ** (-7 * k) for k in range(1, 4))))
