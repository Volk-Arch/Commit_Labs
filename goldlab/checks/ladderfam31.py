"""Лестница остановок, прочитанная СВОИМ семейством каждого поколения (к §247 ☐ «как совмещаются полюс и своё семейство» и к §254–258).
Поколение k несёт семейство мира k (5917, 245, 13) и останавливается там, где метка семейства попадает в окно глубины k: |x′|² + |y′|² < r_k² = R²τ^{−2k} (правило §254;
единичный вес Джонстона §256 или вес по глубине (r_k² − |x′|² − |y′|²)₊). Среднее по событиям = среднее по толстой тени x′, равномерной в 4-шаре радиуса R (как shift_31):
  единичный вес:  A_k = Σ_y P_k(y) · (r_k² − y)₊² / R⁴          (доля событий, где метка семейства внутри окна; при k = 0 окно = мир события ⇒ A_0 = 1 для своего семейства события)
  вес по глубине: A_k = Σ_y P_k(y) · (r_k² − y)₊³ / R⁶         (∫(r_k² − |x′|² − y)₊ d⁴x′ ∝ (r_k² − y)₊³)
P_k(y) — вес семейства мира k (все 8 нулей) на оболочке y = |y′|². Для сравнения: счёт шаром Σ_y c(y)·V(r_k² − y) (как shift_31, c(y) — число меток на оболочке) и «полюс» —
семейство всего мира читает все окна (P_0 вместо P_k). Печать: профили семейств по оболочкам; лестницы 1 : A_1/A_0 : A_2/A_0 и шаги; опыт (верх ×136, ×588; низ ×45, ×20; лептоны ×17, ×207).
Запуск из goldlab: PYTHONUTF8=1 python checks/ladderfam31.py"""
import os, sys, time, numpy as np, scipy.linalg as la
t0 = time.time()
_H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, edges, R2, TAU = g['n'], g['d'], g['y2'], g['edges'], g['R2'], g['TAU']
W = [17, 4, 1]; NAMES = {17: '5917', 4: '245', 1: '13'}; prof = {}; rimW = {}
ys, cnt = np.unique(np.round(y2, 9), return_counts=True)
for wi in W:
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; Zw, gap = g['zeros_world'](ls); Zw = np.asarray(Zw, dtype=complex)
    p = (np.abs(Zw) ** 2).reshape(n, d, -1).sum(axis=(1, 2)); p /= p.sum(); prof[wi] = p; shells = sorted(set(np.round(y2[ls], 9))); rimW[wi] = shells[-1]
    print('мир %s: %d меток, нулей %d, щель %.3f; вес семейства по оболочкам |y′|² → P: %s; %.0f с' % (NAMES[wi], len(ls), Zw.shape[1], gap, '  '.join('%.3f→%.3f' % (s, p[np.abs(y2 - s) < 1e-9].sum()) for s in shells), time.time() - t0), flush=True)
def P(wi, y): return float(prof[wi][np.abs(y2 - y) < 1e-9].sum())
rk2 = [R2 * TAU ** (-2 * k) for k in range(3)]
print('окна: r_k² = %s; оболочки внутри окна глубины 2: %s' % (' '.join('%.3f' % r for r in rk2), ' '.join('%.3f (%d меток)' % (y, c) for y, c in zip(ys, cnt) if y < rk2[2])))
RULES = (('единичный вес (Джонстон)', lambda a: np.clip(a, 0, None) ** 2), ('вес по глубине', lambda a: np.clip(a, 0, None) ** 3))
READ = (('счёт шаром (как shift_31)', lambda k, y: float(cnt[np.abs(ys - y) < 1e-9][0])), ('полюс: семейство всего мира на всех окнах', lambda k, y: P(17, y)), ('своё семейство на своём окне', lambda k, y: P(W[k], y)))
print('лестницы 1 : A_1/A_0 : A_2/A_0 (шаги ×A_0/A_1, ×A_1/A_2); опыт: верх ×136, ×588; низ ×45, ×20; лептоны ×17, ×207')
for rn, V in RULES:
    for nm, Pf in READ:
        A = [sum(Pf(k, y) * V(rk2[k] - y) for y in ys) for k in range(3)]
        if nm.startswith('своё') and rn.startswith('единичный'): A0own = A[0]; A[0] = V(R2)   # окно глубины 0 = мир события: своё семейство события внутри целиком, A_0 = 1 (в единицах V(R²))
        print('  %-26s %-44s 1 : %.2e : %.2e (шаги ×%.0f, ×%.0f)%s' % (rn + ':', nm + ':', A[1] / A[0], A[2] / A[0], A[0] / A[1], A[1] / A[2],
              ('   [с профилем 5917 на окне 0 было бы A_0 = %.3f·V(R²): 1 : %.2e : %.2e]' % (A0own / V(R2), A[1] / A0own, A[2] / A0own)) if (nm.startswith('своё') and rn.startswith('единичный')) else ''), flush=True)
# вклад оболочек в A_2 и A_1 своего семейства (единичный вес): где именно останавливается первое и второе поколение
for k, wi in ((2, 1), (1, 4)):
    parts = [(y, P(wi, y), P(wi, y) * (rk2[k] - y) ** 2 / R2 ** 2) for y in ys if y < rk2[k] and P(wi, y) > 1e-6]; tot = sum(x[2] for x in parts)
    print('  поколение %d (мир %s), единичный вес: вклад оболочек в A_%d: %s' % (3 - k, NAMES[wi], k, '  '.join('%.3f: P %.3f, доля %.2f' % (y, p_, a_ / tot) for y, p_, a_ in parts)), flush=True)
print('готово, %.0f с' % (time.time() - t0), flush=True)
