"""Раздельное правило глубины (журнал `track31-doc` §272; счёт другой сессии — `stops10sep_31`, проверка здесь).
Поворот на глубине k разрешён, если событие глубокое по толстой тени (|x′|² < r_k²) И метка глубокая по тонкой (|y′|² < r_k²) — два условия порознь;
против канона Ц2 (§262): вся внутренняя координата в 10D-шаре (|x′|² + |y′|² < r_k²). Кристалл тот же (шар, 18 миров), меняется только условие поворота.
Оценка первого порядка (как `ladder4_31`, §257: блоки спаривания своего семейства, правило Джонстона, тень равномерно в D-шаре) для D = 1…4 по обоим правилам;
сверка с ветвью 1 + 6 (`stops10_31`, PROF=sep) и 2 + 6 (`stops2d_31`, PROF=sep); сравнение с опытом по сортам и в среднем."""
import os, sys, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24); R2 = R0 * R0; WK = os.path.join(_D, '..', '..', 'work')
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1); sh = sorted(set(np.round(y2, 9))); NW = len(sh)
BU = np.load(os.path.join(WK, 'ladder4_BU.npy'))
def world_of(rb2): return max([i for i in range(NW) if sh[i] < rb2], default=-1)
def ladder(D, rule, K=4, nr=4000):
    rr = (np.arange(nr) + 0.5) / nr * R0; out = []
    for k in range(K):
        rk2 = R2 * TAU ** (-2 * k); tot = 0.0
        for r in rr:
            w = world_of(R2 - r * r)
            if w < 0: continue
            if rule == 'ball': t = rk2 - r * r; ok = t > 0
            else: t = rk2; ok = r * r < rk2
            if not ok: continue
            cf = np.array([1.0 if sh[s] < t else 0.0 for s in range(w + 1)])
            if not cf.any(): continue
            tot += (r ** (D - 1)) * la.svdvals(np.tensordot(cf, BU[w, :w + 1], 1)).max()
        out.append(tot)
    out = np.array(out); return out / out[0]
fmt = lambda a: ' : '.join('%.2e' % x for x in a)
print('оценка первого порядка (своё семейство, единичный вес):')
res = {}
for D in (1, 2, 3, 4):
    for rule in ('ball', 'sep'):
        a = ladder(D, rule); res[D, rule] = a
        print('   D = %d, %-4s: %s (шаги ×%.0f, ×%.0f, ×%.0f)' % (D, 'шар' if rule == 'ball' else 'раздельно', fmt(a), a[0] / a[1], a[1] / a[2], a[2] / a[3]), flush=True)
EXP = {'верх': (172.4 / 1.273, 1.273 / 0.00216), 'низ': (4.18 / 0.0935, 0.0935 / 0.0047), 'лептоны': (1.77693 / 0.1056584, 0.1056584 / 0.000510999)}
gm = [float(np.exp(np.mean([np.log(v[i]) for v in EXP.values()]))) for i in range(2)]
print('опыт: ' + '; '.join('%s ×%.0f, ×%.0f' % (k, *v) for k, v in EXP.items()) + '; среднее (геом.) ×%.0f, ×%.0f' % tuple(gm))
for rule in ('ball', 'sep'):
    a = res[4, rule]; st = (a[0] / a[1], a[1] / a[2])
    print('4 + 6, %s: ×%.0f, ×%.0f; множители сортов к этой лестнице (опыт / модель): %s' % ('шар' if rule == 'ball' else 'раздельно', *st,
          '; '.join('%s ×%.2f, ×%.2f' % (k, v[0] / st[0], v[1] / st[1]) for k, v in EXP.items())))
print('раздельное правило: готово')
