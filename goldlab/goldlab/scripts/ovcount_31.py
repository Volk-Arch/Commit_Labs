"""Д1-тонкий: сколько свободных чисел у кинетики, выведенной из порядка (журнал `track31-doc` §182). Модель 1 + 6 (как `ovlink_31`): срез t = 0 (5917 меток) и слои t > 0.
Для двух событий одного среза порядок видит только числа событий в их общем будущем по слоям, CF_t (общее прошлое — то же по симметрии t → −t окна и конуса). Самый общий оператор
«из порядка» на срезе — функция этих чисел ⇒ свободных коэффициентов = число различных наборов (CF_t) среди близких пар. Плюс проверка: различает ли порядок направления смещения
(вдоль оси / по диагонали; внутри плоскости (01)(23)(45) / поперёк) — окно и порядок симметричны ко всем перестановкам шести осей, значит, плоскостей порядок не видит (проверка числом)."""
import os, sys, math, time, numpy as np
from collections import defaultdict, Counter
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2; R = r_of_rho(0.24)
_, c, cp, I0, w0 = thin_set_r(R); Y0 = c[I0]; n0 = len(Y0)
TL = float(os.environ.get('TL', '2.7')); DMAX = float(os.environ.get('DMAX', '1.3'))
times = sorted(set((round(a + b * TAU, 10), round(a + b * TAU_, 10)) for a in range(-6, 8) for b in range(-6, 8) if 1e-9 < a + b * TAU <= TL + 1e-9 and abs(a + b * TAU_) < R))
CF = []
for t, tp in times:
    _, c_, cp_, I_, w_ = thin_set_r(math.sqrt(R * R - tp * tp)); Yl = c_[I_]
    M = np.zeros((len(Yl), n0), np.float32)
    for s in range(0, len(Yl), 500):
        d2 = ((Yl[s:s+500, None, :] - Y0[None, :, :]) ** 2).sum(2); M[s:s+500] = (t * t - d2 > 1e-9)
    CF.append(np.rint(M.T @ M).astype(np.int32)); print('слой t = %.3f (t′ = %.3f): меток %d   %.0f с' % (t, tp, len(Yl), time.time() - T0), flush=True)
# близкие пары среза
pairs = []
for i in range(n0):
    d2 = ((Y0 - Y0[i]) ** 2).sum(1); js = np.where((d2 > 1e-9) & (d2 <= DMAX ** 2 + 1e-9) & (np.arange(n0) > i))[0]
    for j in js: pairs.append((i, j))
pairs = np.array(pairs); print('близких пар (|Δy| ≤ %.2f): %d   %.0f с' % (DMAX, len(pairs), time.time() - T0), flush=True)
inv = np.stack([C[pairs[:, 0], pairs[:, 1]] for C in CF], 1)
dy = Y0[pairs[:, 1]] - Y0[pairs[:, 0]]; ady = np.sqrt((dy ** 2).sum(1)); nax = (np.abs(dy) > 1e-9).sum(1)
pl = [tuple(sorted(set(int(a) // 2 for a in np.where(np.abs(v) > 1e-9)[0]))) for v in dy]
inplane = np.array([len(p_) == 1 for p_ in pl]); onaxis = nax == 1
classes = defaultdict(list)
for q, row in enumerate(map(tuple, inv)): classes[row].append(q)
print('различных наборов (CF по слоям) среди близких пар: %d — столько свободных чисел у самой общей кинетики «из порядка» на этих расстояниях' % len(classes), flush=True)
geo = Counter((round(a, 4), k) for a, k in zip(ady, nax))
print('для сравнения: различных (|Δy|, число осей) — %d' % len(geo), flush=True)
# различает ли порядок направления: для одинаковой длины |Δy| — разные ли наборы у «по оси» и «по диагонали», «в плоскости» и «поперёк»
for L_ in sorted(set(np.round(ady, 4)))[:12]:
    m = np.abs(ady - L_) < 1e-4
    a1 = set(map(tuple, inv[m & onaxis])); a2 = set(map(tuple, inv[m & ~onaxis]))
    b1 = set(map(tuple, inv[m & inplane & (nax == 2)])); b2 = set(map(tuple, inv[m & ~inplane & (nax == 2)]))
    print('  |Δy| = %.4f: пар %6d; наборов — по оси %d / не по оси %d (общих %d); две оси в одной плоскости %d / в разных %d (общих %d)'
          % (L_, m.sum(), len(a1), len(a2), len(a1 & a2), len(b1), len(b2), len(b1 & b2)), flush=True)
# средняя зависимость CF от длины (на слое 1.618): насколько порядок «видит» расстояние
k = [i for i, (t, tp) in enumerate(times) if abs(t - TAU) < 1e-6]
if k:
    k = k[0]; print('  CF на слое t = τ против |Δy| (среднее ± разброс): %s' % '; '.join('%.3f: %.1f ± %.1f' % (L_, inv[np.abs(ady - L_) < 1e-4, k].mean(), inv[np.abs(ady - L_) < 1e-4, k].std()) for L_ in sorted(set(np.round(ady, 4)))[:10]), flush=True)
print('подсчёт: готово   %.0f с' % (time.time() - T0))
