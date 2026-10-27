"""Д1.1 (журнал `track31-doc` §183): нити в модели 1 + 6 — есть ли у событий «осевые» преемники в порядке.
События (t, y): t ∈ Z[τ] (0 ≤ t ≤ TMAX), y — метки самодуального куба, окно t′² + |y′|² < R². Порядок: A ≺ B ⟺ Δt² > |Δy|².
Для каждого события среза t = 0 и каждого из 12 направлений ±a: преемники B ≻ A, у которых Δy направлен вдоль ±a (строго по оси или с поперечной частью ≤ κ·|Δy_a|);
наименьшее собственное время τ = √(Δt² − |Δy|²) среди них — «шаг нити». Печать: доля событий, у которых осевой преемник есть; распределение (Δt, Δy_a, τ); скорость |Δy|/Δt;
сравнение направлений (все шесть осей должны быть равноправны). Затем — паросочетание (жадно по τ): у скольких событий слоя есть ровно один вход по направлению (условие нити, как в 1+1)."""
import os, sys, math, time, numpy as np
from collections import Counter
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2; R = r_of_rho(0.24)
TMAX = float(os.environ.get('TMAX', '4.3')); KAP = float(os.environ.get('KAP', '0'))
times = sorted(set((round(a + b * TAU, 10), round(a + b * TAU_, 10)) for a in range(-8, 10) for b in range(-8, 10) if -1e-9 < a + b * TAU <= TMAX + 1e-9 and abs(a + b * TAU_) < R))
evT = []; evY = []
for t, tp in times:
    _, c_, cp_, I_, w_ = thin_set_r(math.sqrt(R * R - tp * tp)); evT.append(np.full(len(I_), t)); evY.append(c_[I_])
evT = np.concatenate(evT); evY = np.concatenate(evY)
print('времена (t, t′, меток): %s; событий %d' % (' '.join('(%.3f, %+.3f, %d)' % (t, tp, (np.abs(evT - t) < 1e-9).sum()) for t, tp in times), len(evT)), flush=True)
src = np.where(np.abs(evT) < 1e-9)[0]
res = {}
for a in range(6):
    for sg in (1, -1):
        found = 0; steps = Counter(); taus = []; vel = []
        for i in src:
            dt = evT - evT[i]; dy = evY - evY[i]; d2 = (dy ** 2).sum(1)
            along = sg * dy[:, a]; perp = np.sqrt(np.maximum(d2 - dy[:, a] ** 2, 0))
            m = (dt > 1e-9) & (dt ** 2 - d2 > 1e-9) & (along > 1e-9) & (perp <= KAP * along + 1e-9)
            if not m.any(): continue
            js = np.where(m)[0]; tau = np.sqrt(dt[js] ** 2 - d2[js]); k = js[np.argmin(tau)]
            found += 1; steps[(round(dt[k], 3), round(along[k], 3))] += 1; taus.append(tau.min()); vel.append(math.sqrt(d2[k]) / dt[k])
        res[(a, sg)] = (found, steps, np.array(taus), np.array(vel))
        print('ось %d%s: осевой преемник есть у %d из %d (%.3f); τ шага: %.3f ± %.3f; скорость %.3f ± %.3f; шаги (Δt, Δy_a): %s'
              % (a, '+' if sg > 0 else '−', found, len(src), found / len(src), np.mean(taus) if taus else 0, np.std(taus) if taus else 0, np.mean(vel) if vel else 0, np.std(vel) if vel else 0,
                 ', '.join('(%.3f, %.3f)×%d' % (k[0], k[1], v) for k, v in steps.most_common(4))), flush=True)
print('нити Д1.1: готово   %.0f с' % (time.time() - T0))
