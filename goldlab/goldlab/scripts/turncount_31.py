"""§282: угол поворота — счётом. Встаём на событие кристалла 1+1 (две строки ядра) и пересчитываем его ближайшие продолжения в будущее —
связи (j позже i, и между ними нет события). Частица, бегущая вправо по свету: продолжение «прямо» — связь вправо, «поворот» — связь влево.
Если весь вес — ½ на связь (канон 02: свет = ½ за сравнимую пару), то отношение «поворот / прямо» и есть угол.
Смотрим: сколько связей у события, как они лежат по быстроте η = atanh(Δx/Δt), растёт ли их число с размером куска (точная лоренц-симметрия ⇒ связи вдоль всего конуса)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.core import crystal, precedes, r_for_density
r = r_for_density(1.0, 2)
for T in (12, 24, 48):
    X = crystal([(0, T), (-T, T)], r); C = precedes(X)
    src = np.where((X[:, 0] < 1.5) & (np.abs(X[:, 1]) < 1.0))[0][:6]
    tot = []; rows = []
    for i in src:
        fut = np.where(C[i])[0]
        # j — связь, если нет k: i < k < j
        Cf = C[np.ix_(fut, fut)]; link = fut[~Cf.any(0)]
        d = X[link] - X[i]; eta = np.arctanh(np.clip(d[:, 1] / d[:, 0], -0.999999, 0.999999))
        tot.append(len(link)); rows.append((len(link), (eta > 0).sum(), (eta < 0).sum(), np.abs(eta).max()))
        rows[-1] = rows[-1][:4] + (np.round(np.sqrt(d[:, 0] ** 2 - d[:, 1] ** 2), 3),)
    print('кусок T = %d (событий %d): связей у события %s; вправо/влево %s; наибольшая |η| %s' % (T, len(X), [r_[0] for r_ in rows], [(r_[1], r_[2]) for r_ in rows], [round(r_[3], 2) for r_ in rows]))
i = src[0]; fut = np.where(C[i])[0]; link = fut[~C[np.ix_(fut, fut)].any(0)]; d = X[link] - X[i]
eta = np.arctanh(d[:, 1] / d[:, 0]); s2 = d[:, 0] ** 2 - d[:, 1] ** 2; o = np.argsort(eta)
print('лестница связей события (T = %d): быстрота η и собственная длина² (τ = 1.618, 2τ = 3.236)' % T)
for e, q in zip(eta[o], s2[o]): print('  η = %+.3f   длина² = %.3f' % (e, q))
print('шаг по быстроте = %.4f; вправо = влево точно; связи — копии одной золотым бустом' % np.diff(np.sort(eta)).mean())
