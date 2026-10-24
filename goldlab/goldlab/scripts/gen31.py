"""К7а: три поколения как копии одного состояния в золотом масштабе? Первый тест — спектр тонкого Дирака в M* (журнал `track31-doc` §131).
Гипотеза (другая ИИ): поколения — одно состояние битов в тонких координатах масштаба 1, τ, τ² (растяжение — симметрия мира). Если так, у тонкого оператора в M* кроме лёгкой группы из d мод
(одно поколение, §117, §123) должны быть ещё группы того же состава (d-кратные) с отношениями масс — степенями τ. Смотрим весь спектр k = 2, 4 (точно) и низшие ~60 мод k = 6 (LOBPCG):
кратности групп и отношения масс; плюс где живут группы — доли веса на «оболочках» алфавита |y| = τ⁻¹, 1, τ (и 0)."""
import os, sys, math, time, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10k_util import dense_dirac
from b3_31 import numbers
TAU = (1 + 5 ** 0.5) / 2
def groups(a, tol=2e-3):
    out = []; i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[j + 1] - a[i] < tol * max(1.0, a[i]): j += 1
        out.append((a[i:j + 1].mean(), j - i + 1)); i = j + 1
    return out
if __name__ == '__main__':
    T0 = time.time(); r = 1.7654; c, cp = numbers(-r, r, -r, r); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c)
    for k, Ms in ((2, 1.767621), (4, 3.227714)):
        I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; w = (r * r - Q[ok]) ** 2; w = w / w.sum()
        H0, Gk, d = dense_dirac(c, I, w, k, 1.0); ev, V = la.eigh(H0 - Ms * Gk); a = np.abs(ev); oo = np.argsort(a); a, V = a[oo], V[:, oo]
        g = groups(a)[:14]; mag = np.abs(c[I])                                             # величины меток по осям
        shell = lambda vec: [float((((np.abs(vec) ** 2).sum(1)).reshape(len(I), d).sum(1)[:, None] * (np.isclose(mag, s)).astype(float)).sum() / k / vec.shape[1]) for s in (0, 1 / TAU, 1, TAU)]
        print('К7а. k = %d (d = %d), M* = %.4f: группы |λ| × кратность: %s' % (k, d, Ms, ', '.join('%.4f×%d' % gg for gg in g)), flush=True)
        dgroups = [gg for gg in groups(a) if gg[1] == d]
        print('К7а. k = %d: группы ровно из d = %d мод (кандидаты в «поколения»): %s; отношения к первой ненулевой: %s; степени τ: %s'
              % (k, d, ', '.join('%.4f' % gg[0] for gg in dgroups[:8]), ', '.join('%.3f' % (gg[0] / dgroups[1][0]) for gg in dgroups[1:8]) if len(dgroups) > 1 else '—',
                 ', '.join('%.2f' % (math.log(gg[0] / dgroups[1][0]) / math.log(TAU)) for gg in dgroups[2:8]) if len(dgroups) > 2 else '—'), flush=True)
        sh = np.array(shell(V[:, :d])); print('К7а. k = %d: лёгкая группа по оболочкам |y| = 0, τ⁻¹, 1, τ (доля на ось): %s' % (k, ' '.join('%.3f' % x for x in sh)), flush=True)
    print('   %.0f с' % (time.time() - T0), flush=True)
