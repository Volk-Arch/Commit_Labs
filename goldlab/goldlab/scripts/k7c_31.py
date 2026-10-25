"""К7в: вторая щель массы стенки — сколько поколений становятся точно лёгкими вместе (журнал `track31-doc` §133). Тонкий Дирак с Вильсоном (r = 1), k = 4 оси, кристалл ρ* = 0.24.
1) M₁* = 3.2277: лёгкая группа из d = 4 мод — одно поколение (§123). 2) Вторая точная нуль-точка M₂*: лёгкими становятся «удвоители» с импульсом π вдоль одной оси; их k = 4,
и окно (симметрия осей S₄) делит их на 1 + 3 — тройка точно вырождена и проходит через нуль вместе (12 мод), одиночка остаётся массивной. 3) «Спаривание» осей в комплексные
плоскости (0,1), (2,3) — инвариант y₀²y₁² + y₂²y₃² с малым ε — делит тройку на 2 + 1: вырожденной остаётся группа размера «число плоскостей». На шести осях (наш мир) то же даёт
1 + 5 без спаривания и 1 + 2 + 3 со спариванием в три плоскости — тройка (прогон `k7c6_31`). Со спариванием каждая группа проходит через нуль в своей точке M."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.optimize as so
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10k_util import dense_dirac
from b3_31 import numbers
from k7a_31 import groups
if __name__ == '__main__':
    T0 = time.time(); r = 1.7654; c, cp = numbers(-r, r, -r, r); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c); k = 4
    I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; w = (r * r - Q[ok]) ** 2; w = w / w.sum()
    H0, G, d = dense_dirac(c, I, w, k, 1.0); n = len(I); Y = c[I]
    P = Y[:, 0] ** 2 * Y[:, 1] ** 2 + Y[:, 2] ** 2 * Y[:, 3] ** 2; P = P - P.mean(); Vp = np.kron(np.diag(P), np.eye(d)) @ G
    spec = lambda M, e: np.sort(np.abs(la.eigvalsh(H0 - M * G - e * Vp)))
    for e, lo, hi, nm in ((0.0, 9.2, 9.6, 'без спаривания'), (0.01, 9.562, 9.585, 'спаривание ε = 0.01, нуль двойки'), (0.01, 9.535, 9.560, 'спаривание ε = 0.01, нуль одиночки')):
        f = lambda M: spec(M, e)[0]
        res = so.minimize_scalar(f, bounds=(lo, hi), method='bounded', options={'xatol': 2e-5}); a = spec(res.x, e)
        g = groups(a[:24], 2e-3)
        print('К7в. %s: вторая нуль-точка M₂* = %.4f; группы у нуля |λ| × кратность: %s' % (nm, res.x, ', '.join('%.2e×%d' % gg for gg in g[:5])), flush=True)
    print('   %.0f с' % (time.time() - T0), flush=True)
