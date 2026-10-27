"""Перекос окна по отдельным толстым точкам (журнал `track31-doc` §218): энергия моря тонкого оператора в точке зависит только от набора меток S(x′) = {ℓ : (x′ − δφ_ℓ)² + |y′_ℓ|² < R²};
ансамбль — интеграл по x′ (все толстые точки, равномерно по тени). Теорема: пока шары (здесь отрезки) разных типов вложены — сдвиги меньше зазоров между оболочками |y′|² — набор по x′ — та же
цепочка вложенных множеств, объёмы слоёв те же ⇒ ΔE = 0 точно (перекос по точкам бесплатен; ср. «швы бесплатны», §125). Когда оболочки пересекаются — появляются новые наборы, энергия меняется.
Модель 1 + 2 (K = 2): все 8 типов на разных оболочках. Для K = 6: какие типы делят одну оболочку |y′|² = (n_a + n_b + 2n_c) + τ(n_a − n_c) (n_a = n_{τ⁻¹}, n_b = n₁, n_c = n_τ) —
у таких пар перекос меняет наборы сразу (излом ∝ |δ|)."""
import os, sys, numpy as np, scipy.linalg as la, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set_r, r_of_rho
TAU = (1 + 5 ** 0.5) / 2; R = r_of_rho(0.24)
_, c, cp, I, _ = thin_set_r(R, k=2, rax=R); y2 = (cp[I] ** 2).sum(1); nl = len(I)
s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.diag([1., -1.]).astype(complex); cache = {}
def Eset(mask):
    k = mask.tobytes()
    if k in cache: return cache[k]
    ls = np.where(mask)[0]; n = len(ls)
    if n == 0: cache[k] = 0.0; return 0.0
    pos = {l: i for i, l in enumerate(ls)}; Ds = [np.zeros((n, n)), np.zeros((n, n))]
    for ax in range(2):
        other = I[ls, 1 - ax]
        for v in np.unique(other):
            g = ls[other == v]; g = g[np.argsort(c[I[g, ax]])]
            for a, p in enumerate(g):
                for b, q in enumerate(g):
                    if a != b: Ds[ax][pos[p], pos[q]] = (-1) ** (a - b) / (a - b)
    H = np.kron(1j * Ds[0], s2) + np.kron(1j * Ds[1], s3); E = -0.5 * np.abs(la.eigvalsh(H)).sum(); cache[k] = E; return E
ab = np.abs(c[I])
def typ(r): return (int((r < 1e-6).sum()), int((np.abs(r - 1 / TAU) < 1e-6).sum()), int((np.abs(r - 1) < 1e-6).sum()), int((np.abs(r - TAU) < 1e-6).sum()))
tl = [typ(r) for r in ab]; types = sorted(set(tl)); tid = np.array([types.index(t) for t in tl])
xs = np.linspace(-3, 3, 24001); dx = xs[1] - xs[0]; nev = (2 * np.sqrt(np.clip(R * R - y2, 0, None))).sum()
def Eint(phi, d): return sum(Eset((x - d * phi) ** 2 + y2 < R * R) for x in xs) * dx
E0 = Eint(np.zeros(nl), 0)
print('1 + 2: меток %d; событий на единицу толстой тени %.2f; энергия тонкого моря на событие %.4f' % (nl, nev, E0 / nev))
rad = y2 - y2.mean(); rad /= np.sqrt((rad ** 2).mean())
for nm, phi in [('постоянный', np.ones(nl)), ('радиальный |y′|²', rad)] + [('тип %d%d%d%d' % types[t], ((tid == t) - (tid == t).mean()) / np.std((tid == t) * 1.0)) for t in range(len(types))]:
    print('%-18s ΔE/событие (по точкам): %s' % (nm, ' '.join('δ=%g: %+.5f' % (d, (Eint(phi, d) - E0) / nev) for d in (0.05, 0.1, 0.2, 0.4))), flush=True)
print('K = 6: типы на одной оболочке |y′|² (перекос между ними меняет наборы сразу):')
sh = {}
for n0, na, nb, nc in itertools.product(range(7), repeat=4):
    if n0 + na + nb + nc != 6: continue
    v = na * TAU ** 2 + nb + nc * TAU ** -2
    if v < R * R: sh.setdefault(round(v, 9), []).append('%d%d%d%d' % (n0, na, nb, nc))
for v, ts in sorted(sh.items()):
    if len(ts) > 1: print('  |y′|² = %.4f: %s' % (v, ' '.join(ts)))
print('по точкам: готово')
