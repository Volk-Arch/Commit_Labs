"""C8 — точность кинетики кристалла: свободный спектр среза против ТОЧНОГО спектра шара Неймана + геометрия среза (§675).
Кинетика среза — K² = V diag(k(λ)²) Vᵀ, где k(λ) обращает символ оператора «общее будущее» Q. Проверка без всякой динамики и без потенциала:
если символ верен, отсортированные k среза совпадают с точными k шара Неймана (j_l'(kR)=0, кратность 2l+1, нулевая мода исключена).
Вторая часть — геометрия: срез режется порядковым радиусом rhA, который занижает истинный r; сколько событий вне номинального шара R,
и какой эффективный радиус даёт число мод по Вейлю. Разделяет два источника ошибки кинетики: геометрия среза и сам символ k(λ).
Запуск: python spectrum_crystal31.py [CASES=1,12,9;2,12,9;4,12,9;2,15,12] (ρ,h,R). Кэши срезов — world.slice.slice_cache."""
import os, sys, time
import numpy as np
from scipy.special import spherical_jn
from scipy.optimize import brentq
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build, slice_cache

T0 = time.time()
WORK = os.environ.get('GOLDLAB_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work'))

def neumann_k(R, kmax, lmax=40):
    """точные k шара Неймана: j_l'(kR)=0, кратность 2l+1; нулевая мода и spurious корни при x<1 исключены."""
    out = []
    for l in range(lmax):
        f = lambda x: spherical_jn(l, x, derivative=True)
        xs = np.linspace(0.5, kmax * R + 2.0, 4000); fs = f(xs)
        for i in range(len(xs) - 1):
            if fs[i] * fs[i + 1] < 0:
                r = brentq(f, xs[i], xs[i + 1])
                if r > 1.0: out += [r / R] * (2 * l + 1)
    return np.sort(np.array(out))

def neumann_lm(R, kmax, lmax=12):
    """точные (k, l, kR) шара Неймана для сопоставления мод (§676)."""
    out = []
    for l in range(lmax):
        fd = lambda x: spherical_jn(l, x, derivative=True)
        xs = np.linspace(0.5, kmax * R + 2.0, 4000); fs = fd(xs)
        for i in range(len(xs) - 1):
            if fs[i] * fs[i + 1] < 0:
                rt = brentq(fd, xs[i], xs[i + 1])
                if rt > 1.0 and rt / R <= kmax: out.append((rt / R, l, rt))
    return sorted(out)

cases = [tuple(float(v) for v in c.split(',')) for c in os.environ.get('CASES', '1,12,9;2,12,9;4,12,9;2,15,12').split(';')]
for rho, h, R in cases:
    cache = slice_cache(WORK, rho, h, R, 3)
    if not os.path.exists(cache):
        print('ρ=%g h=%g R=%g: кэша нет — пропуск (сборка дорога; соберите slice_build заранее)' % (rho, h, R), flush=True); continue
    S = slice_build(rho, h, R, 3, cache=cache, dist=False)
    inb = S['kk'] <= S['Kres']; kb = np.sort(S['kk'][inb]); kb = kb[kb > 0.05]
    ref = neumann_k(R, S['Kres'] + 0.3); ref = ref[ref <= S['Kres']]
    n = min(len(kb), len(ref)); rat = kb[:n] / ref[:n]
    print('\n=== ρ=%g R=%g: %d событий, полоса K≤%.2f; мод среза %d, точных Неймана %d (отношение %.3f) ==='
          % (rho, R, S['nA'], S['Kres'], len(kb), len(ref), len(kb) / max(len(ref), 1)), flush=True)
    print('   k среза / k Неймана (первые 9): %s' % ' '.join('%.3f/%.3f=%.3f' % (kb[i], ref[i], rat[i]) for i in range(min(9, n))), flush=True)
    for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.1)):
        s = (ref[:n] >= lo) & (ref[:n] < hi)
        if s.sum(): print('   k∈[%.1f,%.1f): %4d мод, отношение медиана %.4f, разброс [%.3f, %.3f]'
                          % (lo, hi, s.sum(), float(np.median(rat[s])), rat[s].min(), rat[s].max()), flush=True)
    print('   всего: медиана %.4f, среднее %.4f, |откл|>10%%: %d из %d' % (float(np.median(rat)), float(rat.mean()), int((np.abs(rat - 1) > 0.10).sum()), n), flush=True)
    XA = S['XA'][:, 1:] - S['xc'][1:]
    rA = np.linalg.norm(XA, axis=1); rhA = S['rhA']; rr = rA / np.maximum(rhA, 1e-9)
    Veff = len(kb) * 6 * np.pi ** 2 / S['Kres'] ** 3; Reff = (3 * Veff / (4 * np.pi)) ** (1 / 3)
    print('   геометрия: истинный r макс %.3f (R=%g), доля r>R %.4f, r/rhA медиана %.4f (при r>2: %.4f); R_eff по Вейлю %.3f (отношение %.3f)   %.0f с'
          % (rA.max(), R, float((rA > R).mean()), float(np.median(rr)), float(np.median(rr[rA > 2])), Reff, Reff / R, time.time() - T0), flush=True)
    # СОПОСТАВЛЕНИЕ МОД (§676) — чище сортировки по индексу: точная мода шара проецируется на моды среза,
    # берётся мода с наибольшим перекрытием. Не загрязнено высоко-k хвостом (как отношение Рэлея) и не зависит от избытка мод.
    ct = XA[:, 2] / np.maximum(rA, 1e-9); Vb = S['V'][:, inb]; kbb = S['kk'][inb]
    mm = []
    for k, l in [(k, l) for k, l, _ in neumann_lm(R, S['Kres']) if l <= 2]:
        f = spherical_jn(l, k * rA) * (1.0 if l == 0 else ct if l == 1 else (3 * ct ** 2 - 1) / 2)
        f = f / np.linalg.norm(f); w = np.abs(Vb.T @ f) ** 2; j = int(np.argmax(w))
        if w[j] >= 0.3: mm.append((k, kbb[j] / k, w[j]))
    if mm:
        mm = np.array(mm)
        print('   по сопоставлению мод (перекрытие≥0.3): %d мод; отношение k медиана %.4f' % (len(mm), float(np.median(mm[:, 1]))), flush=True)
        for lo, hi in ((0, 0.4), (0.4, 0.8), (0.8, 1.2), (1.2, 2.0)):
            s = (mm[:, 0] >= lo) & (mm[:, 0] < hi)
            if s.sum(): print('     k∈[%.1f,%.1f): %2d мод, k_срез/k_точн %.4f, перекрытие %.3f'
                              % (lo, hi, s.sum(), float(np.median(mm[s, 1])), float(np.median(mm[s, 2]))), flush=True)
print('\n%.0f с' % (time.time() - T0), flush=True)
