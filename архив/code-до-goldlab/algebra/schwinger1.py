"""Модель Швингера, шаг 1: поляризация вакуума из порядка. Для безмассовых фермионов 1+1 индуцированная плотность заряда вакуума в статическом
потенциале V(x) точно локальна: δρ(x) = −V(x)/π (статический отклик не зависит от длины волны) — именно это даёт бозону массу² = e²/π.
Вакуум — SJ (положительная/отрицательная части iΔ, propagate.sj) для компоненты Дирака по световому уголку (m = 0), поле — фаза по уголку.
Мерим: δ diag(W₋) (и W₊) при V и без, усреднение по событиям с одним x, форма против V(x)."""
import sys, os, math, time, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd, fermions as Fe, propagate as Pr
from goldlab.propagate import GridField
L = float(os.environ.get('LL', '16')); rho = 4.0; v0 = float(os.environ.get('V0', '0.05')); T0 = time.time()
w = Wd.gold11(rho, L); t, x, n = w.t, w.x, w.n
tg = np.arange(-L - 0.5, L + 0.51, 0.05); xg = np.arange(-L - 0.5, L + 0.51, 0.05); Tm, Xm = np.meshgrid(tg, xg, indexing='ij')
Vf = lambda xx: v0 * np.exp(-xx * xx / 8)
out = {}
for nm, vv in (('0', 0.0), ('V', 1.0)):
    Uf = GridField(tg, xg, vv * Vf(Xm)); K, _ = Fe.dirac_component_K(w, Uf, 0.0, rho)
    Wp, Wm, lam = Pr.sj(K); out[nm] = (np.real(np.diag(Wp)), np.real(np.diag(Wm)))
    print('V=%s: n=%d, мод iΔ: + %d, − %d   %.0f с' % (nm, n, (lam > 1e-9).sum(), (lam < -1e-9).sum(), time.time() - T0), flush=True)
mid = np.abs(t) < L / 2 - abs(x) * 0 - 2      # центральная часть ромба (подальше от границ)
xs = np.unique(np.round(x[mid & (np.abs(x) < 6)], 6))
dP = out['V'][0] - out['0'][0]; dM = out['V'][1] - out['0'][1]
rows = []
for xv in xs:
    s = mid & (np.abs(x - xv) < 1e-6)
    if s.sum() < 3: continue
    rows.append((xv, Vf(xv), dP[s].mean(), dM[s].mean()))
rows = np.array(rows); A = rows[:, 1]
for col, nm in ((2, 'δW₊'), (3, 'δW₋'), (None, 'δ(W₊ − W₋)')):
    y = rows[:, col] if col else rows[:, 2] - rows[:, 3]
    k = (A @ y) / (A @ A); r = np.corrcoef(A, y)[0, 1]
    print('%s(x) против V(x): коэффициент %.4f (на единицу V; ρ·коэф = %.4f), корреляция формы %.3f' % (nm, k, k * rho, r), flush=True)
print('x, V, δW₊, δW₋:'); print(np.round(rows[::max(1, len(rows) // 12)], 5))
