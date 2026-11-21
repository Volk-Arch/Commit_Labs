"""Перенос li_ci31 (CI лития, возбуждённые состояния) на кристалл — блок G (§651).
Кристалл-версия: срез из порядка (slice_build), ядро Z=3 юкава-счёт, электроны — полная КВ (physics/fci) на орбиталях среза;
Li (N=3, Sz=½) и Li⁺ (N=2, синглет) — нижние 3 состояния (спектр), энергия отрыва IE = E(Li⁺)−E(Li). Эталон — та же задача на 3D-сетке
(Солпитер + eri_grid + FCI, то же поле/стенка). Возбуждённые — относительно основного. Запуск: python li_ci_crystal31.py [RHO=1] [NB=10]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build
from goldlab.physics.reference import salpeter_3d, eri_grid
from goldlab.physics import fci as FC
T0 = time.time()
rho = float(os.environ.get('RHO', '1')); h = 12; R = 9; T = 3; m = 1.0; alpha = 0.5; lamg = 0.5; Z = 3.0
nb = int(os.environ.get('NB', '10')); nr = int(os.environ.get('NR', '3')); g = rho ** -0.25; lam = lamg / g; Rw = R - 1.0; WW = 5.0
law = lambda dd: np.where(dd > 1e-9, alpha * (1 - np.exp(-lam * dd)) / np.maximum(dd, 1e-9), alpha * lam)
cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'levels_crystal31_rho%g.npz' % rho)
os.makedirs(os.path.dirname(cache), exist_ok=True)
S = slice_build(rho, h, R, T, cache=cache if os.path.exists(cache) else None)
V = S['V']; kk = S['kk']; inb = kk <= S['Kres']; V = V[:, inb]; kk = kk[inb]
Dord = S['Dord']; ic = S['ic']; rhA = S['rhA']
sig = Dord[:, ic]; far = ~np.isfinite(sig); sig = np.where(far, np.nanmax(np.where(far, np.nan, sig)), sig)
Dd = np.where(np.isfinite(Dord), Dord, np.nanmax(np.where(np.isfinite(Dord), Dord, np.nan)))
wall = np.where(rhA > Rw, WW, 0.0); E = np.sqrt(kk ** 2 + m * m)
Hb = V.T @ (np.diag(-Z * law(sig) + wall) @ V) + np.diag(E); ev, EVb = np.linalg.eigh(Hb); Orb = V @ EVb[:, :nb]
R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1); eri = (R_ @ law(Dd) @ R_.T).reshape(nb, nb, nb, nb)
eLi = FC.fci(ev[:nb], eri, 3, Sz2=1, nroots=nr)[0]; eLip = FC.fci(ev[:nb], eri, 2, Sz2=0, nroots=nr)[0]
print('литий CI на кристалле ρ=%g (Z=%g, α=%g, Λ=%.2f, %d орбиталей):' % (rho, Z, alpha, lam, nb), flush=True)
print('   Li спектр E−3m: %s; возбуждённые Δ: %s' % (' '.join('%.4f' % (v - 3 * m) for v in eLi), ' '.join('%.4f' % (v - eLi[0]) for v in eLi[1:])), flush=True)
print('   Li⁺ спектр E−2m: %s; IE = %.4f' % (' '.join('%.4f' % (v - 2 * m) for v in eLip), eLip[0] - eLi[0]), flush=True)
e3, V3, r3 = salpeter_3d(m, Z * alpha, lam, Rw, WW, k=nb); eri3 = eri_grid(V3, alpha, lam)
eLi3 = FC.fci(e3, eri3, 3, Sz2=1, nroots=nr)[0]; eLip3 = FC.fci(e3, eri3, 2, Sz2=0, nroots=nr)[0]
print('   эталон 3D Li спектр: %s; Li⁺: %s; IE = %.4f   %.0f с' % (' '.join('%.4f' % (v - 3 * m) for v in eLi3), ' '.join('%.4f' % (v - 2 * m) for v in eLip3), eLip3[0] - eLi3[0], time.time() - T0), flush=True)
print('IE кристалл/эталон = %.3f; E(Li) осн кристалл/эталон = %.3f' % ((eLip[0] - eLi[0]) / (eLip3[0] - eLi3[0]), (eLi[0] - 3 * m) / (eLi3[0] - 3 * m)), flush=True)
print('   возбуждённые Li: Δ кристалл %s / эталон %s (юкава-экранирование + конечный базис — не разрешены, нужен мульти-Z базис как в архивном li_ci31)' % (' '.join('%.4f' % (v - eLi[0]) for v in eLi[1:]), ' '.join('%.4f' % (v - eLi3[0]) for v in eLi3[1:])), flush=True)
print('перенос li_ci31: готово', flush=True)