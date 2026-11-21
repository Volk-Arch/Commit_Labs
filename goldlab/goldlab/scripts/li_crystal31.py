"""Перенос lithium31 (литий, решётка счёта, Хартри — Фок) на кристалл — блок G (§650).
Кристалл-версия: срез из порядка (slice_build), моды «общее будущее», расстояние до ядра σ̂ из порядка; ядро Z=3 — юкава-счёт,
электроны — FCI (полная КВ, не Хартри — Фок) на орбиталях среза (physics/fci, та же машина что «гелий» atom31s).
Li (1s²2s, N=3, Sz=½) и Li⁺ (1s², N=2): энергия отрыва IE = E(Li⁺) − E(Li) — ошибка ядра 1s² сокращается.
Эталон — та же задача на 3D-сетке (Солпитер + eri_grid + FCI, то же юкава-поле и стенка). Запуск: python li_crystal31.py [RHO=1] [NB=10]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build
from goldlab.physics.reference import salpeter_3d, grid_xyz, eri_grid
from goldlab.physics import fci as FC
T0 = time.time()
rho = float(os.environ.get('RHO', '1')); h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '9')); T = float(os.environ.get('TS', '3'))
m = float(os.environ.get('MM', '1.0')); alpha = float(os.environ.get('AL', '0.5')); lamg = float(os.environ.get('LAMG', '0.5')); Z = 3.0
nb = int(os.environ.get('NB', '10')); g = rho ** -0.25; lam = lamg / g; Rw = R - 1.0; WW = 5.0
law = lambda dd: np.where(dd > 1e-9, alpha * (1 - np.exp(-lam * dd)) / np.maximum(dd, 1e-9), alpha * lam)
cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'levels_crystal31_rho%g.npz' % rho)
os.makedirs(os.path.dirname(cache), exist_ok=True)
S = slice_build(rho, h, R, T, cache=cache if os.path.exists(cache) else None)
V = S['V']; kk = S['kk']; inb = kk <= S['Kres']; V = V[:, inb]; kk = kk[inb]
Dord = S['Dord']; ic = S['ic']; rhA = S['rhA']; nA = S['nA']
sig = Dord[:, ic]; far = ~np.isfinite(sig); sig = np.where(far, np.nanmax(np.where(far, np.nan, sig)), sig)
Dd = np.where(np.isfinite(Dord), Dord, np.nanmax(np.where(np.isfinite(Dord), Dord, np.nan)))
wall = np.where(rhA > Rw, WW, 0.0); E = np.sqrt(kk ** 2 + m * m)
print('литий на кристалле: ρ=%g, срез %d событий, мод %d, Z=%g, α=%g, Λ=%.2f, %d орбиталей   %.0f с' % (rho, nA, inb.sum(), Z, alpha, lam, nb, time.time() - T0), flush=True)
# орбитали в поле ядра Z (срез)
Hb = V.T @ (np.diag(-Z * law(sig) + wall) @ V) + np.diag(E); ev, EVb = np.linalg.eigh(Hb); Orb = V @ EVb[:, :nb]
R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1); eri = (R_ @ law(Dd) @ R_.T).reshape(nb, nb, nb, nb)
eLi = FC.fci(ev[:nb], eri, 3, Sz2=1, nroots=1)[0][0]
eLip = FC.fci(ev[:nb], eri, 2, Sz2=0, nroots=1)[0][0]
IE = eLip - eLi
print('   срез: E(Li)−3m %.4f, E(Li⁺)−2m %.4f, IE = %.4f (в единицах mα²=%.3f: IE/Ha %.4f)   %.0f с' % (eLi - 3 * m, eLip - 2 * m, IE, m * alpha ** 2, IE / (m * alpha ** 2), time.time() - T0), flush=True)
# эталон 3D-сетка (то же поле, стенка)
e3, V3, r3 = salpeter_3d(m, Z * alpha, lam, Rw, WW, k=nb); eri3 = eri_grid(V3, alpha, lam)
eLi3 = FC.fci(e3, eri3, 3, Sz2=1, nroots=1)[0][0]; eLip3 = FC.fci(e3, eri3, 2, Sz2=0, nroots=1)[0][0]; IE3 = eLip3 - eLi3
print('   эталон 3D: E(Li)−3m %.4f, E(Li⁺)−2m %.4f, IE = %.4f (IE/Ha %.4f)   %.0f с' % (eLi3 - 3 * m, eLip3 - 2 * m, IE3, IE3 / (m * alpha ** 2), time.time() - T0), flush=True)
print('IE кристалл/эталон = %.3f; E(Li) кристалл/эталон = %.3f' % (IE / IE3, (eLi - 3 * m) / (eLi3 - 3 * m)), flush=True)
print('перенос lithium31: готово', flush=True)