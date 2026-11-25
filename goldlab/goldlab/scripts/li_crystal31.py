"""Перенос lithium31 (литий, решётка счёта, Хартри — Фок) на кристалл — блок G (§650, переведён на резольвенту §663).
Кристалл-версия: срез из порядка (slice_build), моды «общее будущее»; поле ядра Z=3 и e–e — РЕЗОЛЬВЕНТА лапласиана порядка K⁻²
(моды/k из Q, БЕЗ расстояния и без 1/r руками, §660–662); электроны — FCI (полная КВ, не Хартри — Фок) на орбиталях среза
(physics/fci, та же машина что «гелий/литий» slice4). Li (1s²2s, N=3, Sz=½) и Li⁺ (1s², N=2): IE = E(Li⁺) − E(Li).
Эталон — ШАР НЕЙМАНА (gC_ref, срез=шар R) + парабола (N−1)αr²/(2R³) + константа нулевого среднего, e–e — eri_band (та же полоса K).
Недобор IE при полосе K≤1.8 — разрешение кинетики (многоэлектронные), не поле. Запуск: python li_crystal31.py [RHO=1] [NB=10]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build, slice_cache
from goldlab.instruments.slice import gC_ref
from goldlab.physics.reference import grid_xyz, grid_levels, eri_band
from goldlab.physics import fci as FC
T0 = time.time()
rho = float(os.environ.get('RHO', '1')); h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '9')); T = float(os.environ.get('TS', '3'))
m = float(os.environ.get('MM', '1.0')); alpha = float(os.environ.get('AL', '0.5')); Z = 3.0
nb = int(os.environ.get('NB', '10')); g = rho ** -0.25; Rw = R - 1.0; WW = 5.0
cache = slice_cache(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work'), rho, h, R, T)
os.makedirs(os.path.dirname(cache), exist_ok=True)
S = slice_build(rho, h, R, T, cache=cache if os.path.exists(cache) else None)
V = S['V']; kk = S['kk']; inb = kk <= S['Kres']; V = V[:, inb]; kk = kk[inb]
ic = S['ic']; rhA = S['rhA']; nA = S['nA']; rho_s = S['rho_s']; Kres = S['Kres']
wall = np.where(rhA > Rw, WW, 0.0); E = np.sqrt(kk ** 2 + m * m)
nz = kk > 0.05; G1 = (V[:, nz] / kk[nz] ** 2) @ V[:, nz].T          # K⁻² резольвента (без расстояния)
Uc = -4 * math.pi * rho_s * G1[:, ic]                               # поле ядра из порядка (α=1, Z=1)
Gx = grid_xyz(); rg = np.linalg.norm(Gx, axis=-1); wg = np.where(rg > Rw, WW, 0.0)
gC = gC_ref(Kres, R); Cpair = -9 / (5 * R)
EK = lambda P2: np.where(P2 <= Kres ** 2, np.sqrt(P2 + m * m), 50.0)
print('литий на кристалле: ρ=%g, срез %d, мод %d, Z=%g, α=%g, %d орбиталей, резольвента K⁻² + шар Неймана   %.0f с' % (rho, nA, inb.sum(), Z, alpha, nb, time.time() - T0), flush=True)
# срез: орбитали в поле ядра Z (резольвента), e–e — тот же K⁻²
Hb = V.T @ ((Z * alpha * Uc + wall)[:, None] * V) + np.diag(E); ev, EVb = np.linalg.eigh(Hb); Orb = V @ EVb[:, :nb]
R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1); eri = (R_ @ (4 * math.pi * alpha * rho_s * G1) @ R_.T).reshape(nb, nb, nb, nb)
eLi = FC.fci(ev[:nb], eri, 3, Sz2=1, nroots=1)[0][0]
eLip = FC.fci(ev[:nb], eri, 2, Sz2=0, nroots=1)[0][0]
IE = eLip - eLi
print('   срез: E(Li)−3m %.4f, E(Li⁺)−2m %.4f, IE = %.4f (IE/Ha %.4f)   %.0f с' % (eLi - 3 * m, eLip - 2 * m, IE, IE / (m * alpha ** 2), time.time() - T0), flush=True)
# эталон шар Неймана (та же полоса): парабола (N−1)αr²/(2R³) + константа на пару, e–e eri_band
def ref(N, Sz2):
    Ug = Z * alpha * (-4 * math.pi * gC(rg)) + (N - 1) * alpha * rg ** 2 / (2 * R ** 3) + wg
    eg, Vg = grid_levels(EK, Ug, k=nb); eri3 = eri_band(Vg, alpha, Kres)
    return FC.fci(eg, eri3, N, Sz2=Sz2, nroots=1)[0][0] + (N * (N - 1) / 2) * alpha * Cpair
eLi3 = ref(3, 1); eLip3 = ref(2, 0); IE3 = eLip3 - eLi3
print('   эталон Нейман: E(Li)−3m %.4f, E(Li⁺)−2m %.4f, IE = %.4f (IE/Ha %.4f)   %.0f с' % (eLi3 - 3 * m, eLip3 - 2 * m, IE3, IE3 / (m * alpha ** 2), time.time() - T0), flush=True)
print('IE кристалл/эталон = %.3f; E(Li) кристалл/эталон = %.3f' % (IE / IE3, (eLi - 3 * m) / (eLi3 - 3 * m)), flush=True)
print('перенос lithium31: готово', flush=True)