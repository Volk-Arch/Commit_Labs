"""Перенос li_ci31 (CI лития, возбуждённые состояния) на кристалл — блок G (§651, переведён на резольвенту §663).
Кристалл-версия: срез из порядка (slice_build), ядро Z=3 и e–e — РЕЗОЛЬВЕНТА лапласиана порядка K⁻² (без расстояния, §660–662),
электроны — полная КВ (physics/fci) на орбиталях среза; Li (N=3, Sz=½) и Li⁺ (N=2, синглет) — нижние 3 состояния (спектр), IE = E(Li⁺)−E(Li).
Эталон — ШАР НЕЙМАНА (gC_ref) + парабола (N−1)αr²/(2R³) + константа нулевого среднего, e–e — eri_band (та же полоса K).
Мульти-Z базис (Z=3/4.5/1.3/2.2 + Лёвдин, перенос архив li_ci31 §71) — MULTIZ=1 по умолчанию (MULTIZ=0 — одно-Z):
основное состояние ниже (корреляция), 2p-триплет вырожден чисто. Возбуждённые атомные НЕ разрешены и мульти-Z не чинит:
в шаре Неймана 2p ниже 2s (порядок сферической коробки, не кулон-атома), 3-й электрон садится на 2p-триплет — нужен кулон-эталон / большая полоса (§722).
Запуск: python li_ci_crystal31.py [RHO=1] [NB=10] [MULTIZ=1]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build, slice_cache
from goldlab.instruments.slice import gC_ref
from goldlab.physics.reference import grid_xyz, grid_levels, eri_band
from goldlab.physics import fci as FC
T0 = time.time()
rho = float(os.environ.get('RHO', '1')); h = 12; R = 9; T = 3; m = 1.0; alpha = 0.5; Z = 3.0
nb = int(os.environ.get('NB', '10')); nr = int(os.environ.get('NR', '3')); g = rho ** -0.25; Rw = R - 1.0; WW = 5.0
cache = slice_cache(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work'), rho, h, R, T)
os.makedirs(os.path.dirname(cache), exist_ok=True)
S = slice_build(rho, h, R, T, cache=cache if os.path.exists(cache) else None)
V = S['V']; kk = S['kk']; inb = kk <= S['Kres']; V = V[:, inb]; kk = kk[inb]
ic = S['ic']; rhA = S['rhA']; rho_s = S['rho_s']; Kres = S['Kres']
wall = np.where(rhA > Rw, WW, 0.0); E = np.sqrt(kk ** 2 + m * m)
nz = kk > 0.05; G1 = (V[:, nz] / kk[nz] ** 2) @ V[:, nz].T          # K⁻² резольвента (без расстояния)
Uc = -4 * math.pi * rho_s * G1[:, ic]
Gx = grid_xyz(); rg = np.linalg.norm(Gx, axis=-1); wg = np.where(rg > Rw, WW, 0.0)
gC = gC_ref(Kres, R); Cpair = -9 / (5 * R)
EK = lambda P2: np.where(P2 <= Kres ** 2, np.sqrt(P2 + m * m), 50.0)
Hb = V.T @ ((Z * alpha * Uc + wall)[:, None] * V) + np.diag(E)
if os.environ.get('MULTIZ', '1') == '1':
    # МУЛЬТИ-Z базис (перенос архив li_ci31 §71): семейства Z=3 (nb), Z=4.5 (компактные, 1s² core), Z=1.3 (валентные), Z=2.2; канонизация Лёвдина
    Cs = []
    for Zz, kz, sk in ((3.0, nb, 0), (4.5, 5, 0), (1.3, 4, 1), (2.2, 1, 0)):
        Hbz = V.T @ ((Zz * alpha * Uc + wall)[:, None] * V) + np.diag(E); evz, EVbz = np.linalg.eigh(Hbz)
        Cs.append(EVbz[:, sk:sk + kz])
    Cm = np.concatenate(Cs, 1); Sx = Cm.T @ Cm; evx, Uex = np.linalg.eigh(Sx); keep = evx > 1e-6 * evx.max()
    C = Cm @ (Uex[:, keep] / np.sqrt(evx[keep])); Orb = V @ C; nb = Orb.shape[1]   # Лёвдин в базисе мод (V ортонормированы)
    h = C.T @ Hb @ C; h = (h + h.T) / 2                                  # физический Z=3 в мульти-Z базисе (не диагональный)
else:
    ev, EVb = np.linalg.eigh(Hb); C = EVb[:, :nb]; Orb = V @ C; h = np.diag(ev[:nb])   # одно-Z (исходный)
R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1); eri = (R_ @ (4 * math.pi * alpha * rho_s * G1) @ R_.T).reshape(nb, nb, nb, nb)
eLi = FC.fci(h, eri, 3, Sz2=1, nroots=nr)[0]; eLip = FC.fci(h, eri, 2, Sz2=0, nroots=nr)[0]
print('литий CI на кристалле ρ=%g (Z=%g, α=%g, %d орбиталей, резольвента K⁻² + шар Неймана):' % (rho, Z, alpha, nb), flush=True)
print('   Li спектр E−3m: %s; возбуждённые Δ: %s' % (' '.join('%.4f' % (v - 3 * m) for v in eLi), ' '.join('%.4f' % (v - eLi[0]) for v in eLi[1:])), flush=True)
print('   Li⁺ спектр E−2m: %s; IE = %.4f' % (' '.join('%.4f' % (v - 2 * m) for v in eLip), eLip[0] - eLi[0]), flush=True)
def ref(N, Sz2):
    Ug = Z * alpha * (-4 * math.pi * gC(rg)) + (N - 1) * alpha * rg ** 2 / (2 * R ** 3) + wg
    eg, Vg = grid_levels(EK, Ug, k=nb); eri3 = eri_band(Vg, alpha, Kres)
    return FC.fci(eg, eri3, N, Sz2=Sz2, nroots=nr)[0] + (N * (N - 1) / 2) * alpha * Cpair
eLi3 = ref(3, 1); eLip3 = ref(2, 0)
print('   эталон Нейман Li спектр: %s; Li⁺: %s; IE = %.4f   %.0f с' % (' '.join('%.4f' % (v - 3 * m) for v in eLi3), ' '.join('%.4f' % (v - 2 * m) for v in eLip3), eLip3[0] - eLi3[0], time.time() - T0), flush=True)
print('IE кристалл/эталон = %.3f; E(Li) осн кристалл/эталон = %.3f' % ((eLip[0] - eLi[0]) / (eLip3[0] - eLi3[0]), (eLi[0] - 3 * m) / (eLi3[0] - 3 * m)), flush=True)
print('   возбуждённые Li: Δ кристалл %s / эталон %s (шар Неймана: 2p ниже 2s — порядок коробки, не атома; мульти-Z не чинит, нужен кулон-эталон / большая полоса)' % (' '.join('%.4f' % (v - eLi[0]) for v in eLi[1:]), ' '.join('%.4f' % (v - eLi3[0]) for v in eLi3[1:])), flush=True)
print('перенос li_ci31: готово', flush=True)