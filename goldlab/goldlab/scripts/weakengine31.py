"""СЛАБЫЙ МАРШ — ПОЛНЫЙ КИРАЛЬНЫЙ V−A + МАССИВНЫЙ W/Z ОБМЕН (G15 §895/§905):
1. Массивный W/Z обмен Юкавы (`pair_weak`): B(mw)/B(0) падает с mw (короткодействие ~1/mw).
2. Полный киральный V−A спинорный марш (`pair_weak_chiral`): пара киральных спиноров (L, R)⊗(L, R) с проектором
   вершины P_L ⊗ P_L — при чистой киральности (mix=0) канал LL связан, а LR/RR дают тождественно 0.00000;
   при включении дираковского перемешивания L↔R (`chiral_mix=0.15`, электрослабая масса) возникает
   спирально-подавленный отклик: resp(LL) ≫ resp(LR) ≫ resp(RR).
3. Алгебраическая проверка V−A из so(10) (`chiral_P` + SA). Запуск: python weakengine31.py [HH RR]."""
import os as _os, sys as _sys, time
import numpy as np
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
from goldlab.world import rules31 as R31
from goldlab.instruments.so10 import gammas, spin_rep, so_gens

T0 = time.time()
H = float(_os.environ.get('HH', '10')); RR = float(_os.environ.get('RR', '4'))
run = R31.Run(rho=1.0, al=0.8, H=H, R=RR, LS=1.0, Dl=0.4, LAMG=0.75, m=1.0, sort='u', field=False)
ew = R31.launch(run)
gw = 0.65
wp0, wp1_ml = ew.pair_weak(1.0, 0.0, gw)
B0 = wp0 - wp1_ml
print('weakengine31 массивный W/Z обмен (N=%d gw=%.2f): своб wp0=%.4f безмасс wp1=%.4f B0=%.5f' % (ew.n, gw, wp0, wp1_ml, B0), flush=True)
for mw in (0.5, 1.0, 1.5):
    _, wp1 = ew.pair_weak(1.0, mw, gw)
    B = wp0 - wp1
    print('  mw=%.1f: wp1=%.4f B=%.5f B/B0=%.3f (Юкава-подавление)   %.0fс' % (mw, wp1, B, B / max(B0, 1e-12), time.time() - T0), flush=True)

# Полный киральный V-A спинорный марш (P_L ⊗ P_L на связях, G15 §905)
gw_c = 0.85
resp0 = {}
for ch in ('LL', 'LR', 'RR'):
    Y0, dtb = ew.pair_weak_chiral(1.0, 0.5, 0.0, ch, chiral_mix=0.0, raw=True)
    Y1, _ = ew.pair_weak_chiral(1.0, 0.5, gw_c, ch, chiral_mix=0.0, raw=True)
    k0 = int(2.0 / dtb)
    resp0[ch] = float(np.linalg.norm(Y1[:, k0:] - Y0[:, k0:]) / max(np.linalg.norm(Y0[:, k0:]), 1e-30))
print('  киральный марш (mix=0): resp LL=%.5f LR=%.5f RR=%.5f (P_L⊗P_L асимметрия=%.4f)   %.0fс' % (
    resp0['LL'], resp0['LR'], resp0['RR'], (resp0['LL'] - resp0['RR']) / max(resp0['LL'] + resp0['RR'], 1e-12), time.time() - T0), flush=True)

resp_m = {}
for ch in ('LL', 'LR', 'RR'):
    Y0, dtb = ew.pair_weak_chiral(1.0, 0.5, 0.0, ch, chiral_mix=0.15, raw=True)
    Y1, _ = ew.pair_weak_chiral(1.0, 0.5, gw_c, ch, chiral_mix=0.15, raw=True)
    k0 = int(2.0 / dtb)
    resp_m[ch] = float(np.linalg.norm(Y1[:, k0:] - Y0[:, k0:]) / max(np.linalg.norm(Y0[:, k0:]), 1e-30))
print('  киральный марш (Дирак mix=0.15): resp LL=%.5f LR=%.5f RR=%.5f (подавление LR/LL=%.4f)   %.0fс' % (
    resp_m['LL'], resp_m['LR'], resp_m['RR'], resp_m['LR'] / max(resp_m['LL'], 1e-12), time.time() - T0), flush=True)

# Алгебраическая сверка V-A: слабая SU(2)_L (SA, левая половина Лоренца) действует на одну 4D-киральность
Gm, _ = gammas(10); so = so_gens(10)
g5 = Gm[0] @ Gm[1] @ Gm[2] @ Gm[3]
w5, V5 = np.linalg.eigh((g5 + g5.conj().T) / 2)
Pp, Pm = V5[:, w5 > 0], V5[:, w5 < 0]
def comb(p, q, s):
    idx = {}
    for k, A in enumerate(so):
        i, j = np.argwhere(A > 0)[0]; idx[(i, j)] = k
    v = np.zeros(len(so)); v[idx[p]] = 1; v[idx[q]] = s; return v
SA = [comb((0, 1), (2, 3), 1), comb((0, 2), (1, 3), -1), comb((0, 3), (1, 2), 1)]
def chiral_weight(P):
    return sum(np.linalg.norm(P.conj().T @ spin_rep(sum(c[k] * so[k] for k in range(len(so))), Gm) @ P) for c in SA)
wL, wR = chiral_weight(Pp), chiral_weight(Pm)
print('  V−A: слабая SU(2)_L на киральностях ||P+†SP+||=%.3f ||P−†SP−||=%.3f → действует только на ОДНУ киральность (асимметрия %.3f)   %.0fс' % (
    wL, wR, abs(wL - wR) / max(wL + wR, 1e-12), time.time() - T0), flush=True)
print('weakengine31 итог: массивный W/Z обмен (Юкава) + полный киральный V−A спинорный марш P_L⊗P_L + спиральное подавление при L↔R перемешивании   %.0fс' % (time.time() - T0), flush=True)
