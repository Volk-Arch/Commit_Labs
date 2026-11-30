"""СЛАБОЙ МАРШ — МАССИВНЫЙ W/Z ОБМЕН + V−A (G15): ExchangeWorld.pair_weak — массивная вершина на каноническом
pair_mf (mw≠None): обмен подавлен множителем Юкавы e^{−mw·r} (короткодействие ~1/mw, статический предел массивного
пропагатора). V−A (§443/§66): слабая SU(2)_L — левая половина Лоренца, действует только на левую киральную половину
спинора (chiral_P so(10)); правый фермион W не чувствует. Скалярный марш несёт векторную (зарядовую) часть V−A.
Замер: B(mw)/B(0) падает с mw (Юкава), слабая SU(2)_L сидит на одной киральности. Запуск: python weakengine31.py [HH RR]."""
import os as _os, sys as _sys, time
import numpy as np
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
from goldlab.world import rules31 as R31
from goldlab.instruments.so10 import gammas, spin_rep, so_gens, chiral_P

T0 = time.time()
H = float(_os.environ.get('HH', '10')); RR = float(_os.environ.get('RR', '4'))
run = R31.Run(rho=1.0, al=0.8, H=H, R=RR, LS=1.0, Dl=0.4, LAMG=0.75, m=1.0, sort='u', field=False)
ew = R31.launch(run)
gw = 0.65
wp0, wp1_ml = ew.pair_weak(1.0, 0.0, gw)          # mw=0 → безмассовый (предел)
B0 = wp0 - wp1_ml
print('weakengine31 массивный W/Z обмен (N=%d gw=%.2f): своб wp0=%.4f безмасс wp1=%.4f B0=%.5f' % (ew.n, gw, wp0, wp1_ml, B0), flush=True)
for mw in (0.5, 1.0, 1.5):
    _, wp1 = ew.pair_weak(1.0, mw, gw)
    B = wp0 - wp1
    print('  mw=%.1f: wp1=%.4f B=%.5f B/B0=%.3f (Юкава-подавление)   %.0fс' % (mw, wp1, B, B / max(B0, 1e-12), time.time() - T0), flush=True)
# V−A: слабая SU(2)_L (SA, левая половина Лоренца) действует на одну 4D-киральность (γ₅=γ₀γ₁γ₂γ₃)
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
    w = 0.0
    for c in SA:
        S = spin_rep(sum(c[k] * so[k] for k in range(len(so))), Gm)
        w += np.linalg.norm(P.conj().T @ S @ P)
    return w
wL, wR = chiral_weight(Pp), chiral_weight(Pm)
print('  V−A: слабая SU(2)_L на киральностях ||P+†SP+||=%.3f ||P−†SP−||=%.3f → действует только на ОДНУ киральность (асимметрия %.3f)   %.0fс' % (
    wL, wR, abs(wL - wR) / max(wL + wR, 1e-12), time.time() - T0), flush=True)
print('weakengine31 итог: массивный W/Z обмен короткодействующий (Юкава e^{−mw·r}), V−A — слабая SU(2)_L на одной киральности; скалярный марш несёт зарядовую часть V−A, полная киральная структура — спинорный слой   %.0fс' % (time.time() - T0), flush=True)
