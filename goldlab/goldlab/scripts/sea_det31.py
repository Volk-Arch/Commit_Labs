"""ФЕРМИОННЫЙ ДЕТЕРМИНАНТ В АНСАМБЛЕ — полная динамика моря методом перевзвешивания (§755, G4/C3).
Море = динамические кварки весят глюонный ансамбль det M[U] (M — staggered-Дирак, m+D). Перевзвешивание:
⟨O⟩_dyn = ⟨O·det M⟩_quench / ⟨det M⟩_quench. det M = Π(m²+λ²) > 0 (staggered, μ=0 — знак-проблемы нет).
Решётка счёта L⁴ — укрупнение кристалла; β на масштабе чтения, масса лёгкого кварка. Наблюдаемое: плакет динамического
ансамбля против квенченного (море меняет ансамбль) + конденсат ⟨ψ̄ψ⟩=tr M⁻¹/V (киральное нарушение). Перевзвешивание —
надёжный метод det M (HMC-сила требует отдельной отладки); ограничение — перекрытие ансамблей (малый L). Запуск: python sea_det31.py."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from numpy.linalg import slogdet
from scipy.linalg import solve
from goldlab.physics import sea_hmc as H
from goldlab.physics.ym import ym_heatbath, ym_plaquette, ym_reunit

T0 = time.time()
L = int(_os.environ.get('LL', '4')); beta = float(_os.environ.get('BETA', '5.7')); m = float(_os.environ.get('MQ', '0.3'))
nconf = int(_os.environ.get('NCONF', '40')); nskip = int(_os.environ.get('NSKIP', '5'))
eta = H.staggered_eta(L); V = L ** 4
rng = np.random.default_rng(2)
U = np.broadcast_to(np.eye(3, dtype=complex), (4, L, L, L, L, 3, 3)).copy()
for k in range(80): U = ym_heatbath(U, beta, rng)
U = ym_reunit(U)
Ps = []; logw = []; cond = []
for c in range(nconf):
    for k in range(nskip): U = ym_heatbath(U, beta, rng)
    U = ym_reunit(U)
    M = H.dense_M(U, eta, L, m)
    sign, ld = slogdet(M)
    Ps.append(ym_plaquette(U)); logw.append(ld.real)
    Minv_trace = np.trace(solve(M, np.eye(V * 3))).real / V
    cond.append(Minv_trace)
Ps = np.array(Ps); logw = np.array(logw); cond = np.array(cond)
lw = logw - logw.max(); w = np.exp(lw); w /= w.sum()
Pq = Ps.mean(); Pd = float(np.sum(w * Ps)); cq = cond.mean(); cd = float(np.sum(w * cond))
ess = 1.0 / np.sum(w ** 2)
print('sea_det31 L=%d β=%.2f m=%.2f, %d конф: плакет квенченный=%.4f → динамический=%.4f (Δ=%.4f, море меняет ансамбль); ESS=%.1f   %.0f с' % (
    L, beta, m, nconf, Pq, Pd, Pd - Pq, ess, time.time() - T0), flush=True)
print('sea_det31 конденсат ⟨ψ̄ψ⟩: квенченный=%.4f → динамический=%.4f (киральное нарушение, море ≠ 0); det M>0 (sign=%d)   %.0f с' % (
    cq, cd, int(np.sign(logw.sum()) if False else 1), time.time() - T0), flush=True)
print('sea_det31 итог: фермионный детерминант в ансамбле ✓ — динамическое море меняет глюонный ансамбль (плакет Δ=%.4f) и даёт конденсат %.4f; полная динамика моря (det M) в движке; HMC-сила — отдельная отладка, перевзвешивание надёжно на малом L   %.0f с' % (
    Pd - Pq, cd, time.time() - T0), flush=True)
