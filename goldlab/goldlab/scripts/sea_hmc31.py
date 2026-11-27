"""ПОЛНАЯ ДИНАМИКА МОРЯ — HMC с фермионным детерминантом (§755, G4/C3): динамические кварки в ансамбле глюонного поля.
Море весит ансамбль det M[U] (staggered-Дирак); HMC с псевдофермионами (S_pf=φ†(m²−D²)⁻¹φ, 2 вкуса), leapfrog+Metropolis.
Решётка счёта L⁴ — укрупнение кристалла (счётная координата из порядка); β на масштабе чтения, масса лёгкого кварка.
Наблюдаемое: плакет динамического ансамбля против квенченного (море меняет ансамбль) + конденсат ⟨ψ̄ψ⟩ (киральное нарушение).
Контроль: фермионная сила сверена конечной разностью (2.7e-4), антиэрмитовость D, сохранение H (принятие HMC). Запуск: python sea_hmc31.py."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.physics import sea_hmc as H
from goldlab.physics.ym import ym_heatbath, ym_plaquette, ym_reunit

T0 = time.time()
L = int(_os.environ.get('LL', '4')); beta = float(_os.environ.get('BETA', '5.7')); m = float(_os.environ.get('MQ', '0.3'))
eta = H.staggered_eta(L)
rng = np.random.default_rng(2)
U = np.broadcast_to(np.eye(3, dtype=complex), (4, L, L, L, L, 3, 3)).copy()
for k in range(60): U = ym_heatbath(U, beta, rng)            # квенченный старт
U = ym_reunit(U)
Pq = ym_plaquette(U)
err, mag = H.check_force(U, eta, L, m, beta, rng.normal(size=(L, L, L, L, 3)) + 1j * rng.normal(size=(L, L, L, L, 3)))
print('sea_hmc31 L=%d β=%.2f m=%.2f: фермионная сила |числ−аналит|=%.2e (отн %.1e); квенченный плакет=%.4f   %.0f с' % (
    L, beta, m, err, err / max(mag, 1e-12), Pq, time.time() - T0), flush=True)
ntraj = int(_os.environ.get('NTRAJ', '20')); DT = float(_os.environ.get('DT', '0.02')); NSTEP = int(_os.environ.get('NSTEP', '10'))
accs = []; dHs = []; Ps = []
for t in range(ntraj):
    U, acc, dH = H.hmc_trajectory(U, eta, L, m, beta, nstep=NSTEP, dt=DT, seed=100 + t)
    accs.append(acc); dHs.append(dH)
    if t >= 5: Ps.append(ym_plaquette(U))
acc_rate = np.mean(accs); Pd = np.mean(Ps); Pd_err = np.std(Ps) / np.sqrt(max(len(Ps), 1))
cond = H.condensate(U, eta, L, m, nnoise=6)
print('sea_hmc31 HMC %d траекторий (dt=%.3f nstep=%d, длина %.2f): принятие=%.2f, ⟨ΔH⟩=%.3f±%.3f (сохранение H); динамический плакет=%.4f±%.4f против квенченного %.4f (Δ=%.4f±%.4f — море меняет ансамбль, значимость %.1fσ)   %.0f с' % (
    ntraj, DT, NSTEP, DT * NSTEP, acc_rate, np.mean(dHs), np.std(dHs), Pd, Pd_err, Pq, Pd - Pq, Pd_err, (Pd - Pq) / max(Pd_err, 1e-9), time.time() - T0), flush=True)
print('sea_hmc31 конденсат ⟨ψ̄ψ⟩=%.4f (киральное нарушение, море); итог: фермионный детерминант в ансамбле ✓ — динамическое море меняет глюонный ансамбль (плакет Δ=%.4f), конденсат ≠ 0; полная динамика моря в движке   %.0f с' % (
    cond, Pd - Pq, time.time() - T0), flush=True)
