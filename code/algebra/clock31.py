"""Трек 3+1, блок 8: прибор Φ — ход часов из счёта на изогнутом срезе (журнал `track31-doc` §21). Вместе с прибором γ (gamma31) — обе части слабого поля из порядка.
Мир — как в gamma31 (вложенный Шварцшильд, порядок — конус в объемлющем R^{1,7}). Часы неподвижного наблюдателя: событие a около t = 0 и события b на слое t ≈ Δ
(время Киллинга — винтовая симметрия мира, выбор слоя — прибор); собственное время — счётом: τ̂(a, b) = (24N/πρ)^{1/4}, N = |{z: a ≺ z ≺ b}|; неподвижный
наблюдатель — максимум τ̂ по b (самая длинная «цепочка» к слою). ОТО: τ/Δ = √(1 − 2M/r) ≈ 1 − M/r ⇒ подгонка τ̂/Δ = c₀(1 − κ_Φ·M/r): κ_Φ = 1; контроль M = 0 → 0."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import bent_world, rel_rows

def clock(X, rho, r0, Dt, Rs, tol0=0.3, tolD=0.3, dx=0.8):
    t = X[:, 0]; xs = X[:, 1:4]; c = np.array([r0, 0, 0])
    A = np.nonzero((np.abs(t) < tol0) & (np.linalg.norm(xs - c, axis=1) < Rs))[0]
    Bc = np.nonzero(np.abs(t - Dt) < tolD)[0]
    out = []
    for a in A:
        bb = Bc[np.linalg.norm(xs[Bc] - xs[a], axis=1) < dx]
        if len(bb) < 3: continue
        fa = rel_rows(X, np.array([a]))[0]                                                                      # будущее a
        pb = rel_rows(X, np.arange(len(X)), bb)                                                                # [z, b]: z ≺ b
        N = (pb & fa[:, None]).sum(0); tau = (24 * N / (math.pi * rho)) ** 0.25
        j = int(np.argmax(tau)); out.append((np.linalg.norm(xs[a]), tau[j] / (t[bb[j]] - t[a]), *xs[a]))   # по времени Киллинга между a и лучшим b; дальше — место часов (для показа)
    return np.array(out)

if __name__ == '__main__':
    T0 = time.time(); rho = float(os.environ.get('RHO', '8')); h = float(os.environ.get('HH', '6')); r0 = float(os.environ.get('R0', '8')); Dt = float(os.environ.get('DT', '3'))
    Rs = float(os.environ.get('RS', '2.5')); Ms = [float(v) for v in os.environ.get('MS', '0,0.5').split(',')]; seeds = [int(v) for v in os.environ.get('SEEDS', '0,1').split(',')]
    Mfit = float(os.environ.get('MFIT', max(Ms)))
    for M in Ms:
        ks = []
        for sd in seeds:
            X = bent_world(M, r0, h, rho, sd); X = X[np.argsort(X[:, 0])]; r = clock(X, rho, r0, Dt, Rs)
            u = (M if M > 0 else Mfit) / r[:, 0]; A = np.stack([np.ones(len(u)), -u], 1); co, *_ = np.linalg.lstsq(A, r[:, 1], rcond=None)
            res = r[:, 1] - A @ co; cov = np.linalg.inv(A.T @ A) * res.var(); k = co[1] / co[0]; dk = math.sqrt(cov[1, 1]) / co[0]
            ks.append(k); print('M = %g, мир %d (событий %d): часов %d, τ̂/Δ = %.4f·(1 − κ·M/r), κ_Φ = %.3f ± %.3f, разброс τ̂/Δ %.3f   %.0f с'
                               % (M, sd, len(X), len(r), co[0], k, dk, res.std(), time.time() - T0), flush=True)
        ks = np.array(ks); print('== M = %g: κ_Φ = %.3f ± %.3f (ОТО → 1; контроль с «ложной» M = %g → 0)' % (M, ks.mean(), ks.std(ddof=1) / math.sqrt(len(ks)) if len(ks) > 1 else float('nan'), Mfit), flush=True)
