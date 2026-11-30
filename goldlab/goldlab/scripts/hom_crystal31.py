"""Трек 3+1, кристалл-показ (G23): опыт Хонга — Оу — Манделя на причинном золотом кристалле 1+1 (`world/core.crystal`).
Перенос решёточного `hom31` на кристалл: две одинаковые частицы летят навстречу на делитель 50/50 —
унитарный массовый барьер B = −Δm²/ρ в центре кристалла (высота подбирается бисекцией по прохождению T=½ одной частицы).
Причинный марш по слоям времени кристалла (GPU/CPU `world/compute.march_backend`), пропагатор G_ret = ½ J₀(mτ)/ρ.
Двухчастичная волна без взаимодействия: ψ(x₁,x₂) = u_A(x₁)u_B(x₂) ± u_B(x₁)u_A(x₂) (бозоны + слипаются,
фермионы − расходятся, различимые → ½). Задержка одной частицы рисует кривую провала ХОМ.
Запуск: python hom_crystal31.py; VOLSAVE=<npz>."""
import os, sys, math, time
import numpy as np
from scipy.special import j0
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.core import crystal, r_for_density
from goldlab.world.compute import march_backend
from goldlab.instruments.packet import hom_probs


if __name__ == '__main__':
    T0 = time.time()
    rho = float(os.environ.get('RHO', '6.0'))
    m = float(os.environ.get('MM', '0.5')); k0 = float(os.environ.get('K0', '1.0'))
    om = math.hypot(k0, m); sig = 4.5; x0 = 12.0; wb = 0.5
    Tmax = 48.0; Xmax = 32.0

    r = r_for_density(rho, 2)
    X = crystal([(0.0, Tmax), (-Xmax, Xmax)], r)
    n = len(X); t = X[:, 0]; x = X[:, 1]
    t_round = np.round(t, 7); tu = np.unique(t_round)
    ls = np.searchsorted(t_round, tu); le = np.r_[ls[1:], n]

    xp, _, dt = march_backend()
    gpu = xp is not np
    rf = xp.float32 if dt == xp.complex64 else xp.float64

    tg = xp.asarray(t, dtype=rf); xg_dev = xp.asarray(x, dtype=rf)
    umax = float(t.max() ** 2 + 1.0); du = umax / 200000
    ug = np.arange(200001) * du; tau = np.sqrt(ug) + 1e-9
    wg = xp.asarray(0.5 * j0(m * tau) / rho, dtype=rf)
    dt_m = tg[:, None] - tg[None, :]; dx_m = xg_dev[:, None] - xg_dev[None, :]; u = dt_m * dt_m - dx_m * dx_m
    f = u / du; idx = xp.clip(xp.floor(f).astype(xp.int32), 0, len(wg) - 2)
    w = wg[idx] + (f - idx) * (wg[idx + 1] - wg[idx])
    G = xp.where((dt_m > 1e-6) & (u > 1e-10), w, rf(0.0))
    del dt_m, dx_m, u, f, idx, w

    def march_1d(x_start, k_init, dm2):
        t_c = 4.0; sig_t = 1.8
        xe = x_start + (k_init / om) * (t - t_c)
        env = np.exp(-(x - xe) ** 2 / (4 * sig ** 2) - (t - t_c) ** 2 / (2 * sig_t ** 2))
        src = xp.asarray(np.where(t < 10.0, env * np.exp(1j * (k_init * x - om * t)), 0.0), dtype=dt)
        B = xp.asarray(-dm2 * np.exp(-x ** 2 / (2 * wb ** 2)) / rho, dtype=rf)
        phi = xp.zeros(n, dtype=dt)
        for li in range(len(tu)):
            a, b = int(ls[li]), int(le[li])
            if a > 0:
                phi[a:b] = G[a:b, :a] @ src[:a]
                src[a:b] += B[a:b] * phi[a:b]
        return xp.asnumpy(phi) if gpu else phi

    late = (t > 34.0) & (t < 42.0)
    lo, hi = 0.0, 20.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        pA_ = march_1d(-x0, +k0, mid); w_ = np.abs(pA_[late]) ** 2
        if w_[x[late] >= 0].sum() / max(w_.sum(), 1e-30) > 0.5: lo = mid
        else: hi = mid
    dm2 = 0.5 * (lo + hi)
    pA = march_1d(-x0, +k0, dm2)
    wA = np.abs(pA[late]) ** 2; Tp = float(wA[x[late] >= 0].sum() / wA.sum())
    print('делитель на кристалле (N=%d, ρ=%g): массовый барьер Δm²=%.4f — прохождение %.4f (условие ½)   %.0f с' % (
        n, rho, dm2, Tp, time.time() - T0), flush=True)

    delays = [float(v) for v in os.environ.get('DELAYS', '-14,-10,-6,-3,0,3,6,10,14').split(',')]
    rows = []; pB0 = None
    for dl in delays:
        pB = march_1d(+x0 + dl, -k0, dm2)
        if dl == 0.0: pB0 = pB
        pb = hom_probs(pA[late], pB[late], x[late], +1)
        pf = hom_probs(pA[late], pB[late], x[late], -1)
        pd = hom_probs(pA[late], pB[late], x[late], 0)
        rows.append((dl, pb[2], pf[2], pd[2], pb[0], pb[1]))
        ov = math.exp(-dl * dl / (4 * sig * sig))
        print('задержка %+5.1f: совпадения — бозоны %.4f (эталон %.4f), фермионы %.4f (%.4f), различимые %.4f' % (
            dl, pb[2], 0.5 * (1 - ov), pf[2], 0.5 * (1 + ov), pd[2]), flush=True)

    r0 = [r_ for r_ in rows if r_[0] == 0.0][0]
    print('== при одновременном приходе (кристалл): бозоны %.4f (провал ХОМ → 0), фермионы %.4f (→ 1), различимые %.4f   %.0f с' % (
        r0[1], r0[2], r0[3], time.time() - T0), flush=True)

    if os.environ.get('VOLSAVE') and pB0 is not None:
        # 2D кадры |ψ(x1, x2)|² на регулярной сетке по x для 3D показа (x1, x2, t)
        nx = 64; xg = np.linspace(-26.0, 26.0, nx)
        ts = np.linspace(6.0, 42.0, 24)
        fr = []
        for tc in ts:
            m_ = np.abs(t - tc) < 0.8
            if not m_.any():
                fr.append(np.zeros((2, nx, nx), np.float32)); continue
            K = np.exp(-0.5 * ((xg[:, None] - x[m_][None, :]) / 0.7) ** 2)
            Ks = np.maximum(K.sum(1), 1e-12)
            a_ = (K @ pA[m_]) / Ks; b_ = (K @ pB0[m_]) / Ks
            fr.append(np.stack([np.abs(np.outer(a_, b_) + sg * np.outer(b_, a_)) ** 2 for sg in (+1, -1)]).astype(np.float32))
        fr = np.array(fr, dtype=np.float32)
        np.savez_compressed(os.environ['VOLSAVE'], rows=np.array(rows), frames=fr[::3], st=np.moveaxis(fr, 0, -1), ts=ts[::3], T=Tp)
