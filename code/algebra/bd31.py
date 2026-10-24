"""Ш2: действие из порядка на самом кристалле — работает ли оператор Бенинкасы — Доукера с весами посева на золотом кристалле (журнал `track31-doc` §120).
Оператор: Bφ(x) ∝ −φ(x) + Σ_{L1}φ − 9Σ_{L2}φ + 16Σ_{L3}φ − 8Σ_{L4}φ, L_i — события прошлого x, между которыми и x ровно i − 1 событий. Веса (1, −9, 16, −8) выведены для пуассоновского
посева: на постоянной B·1 конечен только потому, что у посева плотность пар с k событиями внутри на единицу объёма ромба D_k(v) = e^{−v}v^k/k! (v — объём ромба в единицах шага),
и две «моменты» f(v) = Σ C_i D_{i−1}(v) равны нулю: ∫f dv = 0 (иначе расходимость по быстроте — объём гиперболоида бесконечен) и ∫f v^{−1/2} dv = 0 (иначе расходимость ∝ T² у светового
конуса). У кристалла D_k(v) свои (он «ровнее» посева). Меряем D_k(v) на 4D-кристалле (шар тени, ρ = 1) парами событий, проверяем оба условия; если они нарушены — веса посева на кристалле
дают бесконечность, и веса надо выводить из самого кристалла (они тогда не выбор, а счёт)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.core import crystal
from ga1_31 import r_for, lorentz

C = np.array([1., -9., 16., -8.])

def pairs_world(kind, rho, seed, tau_max, eta_max, anc_t=1.0, anc_x=2.0, boost=0.3):
    rs = np.random.default_rng(1000 + seed); Lam = lorentz(rs, boost); E = math.cosh(boost) + math.sinh(boost)
    Tc = tau_max * math.cosh(eta_max); R0 = (Tc + anc_x + anc_t + 1.5) * E; box = [(-R0, R0)] * 4
    if kind == 'crystal':
        r = r_for(rho); v = rs.normal(size=4); sh = v / np.linalg.norm(v) * r * 0.9 * rs.random() ** 0.25; X = crystal(box, r, shift=sh)
    else:
        n = rs.poisson(rho * (2 * R0) ** 4); X = rs.uniform(-R0, R0, (n, 4))
    Y = X @ Lam.T; Y[:, 0] -= rs.uniform(0, 1)
    keep = (Y[:, 0] < anc_t + 0.1) & (Y[:, 0] > -anc_t - Tc - 0.1) & (np.abs(Y[:, 1:]).max(1) < anc_x + Tc + 0.1); Y = Y[keep]
    anc = np.nonzero((np.abs(Y[:, 0]) < anc_t) & (np.sqrt((Y[:, 1:] ** 2).sum(1)) < anc_x))[0]
    out_v, out_k, out_e = [], [], []
    for a in anc:
        d = Y[a] - Y; dt = d[:, 0]; s2 = dt ** 2 - (d[:, 1:] ** 2).sum(1)
        cone = np.nonzero((dt > 0) & (s2 > 1e-12) & (dt <= Tc))[0]
        if len(cone) == 0: continue
        tau = np.sqrt(s2[cone]); eta = np.arccosh(np.clip(dt[cone] / tau, 1, None))
        sel = (tau <= tau_max) & (eta <= eta_max); ys = cone[sel]
        if len(ys) == 0: continue
        Z = Y[cone]; cnt = np.empty(len(ys), int)
        for c0 in range(0, len(ys), 256):
            yy = Y[ys[c0:c0 + 256]]; dz = Z[None, :, :] - yy[:, None, :]
            cnt[c0:c0 + 256] = ((dz[..., 0] > 0) & (dz[..., 0] ** 2 - (dz[..., 1:] ** 2).sum(-1) > 1e-12)).sum(1)
        out_v.append(rho * math.pi * tau[sel] ** 4 / 24); out_k.append(cnt); out_e.append(eta[sel])
    return np.concatenate(out_v), np.concatenate(out_k), np.concatenate(out_e), len(anc)

def measure(kind, rho=1.0, nw=8, tau_max=3.6, eta_max=1.0, kmax=6):
    V, K, H, NA = [], [], [], 0
    for s in range(nw):
        v, k, e, na = pairs_world(kind, rho, s, tau_max, eta_max); V.append(v); K.append(k); H.append(e); NA += na
    V, K, H = np.concatenate(V), np.concatenate(K), np.concatenate(H)
    S = math.sinh(2 * eta_max) / 4 - eta_max / 2                      # ρ d⁴y = 24·S·dv на единицу быстроты-объёма
    return V, K, H, NA, S

def moments(V, K, NA, S, vmax, kmax=4):
    """M_k^{(j)} = ∫ D_k(v) v^j dv, D_k — пар с k внутри на якорь на dv на 24·S"""
    M0 = np.array([np.sum((K == k) & (V <= vmax)) for k in range(kmax)]) / (NA * 24 * S)
    Mh = np.array([np.sum(V[(K == k) & (V <= vmax)] ** -0.5) for k in range(kmax)]) / (NA * 24 * S)
    return M0, Mh

if __name__ == '__main__':
    T0 = time.time(); nw = int(os.environ.get('NW', '8')); tmax = float(os.environ.get('TMAX', '3.6')); emax = float(os.environ.get('EMAX', '1.0'))
    vmax = math.pi * tmax ** 4 / 24; res = {}
    from math import gamma, factorial
    P0 = np.ones(4); Ph = np.array([gamma(k + 0.5) / factorial(k) for k in range(4)])
    for kind in ('poisson', 'crystal'):
        V, K, H, NA, S = measure(kind, nw=nw, tau_max=tmax, eta_max=emax); M0, Mh = moments(V, K, NA, S, vmax); res[kind] = (V, K, H, NA, S, M0, Mh)
        lo, hi = H < emax / 2, H >= emax / 2; S1 = math.sinh(emax) / 4 - emax / 4; S2 = S - S1
        m_lo = np.array([np.sum((K == k) & lo) for k in range(4)]) / (NA * 24 * S1); m_hi = np.array([np.sum((K == k) & hi) for k in range(4)]) / (NA * 24 * S2)
        print('Ш2-1. %s: якорей %d, пар %d (τ ≤ %.1f, быстрота ≤ %.1f, v ≤ %.1f). M_k = ∫D_k dv (у посева точно 1): %s; ∫D_k v^{−1/2}dv: %s (посев: %s); '
              'лоренц-проверка M_k по половинам быстроты: %s / %s   %.0f с'
              % ('посев' if kind == 'poisson' else 'кристалл', NA, len(V), tmax, emax, vmax, ' '.join('%.3f' % x for x in M0), ' '.join('%.3f' % x for x in Mh), ' '.join('%.3f' % x for x in Ph),
                 ' '.join('%.3f' % x for x in m_lo), ' '.join('%.3f' % x for x in m_hi), time.time() - T0), flush=True)
        F0 = C @ M0; Fh = C @ Mh; scale = np.abs(C) @ M0; scaleh = np.abs(C) @ Mh
        print('Ш2-2. %s: условия весов посева (1, −9, 16, −8): Σ C_i M_{i−1} = %+.3f (из %.1f); Σ C_i M^{(−1/2)}_{i−1} = %+.3f (из %.1f)'
              % ('посев' if kind == 'poisson' else 'кристалл', F0, scale, Fh, scaleh), flush=True)
    V, K, H, NA, S, M0, Mh = res['crystal']
    edges = np.arange(0, vmax + 1e-9, 0.5); cen = (edges[1:] + edges[:-1]) / 2
    rows = []
    for k in range(4):
        h, _ = np.histogram(V[K == k], edges); D = h / (NA * 24 * S * 0.5); Dp = np.exp(-cen) * cen ** k / math.factorial(k)
        rows.append('k=%d: ' % k + ' '.join('%.2f/%.2f' % (a, b) for a, b in zip(D[:16:2], Dp[:16:2])))
    print('Ш2-3. кристалл: D_k(v) против посева по v = 0.25, 1.25, 2.25, … : ' + ' | '.join(rows), flush=True)
    np.savez(os.path.join(os.environ.get('OUT', '/tmp'), 'bd31_pairs.npz'), V=V, K=K, H=H, NA=NA, S=S)
