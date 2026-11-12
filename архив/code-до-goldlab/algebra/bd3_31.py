"""Ш2в: кинетика как функция Грина из порядка — связи кристалла как безмассовый пропагатор (Джонстон), масса — вес вершины (журнал `track31-doc` §120).
Вместо дифференциального оператора (Лаплас/Дирак на графе, Бенинкаса — Доукер) — сумма по цепочкам связей: K = aL + a²b·L² + …, b = −m²/ρ. В 4D у посева связь ⟨L(x,y)⟩ = e^{−v}
сжимается к δ(τ²) (норма a = √ρ/(2π√6)), а двухзвенные пути ⟨L²(x,y)⟩ → 3π для любых τ ≫ шага (свёртка δ(τ²)*δ(τ²) = θ/(8π) — постоянная): тогда a²b·L² = −m²/(8π) — член
порядка m² массивного запаздывающего пропагатора. Это не требует весов, удвоителей и устойчивости явной схемы. Проверяем на 4D-кристалле: (1) норма связи ∫D₀v^{−1/2}dv;
(2) постоянна ли ⟨L²⟩ по τ и Лоренцу и равна ли 3π·(c_посев/c_кристалл)²."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.core import crystal
from ga1_31 import r_for, lorentz

def run(kind, rho, seed, tau_max, eta_max, anc_t=float(os.environ.get('ANCT', '1.0')), anc_x=float(os.environ.get('ANCX', '2.0')), boost=0.3):
    rs = np.random.default_rng(2000 + seed); Lam = lorentz(rs, boost); E = math.cosh(boost) + math.sinh(boost)
    Tc = tau_max * math.cosh(eta_max); R0 = (Tc + anc_x + anc_t + 1.5) * E; box = [(-R0, R0)] * 4
    if kind == 'crystal':
        r = r_for(rho); v = rs.normal(size=4); sh = v / np.linalg.norm(v) * r * 0.9 * rs.random() ** 0.25; X = crystal(box, r, shift=sh)
    else:
        n = rs.poisson(rho * (2 * R0) ** 4); X = rs.uniform(-R0, R0, (n, 4))
    Y = X @ Lam.T; Y[:, 0] -= rs.uniform(0, 1)
    keep = (Y[:, 0] < anc_t + 0.1) & (Y[:, 0] > -anc_t - Tc - 0.1) & (np.abs(Y[:, 1:]).max(1) < anc_x + Tc + 0.1); Y = Y[keep]
    anc = np.nonzero((np.abs(Y[:, 0]) < anc_t) & (np.sqrt((Y[:, 1:] ** 2).sum(1)) < anc_x))[0]
    out = []
    for a in anc:
        d = Y[a] - Y; dt = d[:, 0]; s2 = dt ** 2 - (d[:, 1:] ** 2).sum(1)
        cone = np.nonzero((dt > 0) & (s2 > 1e-12) & (dt <= Tc))[0]
        if len(cone) < 2: continue
        Z = Y[cone]; tau = np.sqrt(s2[cone]); eta = np.arccosh(np.clip(dt[cone] / tau, 1, None)); sel = np.nonzero((tau <= tau_max) & (eta <= eta_max))[0]
        def prec(A, B):                                                                       # A[i] ≺ B[j]
            out = np.zeros((len(A), len(B)), bool)
            for c0 in range(0, len(A), 512):
                dd = B[None, :, :] - A[c0:c0 + 512, None, :]; out[c0:c0 + 512] = (dd[..., 0] > 0) & (dd[..., 0] ** 2 - (dd[..., 1:] ** 2).sum(-1) > 1e-12)
            return out
        Pzz = prec(Z, Z); nb_x = Pzz.sum(1); Zx = np.nonzero(nb_x == 0)[0]                    # связи якоря: в конусе нет w с z ≺ w
        A_ = Pzz[sel][:, Zx]                                                                  # y ≺ z, z — связь якоря
        between = Pzz[sel].astype(np.float32) @ Pzz[:, Zx].astype(np.float32)                # событий между y и z
        L2 = (A_ & (between < 0.5)).sum(1); lkx = (nb_x == 0)[sel]
        out.append(np.column_stack([tau[sel], eta[sel], L2, lkx]))
    return np.concatenate(out), len(anc)

if __name__ == '__main__':
    T0 = time.time(); nw = int(os.environ.get('NW', '6')); tmax = float(os.environ.get('TMAX', '4.0')); emax = float(os.environ.get('EMAX', '0.8')); rho = 1.0
    for kind in ('poisson', 'crystal'):
        R, NA = [], 0
        for s in range(nw):
            r, na = run(kind, rho, s, tmax, emax); R.append(r); NA += na
        R = np.concatenate(R); tau, eta, L2, lk = R.T; v = rho * math.pi * tau ** 4 / 24
        S = math.sinh(2 * emax) / 4 - emax / 2; c0 = np.sum(lk * v ** -0.5) / (NA * 24 * S)
        edges = np.arange(0.5, tmax + 1e-9, 0.5); rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (tau >= lo) & (tau < hi)
            if m.sum() > 5:
                mlo, mhi = m & (eta < emax / 2), m & (eta >= emax / 2)
                rows.append('τ %.1f–%.1f: %.2f ± %.2f (быстрота ниже/выше %.2f / %.2f)' % (lo, hi, L2[m].mean(), L2[m].std() / math.sqrt(m.sum()), L2[mlo].mean() if mlo.sum() else np.nan, L2[mhi].mean() if mhi.sum() else np.nan))
        print('Ш2в. %s: якорей %d, пар %d. Норма связи c = ∫D₀v^{−1/2}dv = %.3f (посев: √π = 1.772). Двухзвенные пути ⟨L²⟩ по τ: %s   %.0f с'
              % ('посев' if kind == 'poisson' else 'кристалл', NA, len(R), c0, '; '.join(rows), time.time() - T0), flush=True)
