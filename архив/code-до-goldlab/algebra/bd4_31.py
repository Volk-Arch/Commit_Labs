"""Ш2г: лоренц-инвариантность связей кристалла — плотность связей на единицу гиперболического объёма по быстроте (журнал `track31-doc` §120).
У посева плотность связей ⟨L⟩ = e^{−v} и не зависит от быстроты η (ρd⁴y = 24·dv·sinh²η dη на единицу телесного угла/4π). Кристалл статистически лоренц-инвариантен на больших объёмах (окно — шар);
вопрос — на масштабе шага: связи — самая местная структура порядка, на ней стоит любая кинетика из порядка. Меряем c(η) = ∫D₀(v; η) v^{−1/2} dv и ∫D₀ dv по полосам η, без случайного буста мира (рамка кристалла)
и со случайным бустом."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.core import crystal
from ga1_31 import r_for, lorentz

def links(kind, rho, seed, eta_max, boost, tau_max=1.6, anc=1.5):
    rs = np.random.default_rng(3000 + seed); Lam = lorentz(rs, boost) if boost > 0 else np.eye(4); E = math.cosh(boost) + math.sinh(boost)
    Tc = tau_max * math.cosh(eta_max); R0 = (Tc + 2 * anc + 1.5) * E; box = [(-R0, R0)] * 4
    if kind == 'crystal':
        r = r_for(rho); v = rs.normal(size=4); sh = v / np.linalg.norm(v) * r * 0.9 * rs.random() ** 0.25; X = crystal(box, r, shift=sh)
    else:
        n = rs.poisson(rho * (2 * R0) ** 4); X = rs.uniform(-R0, R0, (n, 4))
    Y = X @ Lam.T
    keep = (Y[:, 0] < anc + 0.1) & (Y[:, 0] > -anc - Tc - 0.1) & (np.abs(Y[:, 1:]).max(1) < anc + Tc + 0.1); Y = Y[keep]
    A = np.nonzero((np.abs(Y[:, 0]) < anc) & (np.sqrt((Y[:, 1:] ** 2).sum(1)) < anc))[0]; out = []
    for a in A:
        d = Y[a] - Y; dt = d[:, 0]; s2 = dt ** 2 - (d[:, 1:] ** 2).sum(1); cone = np.nonzero((dt > 0) & (s2 > 1e-12) & (dt <= Tc + 1e-9))[0]
        Z = Y[cone]; dz = Z[None, :, :] - Z[:, None, :]; P = (dz[..., 0] > 0) & (dz[..., 0] ** 2 - (dz[..., 1:] ** 2).sum(-1) > 1e-12)
        lk = P.sum(1) == 0; tau = np.sqrt(s2[cone]); eta = np.arccosh(np.clip(dt[cone] / tau, 1, None)); sel = lk & (tau <= tau_max) & (eta <= eta_max)
        out.append(np.column_stack([rho * math.pi * tau[sel] ** 4 / 24, eta[sel]]))
    return np.concatenate(out), len(A)

if __name__ == '__main__':
    T0 = time.time(); nw = int(os.environ.get('NW', '6')); emax = float(os.environ.get('EMAX', '2.0')); edges = np.linspace(0, emax, 9)
    S = lambda e: math.sinh(2 * e) / 4 - e / 2
    for kind, boost in (('poisson', 0.0), ('crystal', 0.0), ('crystal', 0.6)):
        R, NA = [], 0
        for s in range(nw):
            r, na = links(kind, 1.0, s, emax, boost); R.append(r); NA += na
        R = np.concatenate(R); v, eta = R.T; rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (eta >= lo) & (eta < hi); H = NA * 24 * (S(hi) - S(lo))
            rows.append('%.2f–%.2f: %.2f / %.2f' % (lo, hi, np.sum(m) / H, np.sum(v[m] ** -0.5) / H))
        print('Ш2г. %s%s: якорей %d, связей (τ ≤ 1.6) %d; по полосам быстроты ∫D₀dv / ∫D₀v^{−1/2}dv (посев: 1 / 1.772): %s   %.0f с'
              % ('посев' if kind == 'poisson' else 'кристалл', '' if boost == 0 else ' (случайный буст ≤ %.1f)' % boost, NA, len(v), '; '.join(rows), time.time() - T0), flush=True)
