"""Ш2д: с какого размера интервала порядок кристалла становится лоренц-инвариантным (журнал `track31-doc` §120).
Для пар x ≻ y с ровно k событиями внутри — число таких пар на единицу гиперболического объёма n_k(η) по полосам быстроты η (рамка кристалла, без буста). У посева n_k = 1 при любых k и η.
Разброс σ_k = std_η n_k / mean_η n_k — мера анизотропии на масштабе k событий (объём ромба ≈ k + 1 шагов⁴). Масштаб, где σ_k падает до шума, — масштаб, с которого кристалл «лоренцев»."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.core import crystal
from ga1_31 import r_for

def run(kind, seed, vmax, eta_max, anc=float(os.environ.get('ANC', '1.2')), rho=1.0):
    rs = np.random.default_rng(4000 + seed); tau_max = (24 * vmax / (math.pi * rho)) ** 0.25; Tc = tau_max * math.cosh(eta_max); R0 = Tc + 2 * anc + 1.0; box = [(-R0, R0)] * 4
    if kind == 'crystal':
        r = r_for(rho); v = rs.normal(size=4); sh = v / np.linalg.norm(v) * r * 0.9 * rs.random() ** 0.25; X = crystal(box, r, shift=sh)
    else:
        n = rs.poisson(rho * (2 * R0) ** 4); X = rs.uniform(-R0, R0, (n, 4))
    Y = X[(X[:, 0] < anc + 0.1) & (X[:, 0] > -anc - Tc - 0.1) & (np.abs(X[:, 1:]).max(1) < anc + Tc + 0.1)]
    A = np.nonzero((np.abs(Y[:, 0]) < anc) & (np.sqrt((Y[:, 1:] ** 2).sum(1)) < anc))[0]; out = []
    for a in A:
        d = Y[a] - Y; dt = d[:, 0]; s2 = dt ** 2 - (d[:, 1:] ** 2).sum(1); cone = np.nonzero((dt > 0) & (s2 > 1e-12) & (dt <= Tc + 1e-9))[0]
        tau = np.sqrt(s2[cone]); eta = np.arccosh(np.clip(dt[cone] / tau, 1, None)); sel = np.nonzero((tau <= tau_max) & (eta <= eta_max))[0]
        Z = Y[cone]; ys = Z[sel]; cnt = np.empty(len(sel), int)
        for c0 in range(0, len(sel), 128):
            dz = Z[None, :, :] - ys[c0:c0 + 128, None, :]; cnt[c0:c0 + 128] = ((dz[..., 0] > 0) & (dz[..., 0] ** 2 - (dz[..., 1:] ** 2).sum(-1) > 1e-12)).sum(1)
        out.append(np.column_stack([rho * math.pi * tau[sel] ** 4 / 24, eta[sel], cnt]))
    return np.concatenate(out), len(A)

if __name__ == '__main__':
    T0 = time.time(); nw = int(os.environ.get('NW', '4')); vmax = float(os.environ.get('VMAX', '40')); emax = float(os.environ.get('EMAX', '1.2')); nb = 6
    edges = np.linspace(0, emax, nb + 1); S = lambda e: math.sinh(2 * e) / 4 - e / 2; kb = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63)]
    for kind in ('poisson', 'crystal'):
        R, NA = [], 0
        for s in range(nw):
            r, na = run(kind, s, vmax, emax); R.append(r); NA += na
        R = np.concatenate(R); v, eta, k = R.T; rows = []
        for k0, k1 in kb:
            n = np.array([np.sum((k >= k0) & (k <= k1) & (eta >= lo) & (eta < hi)) / (NA * 24 * (S(hi) - S(lo))) / (k1 - k0 + 1) for lo, hi in zip(edges[:-1], edges[1:])])
            cnt = np.array([np.sum((k >= k0) & (k <= k1) & (eta >= lo) & (eta < hi)) for lo, hi in zip(edges[:-1], edges[1:])])
            noise = np.mean(1 / np.sqrt(np.maximum(cnt, 1)))
            rows.append('k %d–%d: σ = %.2f (шум %.2f; по полосам %s)' % (k0, k1, n.std() / n.mean(), noise, ' '.join('%.2f' % z for z in n)))
        print('Ш2д. %s (рамка мира, без буста): якорей %d, пар %d (v ≤ %g, быстрота ≤ %.1f). Анизотропия по быстроте: %s   %.0f с'
              % ('посев' if kind == 'poisson' else 'кристалл', NA, len(R), vmax, emax, '; '.join(rows), time.time() - T0), flush=True)
