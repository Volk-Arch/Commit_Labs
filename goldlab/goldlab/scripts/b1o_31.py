"""B1 на операторе из порядка (журнал `track31-doc` §206): нелинейный вакуум спаривания по плоскостям, как `vac3_31` (§150), но тонкий оператор — из порядка (§192: счётная координата,
синк-производная, без Вильсона и без M). Энергия моря −½Σ|λ| (конечная амплитуда — без инфракрасной беды §204) как функция сил спаривания ε_j·((y_{2j}y_{2j+1})² − ср.)·Γ₇;
скан по радиусу ρ и углу φ в плоскости расщепления: ε = ε₀(1,1,1) + ρ(cos φ·u₁ + sin φ·u₂), u₁ = (1,1,−2)/√6, u₂ = (1,−1,0)/√2. Печать: ΔE(ρ, φ), лучший угол, массы видов."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
TAU = (1 + 5 ** 0.5) / 2; ab = np.abs(Y)
key = {tuple(v): i for i, v in enumerate(I)}; Ds = []
for a in range(6):
    rows, cols, vals = [], [], []; seen = set()
    for i, v in enumerate(I):
        if i in seen: continue
        ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
        ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
        for x, p in enumerate(ch):
            for z, q in enumerate(ch):
                if x != z: rows.append(p); cols.append(q); vals.append((-1) ** (x - z) / (x - z))
    Ds.append(sp.csr_matrix((vals, (rows, cols)), shape=(n, n)))
Hn = sum(sp.kron(1j * Ds[a], sp.csr_matrix(G[a])) for a in range(6)).tocsr(); Hn = (Hn + Hn.conj().T) / 2
Hn = sum(sp.kron(1j * Ds[a], sp.csr_matrix(G[a])) for a in range(6)).tocsr(); Hn = (Hn + Hn.conj().T) / 2
Pj = []
for j in range(3):
    p_ = Y[:, 2*j]**2 * Y[:, 2*j+1]**2; Pj.append((sp.kron(sp.diags(p_ - p_.mean()), sp.identity(d)) @ G7).tocsr())
blk = {}
for kk, B in Bs.items():
    h = (B.conj().T @ (Hn @ B)).toarray(); blk[kk] = ((h + h.conj().T) / 2, [(B.conj().T @ (P_ @ B)).toarray() for P_ in Pj])
spec_of = {kk: [j for j in range(3) if kk[j] in (3, 5)] for kk in blk}
print('блоки готовы: секторов %d   %.0f с' % (len(blk), time.time() - T0), flush=True)
E0B = float(os.environ.get('E0', '0.0'))
def evalE(eps):
    E = 0.0; low = {0: 1e9, 1: 1e9, 2: 1e9}; zl = 1e9
    for kk, (h, Pb) in blk.items():
        ev = la.eigvalsh(h - sum(e_ * P_ for e_, P_ in zip(eps, Pb))); E += -0.5 * np.abs(ev).sum(); zl = min(zl, np.abs(ev).min())
        for s_ in spec_of[kk]: low[s_] = min(low[s_], np.abs(ev).min())
    return E, [low[0], low[1], low[2]], zl
u1 = np.array([1, 1, -2]) / math.sqrt(6); u2 = np.array([1, -1, 0]) / math.sqrt(2)
E0, m0, z0 = evalE(np.array([E0B] * 3)); print('опора ε₀ = %.3f: наименьшее |λ| %.3e   %.0f с' % (E0B, z0, time.time() - T0), flush=True)
for eb_ in [float(x) for x in os.environ.get('EBS', '-0.1,0.1').split(',')]:
    E, m, z = evalE(np.array([E0B + eb_] * 3)); print('общее Δε = %+.3f: ΔE = %+.4f   %.0f с' % (eb_, E - E0, time.time() - T0), flush=True)
for rho in [float(x) for x in os.environ.get('RHOS', '0.05,0.1,0.2').split(',')]:
    row = []
    for k in range(12):
        ph = k * math.pi / 6; e = E0B + rho * (math.cos(ph) * u1 + math.sin(ph) * u2); E, m, z = evalE(e); row.append((ph, E - E0, m))
    dE = np.array([r_[1] for r_ in row]); kb = int(np.argmin(dE)); eb = E0B + rho * (math.cos(row[kb][0]) * u1 + math.sin(row[kb][0]) * u2)
    print('ρ = %.2f: ΔE по углу (0°…330°, шаг 30°): %s; среднее %+.4f, размах %.4f; минимум при φ = %d° ⇒ ε = (%.3f, %.3f, %.3f); наименьшие |λ| по видам %s   %.0f с'
          % (rho, ' '.join('%+.3f' % x for x in dE), dE.mean(), dE.max() - dE.min(), round(math.degrees(row[kb][0])), *eb, ' '.join('%.2e' % x for x in row[kb][2]), time.time() - T0), flush=True)
print('B1-порядок: готово   %.0f с' % (time.time() - T0))
