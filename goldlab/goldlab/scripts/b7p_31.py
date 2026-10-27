"""B1 + B7 (журнал `track31-doc` §208): тонкий профиль бидублета из моря башни. Член f(ℓ)·Γ₇ ⊗ (γ·n)_толст — компонента бидублета (сдвиг толстой тени n с тонким профилем f); его спектр
вместе с оператором из порядка = спектр H ± f·Γ₇ в 8-мерном тонком спиноре (× кратность), поэтому счёт — тонкий. Профили — индикаторы 19 типов меток (n₀, n_{τ⁻¹}, n₁, n_τ); конечная амплитуда a
(почти нулевые моды — 8 нулей семейства — не ломают энергию, в отличие от второй производной). Выход: ΔE(a) на метку типа и на единицу цены Σφ²·w (метка весит числом своих 4D-событий ∝ w)."""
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
Hn = sum(sp.kron(1j * Ds[a], sp.csr_matrix(G[a])) for a in range(6)).tocsr(); Hn = (Hn + Hn.conj().T) / 2
hb = {}
for kk, B in Bs.items():
    h = (B.conj().T @ (Hn @ B)).toarray(); hb[kk] = (h + h.conj().T) / 2
def typ(r): return (int((r < 1e-6).sum()), int((np.abs(r - 1 / TAU) < 1e-6).sum()), int((np.abs(r - 1) < 1e-6).sum()), int((np.abs(r - TAU) < 1e-6).sum()))
tl = [typ(r_) for r_ in ab]; types = sorted(set(tl)); tid = np.array([types.index(t_) for t_ in tl])
wn = w / w.max()
def E_of(phi, a):
    P = (sp.kron(sp.diags(phi), sp.identity(d)) @ G7).tocsr(); E = 0.0; zl = 1e9
    for kk, B in Bs.items():
        ev = la.eigvalsh(hb[kk] + a * (B.conj().T @ (P @ B)).toarray()); E += -0.5 * np.abs(ev).sum(); zl = min(zl, np.abs(ev).min())
    return E, zl
E0, _ = E_of(np.zeros(n), 0.0); print('секторы готовы, E(0) = %.3f   %.0f с' % (E0, time.time() - T0), flush=True)
AS = [float(x) for x in os.environ.get('AS', '0.1,0.3,1').split(',')]
profs = [('постоянный', np.ones(n))] + [('%d%d%d%d' % types[t], (tid == t).astype(float)) for t in range(len(types))]
if os.environ.get('MEANFREE'):                                       # §203: постоянная часть профиля — перенос окна, ненаблюдаема ⇒ профили без среднего
    fpl = sum(Y[:, 2*j]**2 * Y[:, 2*j+1]**2 for j in range(3))
    profs = [('спаривание B1', fpl)] + [p_ for p_ in profs[1:]]
    profs = [(nm, phi - phi.mean()) for nm, phi in profs]
for nm, phi in profs:
    row = []
    for a in AS:
        E, zl = E_of(phi, a); row.append((E - E0, zl))
    nl = (phi ** 2).sum(); cw = (phi ** 2 * wn).sum()
    print('%-13s Σφ² %8.1f: ΔE/Σφ² %s | ΔE/(Σφ²w) %s | масса семейства (наим. |λ|) %s   %.0f с' % (nm, nl, ' '.join('%+.4f' % (x[0] / nl) for x in row),
          ' '.join('%+.3f' % (x[0] / cw) for x in row), ' '.join('%.3f' % x[1] for x in row), time.time() - T0), flush=True)
print('B7-профиль: готово   %.0f с' % (time.time() - T0))
