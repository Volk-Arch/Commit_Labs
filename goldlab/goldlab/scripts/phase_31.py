"""Фаза частей 10 и 15 на море ВСЕГО кристалла (журнал `track31-doc` §248; п. 7.1 разбора `00-РАЗБОР-28-окт-масса`: решает первое поколение).
Δ = a·(f₁₀ ⊗ U) + b·e^{iφ}·(f₁₅ ⊗ U·J), Намбу на тонком операторе порядка, 64 сектора (как `chan15_31`), a = 0.3. Случаи: 10 ровный по всему миру, 15 — на оболочке τ⁻²
(|y′|² = 0.382, тип 5001, 12 меток — обод мира первого поколения) или на ободе 4101; β = b/a = 0.5, 1, 2; φ = 0°, 90° (и 45° при β = 1); E(π) = E(0) по тождеству §242."""
import os, sys, time, numpy as np, scipy.sparse as sp, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
src = open(os.path.join(_D, 'chan15_31.py'), encoding='utf-8').read(); src = src[:src.index("CH = os.environ")]
g = {'__file__': os.path.join(_D, 'chan15_31.py'), '__name__': 'c15'}; exec(compile(src, 'chan15_31.py', 'exec'), g)
Bs, keys, Bc, hb, pairs, U, J, E0, n, d, tid, types, y2 = (g[k] for k in ('Bs', 'keys', 'Bc', 'hb', 'pairs', 'U', 'J', 'E0', 'n', 'd', 'tid', 'types', 'y2'))
a = 0.3
Bcsr = {k: Bs[k].tocsr() for k in keys}; Bccsr = {k: Bc[k].tocsr() for k in keys}
def blocks(f, M):
    Dfull = sp.kron(sp.diags(f), sp.csr_matrix(M)).tocsr(); out = {}
    for k in keys:
        kp = pairs[k][0]; D = Bcsr[k].conj().T @ (Dfull @ Bccsr[kp]); out[k] = D.toarray() if sp.issparse(D) else np.asarray(D)
    return out
def E(D10, D15, beta, phi):
    Et = 0.0
    for k in keys:
        kp = pairs[k][0]; Dk = a * (D10[k] + beta * np.exp(1j * phi) * D15[k])
        M = np.block([[hb[k], Dk], [Dk.conj().T, -hb[kp].conj()]]); Et += -0.25 * np.abs(la.eigvalsh((M + M.conj().T) / 2)).sum()
    return Et - E0
one = np.ones(n); D10 = blocks(one, U)
for nm, t in (('оболочка τ⁻² (5001, обод мира 13)', (5, 0, 0, 1)), ('обод 4101', (4, 1, 0, 1))):
    f15 = (tid == types.index(t)).astype(float); D15 = blocks(f15, U @ J)
    print('%s: меток %d, |y′|² = %.3f   %.0f с' % (nm, int(f15.sum()), y2[f15 > 0][0], time.time() - T0), flush=True)
    for beta in (0.5, 1.0, 2.0):
        row = [(ph, E(D10, D15, beta, np.radians(ph))) for ph in ((0, 45, 90) if beta == 1.0 else (0, 90))]
        best = min(row, key=lambda q: q[1])
        print('   β = %.1f: ΔE(φ) = %s; E(90°) − E(0°) = %+.4f; минимум при %d°   %.0f с' % (beta, ' '.join('%d°: %.4f' % r for r in row), row[-1][1] - row[0][1], best[0], time.time() - T0), flush=True)
print('фаза на всём море: готово   %.0f с' % (time.time() - T0))
