"""М5, продолжение (журнал `track31-doc` §239): где морю выгодны две части бидублета — «10» (U†, лептон = кварк) и «15» (U†J, B − L, множитель −3 Джорджи — Ярлскога).
Если их выгодные тонкие профили сидят на разной глубине, отношение лептон/кварк меняется от слоя к слою (текстура 1, 3, 1/3 — §233, поправка) без ручек. Счёт: Намбу (частица–частица)
на тонком операторе порядка, 64 сектора; Δ = a·diag f(ℓ) ⊗ M, M = U (канал 10) или U·J (канал 15); профили — индикаторы всех типов меток (n₀, n_{τ⁻¹}, n₁, n_τ) по оболочкам |y′|²;
выигрыш моря ΔE/(a²Σf²) — какой глубине (|y′|²) выгоден каждый канал."""
import os, sys, time, numpy as np, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
src = open(os.path.join(_D, 'nambu_31.py'), encoding='utf-8').read(); src = src[:src.index("ab = np.abs(Y)")]
g = {'__file__': os.path.join(_D, 'nambu_31.py'), '__name__': 'nb'}; exec(compile(src, 'nambu_31.py', 'exec'), g)
Bs, keys, Bc, partner, Umat, E_bdg, E0, n, d, y2, tid, types, G = g['Bs'], g['keys'], g['Bc'], g['partner'], g['Umat'], g['E_bdg'], g['E0'], g['n'], g['d'], g['y2'], g['tid'], g['types'], g['G']
J = sum(1j * G[2 * j] @ G[2 * j + 1] / 2 for j in range(3)); U = Umat(1); a = float(os.environ.get('A', '0.3'))
TYPES = [t for t in types if (tid == types.index(t)).sum() > 0]
import scipy.linalg as la
hb = g['hb']
pairs, _ = partner(sp.kron(sp.identity(n), sp.csr_matrix(U)).tocsr())                     # J коммутирует с поворотами плоскостей ⇒ пары секторов те же, что у U
Bcsr = {k: Bs[k].tocsr() for k in keys}; Bccsr = {k: Bc[k].tocsr() for k in keys}
def E_type(t, Mx):
    rows = np.concatenate([np.arange(l * d, l * d + d) for l in np.where(tid == types.index(t))[0]]); Mbig = sp.kron(sp.identity(len(rows) // d), sp.csr_matrix(Mx)).tocsr()
    E = 0.0; gap = 1e9
    for k in keys:
        kp = pairs[k][0]; Dk = (Bcsr[k][rows].conj().T @ (Mbig @ Bccsr[kp][rows])); Dk = a * (Dk.toarray() if sp.issparse(Dk) else np.asarray(Dk))
        M = np.block([[hb[k], Dk], [Dk.conj().T, -hb[kp].conj()]]); ev = la.eigvalsh((M + M.conj().T) / 2); E += -0.25 * np.abs(ev).sum(); gap = min(gap, np.abs(ev).min())
    return E, gap
CH = os.environ.get('CH', '10,15').split(',')
for nm, Mx in [x for x in (('10 (U†)', U), ('15 (U†J)', U @ J)) if x[0].split()[0] in CH]:
    bij = len(set(v[0] for v in pairs.values())) == len(keys); res = []
    for t in TYPES:
        f = (tid == types.index(t)).astype(float); E, gp = E_type(t, Mx); yy = y2[f > 0][0]; res.append((yy, t, (E - E0) / f.sum() / a ** 2, gp))
        print('   … %s тип %d%d%d%d (|y′|² = %.3f): %+.4f, щель %.4f   %.0f с' % (nm, *t, yy, res[-1][2], gp, time.time() - T0), flush=True)
    res.sort()
    print('канал %s (пары секторов взаимно однозначны: %s), a = %g — выигрыш моря ΔE/(a²Σf²) по типам, от центра к краю:' % (nm, bij, a), flush=True)
    for yy, t, e, gp in res: print('   |y′|² = %.3f, тип %d%d%d%d: %+.4f (щель нулей %.4f)' % (yy, *t, e, gp), flush=True)
    best = min(res, key=lambda q: q[2]); print('   выгоднее всего: тип %d%d%d%d, |y′|² = %.3f   %.0f с' % (*best[1], best[0], time.time() - T0), flush=True)
print('каналы 10 и 15: готово   %.0f с' % (time.time() - T0))
