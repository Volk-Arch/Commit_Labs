"""А1 (журнал `track31-doc` §225): спаривание утра (B1, §206–208) в честной форме Намбу — частица–частица, канал 16·16 → 10 через тонкое зарядовое сопряжение U (`cliffC_31`),
на тонком операторе порядка (§192), по секторам поворотов. H_BdG = [[H, Δ], [Δ†, −H*]], Δ = F ⊗ U ⊗ (толстый множитель-зритель, делающий Δ антисимметричной), F = a·diag f(ℓ).
U_ε: U Γ_a* U† = ε Γ_a; ε = +1 — канал C связывает L с R (дираковская масса, §203), ε = −1 — L с L. Энергия моря E = −¼ Σ|E_BdG| (двойной счёт Намбу) против −½ Σ|λ| без спаривания;
выход: ΔE/Σf² по профилям (постоянный, обод 4101 и 3030, вершины, середины рёбер, радиальный, профиль B1) и щель нулей семейства (наим. |E|) — сравнение с одночастичными числами §208."""
import os, sys, math, time, itertools, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
src = open(os.path.join(_D, 'b7p_31.py'), encoding='utf-8').read(); src = src[:src.index("E0, _ = E_of")]
g = {'__file__': os.path.join(_D, 'b7p_31.py'), '__name__': 'b7p'}; exec(compile(src, 'b7p_31.py', 'exec'), g)
Bs, hb, Hn, G, d, n, Y, tid, types, w = g['Bs'], g['hb'], g['Hn'], g['G'], g['d'], g['n'], g['Y'], g['tid'], g['types'], g['w']
TAU = (1 + 5 ** 0.5) / 2; cp, I = g['cp'], g['I']; y2 = (cp[I] ** 2).sum(1)
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a.conj() @ M.conj().T, eps * a) for a in G): return M
keys = list(Bs); Bc = {k: Bs[k].conj().tocsc() for k in keys}
E0 = sum(-0.5 * np.abs(la.eigvalsh(hb[k])).sum() for k in keys)
print('секторов %d; E(0) = %.3f   %.0f с' % (len(keys), E0, time.time() - T0), flush=True)
def partner(Dfull):
    """для каждого сектора частиц k — сектор дырок k′, с которым Δ его связывает (проверка: ровно один)"""
    DB = {k: (Dfull @ Bc[k]) for k in keys}; out = {}
    for k in keys:
        nr = [(np.linalg.norm((Bs[k].conj().T @ DB[kp]).toarray() if sp.issparse(DB[kp]) else Bs[k].conj().T @ DB[kp]), kp) for kp in keys]
        nr.sort(reverse=True); out[k] = (nr[0][1], nr[0][0], nr[1][0] if len(nr) > 1 else 0.0)
    return out, DB
def E_bdg(Dfull, pairs, DB):
    E = 0.0; gap = 1e9
    for k in keys:
        kp = pairs[k][0]; hk = hb[k]; hh = -hb[kp].conj(); Dk = Bs[k].conj().T @ DB[kp]; Dk = Dk.toarray() if sp.issparse(Dk) else np.asarray(Dk)
        M = np.block([[hk, Dk], [Dk.conj().T, hh]]); ev = la.eigvalsh((M + M.conj().T) / 2); E += -0.25 * np.abs(ev).sum(); gap = min(gap, np.abs(ev).min())
    return E, gap
ab = np.abs(Y)
def ind(t): return (tid == types.index(t)).astype(float)
profs = [('постоянный', np.ones(n)), ('обод 4101', ind((4, 1, 0, 1))), ('обод 3030', ind((3, 0, 3, 0))), ('вершины 0006', ind((0, 0, 0, 6))), ('сер. рёбер 1005', ind((1, 0, 0, 5))),
         ('радиальный |y′|²', y2 / np.sqrt((y2 ** 2).mean())), ('профиль B1', sum(Y[:, 2*j]**2 * Y[:, 2*j+1]**2 for j in range(3)))]
AS = [float(x) for x in os.environ.get('AS', '0.1,0.3').split(',')]
for eps in [int(x) for x in os.environ.get('EPS', '1,-1').split(',')]:
    U = Umat(eps); sym = 'антисим.' if np.allclose(U, -U.T) else 'сим.'
    Dt = sp.kron(sp.identity(n), sp.csr_matrix(U)).tocsr(); pairs, DB = partner(Dt)
    leak = max(v[2] / max(v[1], 1e-30) for v in pairs.values())
    bij = len(set(v[0] for v in pairs.values())) == len(keys)
    print('ε = %+d (U %s): секторы частиц ↔ дырок — одна пара на сектор (утечка %.1e), взаимно однозначно: %s' % (eps, sym, leak, bij), flush=True)
    for nm, f in profs:
        Fd = sp.kron(sp.diags(f), sp.identity(d)).tocsr(); Dfull = (Fd @ Dt).tocsr(); DB = {k: (Dfull @ Bc[k]) for k in keys}
        row = []
        for a in AS:
            DBa = {k: a * v for k, v in DB.items()}; E, gp = E_bdg(Dfull, pairs, DBa); row.append((E - E0, gp))
        nl_ = (f ** 2).sum()
        print('  %-16s Σf² %8.1f: ΔE/Σf² %s | щель нулей %s   %.0f с' % (nm, nl_, ' '.join('%+.4f' % (r[0] / nl_ / a ** 2) for r, a in zip(row, AS)), ' '.join('%.4f' % r[1] for r in row), time.time() - T0), flush=True)
print('Намбу: готово   %.0f с' % (time.time() - T0))
