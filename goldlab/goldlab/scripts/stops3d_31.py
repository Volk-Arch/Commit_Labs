"""Ветвь 3 + 6: лестница поколений на настоящей бегущей ветви с тремя толстыми измерениями (журнал `track31-doc` §275) — продолжение ряда D = 1 (`stops10_31`),
D = 2 (`stops2d_31`) к D = 3, чтобы понять, куда идёт отношение «ветвь / оценка первого порядка» (§272) по пути к нашему D = 4.
События — точки (x₁, x₂, x₃) куба [0, X]³, тень |x′|² < R²; тонкий мир события — метки с |y′|² < R² − |x′|² (только семейства, NLEV = 1, как §249).
Спинор 16 = тонкий 8 ⊗ C²: тонкие Γ_a ⊗ 1, толстые Γ₇ ⊗ σ₁, σ₂, σ₃ (все антикоммутируют). Толстая нить оси μ для оболочки s — события одного ряда, у которых мир содержит
оболочку s; синк по номеру; перенос — перекрытия семейств O[w, w′][s]. Спаривание C = U ⊗ σ₂ (C Γ* C† = Γ для всех девяти). Ветвь — моды малых |E| с наибольшим весом
плоских волн вдоль оси 1. Масса слоя k — первый порядок спаривания на ветви (как §254–256), правила: шар (|x′|² + |y′|² < r_k²) и раздельно (|x′|² < r_k², |y′|² < r_k²)."""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
os.environ['NLEV'] = '1'
src = open(os.path.join(_D, 'transport_31.py'), encoding='utf-8').read(); src = src[:src.index('# цепочка событий')]
g = {'__file__': os.path.join(_D, 'transport_31.py'), '__name__': 'tr'}; exec(compile(src, 'transport_31.py', 'exec'), g)
WS, O, sh, edges, NW, R0, R2, TAU, y2, G = (g[k] for k in ('WS', 'O', 'sh', 'edges', 'NW', 'R0', 'R2', 'TAU', 'y2', 'G'))
d = 8; S = [np.array(m, complex) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
XM = float(os.environ.get('XM3', '6.5'))
def chain(lo, hi):
    out = []
    for b_ in range(int(-hi / TAU) - 4, int(hi / TAU) + 5):
        for a_ in range(int(np.floor(b_ / TAU - R0)) - 1, int(np.ceil(b_ / TAU + R0)) + 2):
            xp = a_ - b_ / TAU; x = a_ + b_ * TAU
            if abs(xp) < R0 and lo <= x <= hi: out.append((x, xp))
    return sorted(out)
C1 = chain(0, XM)
ev = [(x1, x2, x3, p1, p2, p3) for x1, p1 in C1 for x2, p2 in C1 for x3, p3 in C1 if p1 * p1 + p2 * p2 + p3 * p3 < R2]
L = len(ev); xp2 = np.array([e[3] ** 2 + e[4] ** 2 + e[5] ** 2 for e in ev]); wid = np.array([max(i for i in range(NW) if edges[i] < R2 - r) for r in xp2])
dd = 16; N = dd * L; print('событий %d в кубе [0, %g]³; состояний %d   %.0f с' % (L, XM, N, time.time() - T0), flush=True)
G7 = np.eye(d, dtype=complex)
for g_ in G: G7 = G7 @ g_
G7 = G7 / np.sqrt(complex((G7 @ G7)[0, 0])); G7 = (G7 + G7.conj().T) / 2
H = np.zeros((N, N), complex)
for mu in range(3):
    oth = [a for a in range(3) if a != mu]; rows = {}
    for i, e in enumerate(ev): rows.setdefault((round(e[oth[0]], 9), round(e[oth[1]], 9)), []).append(i)
    for idx in rows.values():
        idx = sorted(idx, key=lambda i: ev[i][mu])
        for s in range(NW):
            thr = [i for i in idx if wid[i] >= s]
            for p_, i in enumerate(thr):
                for q_, j in enumerate(thr):
                    if p_ != q_: H[dd * i:dd * i + dd, dd * j:dd * j + dd] += 1j * ((-1) ** (p_ - q_) / (p_ - q_)) * np.kron(O[wid[i], wid[j]][s], S[mu])
H = (H + H.conj().T) / 2; print('оператор собран   %.0f с' % (time.time() - T0), flush=True)
def Umat(eps):
    for r in range(7):
        for Sx in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in Sx: M = M @ G[i]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G): return M
U = Umat(1); GAM = [np.kron(g_, np.eye(2)) for g_ in G] + [np.kron(G7, s_) for s_ in S]; Cc = np.kron(U, S[1])
print('C = U ⊗ σ₂: C Γ* C† = +Γ для всех девяти — %s' % all(np.allclose(Cc @ Ga.conj() @ Cc.conj().T, Ga) for Ga in GAM), flush=True)
x1 = np.array([e[0] for e in ev]); Lx = x1.max() - x1.min()
e0, V0 = la.eigh(H, subset_by_value=(-0.2, 0.2), driver='evr', overwrite_a=True); del H
print('собственные |E| < 0.2: %d   %.0f с' % (len(e0), time.time() - T0), flush=True)
Sw = {(a_, b_): np.kron(np.einsum('lam,lan->mn', WS[a_][1].conj(), WS[b_][1]), np.eye(2)) for a_ in range(NW) for b_ in range(NW)}
xf = np.repeat(x1, dd); sel = set()
for jk in (1, 2, 3):
    k = 2 * np.pi * jk / Lx; Wk = np.exp(-1j * k * xf)[:, None] * V0
    SbW = np.zeros_like(Wk)
    for i in range(L):
        acc = np.zeros((dd, Wk.shape[1]), complex)
        for j in range(L): acc += Sw[wid[i], wid[j]] @ Wk[dd * j:dd * j + dd]
        SbW[dd * i:dd * i + dd] = acc
    Aw = np.real(np.sum(Wk.conj() * SbW, 0)); sel.update(np.argsort(-Aw)[:32].tolist())
Vb = V0[:, sorted(sel)]; print('мод ветви %d (|E| %.3f … %.3f)   %.0f с' % (Vb.shape[1], np.abs(e0[sorted(sel)]).min(), np.abs(e0[sorted(sel)]).max(), time.time() - T0), flush=True)
UPw = [np.einsum('ab,lbn->lan', U, WS[w][1].conj()) for w in range(NW)]
def pert(fev):
    M = 0
    for i in range(L):
        f = fev(i)
        if not f.any(): continue
        P = WS[wid[i]][1]; Dl = np.kron(P.reshape(-1, 8).conj().T @ (UPw[wid[i]] * f[:, None, None]).reshape(-1, 8), S[1])
        M = M + Vb[dd * i:dd * i + dd].conj().T @ Dl @ Vb[dd * i:dd * i + dd].conj()
    return la.svdvals(M).max()
for rule in ('ball', 'sep'):
    rows = []
    for k in range(4):
        rk2 = R2 * TAU ** (-2 * k)
        fev = (lambda i: ((rk2 - xp2[i] - y2) > 0).astype(float)) if rule == 'ball' else (lambda i: float(xp2[i] < rk2) * (y2 < rk2).astype(float))
        rows.append(pert(fev))
    r_ = np.array(rows) / rows[0]
    print('ветвь 3 + 6, %s: %s (шаги ×%.0f, ×%.0f, ×%.0f)   %.0f с' % ('шар' if rule == 'ball' else 'раздельно', ' : '.join('%.2e' % x for x in r_), r_[0] / r_[1], r_[1] / r_[2], r_[2] / r_[3], time.time() - T0), flush=True)
print('ветвь 3 + 6: готово   %.0f с' % (time.time() - T0))
