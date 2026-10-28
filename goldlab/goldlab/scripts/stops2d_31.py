"""Остановки в полном окне на бегущей ветви модели 2 + 6 (журнал `track31-doc` §255) — проверка зависимости лестницы от числа толстых измерений (§254: счёт D = 1 → 2 даёт
1 : 6.3·10⁻³ : 1.2·10⁻⁴ → 1 : 4.2·10⁻³ : 5.4·10⁻⁵). Спинор 16 = 8 ⊗ C² (`transport2d_31`); спаривание C = U ⊗ X, X ∈ {1, σ₁, σ₂, σ₃} — тот, при котором C Γ* C† = ±Γ
для всех восьми Γ с одним знаком. Ветвь — моды малых |E| с наибольшим весом плоских волн вдоль оси 1 (k₂ = 0). Профиль остановок события (r_k² − |x′|² − |y′|²)₊."""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
os.environ.setdefault('XM2', '14')
src = open(os.path.join(_D, 'transport2d_31.py'), encoding='utf-8').read(); src = src[:src.index("e, V = la.eigh(H, subset_by_value")]
g = {'__file__': os.path.join(_D, 'transport2d_31.py'), '__name__': 't2'}; exec(compile(src, 'transport2d_31.py', 'exec'), g)
gi = g['g']; H, WS, wid, L, ev, NW, R2, TAU, y2, S1, S2, dd = (g[k] for k in ('H', 'WS', 'wid', 'L', 'ev', 'NW', 'R2', 'TAU', 'y2', 'S1', 'S2', 'dd')); G, d = gi['G'], gi['d']
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G): return M
U = Umat(1); G7 = np.eye(d, dtype=complex)
for g_ in G: G7 = G7 @ g_
G7 = G7 / np.sqrt(complex((G7 @ G7)[0, 0])); G7 = (G7 + G7.conj().T) / 2
GAM = [np.kron(g_, np.eye(2)) for g_ in G] + [np.kron(G7, S1), np.kron(G7, S2)]
C = None
for nm, X in (('1', np.eye(2)), ('σ₁', S1), ('σ₂', S2), ('σ₃', np.diag([1, -1]).astype(complex))):
    Cc = np.kron(U, X); sg = [np.allclose(Cc @ Ga.conj() @ Cc.conj().T, Ga) - np.allclose(Cc @ Ga.conj() @ Cc.conj().T, -Ga) for Ga in GAM]
    print('C = U ⊗ %s: знаки C Γ* C† = %s' % (nm, sg))
    if C is None and (all(s == 1 for s in sg) or all(s == -1 for s in sg)): C, Cn = Cc, nm
print('выбрано C = U ⊗ %s' % Cn, flush=True)
N = H.shape[0]
e0, V0 = la.eigh(H, subset_by_value=(-0.15, 0.15), driver='evr')
x1 = np.array([e_[0] for e_ in ev]); xp2 = np.array([e_[2] ** 2 + e_[3] ** 2 for e_ in ev]); Lx = x1.max() - x1.min()
# перекрытие базисов событий (семейство ⊗ C²): S_ij = Φ_iᴴΦ_j ⊗ 1
Sw = {(a_, b_): np.kron(np.einsum('lam,lan->mn', WS[a_][1].conj(), WS[b_][1]), np.eye(2)) for a_ in range(NW) for b_ in range(NW)}
Sb = np.zeros((N, N), complex)
for i in range(L):
    for j in range(L): Sb[dd * i:dd * i + dd, dd * j:dd * j + dd] = Sw[wid[i], wid[j]]
xf = np.repeat(x1, dd); sel = set()
for jk in (1, 2, 3):
    k = 2 * np.pi * jk / Lx; Wk = np.exp(-1j * k * xf)[:, None] * V0; Aw = np.real(np.sum(Wk.conj() * (Sb @ Wk), 0)); sel.update(np.argsort(-Aw)[:32].tolist())
del Sb; Vb = V0[:, sorted(sel)]
print('событий %d; мод ветви %d (|E| %.3f … %.3f)   %.0f с' % (L, Vb.shape[1], np.abs(e0[sorted(sel)]).min(), np.abs(e0[sorted(sel)]).max(), time.time() - T0), flush=True)
UPw = [np.einsum('ab,lbn->lan', U, WS[w][1].conj()) for w in range(NW)]
Xm = {'1': np.eye(2), 'σ₁': S1, 'σ₂': S2, 'σ₃': np.diag([1, -1]).astype(complex)}[Cn]
def pert(fev):
    M = 0
    for i in range(L):
        f = fev(i)
        if not f.any(): continue
        P = WS[wid[i]][1]; Dl = np.kron(P.reshape(-1, 8).conj().T @ (UPw[wid[i]] * f[:, None, None]).reshape(-1, 8), Xm)
        M = M + Vb[dd * i:dd * i + dd].conj().T @ Dl @ Vb[dd * i:dd * i + dd].conj()
    return la.svdvals(M).max()
rows = []
prof = (lambda a: (a > 0).astype(float)) if os.environ.get('PROF') == 'ind' else (lambda a: np.clip(a, 0, None))   # ind — правило Джонстона (единичный вес в окне)
for k in range(4):
    rk2 = R2 * TAU ** (-2 * k)
    fev = (lambda i: float(xp2[i] < rk2) * (y2 < rk2).astype(float)) if os.environ.get('PROF') == 'sep' else (lambda i: prof(rk2 - xp2[i] - y2))   # sep — раздельное правило (§272)
    m_full = pert(fev); w_full = sum(fev(i)[y2 < R2 - xp2[i]].sum() for i in range(L))
    rows.append((m_full, w_full)); print('слой %d: масса ветви (полное окно) %.4e; вес остановок %.4e   %.0f с' % (k, m_full, w_full, time.time() - T0), flush=True)
print('лестница ветви 2 + 6: %s' % ' : '.join('%.2e' % (r[0] / rows[0][0]) for r in rows))
print('лестница веса остановок 2 + 6: %s   (счёт §254, D = 2: 1 : 4.2e-3 : 5.4e-5 : 6.0e-6)' % ' : '.join('%.2e' % (r[1] / rows[0][1]) for r in rows))
print('ветвь 2 + 6: готово   %.0f с' % (time.time() - T0))
