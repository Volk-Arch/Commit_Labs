"""C0: точка — мир или предел? (журнал `track31-doc` §243; критерий другой сессии: «шаг инфляции считается, пока тонкий алфавит ещё даёт нити»).
Для слоёв k = 0, 1, 2, 3 (метки |y′|² < r²τ^{−2k}; k = 3 — одна метка, начало):
(1) сколько нитей (меток на одной прямой вдоль тонкой оси, ≥ 2) — есть ли движение;
(2) нули оператора порядка H = Σ Γ_a ⊗ iD_a и их киральность (Γ₇): 4 + 4;
(3) щель между нулями и остальными состояниями (есть ли «море», от которого семейство отделено);
(4) устойчивость нулей: D_a на тех же нитях заменяем случайной антисимметричной матрицей (5 затравок) — держится ли число нулей 8 (нули от строения нитей),
    или их число зависит от величин (случайное совпадение).
Слой 0 (5917 меток) — по умолчанию не считается (8 нулей, щель 0.38 — §192; KS=0,1,2,3 — разреженно)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24)
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
G7 = np.eye(d, dtype=complex)
for g_ in G: G7 = G7 @ g_
G7 = G7 * (1 / np.sqrt(complex(np.trace(G7 @ G7) / d)))
def build(keep, rng=None):
    ls = np.where(keep)[0]; m = len(ls); pos = {l: i for i, l in enumerate(ls)}; key = {tuple(I[l]): l for l in ls}
    H = sp.csr_matrix((m * d, m * d), dtype=complex); nthr = 0; lens = []
    for a in range(6):
        rows, cols, vals = [], [], []; seen = set()
        for l in ls:
            if l in seen: continue
            v = I[l]; ch = [key[t] for t in (tuple(list(v[:a]) + [s] + list(v[a + 1:])) for s in range(len(c))) if t in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            if len(ch) >= 2: nthr += 1; lens.append(len(ch))
            L = len(ch)
            if rng is None: Dm = np.array([[(-1) ** (x - z) / (x - z) if x != z else 0.0 for z in range(L)] for x in range(L)])
            else: A = rng.normal(size=(L, L)); Dm = A - A.T
            for x, p in enumerate(ch):
                for zz, q in enumerate(ch):
                    if Dm[x, zz] != 0: rows.append(pos[p]); cols.append(pos[q]); vals.append(Dm[x, zz])
        Dsp = sp.csr_matrix((vals, (rows, cols)), shape=(m, m))
        H = H + sp.kron(1j * Dsp, sp.csr_matrix(G[a]))
    return (H + H.conj().T) / 2, m, nthr, lens
def low(H, m, kk=40):
    if m * d <= 4000:
        e, V = la.eigh(H.toarray()); return e, V
    e, V = sla.eigsh(H.tocsc(), k=kk, sigma=1e-7, which='LM'); o = np.argsort(np.abs(e)); return e[o], V[:, o]
for k in [int(x) for x in os.environ.get("KS", "1,2,3").split(",")]:
    keep = y2 < R0 * R0 * TAU ** (-2 * k) - 1e-9
    H, m, nthr, lens = build(keep); e, V = low(H, m)
    z = np.abs(e) < 1e-8; nz = int(z.sum())
    if nz: Zv = V[:, z]; ch = la.eigvalsh(Zv.conj().T @ sp.kron(sp.identity(m), sp.csr_matrix(G7)) @ Zv); chi = '%d + %d' % ((ch > 0).sum(), (ch < 0).sum())
    else: chi = '—'
    gap = np.abs(e[~z]).min() if (~z).any() else float('nan'); nst = m * d
    rnd = []
    for s in range(5):
        Hr, _, _, _ = build(keep, np.random.default_rng(s)); er, _ = low(Hr, m); rnd.append(int((np.abs(er) < 1e-8 * max(1, np.abs(er).max())).sum()))
    print('слой %d: меток %4d (состояний %5d), нитей ≥ 2 меток %4d (длины %s); нулей %d (киральность %s); щель до остальных %s; нули при случайных D на тех же нитях: %s   %.0f с' %
          (k, m, nst, nthr, ('%d…%d' % (min(lens), max(lens))) if lens else 'нет', nz, chi, ('%.3f' % gap) if gap == gap else 'нет остальных — моря нет', ' '.join(map(str, rnd)), time.time() - T0), flush=True)
print('точка и нити: готово   %.0f с' % (time.time() - T0))
