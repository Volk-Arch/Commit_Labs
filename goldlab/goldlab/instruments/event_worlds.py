"""МИРЫ СОБЫТИЙ ПО ОБОЛОЧКАМ — тонкий мир каждого события и его низшие состояния (бывшая голова сценария transport_31, §246; им пользуются transport_31 и perstops_31).
Событие с толстой тенью x′ видит тонкие метки с |y′|² < R² − |x′|²; разных миров столько, сколько оболочек |y′|² (NW). Для каждого мира — низшие состояния оператора порядка
на его метках (nlev октетов; малый мир — плотно, большой — секторами поворотов thin_families), кэш work/transport_wII_NK.npz; оболочечные перекрытия ⟨мир a|Γ₇|мир b⟩ — overlaps."""
import os, sys, subprocess, numpy as np, scipy.linalg as la
from goldlab.instruments.thin_families import thin_set_r, r_of_rho, thin_H, sectors, WORK
from goldlab.world.threads import gammas
from goldlab.world.core import TAU
R0 = r_of_rho(0.24); R2 = R0 * R0
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1); n = len(I); Y = c[I]
G = [np.array(g, complex) for g in gammas(6)]; d = 8
G7 = np.eye(d, dtype=complex)
for g_ in G: G7 = G7 @ g_
G7 = G7 / np.sqrt(complex((G7 @ G7)[0, 0])); G7 = (G7 + G7.conj().T) / 2
assert all(np.allclose(G7 @ g_ + g_ @ G7, 0) for g_ in G) and np.allclose(G7 @ G7, np.eye(d))
key0 = {tuple(np.round(Y[l], 6)): l for l in range(n)}
sh = sorted(set(np.round(y2, 9))); edges = sh + [R2]; shell = np.array([sh.index(v) for v in np.round(y2, 9)])
def pick(e, V, nlev):                                                                     # низшие по |E|: nlev октетов, с полным вырожденным набором на границе
    o = np.argsort(np.abs(e)); e, V = e[o], V[:, o]; k = min(8 * nlev, len(e))
    while k < len(e) and abs(abs(e[k]) - abs(e[k - 1])) < 1e-8: k += 1
    return e[:k], V[:, :k]
def world_states(i, nlev):
    fn = os.path.join(WORK, 'transport_w%02d_N%d.npz' % (i, nlev))
    if os.path.exists(fn): z = np.load(fn); return z['e'], z['P']
    lo, hi = edges[i], edges[i + 1]; keep = y2 < (lo + hi) / 2; ls = np.where(keep)[0]; m = len(ls)
    if m * d <= 6000:
        pos = {l: j for j, l in enumerate(ls)}; key = {tuple(I[l]): l for l in ls}; H = np.zeros((m * d, m * d), complex)
        for a in range(6):
            Dm = np.zeros((m, m)); seen = set()
            for l in ls:
                if l in seen: continue
                v = I[l]; ch = [key[t] for t in (tuple(list(v[:a]) + [s] + list(v[a + 1:])) for s in range(len(c))) if t in key]
                ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
                for x, p in enumerate(ch):
                    for zz, q in enumerate(ch):
                        if x != zz: Dm[pos[p], pos[q]] = (-1) ** (x - zz) / (x - zz)
            H += np.kron(1j * Dm, G[a])
        e, V = la.eigh((H + H.conj().T) / 2); e, V = pick(e, V, nlev)
        P = np.zeros((n, d, V.shape[1]), complex); P[ls] = V.reshape(m, d, -1)
    else:
        H = thin_H(ls); E, Z = [], []                                                          # большой мир — по секторам поворотов на 90° (instruments.thin_families)
        for kk, B in sectors(ls, H).items():
            h = (B.conj().T @ (H @ B)).toarray(); ee, U = la.eigh((h + h.conj().T) / 2); o = np.argsort(np.abs(ee))[:8 * nlev + 8]; E.append(ee[o]); Z.append(np.asarray(B @ U[:, o]))
        e, V = pick(np.concatenate(E), np.concatenate(Z, 1), nlev); P = np.zeros((n, d, V.shape[1]), complex); P[ls] = V.reshape(m, d, -1)
    np.savez(fn, e=e, P=P); return e, P
NW = len(sh)
def states(nlev):
    """состояния всех миров; недостающие считаются каждый в своём процессе (память)."""
    for i in range(NW):
        if not os.path.exists(os.path.join(WORK, 'transport_w%02d_N%d.npz' % (i, nlev))):
            subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, %r); from goldlab.instruments import event_worlds as E; E.world_states(%d, %d)' % (os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'), i, nlev)], check=True)
    return [world_states(i, nlev) for i in range(NW)]
def overlaps(WS):
    """O[a, b][s] = Σ_{метки оболочки s} φ_aᴴ Γ₇ φ_b (только s ≤ min(a, b) — оболочка есть в обоих мирах)."""
    O = {}; SH = [np.where(shell == s)[0] for s in range(NW)]; GP = [np.einsum('ab,lbn->lan', G7, w[1]) for w in WS]
    for a in range(NW):
        for b in range(NW):
            Na, Nb = WS[a][1].shape[2], WS[b][1].shape[2]
            O[a, b] = [(WS[a][1][SH[s]].reshape(-1, Na).conj().T @ GP[b][SH[s]].reshape(-1, Nb)) if s <= min(a, b) else None for s in range(NW)]
    return O
