"""Юкава семейства K = 4 (оператор §192 — счётная координата, синк) от мод спинорной ряби вакуума во времени (`ovsj16s_31`) — журнал `track31-doc` §201."""
import os, sys, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
TAU = (1 + 5 ** 0.5) / 2; K = 4; R0 = r_of_rho(0.24)
_, c, cp, I, w = thin_set_r(R0, k=K, rax=R0); Y = c[I]; n = len(I)
G, _ = gammas(K); G = [np.array(g, complex) for g in G]; d = G[0].shape[0]
g5 = np.eye(d, dtype=complex)
for g in G: g5 = g5 @ g
g5 = g5 / np.sqrt((g5 @ g5)[0, 0]); g5 = (g5 + g5.conj().T) / 2
key = {tuple(v): i for i, v in enumerate(I)}; Ds = []
for a in range(K):
    Dm = np.zeros((n, n)); seen = set()
    for i, v in enumerate(I):
        if i in seen: continue
        ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
        ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
        for x, p in enumerate(ch):
            for z, q in enumerate(ch):
                if x != z: Dm[p, q] = (-1) ** (x - z) / (x - z)
    Ds.append(Dm)
H = sum(np.kron(1j * Ds[a], G[a]) for a in range(K)); H = (H + H.conj().T) / 2; e, U = la.eigh(H); Z = U[:, np.abs(e) < 1e-8]
G5 = np.kron(np.eye(n), g5); c7, Rr = la.eigh(Z.conj().T @ G5 @ Z); Z = Z @ Rr
ns_ = la.null_space(np.vstack([np.kron(G[a].conj().T, np.eye(d)) - np.kron(np.eye(d), G[a]) for a in range(K)])); Uc = ns_[:, 0].reshape(d, d, order='F'); Uc /= np.sqrt(np.abs(Uc @ Uc.conj().T)[0, 0])
ZL = Z[:, c7 > 0].reshape(n, d, -1); ZR = Z[:, c7 < 0].reshape(n, d, -1); AU = np.einsum('yx,lxa->lya', Uc.conj(), ZL)
print('нулей %d (L %d, R %d); φ = 1 → юкава %s' % (Z.shape[1], (c7 > 0).sum(), (c7 < 0).sum(), np.round(la.svdvals(np.einsum('lya,lyb->ab', AU, ZR)), 3)))
for T in os.environ.get('TS', '5.3').split(','):
    z = np.load(os.path.join(_D, '..', '..', 'work', 'ovsj16s_K4_T%s.npz' % T)); lorb = z['lorb']; nev_o = z['nev_o']; Ylab = z['Ylab']
    kk = {tuple(np.round(v, 6)): i for i, v in enumerate(Ylab)}; mp = np.array([kk[tuple(np.round(v, 6))] for v in Y])
    for nm in ('Pi1', 'Pig'):
        Pi = z[nm]; Dh = 1 / np.sqrt(nev_o); lam, V = la.eigh(Dh[:, None] * Pi * Dh[None, :]); o = np.argsort(-lam); rows = []
        for r in range(5):
            phi = (Dh * V[:, o[r]])[lorb][mp]; phi = phi / np.linalg.norm(phi) * np.sqrt(n)
            rows.append('%.3f→%.4f' % (lam[o[r]], la.svdvals(np.einsum('l,lya,lyb->ab', phi, AU, ZR)).max()))
        print('T = %s, %s: моды (λ → юкава семейства): %s' % (T, nm, '  '.join(rows)), flush=True)
