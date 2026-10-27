"""Д5, второе условие (журнал `track31-doc` §203): канал C (голоморфная свёртка z_Lᵀ U† z_R через тонкое зарядовое сопряжение U, §172) связывает левое с правым
только при K ≡ 2 mod 4 тонких осей (2, 6, 10); при K = 4, 8 — левое с левым (дираковской массы от собственного вакуума нет, как в §201). Алгебра Клиффорда, без решётки."""
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from worldgen31 import gammas
for K in (2, 4, 6, 8, 10):
    G, _ = gammas(K); d = G[0].shape[0]; g = np.eye(d, dtype=complex)
    for x in G: g = g @ x
    g = g / np.sqrt((g @ g)[0, 0]); PL = (np.eye(d) + g) / 2; PR = (np.eye(d) - g) / 2; out = []
    for eps in (1, -1):
        U = None
        for r in range(K + 1):
            for S in itertools.combinations(range(K), r):
                M = np.eye(d, dtype=complex)
                for i in S: M = M @ G[i]
                if all(np.allclose(M @ a.conj() @ M.conj().T, eps * a) for a in G): U = M; break
            if U is not None: break
        LR = np.linalg.norm(PL.T @ U.conj().T @ PR) / np.sqrt(d / 2); LL = np.linalg.norm(PL.T @ U.conj().T @ PL) / np.sqrt(d / 2)
        out.append('ε = %+d: L–R %.2f, L–L %.2f' % (eps, LR, LL))
    print('K = %2d: %s  ⇒ канал массы %s' % (K, ' | '.join(out), 'есть' if 'L–R 1.00' in out[0] else 'нет'))
