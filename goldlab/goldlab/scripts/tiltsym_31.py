"""Может ли геометрия окна (перекос, изгиб — любое изменение нитей) дать семейству массу — симметрия оператора порядка (журнал `track31-doc` §219). H = Σ Γ_i ⊗ iD_i, D_i — вещественные
антисимметричные (синк по нитям) ⇒ H* = −Σ Γ_i* ⊗ iD_i. Антиунитарная T = U·K с U Γ_i* U† = −Γ_i коммутирует с H при ЛЮБЫХ нитях; если T² = −1 — крамерсовы пары: ⟨Tψ|H′|ψ⟩ = 0 для
всякого T-симметричного H′ ⇒ пара нулей (z, Tz) массы от геометрии не получает ни в каком порядке. Если T нет или T² = +1 — запрета нет. Перебор: толстых n_t + тонких K (статический срез)."""
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from worldgen31 import gammas
for nth, K in [(1, 2), (2, 2), (3, 2), (1, 4), (3, 4), (1, 6), (2, 6), (3, 6)]:
    n = nth + K; G, _ = gammas(n); G = [np.array(g, complex) for g in G]; d = G[0].shape[0]; out = []
    g7 = np.eye(d, dtype=complex)
    for g in G[nth:]: g7 = g7 @ g
    g7 = g7 / np.sqrt((g7 @ g7)[0, 0])
    for eps in (-1, 1):
        U = None
        for r in range(n + 1):
            for S in itertools.combinations(range(n), r):
                M = np.eye(d, dtype=complex)
                for i in S: M = M @ G[i]
                if all(np.allclose(M @ a.conj() @ M.conj().T, eps * a) for a in G): U = M; break
            if U is not None: break
        if U is None: out.append('%s: нет' % ('[T, H] = 0' if eps < 0 else '{C, H} = 0')); continue
        t2 = (U @ U.conj())[0, 0].real; act = U @ g7.conj() @ U.conj().T
        out.append('%s: квадрат %+.0f, тонкую киральность %s' % ('[T, H] = 0' if eps < 0 else '{C, H} = 0', t2, 'переворачивает' if np.allclose(act, -g7) else 'сохраняет' if np.allclose(act, g7) else '—'))
    prot = 'ЗАПРЕТ массы от геометрии (крамерс)' if '[T, H] = 0: квадрат -1' in out[0] else 'запрета нет'
    print('%d толст. + %d тонк. (спинор %d): %s ⇒ %s' % (nth, K, d, ' | '.join(out), prot))
