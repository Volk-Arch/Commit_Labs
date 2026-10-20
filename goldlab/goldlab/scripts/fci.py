"""Малая полная КВ (детерминанты) для N электронов со спином в базисе ортонормированных орбиталей — одна машина для «гелия», «лития», H₂.
E — одночастичные уровни (орбитали — собственные: h диагональна), eri[i,j,k,l] = (ij|kl) = Σ ρ_ij(x) V(x − x′) ρ_kl(x′) (химическая запись)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np, itertools

def fci(E, eri, N, Sz2=None, nroots=3):
    nb = len(E) if np.ndim(E) == 1 else E.shape[0]; M = 2 * nb                                   # спин-орбиталь p = 2i + σ
    Sz2 = (N % 2) if Sz2 is None else Sz2                     # 2·Sz
    na = (N + Sz2) // 2; nbeta = N - na
    dets = []
    for A in itertools.combinations(range(nb), na):
        for B in itertools.combinations(range(nb), nbeta):
            dets.append(tuple(sorted([2 * i for i in A] + [2 * j + 1 for j in B])))
    index = {d: k for k, d in enumerate(dets)}; D = len(dets); H = np.zeros((D, D), complex if (np.iscomplexobj(eri) or np.iscomplexobj(E)) else float)
    def g(p, q, r, s):                                          # ⟨pq|rs⟩ = (p r | q s)·δσ
        if p % 2 != r % 2 or q % 2 != s % 2: return 0.0
        return eri[p // 2, r // 2, q // 2, s // 2]
    for k, d in enumerate(dets):
        occ = list(d); occset = set(d)
        if np.ndim(E) == 1:
            H[k, k] += sum(E[p // 2] for p in occ)
        else:                                                    # общая одночастичная матрица h[i, j] (после неортогонального → ортонормированного базиса)
            for r in occ:
                lst = list(occ); ir = lst.index(r); sg = (-1) ** ir; lst.pop(ir)
                for p in range(r % 2, M, 2):
                    if p in lst: continue
                    l2 = sorted(lst + [p]); sg2 = sg * (-1) ** l2.index(p); j = index.get(tuple(l2))
                    if j is not None: H[j, k] += sg2 * E[p // 2, r // 2]
        # двухчастичное: ½ Σ ⟨pq|rs⟩ a†p a†q a_s a_r, применённое к |d⟩
        for r, s in itertools.permutations(occ, 2):
            # a_s a_r |d⟩: сначала a_r, потом a_s
            lst = list(occ); sg = 1
            ir = lst.index(r); sg *= (-1) ** ir; lst.pop(ir)
            is_ = lst.index(s); sg *= (-1) ** is_; lst.pop(is_)
            for p in range(M):
                if p in lst: continue
                for q in range(M):
                    if q == p or q in lst: continue
                    val = g(p, q, r, s)
                    if val == 0.0: continue
                    # a†p a†q |lst⟩: сначала a†q, потом a†p
                    l2 = sorted(lst + [q]); sg2 = sg * (-1) ** l2.index(q)
                    l3 = sorted(l2 + [p]); sg3 = sg2 * (-1) ** l3.index(p)
                    j = index.get(tuple(l3))
                    if j is not None: H[j, k] += 0.5 * sg3 * val
    w, v = np.linalg.eigh(0.5 * (H + H.conj().T))
    return w[:nroots], v[:, :nroots], dets

def eri_from(P, wx, V):
    """P — список спиноров (ψ_R, ψ_L) на точках с весами wx (ортонормированных); V — матрица взаимодействия на точках."""
    nb = len(P); T = np.array([[(np.conj(P[i][0]) * P[j][0] + np.conj(P[i][1]) * P[j][1]) * wx for j in range(nb)] for i in range(nb)])
    r = np.einsum('ijx,xy,kly->ijkl', T, V, T)
    return r.real if np.abs(r.imag).max() < 1e-10 * max(np.abs(r).max(), 1e-30) else r      # комплексные орбитали (19 окт.): мнимую часть не выбрасываем

def orthonormalize(P, wx, groups):
    """Грам — Шмидт внутри каждой группы (чётности), по возрастанию уровня; возвращает новые P и матрицу перекрытий до ортогонализации."""
    ip = lambda a, b: ((np.conj(a[0]) * b[0] + np.conj(a[1]) * b[1]) * wx).sum()
    P = [(a / np.sqrt(abs(ip((a, b), (a, b)))), b / np.sqrt(abs(ip((a, b), (a, b))))) for a, b in P]
    S0 = np.array([[abs(ip(P[i], P[j])) for j in range(len(P))] for i in range(len(P))])
    for grp in groups:
        for a_, k in enumerate(grp):
            x0, x1 = P[k]
            for j in grp[:a_]:
                c = ip(P[j], (x0, x1)); x0 = x0 - c * P[j][0]; x1 = x1 - c * P[j][1]
            nn = np.sqrt(abs(ip((x0, x1), (x0, x1)))); P[k] = (x0 / nn, x1 / nn)
    return P, S0
