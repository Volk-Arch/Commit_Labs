"""Д1.4 (журнал `track31-doc` §196): механизмы ступени 3 на операторе из порядка (§192: счётная координата, синк, без Вильсона и M). Шесть осей, 64 сектора.
(1) Нули (8): заряды секторов, Γ₇, где живут. (2) Цвет на нулях (флаг Д4, §172): замыкается ли нулевое пространство под спиновыми генераторами SU(4) Σ_ab = (i/2)Γ_aΓ_b — доля, остающаяся в нулях.
(3) Канал C (§172): Y[φ] = Σ φ(ℓ) z_Lᵀ U† z_R; φ = 1 — нормировка; лептон и три цвета равны? (4) Хиггс из отклика моря (как §174): Π по орбитам (нули исключены — это лёгкое 4D-семейство, не море),
главный профиль — где на кубе (вершины / середины рёбер / стена / прочее) и юкава семейства от него."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
TAU = (1 + 5 ** 0.5) / 2; ab = np.abs(Y)
key = {tuple(v): i for i, v in enumerate(I)}; Ds = []
for a in range(6):
    rows, cols, vals = [], [], []; seen = set()
    for i, v in enumerate(I):
        if i in seen: continue
        ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
        ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
        for x, p in enumerate(ch):
            for z, q in enumerate(ch):
                if x != z: rows.append(p); cols.append(q); vals.append((-1) ** (x - z) / (x - z))
    Ds.append(sp.csr_matrix((vals, (rows, cols)), shape=(n, n)))
Hn = sum(sp.kron(1j * Ds[a], sp.csr_matrix(G[a])) for a in range(6)).tocsr(); Hn = (Hn + Hn.conj().T) / 2
orb_of = np.empty(n, int)
for o, orb in enumerate(orbits): orb_of[np.array(orb)] = o
no = len(orbits); osz = np.array([len(o) for o in orbits])
cls = {'вершины': (np.abs(ab - TAU) < 1e-6).all(1), 'сер.рёбер': ((ab < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == 5),
       'стена (одна ±1)': ((np.abs(ab - 1) < 1e-6).sum(1) == 1) & ~(np.abs(ab - 1 / TAU) < 1e-6).any(1), 'обод (±τ⁻¹)': (np.abs(ab - 1 / TAU) < 1e-6).any(1)}
Pi = np.zeros((no, no)); Z = []; Zc7 = []; Zkk = []
for kk, B in Bs.items():
    h = (B.conj().T @ (Hn @ B)).toarray(); g = (B.conj().T @ (G7 @ B)).toarray(); h = (h + h.conj().T) / 2
    e, Uq = la.eigh(h); zm = np.abs(e) < 1e-8
    if zm.any():
        zz = Uq[:, zm]; c7, Rr = la.eigh(zz.conj().T @ g @ zz); zz = zz @ Rr
        for i in range(zz.shape[1]): Z.append(B @ zz[:, i]); Zc7.append(c7[i]); Zkk.append(kk)
    neg = (e < 0) & ~zm; pos = (e > 0) & ~zm; Wm = 2.0 / (np.abs(e[neg])[:, None] + np.abs(e[pos])[None, :])
    Bc = B.tocsc(); co = np.array([orb_of[Bc.indices[Bc.indptr[q]] // d] for q in range(B.shape[1])]); os_ = np.unique(co)
    Un = Uq[:, neg]; Up = Uq[:, pos]; sW = np.sqrt(Wm).astype(np.float32)
    for i0 in range(0, len(os_), 24):                                              # по кускам орбит — память
        ch = os_[i0:i0 + 24]; Ya = np.stack([(sW * (Un[co == o].conj().T @ Up[co == o])).astype(np.complex64).ravel() for o in ch])
        for j0 in range(0, len(os_), 24):
            ch2 = os_[j0:j0 + 24]
            Yb = Ya if j0 == i0 else np.stack([(sW * (Un[co == o].conj().T @ Up[co == o])).astype(np.complex64).ravel() for o in ch2])
            Pi[np.ix_(ch, ch2)] += np.real(Ya @ Yb.conj().T)
Z = np.array(Z).T; Zc7 = np.array(Zc7)
print('(1) нулей %d: Γ₇ %s; секторы %s   %.0f с' % (Z.shape[1], ' '.join('%+.0f' % x for x in Zc7), sorted(set(Zkk)), time.time() - T0), flush=True)
dens = (np.abs(Z.reshape(n, d, -1)) ** 2).sum(1).sum(1) / Z.shape[1]
print('    где живут: %s; прочее %.2f' % (', '.join('%s %.2f' % (k_, dens[v].sum()) for k_, v in cls.items()), 1 - sum(dens[v].sum() for v in cls.values())), flush=True)
# (2) цвет: спиновые генераторы SU(4) на нулевом пространстве (по киральностям)
Gm = [np.array(gq, complex) for gq in G]
for side, msk in (('левые (Γ₇ = +1)', Zc7 > 0), ('правые', Zc7 < 0)):
    Zs = Z[:, msk]; Pz = Zs @ Zs.conj().T if False else None; stay = []; tot = []
    for a_ in range(6):
        for b_ in range(a_ + 1, 6):
            S = 0.5j * Gm[a_] @ Gm[b_]; SZ = np.column_stack([(sp.kron(sp.identity(n), sp.csr_matrix(S)) @ Zs[:, q]) for q in range(Zs.shape[1])])
            inz = Zs.conj().T @ SZ; stay.append(np.linalg.norm(inz) ** 2); tot.append(np.linalg.norm(SZ) ** 2)
    print('(2) %s: доля действия Σ_ab, остающаяся в нулях — %.3f (1 = полный мультиплет SU(4), цвет универсален); по генераторам: мин %.3f, макс %.3f' % (side, sum(stay) / sum(tot), min(s_ / t_ for s_, t_ in zip(stay, tot)), max(s_ / t_ for s_, t_ in zip(stay, tot))), flush=True)
# (3) канал C
ns_ = la.null_space(np.vstack([np.kron(Gm[a_].conj().T, np.eye(d)) - np.kron(np.eye(d), Gm[a_]) for a_ in range(6)]))
Uc = ns_[:, 0].reshape(d, d, order='F'); Uc = Uc / np.sqrt(np.abs(Uc @ Uc.conj().T)[0, 0])
ZL = Z[:, Zc7 > 0].reshape(n, d, -1); ZR = Z[:, Zc7 < 0].reshape(n, d, -1); AU = np.einsum('yx,lxa->lya', Uc.conj(), ZL)
Y1 = np.einsum('lya,lyb->ab', AU, ZR); print('(3) канал C, φ = 1: сингулярные числа %s (1 — норма); U·U* = %+.2f' % (' '.join('%.3f' % s_ for s_ in la.svdvals(Y1)), np.real((Uc @ Uc.conj())[0, 0])), flush=True)
# (4) Хиггс из отклика моря
Dh = 1 / np.sqrt(osz); Ps = Dh[:, None] * Pi * Dh[None, :]; lam, V = la.eigh(Ps); o_ = np.argsort(-lam)
print('(4) Π (симметричные профили, море без нулей): главные числа %s' % ' '.join('%.4f' % lam[i] for i in o_[:6]), flush=True)
np.savez(os.path.join(_D, '..', '..', 'work', 'ovd1d.npz'), Pi=Pi, orb_of=orb_of, osz=osz, AU=AU, ZR=ZR)
for r in range(int(os.environ.get('NMODES', '12'))):
    f = Dh * V[:, o_[r]]; phi = f[orb_of]; w2 = phi ** 2 / (phi ** 2).sum()
    Yp = np.einsum('l,lya,lyb->ab', phi / np.linalg.norm(phi) * math.sqrt(n), AU, ZR)
    print('    мода %d (λ = %.4f): φ² — %s; прочее %.2f; знак + у %.2f меток; юкава семейства (сингулярные, в ед. постоянного Хиггса) %s'
          % (r + 1, lam[o_[r]], ', '.join('%s %.2f' % (k_, w2[v].sum()) for k_, v in cls.items()), 1 - sum(w2[v].sum() for v in cls.values()), (phi > 0).mean(), ' '.join('%.3f' % s_ for s_ in la.svdvals(Yp))), flush=True)
print('Д1.4: готово   %.0f с' % (time.time() - T0))
