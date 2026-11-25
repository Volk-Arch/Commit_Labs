"""К6: что ломает SU(4)×SU(2)_A×SU(2)_B (Пати—Салам из окна R⁴⊕R⁶) до Стандартной модели (§79; восстановлено из архива §742, A6/C3).
Спинор тени R¹⁰ = фоковское пространство 5 мод (биты, §77). Стабилизатор пустого состояния |00000⟩ (синглет СМ — правое нейтрино ν^c):
в so(10) — su(5) (24), в Пати—Салам — su(3)⊕su(2)⊕u(1) (12), u(1)=гиперзаряд Y=−n_цвет/3+n_слаб/2 из битов.
Векторы тени x*∈R⁴/y*∈R⁶ ломают не туда (SU(3) не остаётся). Выделение SU(3) — конденсат пустого состояния битов.
Группы: instruments/so10 (so_gens/gammas/spin_rep/chiral_P, из архива worldgen31). Y из битов напрямую (без engine31).
Запуск: python k6_31.py."""
import os, sys, math, itertools, numpy as np
from scipy.linalg import null_space
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments.so10 import gammas, spin_rep, so_gens, chiral_P

def span_dim(vs, tol=1e-8):
    if not len(vs): return 0
    return np.linalg.matrix_rank(np.array([v.ravel() for v in vs]), tol=tol)

def intersect(A, B, tol=1e-8):
    return A.shape[1] + B.shape[1] - np.linalg.matrix_rank(np.hstack([A, B]), tol=tol)

if __name__ == '__main__':
    n = 10; Gm, m = gammas(n); so = so_gens(n); Sp = [spin_rep(A, Gm) for A in so]; dimS = Sp[0].shape[0]
    def coords(idx_pairs):
        V = np.zeros((len(so), 0))
        for k, A in enumerate(so):
            i, j = np.argwhere(A > 0)[0]
            if (i, j) in idx_pairs or (j, i) in idx_pairs: e = np.zeros((len(so), 1)); e[k] = 1; V = np.hstack([V, e])
        return V
    so4 = coords([(i, j) for i in range(4) for j in range(4) if i < j]); so6 = coords([(i, j) for i in range(4, 10) for j in range(4, 10) if i < j]); PS = np.hstack([so4, so6])
    idx = {}
    for k, A in enumerate(so):
        i, j = np.argwhere(A > 0)[0]; idx[(i, j)] = k
    def comb(p, q, s):
        v = np.zeros(len(so)); v[idx[p]] = 1; v[idx[q]] = s; return v
    SA = np.array([comb((0, 1), (2, 3), 1), comb((0, 2), (1, 3), -1), comb((0, 3), (1, 2), 1)]).T; SB = np.array([comb((0, 1), (2, 3), -1), comb((0, 2), (1, 3), 1), comb((0, 3), (1, 2), -1)]).T
    def stab_vec(psi, sub=None):
        M = np.array([S @ psi for S in Sp]).T
        if sub is not None: M = M @ sub
        Mr = np.vstack([M.real, M.imag]); N = null_space(Mr); return N if sub is None else sub @ N
    def stab_ray(psi):
        M = np.array([S @ psi for S in Sp]).T; P = np.eye(dimS) - np.outer(psi, psi.conj()); M = P @ M; return null_space(np.vstack([M.real, M.imag]))
    Nw = np.diag([float(((k >> 4) & 1) + ((k >> 3) & 1)) for k in range(dimS)])
    def conserves(Sub): return max(np.abs(spin_rep(sum(Sub[k, c] * so[k] for k in range(len(so))), Gm) @ Nw - Nw @ spin_rep(sum(Sub[k, c] * so[k] for k in range(len(so))), Gm)).max() for c in range(3)) < 1e-9
    if conserves(SB): SA, SB = SB, SA
    def st(bits): v = np.zeros(dimS, complex); v[int(bits, 2)] = 1; return v
    out = []
    for nm in ('00000', '10000', '11111'):
        psi = st(nm); S10 = stab_vec(psi); R10 = stab_ray(psi); I = intersect(S10, PS); IA = intersect(S10, SA); IB = intersect(S10, SB); I4 = intersect(S10, so6)
        out.append(('|%s⟩' % nm, S10.shape[1], R10.shape[1], I, IA, IB, I4))
    print('k6_31 стабилизаторы фоковских вакуумов тени R¹⁰ (32 состояния): ' + '; '.join(
        '%s: so(10)=%d (su(5)=24), луч=%d (u(5)=25); Пати—Салам=%d (su3+su2+u1=12); SU(2) слабых битов=%d/3, парная=%d, SU(4)=%d (su3=8)' % o for o in out), flush=True)
    vac = st("00000"); S10 = stab_vec(vac); Ipsb = null_space(np.hstack([S10, -PS])); Wsub = S10 @ Ipsb[:S10.shape[1]]
    Wsub, _ = np.linalg.qr(Wsub); keep = Wsub[:, np.linalg.norm(Wsub, axis=0) > 1e-9]
    gens = [sum(keep[k, c] * so[k] for k in range(len(so))) for c in range(keep.shape[1])]
    big = np.vstack([np.array([np.array([(gens[c] @ gens[d] - gens[d] @ gens[c]).ravel() for c in range(len(gens))]).T for d in range(len(gens))]).reshape(-1, len(gens))])
    Z = null_space(big); zg = sum(Z[c, 0] * gens[c] for c in range(len(gens))); Hz = spin_rep(zg, Gm)
    ys, hs = [], []
    for b in itertools.product((0, 1), repeat=5):
        occ = b
        if sum(occ) % 2: continue
        k = int(''.join(map(str, occ)), 2); hval = (Hz[k, k]).imag if abs(Hz[k, k].imag) > abs(Hz[k, k].real) else Hz[k, k].real
        Y = -sum(occ[2:]) / 3 + sum(occ[:2]) / 2   # гиперзаряд из битов: Y=−n_цвет/3+n_слаб/2 (occ[:2]=слабые, occ[2:]=цвет)
        ys.append(Y); hs.append(float(hval))
    ys, hs = np.array(ys), np.array(hs); sc = (hs @ ys) / (ys @ ys); res = np.abs(hs - sc * ys).max()
    print('k6_31 u(1) центр пересечения (%d образующая) на 16 состояниях = гиперзаряд Y=−n_цвет/3+n_слаб/2 с точностью %.1e (масштаб %.3f) ⇒ пустое состояние оставляет SU(3)×SU(2)_лев×U(1)_Y — Стандартную модель' % (Z.shape[1], res, sc), flush=True)
    print('k6_31 выделение SU(3): выбор комплексной структуры тени (пустое состояние битов |00000⟩, W6/ручность) ломает SU(4)→SU(3) (цвет заперт, лептон свободен); в ключе без вакуума (§542/§544) это структурный выбор, не физический конденсат; естественное правило выбора одной J из орбиты 120 (§99) — открыто', flush=True)
