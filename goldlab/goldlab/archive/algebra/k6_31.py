"""К6: что ломает SU(4) × SU(2)_A × SU(2)_B (Пати — Салам из окна R⁴ ⊕ R⁶) до Стандартной модели (журнал `track31-doc` §79).
Спинор тени R¹⁰ = фоковское пространство 5 мод (биты, §77). Кандидаты-«конденсаты» и их стабилизаторы в so(10) и в so(4) ⊕ so(6):
  (а) тень события в R⁴ (x*, бидублет §70) и во внутренней R⁶ (y*) — векторы;
  (б) пустое состояние битов |00000⟩ (все моды пусты: синглет СМ — правое нейтрино ν^c) — чистый спинор;
  (в) полное |11111⟩ — тот же спинор другой ручности.
Проверяем: стабилизатор (б) в so(10) — su(5) (24), в Пати — Салам — su(3) ⊕ su(2) ⊕ u(1) (12), и эта u(1) — гиперзаряд Y = −n_цвет/3 + n_слаб/2 из битов; какая из двух SU(2) уцелевает
(связь с W6 §76: выбор «тяжёлой половины» и выбор ручности фермионов — один и тот же выбор)."""
import os, sys, math, itertools, numpy as np
from scipy.linalg import null_space
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from worldgen31 import gammas, spin_rep, so_gens, chiral_P

def span_dim(vs, tol=1e-8):
    if not len(vs): return 0
    return np.linalg.matrix_rank(np.array([v.ravel() for v in vs]), tol=tol)

def intersect(A, B, tol=1e-8):
    """размерность пересечения подпространств (столбцы A и B)."""
    return A.shape[1] + B.shape[1] - np.linalg.matrix_rank(np.hstack([A, B]), tol=tol)

if __name__ == '__main__':
    n = 10; Gm, m = gammas(n); so = so_gens(n); Sp = [spin_rep(A, Gm) for A in so]; dimS = Sp[0].shape[0]
    def coords(idx_pairs):                                    # подпространство so(10), натянутое на заданные плоскости (i, j)
        V = np.zeros((len(so), 0))
        for k, A in enumerate(so):
            i, j = np.argwhere(A > 0)[0]
            if (i, j) in idx_pairs or (j, i) in idx_pairs: e = np.zeros((len(so), 1)); e[k] = 1; V = np.hstack([V, e])
        return V
    so4 = coords([(i, j) for i in range(4) for j in range(4) if i < j]); so6 = coords([(i, j) for i in range(4, 10) for j in range(4, 10) if i < j]); PS = np.hstack([so4, so6])
    # SU(2)_A, SU(2)_B — само- и антисамодуальные комбинации в so(4)
    idx = {}
    for k, A in enumerate(so):
        i, j = np.argwhere(A > 0)[0]; idx[(i, j)] = k
    def comb(p, q, s):
        v = np.zeros(len(so)); v[idx[p]] = 1; v[idx[q]] = s; return v
    SA = np.array([comb((0, 1), (2, 3), 1), comb((0, 2), (1, 3), -1), comb((0, 3), (1, 2), 1)]).T; SB = np.array([comb((0, 1), (2, 3), -1), comb((0, 2), (1, 3), 1), comb((0, 3), (1, 2), -1)]).T
    # su(4) = so(6): все 15; su(3) ⊂ so(6) — сохраняющие комплексную структуру J на R⁶ (оси 4..9 = C³)
    def stab_vec(psi, sub=None):
        M = np.array([S @ psi for S in Sp]).T                 # 32 × 45
        if sub is not None: M = M @ sub
        Mr = np.vstack([M.real, M.imag]); N = null_space(Mr); return N if sub is None else sub @ N
    def stab_ray(psi):
        M = np.array([S @ psi for S in Sp]).T; P = np.eye(dimS) - np.outer(psi, psi.conj()); M = P @ M; return null_space(np.vstack([M.real, M.imag]))
    # какая из двух SU(2) сохраняет число слабых битов (её дублеты — частицы с одним слабым битом: Q и L), а какая рождает пару (дублеты ν^c, e^c, u^c, d^c)
    Nw = np.diag([float(((k >> 4) & 1) + ((k >> 3) & 1)) for k in range(dimS)])
    def conserves(Sub): return max(np.abs(spin_rep(sum(Sub[k, c] * so[k] for k in range(len(so))), Gm) @ Nw - Nw @ spin_rep(sum(Sub[k, c] * so[k] for k in range(len(so))), Gm)).max() for c in range(3)) < 1e-9
    if conserves(SB): SA, SB = SB, SA                         # SA — «слабая перестановочная» (левая для вещества в чётной половине), SB — «парная»
    def st(bits): v = np.zeros(dimS, complex); v[int(bits, 2)] = 1; return v
    out = []
    for nm in ('00000', '10000', '11111'):
        psi = st(nm); S10 = stab_vec(psi); R10 = stab_ray(psi); I = intersect(S10, PS); IA = intersect(S10, SA); IB = intersect(S10, SB); I4 = intersect(S10, so6)
        out.append(('|%s⟩' % nm, 'чётная — та же, что у вещества' if nm.count('1') % 2 == 0 else 'нечётная', S10.shape[1], R10.shape[1], I, IA, IB, I4))
    print('К6-1. стабилизаторы фоковских вакуумов (чистые спиноры) тени R¹⁰ (5 мод, 32 состояния; |00000⟩ — вакуум выбранной комплексной структуры, |10000⟩ — вакуум структуры с '
          'обратной ориентацией на R⁴ слабых, |11111⟩ — обратной всюду): ' + '; '.join(
        '%s (%s): в so(10) — %d (su(5) = 24), луча — %d (u(5) = 25); в Пати — Салам — %d; уцелело из SU(2), сохраняющей число слабых битов (дублеты Q, L), %d из 3, из «парной» SU(2) '
        '(дублеты ν^c, e^c) — %d, из SU(4) — %d' % o for o in out), flush=True)
    # векторы: тень x* ∈ R⁴ и y* ∈ R⁶
    def stab_vector(v):
        cols = []
        for k, A in enumerate(so): cols.append(A @ v)
        M = np.array(cols).T; return null_space(M)
    rs = np.random.default_rng(1); x = np.zeros(10); x[:4] = rs.normal(size=4); y = np.zeros(10); y[4:] = rs.normal(size=6)
    Sx = stab_vector(x); Sy = stab_vector(y); Sxy = stab_vector(np.vstack([x, y]).T @ np.ones(2)) if False else null_space(np.vstack([np.array([A @ x for A in so]).T, np.array([A @ y for A in so]).T]))
    print('К6-2. векторы тени как конденсаты (в Пати — Салам 21): x* ∈ R⁴ — %d (so(3) ⊕ so(6) = 18: ломает SU(2)×SU(2) до векторной, §70), y* ∈ R⁶ — %d (so(4) ⊕ so(5) = 16: SU(4) → Sp(4), '
          'не SU(3) × U(1)), оба — %d (so(3) ⊕ so(5) = 13) ⇒ положения тени ломают не туда: SU(3) из них не остаётся'
          % (intersect(Sx, PS), intersect(Sy, PS), intersect(Sxy, PS)), flush=True)
    # уцелевшая u(1) против гиперзаряда из битов
    vac = st("00000"); S10 = stab_vec(vac); Ipsb = null_space(np.hstack([S10, -PS])); Wsub = S10 @ Ipsb[:S10.shape[1]]      # базис пересечения в координатах so(10)
    Wsub, _ = np.linalg.qr(Wsub); keep = Wsub[:, np.linalg.norm(Wsub, axis=0) > 1e-9]
    # выделяем u(1): элемент пересечения, коммутирующий со всем пересечением
    gens = [sum(keep[k, c] * so[k] for k in range(len(so))) for c in range(keep.shape[1])]
    M = []
    for g in gens:
        row = [];
        for c in range(keep.shape[1]):
            h = gens[c]; row.append((g @ h - h @ g).ravel())
        M.append(np.array(row))
    # z = Σ a_c gens_c с [z, gens_d] = 0 ∀ d
    big = np.vstack([np.array([np.array([(gens[c] @ gens[d] - gens[d] @ gens[c]).ravel() for c in range(len(gens))]).T for d in range(len(gens))]).reshape(-1, len(gens))])
    Z = null_space(big); zg = sum(Z[c, 0] * gens[c] for c in range(len(gens))); Hz = spin_rep(zg, Gm)
    import importlib; e31 = importlib.import_module('goldlab.engine31'); ys, hs, Qs = [], [], []
    for b in itertools.product((0, 1), repeat=5):
        occ = b                                                # моды 1..5 = (слаб1, слаб2, цв1, цв2, цв3); биты particle: (r, g, b, u, d)
        if sum(occ) % 2: continue
        k = int(''.join(map(str, occ)), 2); hval = (Hz[k, k]).imag if abs(Hz[k, k].imag) > abs(Hz[k, k].real) else Hz[k, k].real
        bits = list(occ[2:]) + list(occ[:2]); ys.append(float(e31.particle(bits)['Y'])); hs.append(float(hval))
    ys, hs = np.array(ys), np.array(hs); sc = (hs @ ys) / (ys @ ys); res = np.abs(hs - sc * ys).max()
    print('К6-3. уцелевшая u(1) (центр пересечения, %d образующая) на 16 состояниях битов = гиперзаряд Y = −n_цвет/3 + n_слаб/2 из engine31.particle с точностью %.1e (масштаб %.3f) ⇒ '
          'пустое состояние битов оставляет ровно SU(3) × SU(2)_лев × U(1)_Y — Стандартную модель' % (Z.shape[1], res, sc), flush=True)
    print('К6-4. ручность: синглеты СМ среди 32 состояний — фоковские вакуумы с цветом 000 или 111; при слабой части 00 или 11 (пустое |00000⟩, полное |11111⟩) уцелевает SU(2), '
          'переставляющая слабые биты (дублеты — левые Q и L) ⇒ тяжелеет правое W, мир V − A; при слабой части 10 или 01 (например |10111⟩ — нейтрино левого дублета, '
          '|10000⟩) — наоборот, V + A. Пустое состояние — единственное, которое гасят все пять мод (вакуум той же комплексной структуры, которой задано «чётное» вещество); '
          'состояние V + A — член слабого дублета (выделенное направление). Выбор W6 сводится к «конденсирует пустое состояние битов»: из двух выборов руками (левизна вещества W1 и '
          'тяжёлая половина W6) остаётся один плюс естественное правило; кто конденсирует и на каком масштабе — руками', flush=True)
