"""Главный вопрос: откуда может взяться нарушение чётности (слабое, V − A) — журнал `track31-doc` §46.
 А. Геометрия. P точна ⟺ T точна (полная инверсия (t, r) → (−t, −r) — симметрия любой решётки, окно-шар её держит). Хиральный кристалл мог бы дать только подрешётка Λ ⊂ Z[τ]⁴,
    которую бусты кристалла переводят в себя, а отражение x → −x — нет. Ищем все такие «конгруэнц-подрешётки» (классы по модулю p, Лоренц-инвариантные подпространства
    (Z[τ]/p)⁴): для p = 2, 3, 5, 7, 11 — минимальные инвариантные подпространства (замыкание орбиты вектора) и держит ли их отражение.
 Б. Динамика (фаза Аоки). Оператор порядка с ближайшим слоем — вильсоновского типа (§35); лёгкий фермион на нём требует подстройки голой массы к критической (§37). Вблизи неё
    при сильной связи вакуум вильсоновских фермионов может сам выбрать знак псевдоскалярного конденсата ⟨ψ̄iγ₅ψ⟩ — спонтанное нарушение P (Аоки, 1984). Проверка на машине щели
    (`gap31`: струна 8πσ/q⁴, C_F; кинетика Вильсона): решения с затравкой без и с псевдоскаляром, по голой массе m₀."""
import os, sys, math, time, itertools, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))

def rank_mod(M, p):
    M = np.array(M, dtype=np.int64) % p; r = 0; rows, cols = M.shape
    for c in range(cols):
        piv = next((i for i in range(r, rows) if M[i, c]), None)
        if piv is None: continue
        M[[r, piv]] = M[[piv, r]]; inv = pow(int(M[r, c]), p - 2, p); M[r] = (M[r] * inv) % p
        for i in range(rows):
            if i != r and M[i, c]: M[i] = (M[i] - M[i, c] * M[r]) % p
        r += 1
    return r, M[:r]

def part_A():
    """(Z[τ]/p)⁴ = F_p⁸ (координаты a, b у каждой из 4 осей); бусты, повороты куба, умножение на τ — матрицы 8×8 над F_p. Инвариантные подпространства — оболочка орбиты."""
    for p in (2, 3, 5, 7, 11, 13):
        Tm = np.array([[0, 1], [1, 1]])                                                # умножение на τ в базисе (1, τ): (a, b) → (b, a + b)
        I2 = np.eye(2, dtype=int); Z2 = np.zeros((2, 2), int)
        def blk(G):                                                                    # G — 4×4 из элементов Z[τ] как 2×2 блоки
            return np.block([[G[i][j] for j in range(4)] for i in range(4)]) % p
        gens = []
        for ax in (1, 2, 3):
            G = [[I2 if i == j else Z2 for j in range(4)] for i in range(4)]; G[0][0] = Tm; G[ax][ax] = Tm; G[0][ax] = I2; G[ax][0] = Tm; gens.append(blk(G))
        for perm, sg in (((0, 2, 3, 1), (1, 1, 1, 1)), ((0, 2, 1, 3), (1, 1, 1, -1))):
            G = [[(sg[i] * I2) if j == perm[i] else Z2 for j in range(4)] for i in range(4)]; gens.append(blk(G))
        gens.append(blk([[Tm if i == j else Z2 for j in range(4)] for i in range(4)]))   # скаляр τ (подмодуль над Z[τ])
        R = blk([[(-I2 if i == 1 else I2) if i == j else Z2 for j in range(4)] for i in range(4)])
        def span(v):
            B = np.array([v]) % p; r, B = rank_mod(B, p)
            while True:
                new = np.vstack([B] + [(B @ G.T) % p for G in gens]); r2, B2 = rank_mod(new, p)
                if r2 == r: return r, B
                r, B = r2, B2
        rs = np.random.default_rng(p); dims = {}; chir = 0; found = []
        cands = [rs.integers(0, p, 8) for _ in range(60)] + [np.array([0, 1, 1, 0, 1, 0, 1, 0]), np.array([1, 0, 1, 1, 1, 1, 1, 1])]
        for lam in range(p):                                                           # p распадается: τ имеет собственные числа λ (λ² = λ + 1) — затравки в одной «половине»
            if (lam * lam - lam - 1) % p == 0:
                e = np.array([1, lam]) % p                                             # (Tm − λ)e = 0: (b − λa, a + b − λb) = 0 при b = λa
                for _ in range(6): w = rs.integers(0, p, 4); cands.append(np.kron(w, e) % p)
        for v in cands:
            if not v.any(): continue
            r, B = span(v)
            if r < 8:
                key = tuple(map(tuple, B)); 
                if key in found: continue
                found.append(key); dims[r] = dims.get(r, 0) + 1
                rR, _ = rank_mod(np.vstack([B, (B @ R.T) % p]), p)
                if rR > r: chir += 1
        print('А. p = %2d: (Z[τ]/p)⁴ = F_%d⁸; собственных Лоренц-инвариантных подмодулей найдено %d (размерности над F_p: %s); не держит отражение x → −x: %d'
              % (p, p, len(found), dict(sorted(dims.items())), chir), flush=True)

def part_B():
    """фаза Аоки: два решения (без и с псевдоскаляром) и их энергия вакуума Хартри — Фока E = tr[h₀ρ] + ½tr[Σρ], ρ = (1 − Π)/2; ниже — основное состояние."""
    from goldlab.instruments31 import gap_setup, sigma_of, sign_h, beta, g5
    os.environ['KIN'] = 'wilson'; ps = 1j * beta @ g5
    def solve(h0, Vx, ss, sp, it=1500):
        Pi = sign_h(h0 + ss * beta + sp * ps)
        for k in range(it):
            Pn = sign_h(h0 + sigma_of(Pi, Vx)); d = np.abs(Pn - Pi).max(); Pi = 0.5 * Pn + 0.5 * Pi
            if d < 1e-10: break
        Pi = sign_h(h0 + sigma_of(Pi, Vx)); rho = 0.5 * (np.eye(4) - Pi); Sg = sigma_of(Pi, Vx)
        E = np.real(np.einsum('...ij,...ji->...', h0, rho)).mean() + 0.5 * np.real(np.einsum('...ij,...ji->...', Sg, rho)).mean()
        return E, -0.5 * np.real(np.einsum('ij,...ji->...', beta, Pi)).mean(), -0.5 * np.real(np.einsum('ij,...ji->...', ps, Pi)).mean(), d
    Ng = int(os.environ.get('NG', '12'))
    for asq in [float(x) for x in os.environ.get('ASQ', '1.5,2.0').split(',')]:
        print('Б. фаза Аоки: струна σ (a√σ = %.2f, решётка %d³), кинетика Вильсона r = 1:' % (asq, Ng), flush=True)
        for m0 in [float(v) for v in os.environ.get('M0', '-0.3,-1.0,-1.8,-2.0,-2.5,-2.8,-3.0,-3.5,-4.0,-4.2').split(',')]:
            P_, h0, Vx = gap_setup(Ng, asq ** 2, m0); e0 = solve(h0, Vx, 0.3, 0.0); e1 = solve(h0, Vx, 0.3, 0.6); e2 = solve(h0, Vx, 0.0, -0.6)
            print('   m₀ = %+.2f: без P — E = %.6f, ⟨ψ̄ψ⟩ = %+.4f | с P — E = %.6f, ⟨ψ̄ψ⟩ = %+.4f, ⟨ψ̄iγ₅ψ⟩ = %+.4f (невязка %.0e) | другой знак: ⟨ψ̄iγ₅ψ⟩ = %+.4f, E = %.6f; ΔE = %+.5f'
                  % (m0, e0[0], e0[1], e1[0], e1[1], e1[2], e1[3], e2[2], e2[0], min(e1[0], e2[0]) - e0[0]), flush=True)

if __name__ == '__main__':
    T0 = time.time()
    if os.environ.get('PART', 'AB') in ('A', 'AB'): part_A()
    if os.environ.get('PART', 'AB') in ('B', 'AB'): part_B()
    print('   %.0f с' % (time.time() - T0), flush=True)
