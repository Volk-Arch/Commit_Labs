"""Узоры и циклы графа — откуда «тройка» (журнал `track31-doc` §53; идея пользователя 23 окт.: повторяющиеся узоры «3 соседа / 3 предшественника / 3 потомка»,
граф «самозакручивается» — попадает в цикл).
 У1. Валентность: сколько у события ближайших предшественников (связей в прошлое — пар без событий между) в 1+1, 2+1, 3+1. Кристалл против посева Пуассона той же
     плотности в том же ромбе (тот же прибор). Как растёт число связей с размером ромба; сколько среди связей РАЗНЫХ по инварианту Q = τ² собственного времени
     (у кристалла Q — число a + bτ, у посева все разные); сколько связей самой короткой длины.
 Ц1–Ц2. Самозакручивание по модулю p: кристалл по модулю p — конечный «узор» (классы Z[τ]⁴/p); группа Лоренца кристалла (бусты из Z[τ] + повороты куба)
     и инфляция ×τ действуют на нём. Внутренняя симметрия — то, что коммутирует со всей группой Лоренца (коммутант); считаем его размер, коммутативен ли он
     (неабелева внутренняя группа, как у цвета, требует некоммутативного коммутанта), Лоренц-инвариантные классы и как цикл инфляции переставляет орбиты."""
import os, sys, math, itertools, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.core import crystal, TAU

def r_for(rho, d):                                   # плотность = объём шара тени / √5^d
    V1 = math.pi ** (d / 2) / math.gamma(d / 2 + 1); return (rho * 5 ** (d / 2) / V1) ** (1 / d)

def diamond(d, rho, H, kind, seed=1):
    hh = H / 2
    if kind == 'gold':
        P = crystal([(-hh, hh)] * d, r_for(rho, d))
    else:
        rs = np.random.default_rng(seed); Pg = crystal([(-hh, hh)] * d, r_for(rho, d)); Pg = Pg[np.abs(Pg[:, 0]) + np.linalg.norm(Pg[:, 1:], axis=1) <= hh]
        n = len(Pg); P = np.zeros((0, d))
        while len(P) < n:
            Q = rs.uniform(-hh, hh, (4 * n, d)); Q = Q[np.abs(Q[:, 0]) + np.linalg.norm(Q[:, 1:], axis=1) <= hh]; P = np.vstack([P, Q])
        return P[:n]
    return P[np.abs(P[:, 0]) + np.linalg.norm(P[:, 1:], axis=1) <= hh]

def past_links(X, j):
    d = X[j] - X; pas = np.nonzero((d[:, 0] > 0) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 1e-12))[0]
    Y = X[pas]; e = Y[None, :, :] - Y[:, None, :]; prec = (e[..., 0] > 0) & (e[..., 0] ** 2 - (e[..., 1:] ** 2).sum(-1) > 1e-12)
    lk = pas[~prec.any(1)]; dd = X[j] - X[lk]; return lk, dd[:, 0] ** 2 - (dd[:, 1:] ** 2).sum(1)

def part_U1():
    print('У1. Валентность: связи в прошлое у событий в середине ромба (кристалл против посева той же плотности; 12 событий у центра, среднее и разброс)', flush=True)
    cfg = {2: (4.0, (8, 16, 32)), 3: (3.0, (6, 9, 12)), 4: (2.0, (6, 8, 10))}
    for d, (rho, Hs) in cfg.items():
        for H in Hs:
            row = []
            for kind in ('gold', 'pois'):
                X = diamond(d, rho, H, kind); cen = np.argsort(np.linalg.norm(X, axis=1))[:12]
                nl, nq, nmin, q0 = [], [], [], []
                for j in cen:
                    lk, Q = past_links(X, j)
                    if len(lk) == 0: continue
                    nl.append(len(lk)); Qr = np.round(Q, 6); u, c = np.unique(Qr, return_counts=True); nq.append(len(u)); nmin.append(int(c[0])); q0.append(u[0])
                row.append((len(X), np.mean(nl), np.std(nl), np.mean(nq), np.mean(nmin), np.min(nl), np.max(nl)))
            (ng, ml, sl, mq, mm, lo, hi), (npo, mlp, slp, mqp, mmp, lop, hip) = row
            print('   %d+1, ρ = %g, ромб H = %g (%d событий): кристалл — связей %.1f ± %.1f (от %d до %d), разных Q %.1f, самых коротких %.1f; посев — связей %.1f ± %.1f, разных Q %.1f'
                  % (d - 1, rho, H, ng, ml, sl, lo, hi, mq, mm, mlp, slp, mqp), flush=True)
    # начало координат — особое событие (тень = центр окна: у него вся группа Лоренца кристалла) — узор его связей по слоям Q
    X = diamond(4, 2.0, 10, 'gold'); j0 = int(np.argmin(np.linalg.norm(X, axis=1))); lk, Q = past_links(X, j0)
    u, c = np.unique(np.round(Q, 6), return_counts=True)
    print('   начало координат (3+1, H = 10): связей %d, по инварианту Q: %s' % (len(lk), ', '.join('Q = %.4f: %d' % (a, b) for a, b in zip(u[:8], c[:8]))), flush=True)
    print('   (кристалл точно лоренц-инвариантен: бусты Z[τ] переводят связь в связь, поэтому у события бесконечно много связей — в ромбе их число растёт с H; '
          'конечная валентность «3» означала бы выделенную систему отсчёта)', flush=True)

# ---------- Ц1–Ц2: кристалл по модулю p ----------
def ring_mat(c):                                      # умножение на c = a + bτ в базисе (1, τ): τ·1 = τ, τ·τ = 1 + τ
    a, b = c; return np.array([[a, b], [b, a + b]])

def lorentz_gens(p):
    """8×8 матрицы над F_p (4 координаты × 2 коэффициента): бусты вдоль x, y, z (t' = τt + x, x' = τt + τx) и повороты куба (цикл осей, 90° вокруг z)."""
    one, zero, tau = (1, 0), (0, 0), (0, 1); gens = []
    def blk(M):
        B = np.zeros((8, 8), int)
        for i in range(4):
            for j in range(4): B[2 * i:2 * i + 2, 2 * j:2 * j + 2] = ring_mat(M[i][j]).T
        return B % p
    for ax in (1, 2, 3):
        M = [[one if i == j else zero for j in range(4)] for i in range(4)]; M[0][0] = tau; M[ax][ax] = tau; M[0][ax] = one; M[ax][0] = tau; gens.append(blk(M))
    P = [[one if j == k else zero for j in range(4)] for k in (0, 2, 3, 1)]; gens.append(blk(P))
    R = [[one, zero, zero, zero], [zero, zero, (p - 1, 0), zero], [zero, one, zero, zero], [zero, zero, zero, one]]; gens.append(blk(R))
    return gens

def nullspace_mod(A, p):
    A = A.copy() % p; m, n = A.shape; piv = []; r = 0
    for c in range(n):
        k = next((i for i in range(r, m) if A[i, c]), None)
        if k is None: continue
        A[[r, k]] = A[[k, r]]; A[r] = A[r] * pow(int(A[r, c]), p - 2, p) % p
        for i in range(m):
            if i != r and A[i, c]: A[i] = (A[i] - A[i, c] * A[r]) % p
        piv.append(c); r += 1
        if r == m: break
    free = [c for c in range(n) if c not in piv]; basis = []
    for f in free:
        v = np.zeros(n, int); v[f] = 1
        for i, c in enumerate(piv): v[c] = (-A[i, f]) % p
        basis.append(v)
    return basis

def commutant(gens, p):
    n = gens[0].shape[0]; rows = []
    for G in gens:                                    # M G − G M = 0, неизвестные — элементы M (n²)
        for i in range(n):
            for j in range(n):
                r = np.zeros(n * n, int)
                for k in range(n): r[i * n + k] += G[k, j]; r[k * n + j] -= G[i, k]
                rows.append(r % p)
    B = nullspace_mod(np.array(rows), p); return [b.reshape(n, n) for b in B]

def part_C(primes=(2, 3, 5, 7, 11, 13)):
    print('Ц1. Внутренняя симметрия кристалла по модулю p — коммутант группы Лоренца (всё линейное, что перестановочно со всеми бустами и поворотами):', flush=True)
    for p in primes:
        g = lorentz_gens(p); C = commutant(g, p)
        comm = all(((A @ B - B @ A) % p == 0).all() for A in C for B in C)
        a, b, k = 0, 1, 1; x = (0, 1)
        while x != (1, 0): x = ((x[1]) % p, (x[0] + x[1]) % p); k += 1
        kind = 'ветвится' if p == 5 else ('распадается (два множителя F_p × F_p)' if pow(5, (p - 1) // 2, p) == 1 and p != 2 else 'инертно (поле из p² элементов)')
        print('   p = %2d (%s): размер коммутанта %d (2 = только умножения на числа a + bτ), коммутативен: %s; цикл инфляции ×τ длины %d'
              % (p, kind, len(C), 'да' if comm else 'НЕТ', k), flush=True)
    # p = 2: группа обратимых элементов коммутанта
    from collections import Counter
    C = commutant(lorentz_gens(2), 2); I8 = np.eye(8, dtype=int); U = []
    for coef in itertools.product(range(2), repeat=len(C)):
        M = sum(c * B for c, B in zip(coef, C)) % 2 if any(coef) else np.zeros((8, 8), int)
        X = M.copy(); k = 1
        while k <= 64 and not (X == I8).all(): X = X @ M % 2; k += 1
        if k <= 64: U.append((M, k))
    cen = sum(all(((A @ B - B @ A) % 2 == 0).all() for B, _ in U) for A, _ in U)
    comm = {(A @ B @ np.linalg.matrix_power(A, ka - 1) @ np.linalg.matrix_power(B, kb - 1) % 2).tobytes() for A, ka in U for B, kb in U}
    print('   p = 2: обратимых элементов коммутанта %d; порядки элементов %s; центр %d; коммутаторная подгруппа %d — как у A₄ × Z₂² (48; 1/15/8/24; 4; 4)'
          % (len(U), sorted(Counter(k for _, k in U).items()), cen, len(comm)), flush=True)
    print('   механизм: в характеристике 2 форма Лоренца — полный квадрат, Q = ℓ(v)², ℓ = τ²t + x + y + z — инвариантная линейная функция, u = (1, τ², τ², τ²) — инвариантный класс; '
          'коммутант = {a + b·u·ℓ(v) + c·u·ℓ(v)²}, некоммутативность — от сопряжения Галуа ℓ ↦ ℓ² (τ ↔ τ²)', flush=True)
    for p in (2, 3):
        g = lorentz_gens(p); q = p * p; pts = list(itertools.product(range(p), repeat=8)); idx = {v: i for i, v in enumerate(pts)}
        acts = [np.array([idx[tuple((G @ np.array(v)) % p)] for v in pts]) for G in g]
        T = np.zeros((8, 8), int)
        for i in range(4): T[2 * i:2 * i + 2, 2 * i:2 * i + 2] = ring_mat((0, 1)).T
        inf = np.array([idx[tuple((T @ np.array(v)) % p)] for v in pts])
        lab = -np.ones(len(pts), int); orb = []
        for s in range(len(pts)):
            if lab[s] >= 0: continue
            st = [s]; lab[s] = len(orb); cur = [s]
            while st:
                u = st.pop()
                for A in acts:
                    w = A[u]
                    if lab[w] < 0: lab[w] = len(orb); st.append(w); cur.append(w)
            orb.append(cur)
        sizes = sorted(len(o) for o in orb); fixed = [o[0] for o in orb if len(o) == 1]
        cyc = []                                       # как инфляция переставляет орбиты: длины циклов
        seen = set()
        for o in range(len(orb)):
            if o in seen: continue
            L = 0; c = o
            while True:
                seen.add(c); L += 1; c = lab[inf[orb[c][0]]]
                if c == o: break
            cyc.append(L)
        Qof = lambda v: None
        print('Ц2. p = %d: классов %d; орбит группы Лоренца %d, размеры %s; Лоренц-инвариантных классов %d; инфляция переставляет орбиты циклами длины %s'
              % (p, q ** 4, len(orb), (sizes if len(sizes) <= 24 else str(sizes[:10]) + ' … ' + str(sizes[-6:])), len(fixed), sorted(set(cyc))), flush=True)
        if p == 3:
            # инвариант орбиты — значение формы Q = τt² − x² − y² − z² по модулю 3 (элемент F₉); инфляция умножает Q на τ²
            def Qv(v):
                c = [(v[2 * i], v[2 * i + 1]) for i in range(4)]; mul = lambda a, b: ((a[0] * b[0] + a[1] * b[1]) % p, (a[0] * b[1] + a[1] * b[0] + a[1] * b[1]) % p)
                s = mul((0, 1), mul(c[0], c[0]))
                for i in (1, 2, 3): m = mul(c[i], c[i]); s = ((s[0] - m[0]) % p, (s[1] - m[1]) % p)
                return s
            byQ = {}
            for o in orb: byQ.setdefault(Qv(pts[o[0]]), []).append(len(o))
            print('   по модулю 3 орбиты различаются значением формы Q ∈ F₉: %s; инфляция умножает Q на τ² (порядок 4) → тройки нет, есть четвёрки'
                  % '; '.join('Q = %d+%dτ: %s' % (k[0], k[1], sorted(v)) for k, v in sorted(byQ.items())), flush=True)

if __name__ == '__main__':
    T0 = time.time()
    if os.environ.get('PART', 'UC') in ('UC', 'U'): part_U1(); print('   %.0f с' % (time.time() - T0), flush=True)
    if os.environ.get('PART', 'UC') in ('UC', 'C'): part_C(); print('   %.0f с' % (time.time() - T0), flush=True)
