"""Где может прятаться «тройка»: арифметика кристалла по модулю простых (журнал `track31-doc` §38).
Внутреннее число обязано коммутировать с Лоренцем; в §32 с образом Лоренца коммутировали только растяжения на единицы поля (инфляция ×τ). Кристалл Z[τ]⁴ распадается
на классы по модулю идеала I (подкристаллы — сдвиги решётки I·Z[τ]⁴); бусты и повороты переводят классы в классы (матрицы целые над Z[τ]), а умножение на τ —
перестановка классов, коммутирующая с ними (скаляр). Считаем:
 1. порядок τ в кольце Z[τ]/(p) для простых p — какой циклический «внутренний» сдвиг даёт инфляция на классах (для кубического θ = 2cos 2π/7 — то же);
 2. для I = (2): классы F₄⁴ (256), орбиты группы Лоренца кристалла (бусты из Z[τ] + повороты куба) на классах, отдельно — с инфляцией; как делится одна координата;
 3. переставляют ли бусты классы внутри «тройки» (тогда метка класса — не внутренняя, а лоренцева; внутренним остаётся только Z₃ инфляции)."""
import os, sys, math, itertools, numpy as np

def mulmod(a, b, p, c):                         # Z[θ]/(p): элементы — векторы коэффициентов, минимальный многочлен c (моничный, младшие сначала: x^n = −Σ c_k x^k)
    n = len(a); r = [0] * (2 * n - 1)
    for i in range(n):
        for j in range(n): r[i + j] += a[i] * b[j]
    for k in range(2 * n - 2, n - 1, -1):
        t = r[k]; r[k] = 0
        for j in range(n): r[k - n + j] -= t * c[j]
    return tuple(x % p for x in r[:n])

def order(x, p, c):
    one = tuple([1] + [0] * (len(x) - 1)); y = x; k = 1
    while y != one:
        y = mulmod(y, x, p, c); k += 1
        if k > p ** len(x) + 2: return None
    return k

if __name__ == '__main__':
    GOLD = [-1, -1]; CUB = [-1, -2, 1]                                              # τ² = τ + 1 (x² − x − 1); θ³ = −θ² + 2θ + 1 (x³ + x² − 2x − 1)
    print('1. порядок образующей в кольце классов по модулю p (инфляция на классах — циклический сдвиг этого порядка, коммутирует с Лоренцем):', flush=True)
    for nm, c, x in (('золотое τ', GOLD, (0, 1)), ('кубическое θ', CUB, (0, 1, 0))):
        print('   %s: %s' % (nm, '; '.join('p = %d → %s' % (p, order(x, p, c)) for p in (2, 3, 5, 7, 11, 13))), flush=True)
    # 2. классы по модулю 2 у золотого кристалла: F₄ = {0, 1, τ, τ² = τ + 1}
    p = 2; F = [(0, 0), (1, 0), (0, 1), (1, 1)]; ix = {v: i for i, v in enumerate(F)}
    add = lambda a, b: ((a[0] + b[0]) % 2, (a[1] + b[1]) % 2); mul = lambda a, b: mulmod(a, b, 2, GOLD)
    tau = (0, 1); one = (1, 0); zero = (0, 0)
    print('2. по модулю 2: кольцо классов — поле F₄ = {0, 1, τ, τ + 1}; умножение на τ: 1 → τ → τ + 1 → 1 (цикл длины %d), 0 → 0 — каждая координата делится на 1 + 3' % order(tau, 2, GOLD), flush=True)
    vecs = list(itertools.product(range(4), repeat=4))                              # класс события: (t, x, y, z) mod 2, каждая — элемент F₄
    def apply(M, v):
        out = []
        for i in range(4):
            s = zero
            for j in range(4): s = add(s, mul(M[i][j], F[v[j]]))
            out.append(ix[s])
        return tuple(out)
    gens = []
    for ax in (1, 2, 3):                                                             # буст вдоль оси: p = τ, q = 1, θq = τ (p² − τq² = 1)
        M = [[one if i == j else zero for j in range(4)] for i in range(4)]; M[0][0] = tau; M[ax][ax] = tau; M[0][ax] = one; M[ax][0] = tau; gens.append(M)
    for perm in ((0, 2, 3, 1), (0, 2, 1, 3)):                                        # повороты куба: знаки по модулю 2 исчезают, остаются перестановки осей
        gens.append([[one if j == perm[i] else zero for j in range(4)] for i in range(4)])
    def orbits(ops):
        seen = {}; orb = []
        for v in vecs:
            if v in seen: continue
            stack = [v]; seen[v] = len(orb); cur = [v]
            while stack:
                u = stack.pop()
                for op in ops:
                    w = op(u)
                    if w not in seen: seen[w] = len(orb); stack.append(w); cur.append(w)
            orb.append(cur)
        return orb
    L_ops = [lambda v, M=M: apply(M, v) for M in gens]
    infl = lambda v: tuple(ix[mul(tau, F[k])] for k in v)
    oL = orbits(L_ops); oLI = orbits(L_ops + [infl])
    print('   орбиты группы Лоренца кристалла на 256 классах: %d орбит, размеры %s' % (len(oL), sorted(len(o) for o in oL)), flush=True)
    print('   с инфляцией ×τ: %d орбит, размеры %s' % (len(oLI), sorted(len(o) for o in oLI)), flush=True)
    comm = all(apply(M, infl(v)) == infl(apply(M, v)) for M in gens for v in vecs)
    print('   инфляция ×τ коммутирует с бустами и поворотами на всех классах: %s; её порядок на классах: %d' % (comm, max(order(tau, 2, GOLD), 1)), flush=True)
    # 3. держат ли бусты «тройку» по одной координате: класс (0, a, 0, 0), a ∈ {1, τ, τ + 1}
    v1 = (0, 1, 0, 0); im = apply(gens[0], v1)
    print('3. буст вдоль x переводит класс (0, 1, 0, 0) в %s — смешивает время и пространство по модулю 2: метка класса крутится при бусте (лоренцева, не внутренняя); '
          'внутренним остаётся только Z₃ инфляции' % str(tuple('0' if k == 0 else ('1', 'τ', 'τ+1')[k - 1] for k in im)), flush=True)
    # Z₃ инфляции на орбите: делит ли он орбиты Лоренца на тройки
    split = [len(o) for o in oL if infl(o[0]) not in set(o)]
    print('   орбиты Лоренца, которые инфляция переводит в ДРУГИЕ орбиты (тогда Z₃ — честная внутренняя метка «цвет» орбит): %d из %d' % (len(split), len(oL)), flush=True)
    nm = lambda v: '(' + ', '.join('0' if k == 0 else ('1', 'τ', 'τ+1')[k - 1] for k in v) + ')'
    sing = [o[0] for o in oL if len(o) == 1]
    print('4. Лоренц-инвариантные классы (одноэлементные орбиты — подкристаллы, которые ВСЕ бусты и повороты переводят в себя): %s' % ', '.join(nm(v) for v in sing), flush=True)
    print('   инфляция ×τ на них: %s' % '; '.join('%s → %s' % (nm(v), nm(infl(v))) for v in sing), flush=True)
    # доля событий кристалла в каждом из четырёх классов (кристалл ρ = 4, ромб H = 7)
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
    from goldlab import worlds as Wd
    w = Wd.gold31(4.0, 'diamond', H=float(os.environ.get('HW', '14'))); X = w.X.copy(); TAU = (1 + 5 ** .5) / 2
    X[:, 0] /= math.sqrt(TAU)                                                       # время в мире масштабировано √τ; координаты — числа a + bτ
    def cls(x):
        b = round((x - round(x)) / (TAU - 1)) if False else None
        # a + bτ = x: b — из сопряжения нельзя (нет тени здесь), ищем целые a, b с |a + bτ − x| < 1e-9 перебором b
        for bb in range(-40, 41):
            aa = round(x - bb * TAU)
            if abs(aa + bb * TAU - x) < 1e-7: return (aa % 2, bb % 2)
        return None
    C = np.array([[ix[cls(x)] for x in row] for row in X]); cnt = {}
    for row in map(tuple, C): cnt[row] = cnt.get(row, 0) + 1
    print('   доля событий мира (ρ = 4, ромб, %d событий; занято классов %d из 256) в этих классах: %s; в среднем на класс 1/256 = %.4f' % (len(X), len(cnt), ', '.join('%s %.4f' % (nm(v), cnt.get(v, 0) / len(X)) for v in sing), 1 / 256), flush=True)
