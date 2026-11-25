"""Р2: кристалл на икосианах — даёт ли «большее внутреннее пространство» (E₈ ⊃ SU(3) × E₆) внутреннюю группу (журнал `track31-doc` §57).
Икосианы I — Z-оболочка 120 единиц бинарного икосаэдра 2I в кватернионах над Q(√5): кольцо, ранг 8 над Z (с формой «норма + сопряжённая норма» — решётка E₈).
Кристалл того же устройства, что золотой: событие x ∈ I есть ⟺ тень x′ в шаре; порядок — по форме q(x) = τx₀² − x₁² − x₂² − x₃² (лоренцева, у тени — определённая).
Считаем точно:
 1. ранг и индекс: Z[τ]⁴ ⊂ I (насколько икосианы плотнее нашей решётки);
 2. группа покоя: сопряжения x ↦ u x ū (u ∈ 2I) сохраняют I и q — вращения икосаэдра (у Z[τ]⁴ — только куб);
 3. буст золотого кристалла Λ (t′ = τt + x, x′ = τt + τx): сохраняет ли I, какая наименьшая степень сохраняет;
 4. внутреннее: коммутант группы Лоренца икосианового кристалла (над Q и по модулю 2) — то, что перестановочно со всеми бустами и вращениями;
 5. левые умножения на единицы x ↦ u x: сохраняют решётку и окно тени (|u′x′| = |x′|), но сохраняют ли порядок (форму q)?"""
import os, sys, itertools, numpy as np, sympy as sp
from fractions import Fraction as Fr
from sympy.matrices.normalforms import hermite_normal_form

T = sp.GoldenRatio
def num(p, q): return (Fr(p), Fr(q))                         # p + qτ
def nmul(a, b): return (a[0] * b[0] + a[1] * b[1], a[0] * b[1] + a[1] * b[0] + a[1] * b[1])
def nadd(a, b): return (a[0] + b[0], a[1] + b[1])
def nneg(a): return (-a[0], -a[1])
def qmul(x, y):                                               # кватернионы: (w, i, j, k)
    w1, x1, y1, z1 = x; w2, x2, y2, z2 = y; m = nmul; ad = lambda *a: (sum(t[0] for t in a), sum(t[1] for t in a))
    return (ad(m(w1, w2), nneg(m(x1, x2)), nneg(m(y1, y2)), nneg(m(z1, z2))), ad(m(w1, x2), m(x1, w2), m(y1, z2), nneg(m(z1, y2))),
            ad(m(w1, y2), nneg(m(x1, z2)), m(y1, w2), m(z1, x2)), ad(m(w1, z2), m(x1, y2), nneg(m(y1, x2)), m(z1, w2)))
def qconj(x): return (x[0], nneg(x[1]), nneg(x[2]), nneg(x[3]))
def vec(x): return [c for comp in x for c in comp]           # 8 рациональных координат (p, q) по компонентам

def units():
    h = Fr(1, 2); U = set()
    for k in range(4):
        for s in (1, -1):
            v = [num(0, 0)] * 4; v[k] = num(s, 0); U.add(tuple(v))
    for sg in itertools.product((1, -1), repeat=4): U.add(tuple(num(s * h, 0) for s in sg))
    base = [num(0, 0), num(h, 0), num(-h, h), num(0, h)]     # 0, ½, ½τ⁻¹ = ½(τ − 1), ½τ
    for perm in itertools.permutations(range(4)):
        inv = sum(1 for a in range(4) for b in range(a + 1, 4) if perm[a] > perm[b])
        if inv % 2: continue
        for sg in itertools.product((1, -1), repeat=3):
            v = [None] * 4; si = iter(sg)
            for pos, src in enumerate(perm):
                c = base[src]; v[pos] = c if src == 0 else (c if next(si) > 0 else nneg(c))
            U.add(tuple(v))
    return sorted(U)

def matrix_of(f):                                             # 8×8 рациональная матрица линейного отображения кватернионов
    E = []
    for k in range(4):
        for r in range(2):
            x = [num(0, 0)] * 4; x[k] = num(1, 0) if r == 0 else num(0, 1); E.append(vec(f(tuple(x))))
    return sp.Matrix(E).T

if __name__ == '__main__':
    U = units(); print('Р2. единиц бинарного икосаэдра 2I: %d (замкнуты относительно умножения: %s)' % (len(U), all(qmul(a, b) in set(U) for a in U[:20] for b in U[:20])), flush=True)
    V = sp.Matrix([[int(2 * c) for c in vec(u)] for u in U]).T                                       # координаты × 2 — целые
    H = hermite_normal_form(V); B = H[:, :8] if H.shape[1] >= 8 else H                                 # базис решётки I (в координатах ×2)
    B = sp.Matrix(B); rank = B.rank(); detI = abs(B.det()) / 2 ** 8; detZ = 1
    print('1. икосианы I: ранг над Z %d; объём ячейки %s против Z[τ]⁴ (1) → индекс [I : Z[τ]⁴] = %s (икосианы плотнее в %s раз)' % (rank, detI, 1 / detI, 1 / detI), flush=True)
    Binv = B.inv()
    def preserves(M):                                         # M в координатах (p, q); решётка — столбцы B/2
        X = Binv * M * B; return all(x.is_integer for x in X)
    conj = {}
    for u in U:
        M = matrix_of(lambda x, u=u: qmul(qmul(u, x), qconj(u))); conj[tuple(M)] = M
    Q = sp.diag(*[1, 0, 0, 0, 0, 0, 0, 0])
    def qform(x):                                             # q = τx₀² − |x⃗|² как число p + qτ
        s = nmul(nmul(num(0, 1), x[0]), x[0])
        for k in (1, 2, 3): s = nadd(s, nneg(nmul(x[k], x[k])))
        return s
    rs = np.random.default_rng(0); test = [tuple(num(int(rs.integers(-5, 6)), int(rs.integers(-5, 6))) for _ in range(4)) for _ in range(30)]
    qok = all(qform(qmul(qmul(u, x), qconj(u))) == qform(x) for u in U[:30] for x in test)
    print('2. группа покоя: сопряжения x ↦ u x ū — различных %d (вращения икосаэдра A₅: 60), сохраняют I: %s, сохраняют форму q: %s (у Z[τ]⁴ группа покоя — куб, 24)'
          % (len(conj), all(preserves(M) for M in list(conj.values())[:60]), qok), flush=True)
    def boost(x):
        t, a = x[0], x[1]; return (nadd(nmul(num(0, 1), t), a), nadd(nmul(num(0, 1), t), nmul(num(0, 1), a)), x[2], x[3])
    L = matrix_of(boost); k = 1; P = L
    while not preserves(P) and k < 30: P = P * L; k += 1
    print('3. буст Λ (t′ = τt + x, x′ = τt + τx): сохраняет I — %s; наименьшая сохраняющая степень Λ^%d' % ('да' if preserves(L) else 'нет', k), flush=True)
    gensL = [P] + [conj[c] for c in list(conj)[:12]]
    # 4. коммутант над Q
    Ms = sp.symbols('m0:64'); Msym = sp.Matrix(8, 8, Ms); eqs = []
    for G in gensL: eqs += list(Msym * G - G * Msym)
    sol = sp.linsolve(eqs, Ms); free = None
    for s_ in sol: free = len(set().union(*[e.free_symbols for e in s_]))
    print('4. коммутант группы Лоренца икосианового кристалла над Q: размерность %d (2 — только умножения на числа a + bτ)' % free, flush=True)
    # по модулю 2: действие на I/2I в базисе B
    def mod2(M): X = Binv * M * B; return np.array([[int(x) % 2 for x in X.row(i)] for i in range(8)])
    G2 = [mod2(G) for G in gensL]
    rows = []
    for G in G2:
        for i in range(8):
            for j in range(8):
                r = np.zeros(64, int)
                for kk in range(8): r[i * 8 + kk] += G[kk, j]; r[kk * 8 + j] -= G[i, kk]
                rows.append(r % 2)
    A = np.array(rows) % 2; m_, n_ = A.shape; rk = 0; A = A.copy()
    for c in range(n_):
        piv = next((i for i in range(rk, m_) if A[i, c]), None)
        if piv is None: continue
        A[[rk, piv]] = A[[piv, rk]]
        for i in range(m_):
            if i != rk and A[i, c]: A[i] ^= A[rk]
        rk += 1
    print('   по модулю 2 (I/2I): размер коммутанта над F₂ %d (у Z[τ]⁴ было 6 — A₄ × Z₂²)' % (64 - rk), flush=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from patterns31 import nullspace_mod
    from collections import Counter
    rows2 = []
    for G in G2:
        for i in range(8):
            for j in range(8):
                r = np.zeros(64, int)
                for kk in range(8): r[i * 8 + kk] += G[kk, j]; r[kk * 8 + j] -= G[i, kk]
                rows2.append(r % 2)
    Cb = [b.reshape(8, 8) for b in nullspace_mod(np.array(rows2), 2)]; I8 = np.eye(8, dtype=int); Ug = []
    for coef in itertools.product(range(2), repeat=len(Cb)):
        M = sum(c * Bm for c, Bm in zip(coef, Cb)) % 2 if any(coef) else np.zeros((8, 8), int)
        X = M.copy(); kk = 1
        while kk <= 64 and not (X == I8).all(): X = X @ M % 2; kk += 1
        if kk <= 64: Ug.append((M, kk))
    cen = sum(all(((A_ @ B_ - B_ @ A_) % 2 == 0).all() for B_, _ in Ug) for A_, _ in Ug)
    print('   его обратимые: %d, порядки %s, центр %d (у Z[τ]⁴: 48; 1/15/8/24; 4 — A₄ × Z₂²)' % (len(Ug), sorted(Counter(k_ for _, k_ in Ug).items()), cen), flush=True)
    # 5. левые умножения
    lq = all(qform(qmul(u, x)) == qform(x) for u in U[:30] for x in test); ln = True
    nrm = lambda x: nadd(nadd(nmul(x[0], x[0]), nmul(x[1], x[1])), nadd(nmul(x[2], x[2]), nmul(x[3], x[3])))
    ln = all(nrm(qmul(u, x)) == nrm(x) for u in U[:30] for x in test)
    frac = np.mean([qform(qmul(u, x)) == qform(x) for u in U for x in test])
    print('5. левые умножения x ↦ u x: сохраняют решётку и окно тени (норма кватерниона — да: %s), сохраняют порядок (форму q) — %s (доля пар %.3f): '
          'это симметрия множества событий, но не порядка' % (ln, 'да' if lq else 'нет', frac), flush=True)
