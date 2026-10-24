"""Главный вопрос, шаг 1б: полная внутренняя группа на классах по модулю 2 — все преобразования классов, коммутирующие с группой Лоренца кристалла (журнал `track31-doc` §41).
Классы разности событий по модулю 2 — пространство F₄⁴; бусты (p = τ, q = 1) и повороты куба действуют линейно. Ищем точно (линейная алгебра над F₄):
 1. линейные M с MG = GM для всех образующих G (алгебра-централизатор; обратимые — группа);
 2. полулинейные (с Фробениусом x ↦ x², τ ↔ τ + 1 — сопряжение Галуа по модулю 2): M·σ(G) = G·M;
 3. сдвиги c с Gc = c (неподвижные классы: ожидаем прямую L = F₄·u);
 4. как найденная группа действует на L (u, τu, τ²u): ждём A₄ = V₄ ⋊ Z₃ (группа тетраэдра, неприводимые 1, 1′, 1″, 3)."""
import itertools, numpy as np
ADD = lambda a, b: a ^ b
MUL = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]                       # 0, 1, τ (2), τ+1 (3): τ² = τ + 1
INV = {1: 1, 2: 3, 3: 2}; FROB = [0, 1, 3, 2]
def matmul(A, B):
    n = len(A); m = len(B[0]); k = len(B); C = [[0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = 0
            for t in range(k): s ^= MUL[A[i][t]][B[t][j]]
            C[i][j] = s
    return C
def nullspace(rows, nv):
    R = [r[:] for r in rows]; piv = []; rr = 0
    for c in range(nv):
        p = next((i for i in range(rr, len(R)) if R[i][c]), None)
        if p is None: continue
        R[rr], R[p] = R[p], R[rr]; iv = INV[R[rr][c]]; R[rr] = [MUL[iv][x] for x in R[rr]]
        for i in range(len(R)):
            if i != rr and R[i][c]:
                f = R[i][c]; R[i] = [x ^ MUL[f][y] for x, y in zip(R[i], R[rr])]
        piv.append(c); rr += 1
    free = [c for c in range(nv) if c not in piv]; basis = []
    for fcol in free:
        v = [0] * nv; v[fcol] = 1
        for i, pc in enumerate(piv): v[pc] = R[i][fcol]                               # над F₄ минус = плюс
        basis.append(v)
    return basis
def det(M):
    M = [r[:] for r in M]; n = len(M); d = 1
    for c in range(n):
        p = next((i for i in range(c, n) if M[i][c]), None)
        if p is None: return 0
        M[c], M[p] = M[p], M[c]; d = MUL[d][M[c][c]]; iv = INV[M[c][c]]
        for i in range(c + 1, n):
            if M[i][c]:
                f = MUL[M[i][c]][iv]; M[i] = [x ^ MUL[f][y] for x, y in zip(M[i], M[c])]
    return d

if __name__ == '__main__':
    one, tau = 1, 2
    gens = []
    for ax in (1, 2, 3):
        G = [[1 if i == j else 0 for j in range(4)] for i in range(4)]; G[0][0] = tau; G[ax][ax] = tau; G[0][ax] = one; G[ax][0] = tau; gens.append(G)
    for perm in ((0, 2, 3, 1), (0, 2, 1, 3)): gens.append([[1 if j == perm[i] else 0 for j in range(4)] for i in range(4)])
    def centralizer(semi):
        rows = []
        for G in gens:
            Gs = [[FROB[x] for x in r] for r in G] if semi else G
            for i in range(4):
                for k in range(4):                                                      # (M·Gs − G·M)_ik = Σ_j m_ij Gs_jk + Σ_j G_ij m_jk (над F₄ минус = плюс)
                    row = [0] * 16
                    for j in range(4): row[4 * i + j] ^= Gs[j][k]; row[4 * j + k] ^= G[i][j]
                    rows.append(row)
        B = nullspace(rows, 16); mats = []
        for coefs in itertools.product(range(4), repeat=len(B)):
            v = [0] * 16
            for c, b in zip(coefs, B):
                if c: v = [x ^ MUL[c][y] for x, y in zip(v, b)]
            M = [v[4 * i:4 * i + 4] for i in range(4)]
            if det(M): mats.append(M)
        return len(B), mats
    dl, lin = centralizer(False); ds, semi = centralizer(True)
    print('1. линейный централизатор группы Лоренца на F₄⁴: алгебра размерности %d (4^%d = %d элементов), обратимых — %d' % (dl, dl, 4 ** dl, len(lin)), flush=True)
    print('2. полулинейный (с сопряжением Галуа по модулю 2): решений-обратимых %d' % len(semi), flush=True)
    rows = []
    for G in gens:
        for i in range(4): rows.append([G[i][j] ^ (1 if i == j else 0) for j in range(4)])
    fix = nullspace(rows, 4); print('3. неподвижные классы (Gc = c для всех G): подпространство размерности %d над F₄ — %s' % (len(fix), fix), flush=True)
    u = [1, 3, 3, 3]; Lv = [[0, 0, 0, 0], u, [MUL[2][x] for x in u], [MUL[3][x] for x in u]]
    key = lambda v: tuple(v); idx = {key(v): k for k, v in enumerate(Lv)}
    acts = set()
    for M in lin:
        img = [key([sum(0 for _ in []) or 0 for _ in range(4)]) for _ in range(0)]
        perm = []
        ok = True
        for v in Lv:
            w = [0] * 4
            for i in range(4):
                s = 0
                for j in range(4): s ^= MUL[M[i][j]][v[j]]
                w[i] = s
            if key(w) not in idx: ok = False; break
            perm.append(idx[key(w)])
        if ok: acts.add(tuple(perm))
    print('4. действие централизатора на L = {0, u, τu, τ²u}: различных перестановок %d: %s' % (len(acts), sorted(acts)), flush=True)
    print('   с сдвигами на L (группа Клейна V₄, коммутируют с Лоренцем, т. к. L неподвижна): группа на L порядка %d (A₄ = V₄ ⋊ Z₃ — 12)' % (4 * len({p for p in acts if p[0] == 0})), flush=True)
