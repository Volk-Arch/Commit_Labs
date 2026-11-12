"""Н2 + Р5: какие заряды несут дислокации окна (фазон) и нет ли среди них зарядов «по модулю трети» (журнал `track31-doc` §56).
Дислокация окна: сдвиг окна, обходя линию, набегает на тень вектора решётки b* — кристалл по ту сторону разреза сдвинут на b (§54: сдвиг окна на b* = сдвиг кристалла на b).
Заряд дислокации, не зависящий от системы отсчёта, — аддитивная функция от b, которую все бусты и повороты оставляют на месте: это фактор-группа решётки Z[τ]^n по подгруппе,
порождённой (Λ − 1)b (коинварианты Лоренца). Считаем её точно — нормальной формой Смита над Z; проверяем, что найденный заряд — ℓ(b) = τ²b_t + b_x + b_y + b_z по модулю 2,
что растяжение ×τ переставляет три ненулевых заряда (Z₃), и есть ли целая (U(1)) или тройная (Z₃, «трети») часть."""
import os, sys, itertools, numpy as np, sympy as sp
from sympy.matrices.normalforms import smith_normal_form

def rm(a, b): return np.array([[a, b], [b, a + b]])                  # умножение на a + bτ в базисе (1, τ)
def blk(M, n):
    B = np.zeros((2 * n, 2 * n), int)
    for i in range(n):
        for j in range(n): B[2 * i:2 * i + 2, 2 * j:2 * j + 2] = rm(*M[i][j]).T
    return B
one, zero, tau, m1 = (1, 0), (0, 0), (0, 1), (-1, 0)

def gens(n):
    G = []
    for ax in range(1, n):
        M = [[one if i == j else zero for j in range(n)] for i in range(n)]; M[0][0] = tau; M[ax][ax] = tau; M[0][ax] = one; M[ax][0] = tau; G.append(blk(M, n))
    if n == 4:
        G.append(blk([[one if j == k else zero for j in range(4)] for k in (0, 2, 3, 1)], 4))
        G.append(blk([[one, zero, zero, zero], [zero, zero, m1, zero], [zero, one, zero, zero], [zero, zero, zero, one]], 4))
        G.append(blk([[one, zero, zero, zero], [zero, m1, zero, zero], [zero, zero, one, zero], [zero, zero, zero, one]], 4))   # отражение оси (P)
    else:
        G.append(blk([[one, zero], [zero, m1]], 2))
    return G

def coinv(G, n):
    A = np.hstack([g - np.eye(2 * n, dtype=int) for g in G]); S = smith_normal_form(sp.Matrix(A), domain=sp.ZZ)
    d = [abs(int(S[i, i])) for i in range(min(S.shape)) if S[i, i] != 0]; return [x for x in d if x != 1], 2 * n - len(d)

if __name__ == '__main__':
    for n, nm in ((2, '1+1'), (4, '3+1')):
        tors, free = coinv(gens(n), n)
        print('%s: заряды дислокаций, не зависящие от системы отсчёта (коинварианты Лоренца решётки Z[τ]^%d): кручение %s, целых (U(1)) %d → группа зарядов %s'
              % (nm, n, tors, free, ' × '.join('Z%d' % t for t in tors) + (' × Z^%d' % free if free else '') if tors or free else 'тривиальна'), flush=True)
    # явный заряд: ℓ(b) mod 2 инвариантен и различает все 4 класса фактор-группы
    G = gens(4); rs = np.random.default_rng(1); ok = True
    def ell(b):                                                       # b — 8 целых (a, b по осям t, x, y, z); ℓ = τ²t + x + y + z в F₄ = Z[τ]/2
        t = (b[0] + b[1], b[0] + 2 * b[1]); return tuple(((t[k] + b[2 + k] + b[4 + k] + b[6 + k]) % 2) for k in range(2))   # τ²(a + bτ) = (a + b) + (a + 2b)τ
    for _ in range(2000):
        b = rs.integers(-9, 10, 8)
        for g in G: ok &= ell(g @ b) == ell(b)
    vals = {ell(np.array(v)) for v in itertools.product(range(2), repeat=8)}
    print('заряд ℓ(b) = τ²b_t + b_x + b_y + b_z (mod 2): не меняется ни одним бустом/поворотом/отражением на 2000 случайных b: %s; принимает %d значения {0, 1, τ, τ²}; '
          'складывается при слиянии дислокаций (ℓ линейна); два одинаковых заряда гасят друг друга (2ℓ = 0)' % ('да' if ok else 'НЕТ', len(vals)), flush=True)
    T = np.zeros((8, 8), int)
    for i in range(4): T[2 * i:2 * i + 2, 2 * i:2 * i + 2] = rm(0, 1).T
    name = {(0, 0): '0', (1, 0): '1', (0, 1): 'τ', (1, 1): 'τ²'}
    b = np.array([1, 0, 0, 0, 0, 0, 0, 0]); cyc = [name[ell(b)]]
    for _ in range(3): b = T @ b; cyc.append(name[ell(b)])
    comm = all((g @ T == T @ g).all() for g in G)
    print('растяжение ×τ (коммутирует с Лоренцем: %s) переставляет заряды: %s — Z₃ действует на заряды как автоморфизм, сама группа зарядов Z₂ × Z₂ (тройной части нет)'
          % ('да' if comm else 'НЕТ', ' → '.join(cyc)), flush=True)
    print('коразмерность: дислокация окна — линия в пространстве (струна в 3+1, как вихрь), а не точка: заряд ℓ несут струны, точечных зарядов у сдвига окна нет', flush=True)
    Pm = G[-1]; fixP = all(ell(Pm @ np.array(v)) == ell(np.array(v)) for v in itertools.product(range(2), repeat=8))
    print('проверка совпадения «Z₂ × Z₂ = центр Spin(4) = SU(2)_L × SU(2)_R»: отражение P в Spin(4) меняет местами (−1, 1) и (1, −1); на зарядах окна P действует %s → '
          'отождествление с центром двойника Лоренца %s' % ('тождественно' if fixP else 'нетривиально', '✗ (совпадение чисел, не структуры)' if fixP else 'возможно'), flush=True)
    print('для Н2: дробные заряды «в третях» потребовали бы Z₃ в группе зарядов — её нет (2 × 2, а не 3); N = 3 из аномалий через заряды окна — ✗', flush=True)
