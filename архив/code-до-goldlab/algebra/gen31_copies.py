"""Пункты 1–2 (§43): «копий» в кристалле ровно 4 = 1 + 3 и «ловушка» для тройки; чётность ядра (журнал `track31-doc` §43, опыт `gen31`).
↺ Восстановлено 24 окт. (вечер): исходный `gen31.py` был по ошибке перезаписан опытом К7а (§131, теперь `k7a_31.py`); пересобрано по записи §43 и разбору опыта в реестре.
 1. Лоренц-инвариантные подкристаллы: классы координат Z[τ]⁴ по модулю n (кольцо Z[τ]/(n), n² элементов на координату); группа Лоренца кристалла — золотые бусты вдоль трёх осей
    (p = τ, q = 1) и повороты куба на 90°; считаем одноэлементные орбиты — подкристаллы, которые все бусты и повороты переводят в себя.
 2. «Ловушка»: среди связей порядка (пары без событий между) и среди всех отношений — доли разностей из классов тройки u = (1, τ², τ², τ²), τu, τ²u (по модулю 2) и их собственное время.
 3. Чётность: отражение оси x → −x и инверсия r → −r переводят мир в себя (доля образов, оказавшихся событиями)."""
import os, sys, math, itertools, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
TAU = (1 + 5 ** 0.5) / 2

def ring(n):
    els = [(a, b) for a in range(n) for b in range(n)]
    mul = lambda x, y: ((x[0] * y[0] + x[1] * y[1]) % n, (x[0] * y[1] + x[1] * y[0] + x[1] * y[1]) % n)   # τ² = τ + 1
    add = lambda x, y: ((x[0] + y[0]) % n, (x[1] + y[1]) % n)
    return els, mul, add

def invariant_classes(n):
    els, mul, add = ring(n); ix = {v: i for i, v in enumerate(els)}; E = len(els); one, zero, tau = (1, 0), (0, 0), (0, 1); neg = lambda x: ((-x[0]) % n, (-x[1]) % n)
    mats = []
    for ax in (1, 2, 3):
        M = [[one if i == j else zero for j in range(4)] for i in range(4)]; M[0][0] = tau; M[ax][ax] = tau; M[0][ax] = one; M[ax][0] = tau; mats.append(M)
    for (i1, i2) in ((1, 2), (2, 3), (1, 3)):                                     # поворот на 90° в плоскости (i1, i2): x_i1 → −x_i2, x_i2 → x_i1
        M = [[one if i == j else zero for j in range(4)] for i in range(4)]; M[i1][i1] = zero; M[i2][i2] = zero; M[i1][i2] = neg(one); M[i2][i1] = one; mats.append(M)
    # таблицы умножения для скорости
    mt = np.array([[ix[mul(a, b)] for b in els] for a in els]); at = np.array([[ix[add(a, b)] for b in els] for a in els])
    V = np.array(list(itertools.product(range(E), repeat=4)), dtype=np.int64)
    def apply(M, V):
        out = np.zeros_like(V)
        for i in range(4):
            s = np.full(len(V), ix[zero])
            for j in range(4): s = at[s, mt[ix[M[i][j]], V[:, j]]]
            out[:, i] = s
        return out
    code = lambda V: ((V[:, 0] * E + V[:, 1]) * E + V[:, 2]) * E + V[:, 3]
    base = code(V); fixed = np.ones(len(V), bool)
    for M in mats: fixed &= code(apply(M, V)) == base
    return len(V), int(fixed.sum())

if __name__ == '__main__':
    T0 = time.time()
    for n in [int(x) for x in os.environ.get('NS', '2,3,4,5').split(',')]:
        N, k = invariant_classes(n); print('1. n = %d: классов %d, инвариантных %d' % (n, N, k), flush=True)
    from goldlab import worlds as Wd
    w = Wd.gold31(4.0, 'diamond', H=float(os.environ.get('HW', '8'))); X = w.X.copy(); n = len(X)
    Xc = X.copy(); Xc[:, 0] /= math.sqrt(TAU)
    def ab(x):
        b = np.rint((x - np.rint(x)) / 1.0)
        bb = np.zeros(x.shape, int); aa = np.zeros(x.shape, int); done = np.zeros(x.shape, bool)
        for k in range(-60, 61):
            a = np.rint(x - k * TAU); hit = (~done) & (np.abs(a + k * TAU - x) < 1e-7); bb[hit] = k; aa[hit] = a[hit].astype(int); done |= hit
        return aa, bb
    A, B = ab(Xc); assert A.shape == Xc.shape
    F = {(0, 0): 0, (1, 0): 1, (0, 1): 2, (1, 1): 3}                                # 0, 1, τ, τ² = τ + 1
    cls = (A % 2) * 1 + (B % 2) * 2                                                    # код F₄: (a mod 2) + 2(b mod 2) → 0, 1, 2 (τ), 3 (τ²)
    u = (1, 3, 3, 3); tu = (2, 1, 1, 1); t2u = (3, 2, 2, 2)
    dt = X[:, None, 0] - X[None, :, 0]; dx2 = ((X[:, None, 1:] - X[None, :, 1:]) ** 2).sum(-1); R = (dt > 0) & (dt * dt - dx2 > 1e-12)
    Rf = R.astype(np.float32); L = R & ~((Rf @ Rf) > 0.5)
    def stats(M):
        I, J = np.nonzero(M); dc = cls[I] ^ cls[J]                                    # разность по модулю 2 — сложение в F₄ = XOR кодов
        tau_p = np.sqrt(dt[I, J] ** 2 - dx2[I, J]); out = []
        for c in (u, tu, t2u):
            m = np.all(dc == np.array(c), 1); out.append((m.mean() if len(m) else 0.0, float(np.median(tau_p[m])) if m.any() else 0.0))
        return len(I), out
    nl, sl = stats(L); nr, sr = stats(R)
    print('2. связи (%d): доля разностей u / τu / τ²u = %.4f / %.4f / %.4f (в среднем на класс 1/256 = 0.0039); медиана собственного времени %.3f / %.3f' % (nl, sl[0][0], sl[1][0], sl[2][0], sl[0][1], sl[1][1]), flush=True)
    print('   все отношения (%d): доли %.4f / %.4f / %.4f; медиана собственного времени %.3f / %.3f / %.3f' % (nr, sr[0][0], sr[1][0], sr[2][0], sr[0][1], sr[1][1], sr[2][1]), flush=True)
    S = {tuple(np.round(x, 6)) for x in X}
    refl = np.mean([tuple(np.round(x * np.array([1, -1, 1, 1]), 6)) in S for x in X]); inv = np.mean([tuple(np.round(x * np.array([1, -1, -1, -1]), 6)) in S for x in X])
    print('3. мир: %d событий; отражение одной оси x → −x: совпало %.6f; инверсия r → −r: совпало %.6f   %.0f с' % (n, refl, inv, time.time() - T0), flush=True)
