"""У2: словарь окрестностей 3+1 — сколько разных узоров радиуса R, как часто они повторяются, есть ли узоры с симметрией 3-го порядка (журнал `track31-doc` §57).
Окрестность события — точный набор разностей до событий в кубе |Δ|∞ ≤ R (координаты Z[τ], без округлений; система отсчёта — лабораторная, это словарь, а не инвариант).
 1. число разных окрестностей N(R) и доля самых частых (у кристалла узоров конечное число — функция сложности; у посева все разные);
 2. симметрия узора: стабилизатор в группе куба (48 — повороты и отражения осей): есть ли элементы порядка 3 (поворот вокруг диагонали: «три равноправных соседа»),
    порядка 4 и 2; как доля симметричных узоров зависит от R (теория: точная симметрия — только когда тень события на оси поворота, приближённая исчезает с ростом R);
 3. «координационное число»: сколько ближайших соседей (по 4-мерному расстоянию в лабораторной системе) на минимальном расстоянии — выделено ли 3."""
import os, sys, math, itertools, time, numpy as np
from collections import Counter
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from holo31 import gen31

def cube_group():
    G = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3), int)
            for i in range(3): M[i, perm[i]] = sg[i]
            G.append(M)
    return G

def order(M):
    X = M.copy(); k = 1
    while not (X == np.eye(3, dtype=int)).all(): X = X @ M; k += 1
    return k

if __name__ == '__main__':
    T0 = time.time(); rho = float(os.environ.get('RHO', '2')); H = float(os.environ.get('HW', '12'))
    r = (25 * rho / (math.pi ** 2 / 2)) ** 0.25; X, S, A, Bc = gen31(H, r); n = len(X); Z = np.stack([A, Bc], -1)          # (n, 4, 2) целые
    G = cube_group(); ords = [order(M) for M in G]; dets = [int(round(np.linalg.det(M))) for M in G]
    print('У2. мир ядра 3+1, ρ = %g, ромб H = %g: событий %d   %.0f с' % (rho, H, n, time.time() - T0), flush=True)
    tree = cKDTree(X)
    for R in (0.8, 1.2, 1.6, 2.0):
        inner = np.nonzero(np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= H / 2 - 2 * R)[0]
        keys = []; stabs = []
        for i in inner:
            nb = [j for j in tree.query_ball_point(X[i], R, p=np.inf) if j != i]
            D = Z[nb] - Z[i]                                                  # (k, 4, 2)
            key = frozenset(map(lambda d: tuple(d.ravel()), D)); keys.append(key)
            st = []
            for M, o in zip(G, ords):
                Dr = D.copy(); Dr[:, 1:, :] = np.einsum('ij,kjl->kil', M, D[:, 1:, :])
                if frozenset(map(lambda d: tuple(d.ravel()), Dr)) == key: st.append(o)
            stabs.append(st)
        cnt = Counter(keys); top = cnt.most_common(3)
        has3 = np.mean([3 in s for s in stabs]); has4 = np.mean([4 in s for s in stabs]); has2 = np.mean([len(s) > 1 for s in stabs])
        sizes = Counter(len(s) for s in stabs)
        Zi = Z[inner][:, 1:, :]
        mag = lambda z: (abs(z[0] * 1.0 + z[1] * 1.618033988749895))
        ondiag = np.array([abs(mag(z[0]) - mag(z[1])) < 1e-9 and abs(mag(z[1]) - mag(z[2])) < 1e-9 for z in Zi])
        onaxis = np.array([sum(mag(c) < 1e-9 for c in z) >= 2 for z in Zi])
        s3 = np.array([3 in s for s in stabs]); s4 = np.array([4 in s for s in stabs])
        diag_line = '        поворот 3-го порядка ⟺ событие на диагонали куба через начало (или на оси времени): совпадение %d из %d (на диагонали %d); 4-го ⟺ на оси: %d из %d (на оси %d)' % (
            int((s3 == ondiag).sum()), len(s3), int(ondiag.sum()), int((s4 == onaxis).sum()), len(s4), int(onaxis.sum()))
        print('   R = %.1f: окрестностей %d, разных %d (%.3f на событие), самые частые — %s; симметричных (стабилизатор > 1): %.3f; с поворотом 3-го порядка: %.4f, 4-го: %.4f; '
              'порядки стабилизаторов %s   %.0f с' % (R, len(inner), len(cnt), len(cnt) / len(inner), ', '.join('%d×' % c for _, c in top), has2, has3, has4,
                                                   dict(sorted(sizes.items())), time.time() - T0), flush=True)
        print(diag_line, flush=True)
    # координационное число
    d, idx = tree.query(X, k=13); inner = np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= H / 2 - 2
    coord = [int(np.sum(np.abs(d[i, 1:] - d[i, 1]) < 1e-9)) for i in np.nonzero(inner)[0]]
    print('   координационное число (соседей на минимальном 4-мерном расстоянии в лабораторной системе): %s' % dict(sorted(Counter(coord).items())), flush=True)
    rs = np.random.default_rng(3); P = X + 0 * X; P = np.column_stack([rs.uniform(X[:, k].min(), X[:, k].max(), n) for k in range(4)])
    tp = cKDTree(P); dp, _ = tp.query(P, k=4); cp = Counter(int(np.sum(np.abs(dp[i, 1:] - dp[i, 1]) < 1e-9)) for i in range(n))
    print('   (у посева той же плотности: %s — все окрестности разные, ничьих нет)' % dict(sorted(cp.items())), flush=True)
