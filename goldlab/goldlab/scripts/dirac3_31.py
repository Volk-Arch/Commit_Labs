"""Ц3 по-фермионному (журнал `track31-doc` §261): масса Дирака из поворотов только на глубоких событиях пространственного золотого кристалла 3D.
Скалярная машина Джонстона 3+1 (связи + остановки) массу не читает — разгон (dirac-doc §40–41; здесь: остановки везде дают частоту 0.21 и рост +0.26 при m = 1).
Поэтому — оператор Дирака первого порядка на срезе: события — срез t = 0 кристалла 3+1 (окно-шар тени радиуса r, тень времени 0); нити — события с двумя одинаковыми координатами; производная —
та же синк по номеру на нити, что у оператора порядка (§192). H = Σ_i α_i ⊗ iD_i + β·κ·[событие глубокое], α, β — матрицы Дирака 4 × 4.
Глубокие слоя k — тень в шаре r·τ^{−k} (вложенный кристалл). Масса — щель у нуля. Ожидание: m = κ·(доля глубоких) — линейно; доля падает как τ^{−3} на слой (3D тень)."""
import sys, math, time, numpy as np, scipy.linalg as la
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from goldlab.core import crystal
TAU = (1 + 5 ** 0.5) / 2; T0 = time.time(); A = float(__import__('os').environ.get('BOX', '5.0'))
r = Wd.r_for_density31(float(__import__('os').environ.get('RHO', '1.0'))); box = [(-1e-6, 1e-6)] + [(-A, A)] * 3      # срез t = 0 кристалла 3+1: тень времени 0
X = crystal(box, r)[:, 1:]; n = len(X); key = {tuple(np.round(p, 6)): i for i, p in enumerate(X)}
deep = []
for k in range(4):
    P = crystal(box, r * TAU ** (-k))[:, 1:]; mk = np.zeros(n, bool); mk[[key[tuple(np.round(p, 6))] for p in P]] = True; deep.append(mk)
print('событий %d (куб ±%g); доли глубоких: %s (τ^{−3k}: %s)' % (n, A, ' '.join('%.4f' % d.mean() for d in deep), ' '.join('%.4f' % TAU ** (-3 * k) for k in range(4))), flush=True)
s1 = np.array([[0, 1], [1, 0]], complex); s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.diag([1, -1]).astype(complex); I2 = np.eye(2)
alpha = [np.kron(s1, s) for s in (s1, s2, s3)]; beta = np.kron(s3, I2)
D = [np.zeros((n, n)) for _ in range(3)]
for a in range(3):
    oth = [b for b in range(3) if b != a]; rows = {}
    for i, p in enumerate(X): rows.setdefault((round(p[oth[0]], 6), round(p[oth[1]], 6)), []).append(i)
    for idx in rows.values():
        idx = sorted(idx, key=lambda q: X[q, a])
        for x_, p_ in enumerate(idx):
            for z_, q_ in enumerate(idx):
                if x_ != z_: D[a][p_, q_] = (-1) ** (x_ - z_) / (x_ - z_)
H0 = sum(np.kron(1j * D[a], alpha[a]) for a in range(3)); H0 = (H0 + H0.conj().T) / 2
def gap(mask, kap):
    Hm = H0 + np.kron(np.diag(kap * mask.astype(float)), beta); e = la.eigvalsh(Hm); return np.abs(e).min()
g0 = gap(np.zeros(n, bool), 0.0); print('без массы: наим. |E| %.4f (конечный мир; шаг уровней)   %.0f с' % (g0, time.time() - T0), flush=True)
for kap in (0.3,):
    ga = gap(np.ones(n, bool), kap); print('масса везде κ = %.2f: щель %.4f' % (kap, ga), flush=True)
    gs = []
    for k in range(4):
        g = gap(deep[k], kap); gs.append(g); print('   только глубокие слоя %d (доля %.4f): щель %.4f; κ·доля = %.4f; √(щель² − щель₀²) = %.4f   %.0f с' %
              (k, deep[k].mean(), g, kap * deep[k].mean(), math.sqrt(max(g * g - g0 * g0, 0)), time.time() - T0), flush=True)
    rnd = np.random.default_rng(2).random(n) < deep[1].mean(); gr = gap(rnd, kap)
    print('   случайные той же доли, что слой 1: щель %.4f (глубокие %.4f)' % (gr, gs[1]))
print('Дирак 3D: готово   %.0f с' % (time.time() - T0))
