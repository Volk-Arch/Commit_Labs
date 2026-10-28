"""Ц3, чище (журнал `track31-doc` §262): ветвь Дирака на срезе кристалла 3+1 по плоским волнам — закон дисперсии E² = m² + v²k² вместо щели немногих нулей (§261).
Тот же оператор, что `dirac3_31` (срез t = 0, нити, синк по номеру), разреженно; 200 собственных пар у нуля (сдвиг-обращение); пик E(k) по весу плоской волны вдоль оси x
(k = 2πn/L_x); подгонка E² = m² + v²k². Масса: везде κ; только на глубоких слоя 1 и 2; случайные той же доли, что слой 1."""
import sys, os, math, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from goldlab.core import crystal
TAU = (1 + 5 ** 0.5) / 2; T0 = time.time(); A = float(os.environ.get('BOX', '7.0')); kap = 0.3
r = Wd.r_for_density31(1.0); box = [(-1e-6, 1e-6)] + [(-A, A)] * 3
X = crystal(box, r)[:, 1:]; n = len(X); key = {tuple(np.round(p, 6)): i for i, p in enumerate(X)}
deep = []
for k in range(3):
    P = crystal(box, r * TAU ** (-k))[:, 1:]; mk = np.zeros(n, bool); mk[[key[tuple(np.round(p, 6))] for p in P]] = True; deep.append(mk)
s1 = np.array([[0, 1], [1, 0]], complex); s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.diag([1, -1]).astype(complex); I2 = np.eye(2)
alpha = [np.kron(s1, s) for s in (s1, s2, s3)]; beta = np.kron(s3, I2)
H0 = sp.csr_matrix((4 * n, 4 * n), dtype=complex)
for a in range(3):
    oth = [b for b in range(3) if b != a]; rows = {}; R_, C_, V_ = [], [], []
    for i, p in enumerate(X): rows.setdefault((round(p[oth[0]], 6), round(p[oth[1]], 6)), []).append(i)
    for idx in rows.values():
        idx = sorted(idx, key=lambda q: X[q, a])
        for x_, p_ in enumerate(idx):
            for z_, q_ in enumerate(idx):
                if x_ != z_: R_.append(p_); C_.append(q_); V_.append((-1) ** (x_ - z_) / (x_ - z_))
    H0 = H0 + sp.kron(sp.csr_matrix((1j * np.array(V_), (R_, C_)), shape=(n, n)), sp.csr_matrix(alpha[a]))
H0 = ((H0 + H0.conj().T) / 2).tocsr()
print('событий %d (куб ±%g), доли глубоких 1, 2: %.4f, %.4f   %.0f с' % (n, A, deep[1].mean(), deep[2].mean(), time.time() - T0), flush=True)
xs = X[:, 0]; Lx = 2 * A
def branch(mask, nm):
    Hm = (H0 + sp.kron(sp.diags(kap * mask.astype(float)), sp.csr_matrix(beta))).tocsc()
    e, V = sla.eigsh(Hm, k=int(os.environ.get('NEV', '80')), sigma=float(os.environ.get('SIG', '0.03')), which='LM'); out = []
    for nn in (1, 2, 3, 4, 5):
        k = 2 * np.pi * nn / Lx; ph = np.repeat(np.exp(-1j * k * xs), 4)
        Aw = np.zeros(len(e))
        for c in range(4):
            sel = np.arange(c, 4 * n, 4); Aw += np.abs(np.exp(-1j * k * xs) @ V[sel]) ** 2
        q = np.argmax(np.where(e > 0, Aw, 0)); out.append((k, e[q]))
    ks, Es = np.array(out).T; c2 = np.polyfit(ks ** 2, Es ** 2, 1); m = math.sqrt(max(c2[1], 0)); v = math.sqrt(max(c2[0], 0))
    print('%-28s пики E(k): %s; m = %.4f, v = %.3f   %.0f с' % (nm, ' '.join('%.3f→%.4f' % (a_, b_) for a_, b_ in zip(ks, Es)), m, v, time.time() - T0), flush=True); return m
m0 = branch(np.zeros(n, bool), 'без массы')
ma = branch(np.ones(n, bool), 'масса везде κ = %.1f' % kap)
m1 = branch(deep[1], 'только глубокие слоя 1')
m2 = branch(deep[2], 'только глубокие слоя 2')
mr = branch(np.random.default_rng(2).random(n) < deep[1].mean(), 'случайные (доля слоя 1)')
print('m/κ: везде %.3f; слой 1 %.3f (доля %.3f); слой 2 %.3f (доля %.3f); случайные %.3f; отношение слоёв %.2f (доли %.2f)' % (ma / kap, m1 / kap, deep[1].mean(), m2 / kap, deep[2].mean(), mr / kap, m1 / max(m2, 1e-9), deep[1].mean() / deep[2].mean()))
print('ветвь Дирака 3D: готово   %.0f с' % (time.time() - T0))
