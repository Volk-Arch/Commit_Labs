"""Ц3: масса из поворотов на глубоких событиях 3D-среза, прибор «нули + первый порядок». Та же машина, что dirac3_31 (срез t = 0 кристалла 3+1, нити по осям,
синк по номеру, H = Σ α_i ⊗ iD_i + β·κ·P, P — маска глубоких событий слоя k: тень в шаре r·τ^{−k}). Плоские волны на малом срезе ветвь не выделяют (dirac3m_31),
поэтому: точные нули безмассового оператора на конечном куске — это «k = 0» (как семейства тонких миров); массовый член расщепляет их в первом порядке:
спектр матрицы M = Z†(β ⊗ P)Z (Z — нули), массы = κ·|μ_i| парами ±. Если нули однородны по событиям, все |μ_i| ≈ доля глубоких ⇒ m = κ·доля (первый порядок точен).
Печать: число нулей; для каждой маски — доля, спектр |μ| (min / медиана / среднее / max), точная щель массивного оператора (как dirac3_31) против κ·|μ|_min и κ·доля;
случайные маски той же доли — разброс |μ| как мера «структура держит массу». Нули: плотно при 4n ≤ DENSE, иначе сдвиг-обращение при σ = 1e-6 (NEIG штук).
Запуск из goldlab: PYTHONUTF8=1 python checks/dirac3z_31.py   [BOX=7 KAP=0.3 DENSE=12000 NEIG=400 EXACT=1]"""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_H, '..'))
from goldlab import worlds as Wd
from goldlab.core import crystal
TAU = (1 + 5 ** 0.5) / 2
A = float(os.environ.get('BOX', '7')); kap = float(os.environ.get('KAP', '0.3')); DENSE = int(os.environ.get('DENSE', '12000')); NEIG = int(os.environ.get('NEIG', '400')); EXACT = os.environ.get('EXACT', '1') != '0'
r = Wd.r_for_density31(1.0); box = [(-1e-6, 1e-6)] + [(-A, A)] * 3
X = crystal(box, r)[:, 1:]; n = len(X); key = {tuple(np.round(p, 6)): i for i, p in enumerate(X)}
deep = []
for k in range(4):
    Pk = crystal(box, r * TAU ** (-k))[:, 1:]; mk = np.zeros(n, bool); mk[[key[tuple(np.round(p, 6))] for p in Pk]] = True; deep.append(mk)
s1 = np.array([[0, 1], [1, 0]], complex); s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.diag([1, -1]).astype(complex); I2 = np.eye(2)
alpha = [np.kron(s1, s) for s in (s1, s2, s3)]; beta = np.kron(s3, I2)
H0 = sp.csr_matrix((4 * n, 4 * n), dtype=complex); nothr = np.ones(n, bool)
for a in range(3):
    oth = [b for b in range(3) if b != a]; rows = {}; R_, C_, V_ = [], [], []
    for i, p in enumerate(X): rows.setdefault((round(p[oth[0]], 6), round(p[oth[1]], 6)), []).append(i)
    for idx in rows.values():
        if len(idx) > 1: nothr[idx] = False
        idx = sorted(idx, key=lambda q: X[q, a])
        for x_, p_ in enumerate(idx):
            for z_, q_ in enumerate(idx):
                if x_ != z_: R_.append(p_); C_.append(q_); V_.append((-1) ** (x_ - z_) / (x_ - z_))
    H0 = H0 + sp.kron(sp.csr_matrix((1j * np.array(V_), (R_, C_)), shape=(n, n)), sp.csr_matrix(alpha[a]))
H0 = ((H0 + H0.conj().T) / 2).tocsr(); N = 4 * n
print('событий %d (куб ±%g, N = %d); без нитей вовсе: %d событий; доли глубоких слоёв 1–3: %s (τ⁻³ᵏ: %s); κ = %.2f; %.0f с' % (
    n, A, N, int(nothr.sum()), ' '.join('%.4f' % d.mean() for d in deep[1:]), ' '.join('%.4f' % TAU ** (-3 * k) for k in (1, 2, 3)), kap, time.time() - t0), flush=True)
if N <= DENSE:
    e, V = la.eigh(H0.toarray()); z = np.abs(e) < 1e-8; Z = V[:, z]; gap0 = np.abs(e[~z]).min(); nsmall = int((np.abs(e) < 0.05).sum())
else:                                                                                           # разреженно: наименьшие собственные значения H² (Ланцош без факторизации)
    def lowest(Hm, k):
        op = sla.LinearOperator((N, N), matvec=lambda v: Hm @ (Hm @ v), dtype=complex); w, U = sla.eigsh(op, k=k, which='SA', ncv=max(4 * k, 40), tol=1e-10, maxiter=20000)
        o = np.argsort(w); w = np.clip(w[o], 0, None); U = U[:, o]; return np.sqrt(w), U
    ab, V = lowest(H0, NEIG); z = ab < 1e-5; Z = V[:, z]; e = ab; gap0 = ab[~z].min() if (~z).any() else float('nan'); nsmall = int((ab < 0.05).sum())
    if z.sum() == NEIG: print('  ! все %d найденных — нули; нулей больше, увеличьте NEIG' % NEIG)
    # собственные векторы H² при нулевом значении — и есть нули H; ортонормируем
    Z, _ = np.linalg.qr(Z)
dens = (np.abs(Z) ** 2).reshape(n, 4, -1).sum(axis=(1, 2)) / Z.shape[1]                      # средняя плотность нулей по событиям
print('нулей %d (|E| < 1e-8), следующий уровень %.4f, состояний |E| < 0.05: %d; плотность нулей: на событиях без нитей %.4f, с нитями %.4f (среднее 1/n = %.4f); %.0f с' % (
    Z.shape[1], gap0, nsmall, dens[nothr].mean() if nothr.any() else float('nan'), dens[~nothr].mean(), 1 / n, time.time() - t0), flush=True)
def first_order(mask):
    BP = sp.kron(sp.diags(mask.astype(float)), sp.csr_matrix(beta)); M = Z.conj().T @ (BP @ Z); M = (M + M.conj().T) / 2; mu = np.abs(la.eigvalsh(M)); return np.sort(mu)
def exact_gap(mask):
    Hm = (H0 + sp.kron(sp.diags(kap * mask.astype(float)), sp.csr_matrix(beta))).tocsr()
    if N <= DENSE: ev = la.eigvalsh(Hm.toarray()); return np.sort(np.abs(ev))[:Z.shape[1] + 2]
    ab, _ = lowest(Hm, Z.shape[1] + 6); return ab                                         # запас на вырожденные пары (Ланцош может пропустить копии)
rng = np.random.default_rng(2)
VAR = [('везде', np.ones(n, bool))] + [('глубокие слоя %d' % k, deep[k]) for k in (1, 2, 3) if deep[k].any()] + [('случайные, доля слоя %d' % k, rng.random(n) < deep[k].mean()) for k in (1, 2) if deep[k].any()]
print('первый порядок на нулях: массы κ·|μ_i|; точная щель — наименьшие |E| массивного оператора (их столько же, сколько нулей, ± парами):')
res = {}
for nm, mask in VAR:
    mu = first_order(mask); fr = mask.mean(); line = '  %-24s доля %.4f; |μ|: min %.4f, медиана %.4f, среднее %.4f, max %.4f (доля/медиана %.2f)' % (nm + ':', fr, mu[0], np.median(mu), mu.mean(), mu[-1], fr / max(np.median(mu), 1e-12))
    if EXACT:
        ev = exact_gap(mask); line += '; точно: |E| min %.4f, медиана по %d нижним %.4f  (κ·|μ|min = %.4f, κ·медиана = %.4f, κ·доля = %.4f)' % (ev[0], Z.shape[1], np.median(ev[:Z.shape[1]]), kap * mu[0], kap * np.median(mu), kap * fr)
    res[nm] = (fr, np.median(mu), mu.mean()); print(line + '; %.0f с' % (time.time() - t0), flush=True)
k1, k2 = res.get('глубокие слоя 1'), res.get('глубокие слоя 2')
if k1 and k2: print('ступень слой 1 → 2: по медиане |μ| ×%.2f, по среднему ×%.2f; по долям ×%.2f (τ³ = %.2f)' % (k1[1] / k2[1], k1[2] / k2[2], k1[0] / k2[0], TAU ** 3))
print('готово, %.0f с' % (time.time() - t0), flush=True)
