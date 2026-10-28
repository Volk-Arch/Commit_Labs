"""Ц3 на периодическом аппроксиманте 3D-среза кристалла 3+1 (к §263 и к вопросу «сходится ли вес состояния k = 0 на глубоких событиях»).
Аппроксимант порядка n: τ → p/q = F_{n+1}/F_n; точки x_i = a_i + b_i·p/q, тени x_i′ = a_i − b_i·q/p (сопряжение p/q → −q/p), окно Σ x_i′² ≤ r² (r — как у среза плотности 1,
r_for_density31(1)); множество периодично с периодом L = q + p²/q по каждой оси (сдвиг (a, b) → (a + q, b + p) тень не меняет). Нити — периодические цепочки событий с равными двумя
другими координатами; производная — периодический синк по номеру (спектральная матрица на N точках: (π/N)(−1)^d / sin(πd/N) при N нечётном, (π/N)(−1)^d·ctg(πd/N) при чётном;
при N → ∞ переходит в (−1)^d/d открытого среза). H = Σ α_i ⊗ iD_i + β·κ·P. Ожидание: однородный спинор — точный нуль H₀ (константа вдоль каждой нити), ровно 4 нуля ⇒ в первом
порядке m = κ·доля ТОЧНО для любой маски; отличие точной щели от κ·доли — второй порядок (структура маски). Маски: везде; глубокие слоёв 1–3 (тень в шаре r·τ^{−k}); случайные тех же долей.
Запуск из goldlab: PYTHONUTF8=1 python checks/dirac3p_31.py   [PQ=8/5 KAP=0.3 NEIG=8]"""
import os, sys, math, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_H, '..'))
from goldlab import worlds as Wd
TAU = (1 + 5 ** 0.5) / 2; p, q = [int(x) for x in os.environ.get('PQ', '8/5').split('/')]; kap = float(os.environ.get('KAP', '0.3')); NEIG = int(os.environ.get('NEIG', '8'))
r = Wd.r_for_density31(1.0); L = q + p * p / q
# одна ось: все (x, x′) в одном периоде
ax = []
for a in range(-4 * int(L) - 10, 4 * int(L) + 10):
    for b in range(-4 * int(L) - 10, 4 * int(L) + 10):
        x = a + b * p / q; xs = a - b * q / p
        if 0 <= x < L - 1e-9 and abs(xs) <= r: ax.append((x, xs))
ax = sorted(set((round(x, 9), round(xs, 9)) for x, xs in ax)); x1 = np.array([v[0] for v in ax]); s1 = np.array([v[1] for v in ax])
print('аппроксимант p/q = %d/%d (τ ≈ %.4f): период L = %.4f, r = %.4f, точек на оси в периоде %d; %.0f с' % (p, q, p / q, L, r, len(ax), time.time() - t0), flush=True)
# три оси: тройки с Σ тень² ≤ r²
I3 = np.array(np.meshgrid(np.arange(len(ax)), np.arange(len(ax)), np.arange(len(ax)), indexing='ij')).reshape(3, -1).T
S2 = (s1[I3] ** 2).sum(1); keep = S2 <= r * r + 1e-12; I3 = I3[keep]; S2 = S2[keep]; X = x1[I3]; n = len(X)
deep = [S2 <= (r * TAU ** (-k)) ** 2 + 1e-12 for k in range(4)]
print('событий в ячейке %d (плотность %.3f); доли глубоких слоёв 1–3: %s (τ⁻³ᵏ: %s); %.0f с' % (n, n / L ** 3, ' '.join('%.4f' % d.mean() for d in deep[1:]), ' '.join('%.4f' % TAU ** (-3 * k) for k in (1, 2, 3)), time.time() - t0), flush=True)
sg1 = np.array([[0, 1], [1, 0]], complex); sg2 = np.array([[0, -1j], [1j, 0]]); sg3 = np.diag([1, -1]).astype(complex); I2 = np.eye(2)
alpha = [np.kron(sg1, s) for s in (sg1, sg2, sg3)]; beta = np.kron(sg3, I2)
def Dper(N):
    d = np.arange(N)[:, None] - np.arange(N)[None, :]; D = np.zeros((N, N)); off = d != 0
    if N % 2: D[off] = (np.pi / N) * (-1.0) ** d[off] / np.sin(np.pi * d[off] / N)
    else: D[off] = (np.pi / N) * (-1.0) ** d[off] / np.tan(np.pi * d[off] / N)
    return D
H0 = None; lens = []
for a in range(3):
    oth = [b for b in range(3) if b != a]; chains = {}
    for i in range(n): chains.setdefault((I3[i, oth[0]], I3[i, oth[1]]), []).append(i)
    R_, C_, V_ = [], [], []
    for idx in chains.values():
        idx = np.array(sorted(idx, key=lambda i_: X[i_, a])); N = len(idx); lens.append(N)
        if N < 2: continue
        D = Dper(N); ii, jj = np.nonzero(D); R_.append(idx[ii]); C_.append(idx[jj]); V_.append(D[ii, jj])
    Da = sp.csr_matrix((1j * np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(n, n)); term = sp.kron(Da, sp.csr_matrix(alpha[a])); H0 = term if H0 is None else H0 + term
H0 = ((H0 + H0.conj().T) / 2).tocsr(); Nd = 4 * n
print('оператор: N = %d, ненулевых %d, длины нитей %d–%d (медиана %d), нитей длины 1: %d; %.0f с' % (Nd, H0.nnz, min(lens), max(lens), int(np.median(lens)), sum(1 for l_ in lens if l_ == 1), time.time() - t0), flush=True)
# однородный спинор — нуль?
U = np.zeros((Nd, 4), complex)
for c in range(4): U[c::4, c] = 1 / math.sqrt(n)
print('|H₀·(однородный спинор)| по 4 компонентам: %s' % ' '.join('%.1e' % np.linalg.norm(H0 @ U[:, c]) for c in range(4)), flush=True)
def lowest(Hm, k):
    op = sla.LinearOperator((Nd, Nd), matvec=lambda v: Hm @ (Hm @ v), dtype=complex); w, V = sla.eigsh(op, k=k, which='SA', ncv=max(5 * k, 40), tol=1e-11, maxiter=50000)
    o = np.argsort(w); return np.sqrt(np.clip(w[o], 0, None)), V[:, o]
ab, V0 = lowest(H0, NEIG); nz = int((ab < 1e-6).sum())
ovl = np.linalg.norm(U.conj().T @ V0[:, :nz]) ** 2 / max(nz, 1) if nz else 0.0
print('нули H₀: %d (|E| < 1e-6), следующие |E|: %s; доля нулей внутри однородного 4-плета: %.6f; %.0f с' % (nz, ' '.join('%.4f' % x for x in ab[nz:nz + 3]), ovl, time.time() - t0), flush=True)
rng = np.random.default_rng(2)
VAR = [('везде', np.ones(n, bool))] + [('глубокие слоя %d' % k, deep[k]) for k in (1, 2, 3) if deep[k].any()] + [('случайные, доля слоя 1 (%d)' % s, np.random.default_rng(s).random(n) < deep[1].mean()) for s in (2, 3)] + [('случайные, доля слоя 2', rng.random(n) < deep[2].mean())]
print('точная щель массивного оператора против κ·доля (первый порядок на однородном нуле точен ⇒ отличие = второй порядок):')
res = {}
for nm, mask in VAR:
    Hm = (H0 + sp.kron(sp.diags(kap * mask.astype(float)), sp.csr_matrix(beta))).tocsr(); ev, _ = lowest(Hm, 6); fr = mask.mean(); res[nm] = (fr, ev[0])
    print('  %-30s доля %.4f: наим. |E| %s; κ·доля = %.4f; щель/(κ·доля) = %.3f; %.0f с' % (nm + ':', fr, ' '.join('%.4f' % x for x in ev[:5]), kap * fr, ev[0] / (kap * fr), time.time() - t0), flush=True)
k1, k2, k3 = res.get('глубокие слоя 1'), res.get('глубокие слоя 2'), res.get('глубокие слоя 3')
if k1 and k2: print('ступень 1 → 2: по щели ×%.2f, по долям ×%.2f (τ³ = %.2f)%s' % (k1[1] / k2[1], k1[0] / k2[0], TAU ** 3, ('; 2 → 3: по щели ×%.2f, по долям ×%.2f' % (k2[1] / k3[1], k2[0] / k3[0])) if k3 else ''))
print('готово, %.0f с' % (time.time() - t0), flush=True)
