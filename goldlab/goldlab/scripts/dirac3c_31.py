"""Ц3, третий заход (журнал `track31-doc` §263): ветвь Дирака на большом срезе кристалла 3+1 — спектральная функция плоской волны методом Ланцоша (без собственных векторов).
Срез t = 0 (куб ±BOX), нити по осям, синк-производная по номеру (как `dirac3_31`); H = Σ α_i ⊗ iD_i + β·κ·[маска]. A_k(E) = −Im⟨k|(E + iη − H)⁻¹|k⟩/π, |k⟩ = e^{ikx} ⊗ спинор,
сумма по четырём спинорам; цепная дробь Ланцоша (300 шагов). Пик A_k(E) при E > 0 ⇒ E(k); подгонка E² = m² + v²k². Маски: нет, везде, глубокие слоя 1 и 2, случайные (доля слоя 1)."""
import sys, os, math, time, numpy as np, scipy.sparse as sp
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from goldlab.core import crystal
TAU = (1 + 5 ** 0.5) / 2; T0 = time.time(); A = float(os.environ.get('BOX', '15')); kap = 0.3; NL = 300; eta = 0.01
r = Wd.r_for_density31(1.0); box = [(-1e-6, 1e-6)] + [(-A, A)] * 3
X = crystal(box, r)[:, 1:]; n = len(X); key = {tuple(np.round(p, 6)): i for i, p in enumerate(X)}
deep = []
for k in range(3):
    P = crystal(box, r * TAU ** (-k))[:, 1:]; mk = np.zeros(n, bool); mk[[key[tuple(np.round(p, 6))] for p in P]] = True; deep.append(mk)
print('событий %d (куб ±%g); доли глубоких 1, 2: %.4f, %.4f   %.0f с' % (n, A, deep[1].mean(), deep[2].mean(), time.time() - T0), flush=True)
s1 = np.array([[0, 1], [1, 0]], complex); s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.diag([1, -1]).astype(complex); I2 = np.eye(2)
alpha = [np.kron(s1, s) for s in (s1, s2, s3)]; beta = np.kron(s3, I2)
H0 = None
for a in range(3):
    oth = [b for b in range(3) if b != a]; rows = {}; R_, C_, V_ = [], [], []
    for i, p in enumerate(X): rows.setdefault((round(p[oth[0]], 6), round(p[oth[1]], 6)), []).append(i)
    for idx in rows.values():
        idx = np.array(sorted(idx, key=lambda q: X[q, a])); m_ = len(idx)
        if m_ < 2: continue
        ii, jj = np.meshgrid(np.arange(m_), np.arange(m_), indexing='ij'); off = ii != jj; d_ = (ii - jj)[off]
        R_.append(idx[ii[off]]); C_.append(idx[jj[off]]); V_.append(((-1.0) ** np.abs(d_)) / d_)
    Da = sp.csr_matrix((1j * np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(n, n))
    term = sp.kron(Da, sp.csr_matrix(alpha[a])); H0 = term if H0 is None else H0 + term
H0 = ((H0 + H0.conj().T) / 2).tocsr(); print('оператор: ненулевых %d   %.0f с' % (H0.nnz, time.time() - T0), flush=True)
xs = X[:, 0]; Lx = 2 * A; Eg = np.linspace(0.0, 1.2, 1201)
def lanczos_spec(H, v0):
    v = v0 / np.linalg.norm(v0); vp = np.zeros_like(v); b = 0.0; al, be = [], []
    for _ in range(NL):
        w = H @ v - b * vp; a_ = np.vdot(v, w).real; w -= a_ * v; b = np.linalg.norm(w); al.append(a_); be.append(b)
        if b < 1e-12: break
        vp, v = v, w / b
    z = Eg + 1j * eta; G = np.zeros_like(z)
    for k in range(len(al) - 1, -1, -1): G = 1.0 / (z - al[k] - (be[k] ** 2 * G if k < len(al) - 1 else 0))
    return -G.imag / np.pi
def branch(mask, nm):
    H = (H0 + sp.kron(sp.diags(kap * mask.astype(float)), sp.csr_matrix(beta))).tocsr(); out = []
    for nn in (1, 2, 3, 4, 6):
        k = 2 * np.pi * nn / Lx; ph = np.exp(1j * k * xs); Asum = 0
        for c in range(4):
            v0 = np.zeros(4 * n, complex); v0[c::4] = ph; Asum = Asum + lanczos_spec(H, v0)
        out.append((k, Eg[np.argmax(Asum)]))
    ks, Es = np.array(out).T; c2 = np.polyfit(ks ** 2, Es ** 2, 1); m = math.sqrt(max(c2[1], 0)); v = math.sqrt(max(c2[0], 0))
    print('%-26s пики E(k): %s; m = %.4f, v = %.3f   %.0f с' % (nm, ' '.join('%.3f→%.3f' % (a_, b_) for a_, b_ in zip(ks, Es)), m, v, time.time() - T0), flush=True); return m
m0 = branch(np.zeros(n, bool), 'без массы'); ma = branch(np.ones(n, bool), 'масса везде κ = %.1f' % kap)
m1 = branch(deep[1], 'только глубокие слоя 1'); m2 = branch(deep[2], 'только глубокие слоя 2'); mr = branch(np.random.default_rng(2).random(n) < deep[1].mean(), 'случайные (доля слоя 1)')
print('m/κ: везде %.3f; слой 1 %.3f (доля %.3f); слой 2 %.3f (доля %.3f); случайные %.3f' % (ma / kap, m1 / kap, deep[1].mean(), m2 / kap, deep[2].mean(), mr / kap))
print('ветвь Дирака 3D (Ланцош): готово   %.0f с' % (time.time() - T0))
