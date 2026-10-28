"""Ц3: масса ветви Дирака на 3D-срезе кристалла 3+1 — та же машина, что dirac3_31 / dirac3b_31 другой сессии (срез t = 0, нити по осям = события с двумя
одинаковыми координатами, синк-производная по номеру, H = Σ α_i ⊗ iD_i + β·κ·[событие глубокое], глубокие слоя k — тень в шаре r·τ^{−k}), но замер — закон
дисперсии ветви по плоским волнам вдоль всех трёх осей (k = 2πn/L), на бо́льших срезах, и сверка с первым порядком:
  (1) спектр у нуля: плотно при 4n ≤ DENSE, иначе сдвиг-обращение при σ = 0.05 (у массивного нулей нет, у безмассового σ ≠ 0 обходит точные нули);
  (2) пик E(k) по весу плоской волны (|Σ_i e^{−ikx_i} ψ_i|²/n, по 4 компонентам), подгонка E² = m² + v²k² по всем осям и n = 1..NPW;
  (3) первый порядок на безмассовой ветви: m₁ = κ·σ(Ψ₋ᴴ(β ⊗ P)Ψ₊) — связь состояний ветви ±|E| через массовый член, и ⟨P⟩₊ — доля глубоких по плотности ветви.
Варианты массы: везде; только глубокие слоя 1, 2; случайные той же доли, что слой 1 (и слой 2).
Запуск из goldlab: PYTHONUTF8=1 python checks/dirac3m_31.py   [BOX=7 KAP=0.3 NPW=4 DENSE=12000 NEIG=300]"""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_H, '..'))
from goldlab import worlds as Wd
from goldlab.core import crystal
TAU = (1 + 5 ** 0.5) / 2
A = float(os.environ.get('BOX', '7')); kap = float(os.environ.get('KAP', '0.3')); NPW = int(os.environ.get('NPW', '4')); DENSE = int(os.environ.get('DENSE', '12000')); NEIG = int(os.environ.get('NEIG', '300'))
r = Wd.r_for_density31(1.0); box = [(-1e-6, 1e-6)] + [(-A, A)] * 3
X = crystal(box, r)[:, 1:]; n = len(X); key = {tuple(np.round(p, 6)): i for i, p in enumerate(X)}
deep = []
for k in range(3):
    P = crystal(box, r * TAU ** (-k))[:, 1:]; mk = np.zeros(n, bool); mk[[key[tuple(np.round(p, 6))] for p in P]] = True; deep.append(mk)
s1 = np.array([[0, 1], [1, 0]], complex); s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.diag([1, -1]).astype(complex); I2 = np.eye(2)
alpha = [np.kron(s1, s) for s in (s1, s2, s3)]; beta = np.kron(s3, I2)
H0 = sp.csr_matrix((4 * n, 4 * n), dtype=complex); nthr = []
for a in range(3):
    oth = [b for b in range(3) if b != a]; rows = {}; R_, C_, V_ = [], [], []
    for i, p in enumerate(X): rows.setdefault((round(p[oth[0]], 6), round(p[oth[1]], 6)), []).append(i)
    nthr.append(sum(1 for idx in rows.values() if len(idx) > 1))
    for idx in rows.values():
        idx = sorted(idx, key=lambda q: X[q, a])
        for x_, p_ in enumerate(idx):
            for z_, q_ in enumerate(idx):
                if x_ != z_: R_.append(p_); C_.append(q_); V_.append((-1) ** (x_ - z_) / (x_ - z_))
    H0 = H0 + sp.kron(sp.csr_matrix((1j * np.array(V_), (R_, C_)), shape=(n, n)), sp.csr_matrix(alpha[a]))
H0 = ((H0 + H0.conj().T) / 2).tocsr(); L = 2 * A
print('событий %d (куб ±%g, 4n = %d, nnz %d), нитей по осям %s; доли глубоких слоёв 1, 2: %.4f, %.4f (τ⁻³, τ⁻⁶ = %.4f, %.4f); κ = %.2f; %.0f с' % (
    n, A, 4 * n, H0.nnz, nthr, deep[1].mean(), deep[2].mean(), TAU ** -3, TAU ** -6, kap, time.time() - t0), flush=True)
def spectrum(Hm):
    if Hm.shape[0] <= DENSE: e, V = la.eigh(Hm.toarray()); sel = np.abs(e) < 1.5; return e[sel], V[:, sel]
    e, V = sla.eigsh(Hm.tocsc(), k=NEIG, sigma=0.05, which='LM'); o = np.argsort(e); return e[o], V[:, o]
def pw(V, a, k):
    w = np.exp(-1j * k * X[:, a]) / math.sqrt(n); return sum(np.abs(w @ V[c::4]) ** 2 for c in range(4))
KS = [(a, 2 * math.pi * nn / L) for a in range(3) for nn in range(1, NPW + 1)]
def analyze(mask, nm, keep=False):
    Hm = H0 if mask is None else (H0 + sp.kron(sp.diags(kap * mask.astype(float)), sp.csr_matrix(beta))).tocsr()
    e, V = spectrum(Hm); rows = []; states = []
    for a, k in KS:
        Aw = pw(V, a, k); ip = np.where(e > 0)[0]; im = np.where(e < 0)[0]
        jp = ip[np.argsort(Aw[ip])[::-1][:2]]; jm = im[np.argsort(Aw[im])[::-1][:2]]      # по два состояния ветви (спин) на знак
        rows.append((k, e[jp[0]], Aw[jp[0]], -e[jm[0]], Aw[jm[0]])); states.append((k, V[:, jp], V[:, jm]))
    ks = np.array([q[0] for q in rows]); Es = np.array([q[1] for q in rows]); c2 = np.polyfit(ks ** 2, Es ** 2, 1); m = math.sqrt(max(c2[1], 0)); v = math.sqrt(max(c2[0], 0))
    Em = np.array([q[3] for q in rows]); c2m = np.polyfit(ks ** 2, Em ** 2, 1); mm = math.sqrt(max(c2m[1], 0))
    print('%-34s %d состояний |E| < 1.5; пики E(k) [вес]: %s; подгонка E² = m² + v²k²: m = %.4f (ветвь E < 0: %.4f), v = %.3f; %.0f с' % (
        nm + ':', len(e), ' '.join('%.3f→%.4f[%.2f]' % (q[0], q[1], q[2]) for q in rows), m, mm, v, time.time() - t0), flush=True)
    return (m, states) if keep else m
m0, st0 = analyze(None, 'без массы', keep=True)
frac1, frac2 = deep[1].mean(), deep[2].mean()
rng = np.random.default_rng(2); rnd1 = rng.random(n) < frac1; rnd2 = rng.random(n) < frac2
VAR = [('везде', np.ones(n, bool)), ('глубокие слоя 1', deep[1]), ('глубокие слоя 2', deep[2]), ('случайные, доля слоя 1', rnd1), ('случайные, доля слоя 2', rnd2)]
# первый порядок на безмассовой ветви: связь ±|E| через β ⊗ P и доля глубоких по плотности ветви
print('первый порядок на безмассовой ветви (по k: σ(Ψ₋ᴴ(β⊗P)Ψ₊) и ⟨P⟩₊; P — маска варианта):')
for nm, mask in VAR:
    cs = []; ds = []
    for k, Vp, Vm in st0:
        M = Vm.conj().T @ (sp.kron(sp.diags(mask.astype(float)), sp.csr_matrix(beta)) @ Vp); cs.append(la.svdvals(M).mean()); ds.append(float(np.sum(np.abs(Vp[:, 0]) ** 2 * np.repeat(mask, 4))))
    print('   %-26s связь %.4f ± %.4f, ⟨P⟩₊ %.4f ± %.4f, доля %.4f  ⇒ m₁ = κ·связь = %.4f' % (nm + ':', np.mean(cs), np.std(cs), np.mean(ds), np.std(ds), mask.mean(), kap * np.mean(cs)), flush=True)
res = {}
for nm, mask in VAR: res[nm] = analyze(mask, 'масса κ на: ' + nm)
print('итог: m/κ — везде %.3f; слой 1 %.3f (доля %.3f, отношение %.2f); слой 2 %.3f (доля %.3f, отношение %.2f); случайные 1: %.3f, 2: %.3f; ступень слой 1/слой 2 = %.2f (доли %.2f, τ³ = %.2f)' % (
    res['везде'] / kap, res['глубокие слоя 1'] / kap, frac1, res['глубокие слоя 1'] / kap / frac1, res['глубокие слоя 2'] / kap, frac2, res['глубокие слоя 2'] / kap / frac2,
    res['случайные, доля слоя 1'] / kap, res['случайные, доля слоя 2'] / kap, res['глубокие слоя 1'] / max(res['глубокие слоя 2'], 1e-12), frac1 / frac2, TAU ** 3), flush=True)
print('готово, %.0f с' % (time.time() - t0), flush=True)
