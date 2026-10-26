"""Независимая проверка (26 окт., разбор): «арифметические удвоители» 4D-кристалла — прибор §35 (`doublers31`, раздел 6) с волновым пакетом,
умноженным на лоренц-инвариантный характер классов по модулю 2. Классы: L(x) = τ²·t̄ + x̄₁ + x̄₂ + x̄₃ ∈ F₄ = Z[τ]/2 (Q(x) ≡ L(x)² mod 2), Γ-инвариантны;
характеры χ_a(x) = (−1)^{Tr(a·L(x))}, a ∈ {1, τ, τ²} — три нетривиальных, инфляция ×τ переставляет их по кругу (Z₃). Вопрос: лёгкие ли копии
(пакет χ_a·g·e^{ipx} при p = 0) у первого порядка из порядка — в сравнении с гиперкубическими углами (π,0,0) того же прибора (§35: масса² 0.40).
Также скалярный тест на операторе «общее будущее» Q_1.5: L(χ_a) = Σ K_ij (1 − χ_a(i)χ_a(j)) / c₂ — «масса²» скалярного удвоителя характера.
Запуск: PYTHONIOENCODING=utf-8 python checks/arith_doublers31.py  (строит кэш среза work/doublers/slice_r1_h12_R75_L.npz, ~5 мин)."""
import os, sys, math, time, numpy as np
os.environ.setdefault('KEEPQ', '1'); os.environ.setdefault('KEEPF', '1'); os.environ.setdefault('KEEPL', '1'); os.environ.setdefault('QT', '1.5,3.0')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
from goldlab.instruments31 import slice_build, count_sites
from goldlab.core import TAU, TAU_, S5, ST
T0 = time.time(); rho, h, R, T = 1.0, 12.0, 7.5, 3.0
cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'doublers', 'slice_r1_h12_R75_L.npz')
B = slice_build(rho, h, R, T, cache); site, a_ = count_sites(B); nn = len(site); XA = B['XA']
print('срез: узлов %d, ā = %.3f   %.0f с' % (nn, a_, time.time() - T0), flush=True)
r = float(B['R']) if 'R' in B else None
rw = (25 * rho / (math.pi ** 2 / 2)) ** 0.25                      # радиус окна тени (r_for_density, 4D)
def ab_of(v, rmax):
    out = np.empty((len(v), 2), int)
    for i, x in enumerate(v):
        for b in range(int(math.floor((x - rmax) / S5)) - 1, int(math.ceil((x + rmax) / S5)) + 2):
            a = int(round(x - b * TAU))
            if abs(a + b * TAU - x) < 1e-6 and abs(a + b * TAU_) <= rmax + 1e-6: out[i] = (a, b); break
        else: raise RuntimeError(x)
    return out
def f4(ab): return (ab[:, 0] % 2, ab[:, 1] % 2)
def f4_add(u, v): return ((u[0] + v[0]) % 2, (u[1] + v[1]) % 2)
def f4_mul(u, v): p, q = u; s, t = v; return ((p * s + q * t) % 2, (p * t + q * s + q * t) % 2)
def classes(X):
    AB = [ab_of(X[:, 0] / ST, rw / math.sqrt(-TAU_) + 1e-9)] + [ab_of(X[:, k], rw + 1e-9) for k in range(1, 4)]
    L = f4_mul((np.ones(len(X), int), np.ones(len(X), int)), f4(AB[0]))
    for k in (1, 2, 3): L = f4_add(L, f4(AB[k]))
    return L
def trace_f4(u):   # Tr(ξ) = ξ + ξ² ∈ F₂; for ξ = p + qτ: ξ² = (p + q) + qτ ⇒ Tr = (p + p + q) + (q + q)τ = q (mod 2)
    return u[1] % 2
F4 = {'1': (1, 0), 'τ': (0, 1), 'τ²': (1, 1)}
def chi(L, a):
    aL = f4_mul((np.full(len(L[0]), a[0]), np.full(len(L[0]), a[1])), L); return 1.0 - 2.0 * trace_f4(aL)
LA = classes(XA); codeA = LA[0] + 2 * LA[1]
print('классы узлов среза: ' + ', '.join('%s: %d' % (nm, (codeA == k).sum()) for k, nm in enumerate(['0', '1', 'τ', 'τ²'])), flush=True)
inner = np.linalg.norm(site, axis=1) * a_ < R - 2.5
# ---- скалярный тест на операторе «общее будущее» ----
Q = np.array(B['Q_1.5'], float); rs = Q.sum(1); Kn = Q / np.sqrt(np.outer(rs, rs)); np.fill_diagonal(Kn, 0.0)
d = site[:, None, :] - site[None, :, :]
W_in = np.outer(inner, np.ones(nn, bool))
c2 = 0.5 * (Kn[W_in] * (d[W_in][:, 0] ** 2)).sum() / inner.sum()          # L ≈ c₂ p² у нуля (внутренние строки)
def Lsym_char(ch): return (Kn[W_in] * (1 - np.outer(ch, ch)[W_in])).sum() / inner.sum() / c2
def Lsym_p(p): ph = np.cos(d @ np.asarray(p)); return (Kn[W_in] * (1 - ph[W_in])).sum() / inner.sum() / c2
print('скалярный символ L/c₂ (ближайший слой T = 1.5): углы (π,0,0) %.2f, (π,π,0) %.2f, (π,π,π) %.2f; характеры: %s' % (
    Lsym_p((math.pi, 0, 0)), Lsym_p((math.pi, math.pi, 0)), Lsym_p((math.pi, math.pi, math.pi)),
    ', '.join('χ_%s %.2f' % (nm, Lsym_char(chi(LA, av))) for nm, av in F4.items())), flush=True)
# ---- первый порядок (прибор §35, раздел 6) ----
fk = 'F_1.5'; F = np.array(B[fk], float); deg = F.sum(0); ev = np.nonzero(deg > 0)[0]; F = F[:, ev]; deg = deg[ev]
xe = (F.T @ site) / deg[:, None]; rows, cols = np.nonzero(F); Wv = site[rows] - xe[cols]
G = [np.zeros(F.shape) for _ in range(3)]
for i in range(3): G[i][rows, cols] = Wv[:, i]
sig = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]
sw = 4.0; cents = [np.zeros(3)] + [2.0 * v for v in np.r_[np.eye(3), -np.eye(3)]]
def ray(p, c0, ch=None):
    gg = np.exp(-((site - c0) ** 2).sum(1) / (2 * sw ** 2)); v = gg * np.exp(1j * site @ np.asarray(p, float))
    if ch is not None: v = v * ch
    u = [O.T @ v for O in G]; A = sum(sig[i] @ sig[j] * (np.conj(u[i]) @ u[j]) for i in range(3) for j in range(3)) / (np.conj(v) @ v)
    return np.linalg.eigvalsh(0.5 * (A + A.conj().T))[0]
e = lambda p, ch=None: np.mean([ray(p, c0, ch) for c0 in cents])
e0 = e((0, 0, 0)); c = (e((0.3, 0, 0)) - e0) / 0.09; m2 = lambda p, ch=None: (e(p, ch) - e0) / c
print('первый порядок из F (ближайший слой): масса² углов (π,0,0) %.3f, (π,π,0) %.3f, (π,π,π) %.3f (§35: 0.40 / 0.26 / 0.27)' % (m2((math.pi, 0, 0)), m2((math.pi, math.pi, 0)), m2((math.pi, math.pi, math.pi))), flush=True)
for nm, av in F4.items():
    ch = chi(LA, av); print('   характер χ_%s: масса² при p = 0: %.3f; при p = 0.3: %.3f (контроль: гладкая p = 0.3 даёт %.3f)' % (nm, m2((0, 0, 0), ch), m2((0.3, 0, 0), ch), m2((0.3, 0, 0))), flush=True)
# контроль: случайный знак на узлах (не характер) — насколько «тяжёл» произвольный шум
rs_ = np.random.default_rng(1).choice([-1.0, 1.0], size=nn)
print('   контроль — случайные знаки: масса² %.3f' % m2((0, 0, 0), rs_), flush=True)
# доля веса F на связях узел→событие с изменением класса (по характеру)
XF = np.array(B['XF_1.5'])[ev] if 'XF_1.5' in B else None
if XF is not None:
    LF = classes(XF)
    for nm, av in F4.items():
        cA = chi(LA, av)[rows]; cF = chi(LF, av)[cols]; print('   χ_%s: доля связей узел→событие слоя с χ(узел)·χ(событие) = −1: %.3f' % (nm, (cA * cF < 0).mean()), flush=True)
print('готово   %.0f с' % (time.time() - T0), flush=True)
