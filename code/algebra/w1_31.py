"""Блок W (слабое): тень = кватернионы — откуда в кристалле две SU(2) и может ли он выбрать левую (журнал `track31-doc` §58).
 А. Левая и правая половины. Двойник Лоренца в тени SO(4) = SU(2)_L × SU(2)_R. Проверяем точно, что это образы физических половин группы Лоренца — самодуальной (левые
    спиноры) и антисамодуальной (правые) — при сопряжении Галуа √τ ↦ i/√τ и повороте Вика (t ↦ it): след преобразования на самодуальных 2-формах в мире c (комплексный),
    его образ σ(c) против следов на само- и антисамодуальных 2-формах в тени s₊, s₋ (вещественные). Тень считается правилом кристалла (τ ↦ τ′ в целых матрицах), не через σ.
 Б. Можно ли выбрать левую половину окном: образ группы Лоренца плотен в SO(4) — углы левой и правой частей случайных слов из бустов и поворотов заполняют квадрат независимо;
    тогда окно, сохраняющее Лоренц, обязано быть инвариантным относительно SU(2)_L × SU(2)_R — это шар (SU(2)_L уже транзитивна на сферах), а шар зеркально симметричен.
 В. Спонтанный выбор: есть ли у ядра склонность к согласованной ручности. Ручность пути из 4 связей h = sign det(d₁, d₂, d₃, d₄) (лоренц-инвариантна, P-нечётна): среднее (обязано
    быть 0 — ядро P-симметрично) и корреляция ручностей соседних путей (P-чётная, может быть ≠ 0: «ферромагнитная» склонность — затравка спонтанного нарушения)."""
import os, sys, math, itertools, time, numpy as np, sympy as sp
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.core import TAU, TAU_, ST, SI

s = sp.symbols('s', positive=True)                    # s = √τ
tau_s = s ** 2

def gens_coef():
    """целые матрицы над Z[τ] в координатах коэффициентов (t, x, y, z) как пары (a, b): элемент a + bτ"""
    G = []
    for ax in (1, 2, 3):
        M = [[(1, 0) if i == j else (0, 0) for j in range(4)] for i in range(4)]; M[0][0] = (0, 1); M[ax][ax] = (0, 1); M[0][ax] = (1, 0); M[ax][0] = (0, 1); G.append(M)
    P = [[(1, 0) if j == k else (0, 0) for j in range(4)] for k in (0, 2, 3, 1)]; G.append(P)
    R = [[(1, 0), (0, 0), (0, 0), (0, 0)], [(0, 0), (0, 0), (-1, 0), (0, 0)], [(0, 0), (1, 0), (0, 0), (0, 0)], [(0, 0), (0, 0), (0, 0), (1, 0)]]; G.append(R)
    return G

def as_num(M, t):  return np.array([[a + b * t for a, b in row] for row in M], dtype=complex)
def as_sym(M):     return sp.Matrix([[a + b * tau_s for a, b in row] for row in M])

def wedge2(L):
    idx = list(itertools.combinations(range(4), 2)); W = np.zeros((6, 6), dtype=complex)
    for a, (i, j) in enumerate(idx):
        for b, (k, l) in enumerate(idx): W[a, b] = L[i, k] * L[j, l] - L[i, l] * L[j, k]
    return W, idx

def hodge(idx, sig):
    """⋆ на 2-формах (индексы вверх-вниз упрощены: e^{ij} ↦ ε_{ijkl} η... для диагональной метрики sig)"""
    H = np.zeros((6, 6)); pos = {p: a for a, p in enumerate(idx)}
    for a, (i, j) in enumerate(idx):
        k, l = [m for m in range(4) if m not in (i, j)]
        perm = [i, j, k, l]; sgn = np.linalg.det(np.eye(4)[perm])
        H[pos[(k, l)], a] = sgn * sig[k] * sig[l]
    return H

def part_A(nword=40, seed=1):
    G = gens_coef(); rs = np.random.default_rng(seed)
    Sp = np.diag([ST, 1, 1, 1]); Ss = np.diag([SI, 1, 1, 1]); Sps = sp.diag(s, 1, 1, 1)
    eta = [1, -1, -1, -1]; eu = [1, 1, 1, 1]; worst = 0.0; worst_orth = 0.0; rows = []; gen = []
    for w in range(nword):
        word = rs.integers(0, len(G), rs.integers(2, 6)); inv = rs.integers(0, 2, len(word))
        Mn = np.eye(4, dtype=complex); Ms = np.eye(4, dtype=complex); Msym = sp.eye(4)
        for g, iv in zip(word, inv):
            A = as_num(G[g], TAU); B = as_num(G[g], TAU_); C = as_sym(G[g])
            if iv: A = np.linalg.inv(A); B = np.linalg.inv(B); C = C.inv()
            Mn = A @ Mn; Ms = B @ Ms; Msym = C * Msym
        L = Sp @ Mn @ np.linalg.inv(Sp); Ls = Ss @ Ms @ np.linalg.inv(Ss)                     # мир (T = √τ t) и тень (T* = √|τ′| t′) — правилом кристалла
        worst_orth = max(worst_orth, np.abs(Ls.real @ Ls.real.T - np.eye(4)).max())
        W, idx = wedge2(L); Hm = hodge(idx, eta); Pp = (np.eye(6) - 1j * Hm) / 2; c = np.trace(Pp @ W)
        Ws, _ = wedge2(Ls); He = hodge(idx, eu); s_p = np.trace((np.eye(6) + He) / 2 @ Ws).real; s_m = np.trace((np.eye(6) - He) / 2 @ Ws).real
        # σ(c): тот же многочлен на символической матрице, s ↦ i/s
        Lsym = Sps * Msym * Sps.inv(); Wsym = sp.zeros(6, 6)
        for a, (i, j) in enumerate(idx):
            for b, (k, l) in enumerate(idx): Wsym[a, b] = Lsym[i, k] * Lsym[j, l] - Lsym[i, l] * Lsym[j, k]
        csym = sum(((sp.eye(6) - sp.I * sp.Matrix(Hm)) / 2 * Wsym)[a, a] for a in range(6))
        sig_c = complex(sp.N(csym.subs(s, sp.I / sp.sqrt(TAU)), 30)) if False else complex(sp.N(csym.subs(s, sp.I / sp.sqrt(sp.GoldenRatio)), 30))
        d = min(abs(sig_c - s_p), abs(sig_c - s_m)); worst = max(worst, d); rows.append((c, sig_c, s_p, s_m)); gen.append((abs(s_p - s_m) > 1e-6, abs(sig_c - s_p) < abs(sig_c - s_m)))
    i0 = next((k for k, g in enumerate(gen) if g[0]), 0); c, sc, sp_, sm_ = rows[i0]
    ng = sum(g[0] for g in gen); npick = sum(g[1] for g in gen if g[0])
    print('А. левая/правая половины: пример слова — в мире след на самодуальных 2-формах c = %.4f%+.4fi; его образ Галуа σ(c) (√τ ↦ i/√τ) = %.6f%+.1ei; в тени s₊ = %.6f, s₋ = %.6f'
          % (c.real, c.imag, sc.real, sc.imag, sp_, sm_), flush=True)
    print('   по %d случайным словам из бустов и поворотов: σ(c) совпадает с одним из s₊, s₋ с точностью %.1e; тень — честный поворот (|ΛΛᵀ − 1| ≤ %.1e) → '
          'SU(2)_L и SU(2)_R тени — это образы левой и правой половин группы Лоренца (Галуа + поворот Вика)' % (nword, worst, worst_orth), flush=True)
    print('   слов, где половины тени различаются (s₊ ≠ s₋): %d из %d; σ(c) самодуальной половины мира всегда попадает в одну и ту же половину тени: %d из %d' % (ng, nword, max(npick, ng - npick), ng), flush=True)
    return worst

def quat_split(R):
    """R ∈ SO(4) = L(p) R(q): углы p и q (через самодуальную/антисамодуальную части: след на ±-формах = 1 + 2cos θ)"""
    W, idx = wedge2(R.astype(complex)); He = hodge(idx, [1, 1, 1, 1])
    tp = np.trace((np.eye(6) + He) / 2 @ W).real; tm = np.trace((np.eye(6) - He) / 2 @ W).real
    return math.acos(max(-1, min(1, (tp - 1) / 2))), math.acos(max(-1, min(1, (tm - 1) / 2)))

def part_B(nword=4000, seed=2):
    G = gens_coef(); rs = np.random.default_rng(seed); Ss = np.diag([SI, 1, 1, 1]); ang = []
    for _ in range(nword):
        Ms = np.eye(4)
        for g in rs.integers(0, len(G), 12):
            B = as_num(G[g], TAU_).real
            if rs.integers(0, 2): B = np.linalg.inv(B)
            Ms = B @ Ms
        ang.append(quat_split(Ss @ Ms @ np.linalg.inv(Ss)))
    A = np.array(ang); H2, _, _ = np.histogram2d(A[:, 0], A[:, 1], bins=12, range=[[0, math.pi], [0, math.pi]])
    exp = np.outer(np.histogram(A[:, 0], bins=12, range=(0, math.pi))[0], np.histogram(A[:, 1], bins=12, range=(0, math.pi))[0]) / len(A)
    corr = np.corrcoef(A[:, 0], A[:, 1])[0, 1]; cover = (H2 > 0).mean()
    # распределение угла одной SU(2) для Хаара: плотность ∝ sin²(θ/2)... (угол поворота SO(3) θ ∈ [0, π] с плотностью (1 − cos θ)/π)
    hist = np.histogram(A[:, 0], bins=6, range=(0, math.pi))[0] / len(A); edges = np.linspace(0, math.pi, 7)
    haar = [((e2 - math.sin(e2)) - (e1 - math.sin(e1))) / math.pi for e1, e2 in zip(edges[:-1], edges[1:])]
    print('Б. %d случайных слов: углы левой и правой частей тени заполняют квадрат (покрыто %.2f клеток 12×12), корреляция углов %.3f; распределение левого угла %s против Хаара %s → '
          'образ плотен в SU(2)_L × SU(2)_R' % (nword, cover, corr, ' '.join('%.3f' % h for h in hist), ' '.join('%.3f' % h for h in haar)), flush=True)
    print('   следствие (теорема): окно, сохраняющее Лоренц, инвариантно относительно SU(2)_L × SU(2)_R; уже SU(2)_L транзитивна на каждой сфере S³ — значит окно — шар или слои, '
          'а они зеркально симметричны. Выбрать левую половину формой окна нельзя: нарушение P только динамикой или новой структурой', flush=True)
    return cover, corr

def part_C(rho=2.0, H=10.0, nstart=20000, seed=3):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from holo31 import gen31
    r = (25 * rho / (math.pi ** 2 / 2)) ** 0.25; X, S, _, _ = gen31(H, r); n = len(X)
    d = X[None, :, :] - X[:, None, :]; C = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12); del d
    Cf = C.astype(np.float32); Lk = C & ((Cf @ Cf) < 0.5); del Cf
    succ = [np.nonzero(Lk[i])[0] for i in range(n)]; rs = np.random.default_rng(seed)
    def hand(i):
        p = [i]
        for _ in range(4):
            if len(succ[p[-1]]) == 0: return None
            p.append(int(rs.choice(succ[p[-1]])))
        D = np.diff(X[p], axis=0); return float(np.sign(np.linalg.det(D)))
    lowz = np.nonzero((X[:, 0] < -1.0) & (np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) < H / 2 - 2.5))[0]; hs = []; same = []; nb = []; far = []
    for _ in range(nstart):
        i = int(rs.choice(lowz)); h1 = hand(i); h2 = hand(i)
        if h1 is None or h2 is None: continue
        hs.append(h1); same.append(h1 * h2)
        if len(succ[i]):
            j = int(rs.choice(succ[i])); h3 = hand(j)
            if h3 is not None: nb.append(h1 * h3)
        k = int(rs.choice(lowz)); h4 = hand(k)
        if h4 is not None: far.append(h1 * h4)
    e = lambda a: (np.mean(a), np.std(a) / math.sqrt(len(a)))
    print('В. ручность путей из 4 связей (мир ядра ρ = %g, ромб H = %g, %d событий): ⟨h⟩ = %+.3f ± %.3f (ядро P-симметрично — должно быть 0); корреляции ⟨h h′⟩: два пути из одного '
          'события %+.3f ± %.3f, из связанных событий %+.3f ± %.3f, из случайных %+.3f ± %.3f' % (rho, H, n, *e(hs), *e(same), *e(nb), *e(far)), flush=True)
    return e(hs), e(same), e(nb), e(far)

if __name__ == '__main__':
    T0 = time.time(); part_A(); part_B(); part_C(); print('   %.0f с' % (time.time() - T0), flush=True)
