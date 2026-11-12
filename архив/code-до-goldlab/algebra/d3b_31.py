"""Д3б: поле масс как билинейная форма состояния битов — почему нижние массы равны нулю в главном порядке (журнал `track31-doc` §119).
Биты события — спинор тени R¹⁰ (§77): 16 состояний = числа заполнения 5 мод (3 тонкие пары осей — цвет/лептон, 2 толстые — слабые SU(2)_L × SU(2)_R). Пустое состояние |00000⟩ = ν^c, его
квадрат — пара ν^cν^c, ломающая SU(2)_R (§86, §113). Гипотеза (без новых чисел): поле масс — не положение тени x* (вещественный вектор, §70/§108: m_b = m_t), а та же билинейная форма χχ
состояния битов χ, что даёт пару; её векторная часть (10) — бидублет, часть 126 — пара ν^cν^c и (15,2,2).
Проверяем: (1) тождество Фирца — векторная часть χΓχ любого спинора нулевая по длине; (2) при целом цвете (тонкая часть = 0) толстая часть нулевая ⇒ det Φ = 0 ⇒ ранг 1 ⇒ одна масса
в каждой паре (верх/низ) равна нулю; (3) какая — решает сопряжение: голоморфная свёртка 126 × 126 тождественно нуль, поэтому майорановская масса ν^c требует χχ* — и то же правило даёт
массу верхним (t и дираковской ν), а нижние (b, τ) — нуль; (4) общее состояние битов, сохраняющее цвет и заряд: χ = α ν^c + β ν — вывод не зависит от α, β."""
import itertools, math, numpy as np

# ── 16 через 5 фермионных мод (Йордан — Вигнер); моды 0–2 — тонкие (цвет), 3–4 — толстые (слабые)
Z = np.diag([1., -1.]); I2 = np.eye(2); sm = np.array([[0., 1.], [0., 0.]])          # sm: |1⟩ → |0⟩ (уничтожение)
def kron(*ms):
    out = np.eye(1)
    for m in ms: out = np.kron(out, m)
    return out
b = [kron(*([Z] * k + [sm] + [I2] * (4 - k))) for k in range(5)]
G = []
for k in range(5):
    G += [b[k] + b[k].T, 1j * (b[k] - b[k].T)]                                          # Γ_{2k}, Γ_{2k+1}
G = [g.astype(complex) for g in G]
assert all(np.allclose(G[i] @ G[j] + G[j] @ G[i], 2 * (i == j) * np.eye(32)) for i in range(10) for j in range(10))
C = G[1] @ G[3] @ G[5] @ G[7] @ G[9]                                                    # C Γ_a C⁻¹ = −Γ_aᵀ
occ = [tuple((s >> (4 - k)) & 1 for k in range(5)) for s in range(32)]                  # порядок кронекера: мода 0 — старший бит
even = [s for s in range(32) if sum(occ[s]) % 2 == 0]; assert len(even) == 16
P = np.zeros((32, 16)); P[even, range(16)] = 1
CG = [P.T @ (C @ g) @ P for g in G]                                                     # 16 × 16, симметричные
assert all(np.allclose(m, m.T) for m in CG)
THIN, THICK = range(0, 6), range(6, 10)

def qn(s):
    n = occ[s]; nc = sum(n[:3]); t3l = (n[3] - n[4]) / 2; t3r = (n[3] + n[4] - 1) / 2; bl = -(2 / 3) * (nc - 1.5)
    return nc, t3l, t3r, bl, t3l + t3r + bl / 2
def state(n):
    i = even.index(int(''.join(map(str, n)), 2)); v = np.zeros(16, complex); v[i] = 1; return v
names = {}
for i, s in enumerate(even):
    nc, t3l, t3r, bl, q = qn(s); n = occ[s]
    if nc in (0, 3):
        key = {(0, 0, -.5): 'ν^c', (0, 0, .5): 'e^c', (3, .5, 0): 'ν', (3, -.5, 0): 'e'}[(nc, t3l, t3r)]
    else:
        key = {(2, 0, -.5): 'u^c', (2, 0, .5): 'd^c', (1, .5, 0): 'u', (1, -.5, 0): 'd'}[(nc, t3l, t3r)]
    names[i] = key
idx = {k: [i for i in range(16) if names[i] == k] for k in set(names.values())}
assert all(abs(qn(even[i])[4] - {'ν^c': 0, 'e^c': 1, 'ν': 0, 'e': -1, 'u^c': -2/3, 'd^c': 1/3, 'u': 2/3, 'd': -1/3}[names[i]]) < 1e-12 for i in range(16))

def vec(chi): return np.array([chi @ m @ chi for m in CG])                               # X^a = χᵀ C Γ^a χ
def bidoublet(X4):                                                                      # Φ = x⁰ + i x·τ (вещественные x — вещественный бидублет)
    t = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    return X4[0] * np.eye(2) + 1j * sum(X4[k + 1] * t[k] for k in range(3))
def masses(H, forms=None):
    """массы пар (f, f^c) из свёртки Σ_A (CΓ_A)_{f f^c} H_A; для кварков — сингулярные числа 3 × 3 цветовой матрицы"""
    forms = CG if forms is None else forms
    M = sum(h * f for h, f in zip(H, forms)); out = {}
    for f, fc in (('u', 'u^c'), ('d', 'd^c'), ('ν', 'ν^c'), ('e', 'e^c')):
        out[f] = np.linalg.svd(M[np.ix_(idx[f], idx[fc])], compute_uv=False).max()
    out['ν^cν^c'] = abs(M[idx['ν^c'][0], idx['ν^c'][0]]); return out

if __name__ == '__main__':
    rng = np.random.default_rng(1)
    # (1) Фирц
    worst = max(abs(vec(c) @ vec(c)) / np.linalg.norm(vec(c)) ** 2 for c in (rng.normal(size=16) + 1j * rng.normal(size=16) for _ in range(200)))
    print('Д3б-1. тождество Фирца: для 200 случайных спиноров |X·X| / |X|² ≤ %.1e — векторная часть χΓχ всегда нулевой длины' % worst, flush=True)
    # (2) положение тени против билинейной формы
    x = rng.normal(size=4); s = np.linalg.svd(bidoublet(x), compute_uv=False)
    mm = masses(np.r_[np.zeros(6), x])
    print('Д3б-2. поле масс = положение тени x* (вещественный вектор): сингулярные числа Φ %.3f / %.3f ⇒ m_d/m_u = %.3f, m_e/m_ν = %.3f (§108: m_b = m_t, ✗)'
          % (s[0], s[1], mm['d'] / mm['u'], mm['e'] / mm['ν']), flush=True)
    rows = []
    for a, bb in ((1, 0.1), (1, 0.5), (1, 1), (0.3, 1)):
        chi = a * state((0, 0, 0, 0, 0)) + bb * state((1, 1, 1, 1, 0))                   # α ν^c + β ν — общее состояние битов с целым цветом и зарядом
        X = vec(chi); s = np.linalg.svd(bidoublet(X[6:]), compute_uv=False)
        rows.append('α/β = %.1f: |Y| = %.0e, X·X = %.0e, Φ: %.3f / %.0e' % (a / bb, np.linalg.norm(X[:6]), abs(X[6:] @ X[6:]), s[0], s[1]))
    print('Д3б-3. поле масс = χχ, χ = α ν^c + β ν (единственное состояние битов, не ломающее цвет и заряд): ' + '; '.join(rows) + ' ⇒ тонкая часть нуль, толстая нулевой длины, ранг Φ = 1', flush=True)
    # (3) сопряжение: 126 × 126 голоморфно = 0
    F5 = []
    for A in itertools.combinations(range(10), 5):
        g = np.eye(32, dtype=complex)
        for a in A: g = g @ G[a]
        F5.append(P.T @ (C @ g) @ P)
    hol = max(abs(sum((p @ f @ p) * (q @ f @ q) for f in F5)) / (np.linalg.norm(p) * np.linalg.norm(q)) ** 2 for p, q in
              ((rng.normal(size=16) + 1j * rng.normal(size=16), rng.normal(size=16) + 1j * rng.normal(size=16)) for _ in range(20)))
    herm = np.mean([abs(sum((p @ f @ p) * np.conj(p @ f @ p) for f in F5)) / np.linalg.norm(p) ** 4 for p in (rng.normal(size=16) + 1j * rng.normal(size=16) for _ in range(20))])
    print('Д3б-4. свёртка частей 126: голоморфная (ψψ)·(χχ) ≤ %.0e (тождественный нуль), с сопряжением (ψψ)·(χχ)* ≈ %.0f ⇒ майорановская масса ν^c от пары возможна только через χχ*' % (hol, herm), flush=True)
    chi = state((0, 0, 0, 0, 0)) + 0.1 * state((1, 1, 1, 1, 0))
    X = vec(chi); D = np.array([chi @ f @ chi for f in F5])
    m10c, m10h = masses(np.conj(X)), masses(X)
    m126 = masses(np.conj(D), F5)
    fmt = lambda m: 'u %.3f, d %.3f, ν^D %.3f, e %.3f' % (m['u'], m['d'], m['ν'], m['e'])
    print('Д3б-5. массы от части 10 (χ = ν^c + 0.1 ν): с сопряжением (то же правило, что у пары) — %s; без сопряжения — %s' % (fmt(m10c), fmt(m10h)), flush=True)
    print('Д3б-6. массы от части 126 (с сопряжением): майорановская ν^cν^c %.2f; дираковские %s ⇒ (15,2,2) из той же пары тоже кормит только верхние, с отношением ν^D/u = %.1f'
          % (m126['ν^cν^c'], fmt(m126), m126['ν'] / m126['u']), flush=True)
    # (4) что нужно от следующего порядка
    from ytop31 import gauge_at, rge, Mb, MZ
    from scipy.integrate import solve_ivp
    gB = gauge_at(Mb); out = []
    for r in (1 / 20, 1 / 40, 1 / 60, 1 / 80):
        sol = solve_ivp(rge, (math.log(Mb / MZ), 0), [*gB, gB[1], gB[1] * r], rtol=1e-10, dense_output=True)
        y = sol.sol(math.log(4.18 / MZ)); y2 = sol.sol(math.log(163 / MZ)); out.append('%.3f → %.4f' % (r, y[4] / y2[3]))
    print('Д3б-7. нижние массы — следующий порядок; что от него нужно (бег СМ, y_t = g₂ на шаге): y_b/y_t на шаге → y_b(m_b)/y_t(m_t): ' + '; '.join(out) + ' (опыт m_b/m_t ≈ 4.18/163 = 0.026)', flush=True)
    print('Д3б-итог. Если поле масс — билинейная форма того же состояния битов, что даёт пару ν^cν^c, то: тождество Фирца + целый цвет ⇒ det Φ = 0; запрет голоморфной свёртки 126 ⇒ χχ* ⇒ '
          'массы получают только верхние (t, дираковская ν = m_t, как и предполагалось в §113), а b и τ в главном порядке — нуль. Иерархия m_b ≪ m_t — ✓ качественно (без чисел); величина m_b, m_τ '
          '(нужно y_b/y_t ≈ 1/70 на шаге) — следующий порядок, ☐', flush=True)
