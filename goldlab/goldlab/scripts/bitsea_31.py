"""Ц8 / §286: различает ли море «снять бит» и «добавить бит», если в вакууме сидит пара ν^cν^c (идея другой сессии, 29 окт.).
Частица — 5 битов (спинор Spin(10), 32 = 16 ⊕ 16̄; биты 1–3 — тонкие (цвет, лептон), 4–5 — толстые (слабые)); Γ — Йордан — Вигнер по битам.
Море: h(p) = Σ_a Γ_a p_a (оператор порядка в импульсах), p — толстые 4 и тонкие 6 компонент; спаривание (Намбу) Δ = M ⊗ ε (ε — лоренцев множитель-зритель).
  ν^cν^c: M_R = |00000⟩⟨00000| (пустое состояние — вакуум §79, правое нейтрино);
  бидублет (толстые компоненты 10): M = C·b₄, C·b₄†, C·b₅, C·b₅†, C = Γ₁Γ₃Γ₅Γ₇Γ₉ (CΓ симметрична); какой канал верх — по тому, задевает ли он ν^c
  (дираковская масса нейтрино сидит в верхнем канале 10: m_D(ν) = m_u).
Энергия моря E = −¼ Σ|E_BdG| по выборке импульсов. Смотрим перекрёстный член c = E(R + X) − E(R) − E(X) + E(0) для X = снять / добавить: разный ли он."""
import numpy as np, scipy.linalg as la, os
I2 = np.eye(2); Z = np.diag([1., -1.]); bm = np.array([[0., 1.], [0., 0.]])
def kron(*a):
    out = np.array([[1.]])
    for x in a: out = np.kron(out, x)
    return out
b = [kron(*([Z] * j + [bm] + [I2] * (4 - j))) for j in range(5)]
G = []
for j in range(5): G += [b[j] + b[j].T, 1j * (b[j].T - b[j])]
C = G[0] @ G[2] @ G[4] @ G[6] @ G[8]
assert all(np.allclose(C @ g, (C @ g).T) for g in G)
eps = np.array([[0., 1.], [-1., 0.]])
v = np.zeros(32); v[0] = 1.0; MR = np.outer(v, v)
rng = np.random.default_rng(int(os.environ.get('SEED', '1'))); NP = int(os.environ.get('NP', '3000'))
def sample(sT, st):
    P = np.zeros((NP, 10)); P[:, 6:] = rng.normal(size=(NP, 4)) * sT; P[:, :6] = rng.normal(size=(NP, 6)) * st; return P
def E(P, M):
    D = np.kron(M, eps); tot = 0.0
    for p in P:
        h = np.kron(sum(p[a] * G[a] for a in range(10)), I2)
        H = np.block([[h, D], [D.conj().T, -h.T]]); tot += -0.25 * np.abs(la.eigvalsh(H)).sum()
    return tot / len(P)
X = {'C·b₄': C @ b[3], 'C·b₄†': C @ b[3].T, 'C·b₅': C @ b[4], 'C·b₅†': C @ b[4].T}
R = float(os.environ.get('R', '0.3')); F = float(os.environ.get('F', '0.1'))
for sT, st in ((1.0, 1.0), (1.0, 0.3), (0.3, 1.0)):
    P = sample(sT, st); E0 = E(P, 0 * MR); ER = E(P, R * MR)
    print('импульсы: толстые ×%.1f, тонкие ×%.1f;  выигрыш ν^cν^c: %.3e' % (sT, st, ER - E0))
    for k, M in X.items():
        EX = E(P, F * M); ERX = E(P, R * MR + F * M); c = ERX - ER - EX + E0
        print('   %-30s  выигрыш сам %.4e   перекрёстный с ν^cν^c %+.3e   (доля %+.3f)' % (k, EX - E0, c, c / (EX - E0)), flush=True)
# какой канал — верх: дираковская масса нейтрино (ν с ν^c) сидит в верхнем канале 10 (m_D(ν) = m_u); ν^c = |00000⟩ ⇒ верхний — тот, что задевает |00000⟩
for k, M in X.items(): print('канал %-30s задевает ν^c = |00000⟩: %s' % (k, 'да ⇒ ВЕРХ' if np.abs(M[0]).max() > 1e-12 or np.abs(M[:, 0]).max() > 1e-12 else 'нет ⇒ низ'))
print('\nжёсткость канала a = [E(R + F·X) − E(R)]/F² при F = 0.05 — как зависит от величины пары ν^cν^c R (выборка ×1, ×1):')
P = sample(1.0, 1.0); F = 0.05
for R in (0.0, 0.3, 1.0, 3.0, 10.0):
    ER = E(P, R * MR); a = {k: (E(P, R * MR + F * M) - ER) / F ** 2 for k, M in X.items()}
    ks = list(a); print('  R = %5.1f:  %s   верх/низ (бит 5) = %.3f, (бит 4) = %.3f' % (R, '  '.join('%.4f' % a[k] for k in ks), a[ks[3]] / a[ks[2]], a[ks[1]] / a[ks[0]]), flush=True)
# распределение импульсов из кристалла (без выбора масштабов): |p_тонк| — из спектра тонкой башни всего мира (work/ad_tower.npz, §205), направление — случайное в 6D;
# p_толст — равномерно в 4-шаре радиуса Λ = наибольшее |λ| башни (общая обрезка, плотность состояний ∝ p³). ν^cν^c — тяжёлая (R ≫ Λ, как M_R ≫ v).
lam = np.abs(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'ad_tower.npz'))['lam']); Lam = lam.max()
def sample_cr(N):
    P = np.zeros((N, 10)); u = rng.normal(size=(N, 6)); u /= np.linalg.norm(u, axis=1, keepdims=True); P[:, :6] = u * rng.choice(lam, N)[:, None]
    w = rng.normal(size=(N, 4)); w /= np.linalg.norm(w, axis=1, keepdims=True); P[:, 6:] = w * (Lam * rng.random(N) ** 0.25)[:, None]; return P
P = sample_cr(int(os.environ.get('NPC', '4000'))); F = 0.05 * Lam; ks = list(X)
for R in (0.0, 1e2 * Lam, 1e4 * Lam):
    ER = E(P, R * MR); a = [(E(P, R * MR + F * X[k]) - ER) / F ** 2 for k in ks]
    print('импульсы из кристалла, R = %.0e·Λ: жёсткость верх/низ — бит 4 %.3f, бит 5 %.3f' % (R / Lam, a[1] / a[0], a[3] / a[2]), flush=True)
