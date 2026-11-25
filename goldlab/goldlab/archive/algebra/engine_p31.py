"""Движок мира, опыт 4 (Е4): протон из трёх кварков по правилу «5 битов» (журнал `track31-doc` §63).
Кварк — состояние с одним цветовым и одним слабым битом (левый дублет Q: Y = 1/6, заряды u = 2/3, d = −1/3 — из формулы §60, не руками).
 1. Цвет: три кварка, каждый со своим цветовым битом; бесцветное состояние — единственное (ε — полностью антисимметричное) — проверка размерности синглета в 3⊗3⊗3.
 2. Принцип Паули (кварки — фермионы) + антисимметричный цвет ⇒ остальное (пространство × спин × аромат) симметрично; в основном состоянии пространство симметрично ⇒ спин × аромат
    симметричны. Строим явно (2⁶ = 64 состояния): протон (S = ½, I₃ = +½), нейтрон, Δ⁺⁺; заряды из битов: p = +1, n = 0; магнитные моменты μ = Σ Q_i σ_z,i (в e/2m_q):
    μ_p/μ_n против опыта −1.4599; μ_p при m_q = M_N/3 — в ядерных магнетонах против 2.793.
 3. Пространство: три кварка со струной (закон Δ, σ/2 на пару) и кулоном цвета на решётке счёта (машина `baryon31`, с волновой функцией): зарядовый радиус протона
    r_p² = ⟨r_ij²⟩/3 (симметричное пространство) против 0.841 фм; руками — масса составляющего кварка и α_s (как в `baryon31`).
 4. Атом с собранным протоном: r_p/a₀ ≈ 1.6·10⁻⁵ — поправка к 1s ΔE/E ≈ (4/3)(r_p/a₀)²; на решётке атома (a₀ = 4ā) протон меньше шага в 10⁴ раз — «точечное ядро на узле»
    из правила [руками] становится следствием разделения масштабов."""
import os, sys, math, itertools, json, time, numpy as np
from fractions import Fraction as F
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import engine31 as E
from goldlab.instruments31 import pot_pair
from scipy.sparse.linalg import eigsh, LinearOperator

def Ybits(nc, nw): return F(-nc, 3) + F(nw, 2)

def part12():
    # 1. цветовой синглет 3⊗3⊗3: размерность инвариантного подпространства относительно SU(3) (проверка — генераторы Гелл-Манна)
    lam = []
    for a, b in itertools.combinations(range(3), 2):
        M = np.zeros((3, 3), complex); M[a, b] = M[b, a] = 1; lam.append(M)
        M = np.zeros((3, 3), complex); M[a, b] = -1j; M[b, a] = 1j; lam.append(M)
    lam.append(np.diag([1, -1, 0]).astype(complex)); lam.append(np.diag([1, 1, -2]).astype(complex) / math.sqrt(3))
    I3 = np.eye(3); K = lambda A, B, C: np.kron(np.kron(A, B), C)
    Ts = [K(l, I3, I3) + K(I3, l, I3) + K(I3, I3, l) for l in lam]
    A = np.vstack(Ts); _, sv, Vh = np.linalg.svd(A); null = Vh[np.sum(sv > 1e-9):].conj()
    eps = np.zeros(27);
    for p in itertools.permutations(range(3)): eps[p[0] * 9 + p[1] * 3 + p[2]] = np.linalg.det(np.eye(3)[list(p)])
    anti = abs(null[0] @ eps) / np.linalg.norm(eps) if len(null) else 0
    print('Е4-1. цвет: бесцветных состояний трёх кварков (синглетов SU(3) в 3⊗3⊗3) — %d; оно совпадает с ε (полностью антисимметричным) на %.6f' % (len(null), anti), flush=True)
    # 2. спин × аромат: кварк = (спин ↑↓) ⊗ (аромат u, d); u — слабый бит «верх», d — «низ»; заряды по формуле битов (1 цветовой + 1 слабый, T₃ = ±½)
    Qu = F(1, 2) + Ybits(1, 1); Qd = F(-1, 2) + Ybits(1, 1)
    sx = np.array([[0, 1], [1, 0]]); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1, -1]); I2 = np.eye(2); I4 = np.eye(4)
    def one(op_s, op_f): return np.kron(op_s, op_f)                    # на одном кварке: спин ⊗ аромат (4)
    def on(i, X): mats = [I4, I4, I4]; mats[i] = X; return np.kron(np.kron(mats[0], mats[1]), mats[2])
    S = [sum(on(i, one(s / 2, I2)) for i in range(3)) for s in (sx, sy, sz)]; Tf = [sum(on(i, one(I2, s / 2)) for i in range(3)) for s in (sx, sy, sz)]
    S2 = sum(x @ x for x in S); T2 = sum(x @ x for x in Tf)
    Qop = sum(on(i, one(I2, np.diag([float(Qu), float(Qd)]))) for i in range(3)); Mu = sum(on(i, one(sz, np.diag([float(Qu), float(Qd)]))) for i in range(3))
    # симметризатор по перестановкам кварков
    def perm_op(p):
        P = np.zeros((64, 64))
        for idx in range(64):
            d = [(idx >> (2 * (2 - k))) & 3 for k in range(3)]; nd = [d[p.index(k)] for k in range(3)]
            P[nd[0] * 16 + nd[1] * 4 + nd[2], idx] = 1
        return P
    Sym = sum(perm_op(list(p)) for p in itertools.permutations(range(3))) / 6
    def state(Sval, Sz, Ival, I3):
        A = np.vstack([S2 - Sval * (Sval + 1) * np.eye(64), S[2] - Sz * np.eye(64), T2 - Ival * (Ival + 1) * np.eye(64), Tf[2] - I3 * np.eye(64), Sym - np.eye(64)])
        _, sv, Vh = np.linalg.svd(A); null = Vh[np.sum(sv > 1e-8):].conj(); return null
    res = {}
    for nm, q in (('p', (0.5, 0.5, 0.5, 0.5)), ('n', (0.5, 0.5, 0.5, -0.5)), ('Δ⁺⁺', (1.5, 1.5, 1.5, 1.5))):
        null = state(*q); v = null[0]; res[nm] = (len(null), float((v.conj() @ Qop @ v).real), float((v.conj() @ Mu @ v).real))
    mp, mn = res['p'][2], res['n'][2]; MN = 938.272; mq = MN / 3
    print('Е4-2. заряды кварков из битов: u = %s, d = %s; симметричных (спин × аромат) состояний: p — %d, n — %d, Δ⁺⁺ — %d; заряды p = %+.3f, n = %+.3f, Δ⁺⁺ = %+.3f; '
          'моменты (в e/2m_q): μ_p = %.4f, μ_n = %.4f, μ_Δ⁺⁺ = %.4f; μ_p/μ_n = %.4f (опыт −1.4599: %+.1f %%); при m_q = M_N/3: μ_p = %.3f μ_N (опыт 2.793: %+.1f %%)'
          % (Qu, Qd, res['p'][0], res['n'][0], res['Δ⁺⁺'][0], res['p'][1], res['n'][1], res['Δ⁺⁺'][1], mp, mn, res['Δ⁺⁺'][2], mp / mn, 100 * (mp / mn / -1.4599 - 1),
             mp * MN / mq, 100 * (mp * MN / mq / 2.793 - 1)), flush=True)
    return res

def part3(Ng=10, asq=0.8, mq_s=0.76, als=0.4):
    """3 кварка, струна σ/2 и кулон (2/3)α_s/2… на пару (как baryon31), волновая функция → ⟨r₁₂²⟩."""
    sig = asq ** 2; kap = (4 / 3) * als; m = mq_s * asq                                    # в единицах шага: σ = (a√σ)², m = (m/√σ)(a√σ)
    V, c = pot_pair(Ng, sig / 2, kap / 2)
    p = 2 * np.pi * np.fft.fftfreq(Ng, 1.0); Pg = np.stack(np.meshgrid(p, p, p, indexing='ij'), -1)
    fold = lambda q: (q + np.pi) % (2 * np.pi) - np.pi
    p1 = Pg[:, :, :, None, None, None, :]; p2 = Pg[None, None, None, :, :, :, :]
    En = lambda q2: np.sqrt(q2 + m * m) - m
    T = En((p1 ** 2).sum(-1)) + En((p2 ** 2).sum(-1)) + En((fold(-(p1 + p2)) ** 2).sum(-1))
    i = np.arange(Ng); d = (i[:, None] - i[None, :]) % Ng
    Vt = V[:, :, :, None, None, None] + V[None, None, None, :, :, :] + V[d[:, None, None, :, None, None], d[None, :, None, None, :, None], d[None, None, :, None, None, :]]
    sh = (Ng,) * 6; mv = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(sh))).real + Vt * v.reshape(sh)).ravel()
    w, U = eigsh(LinearOperator((Ng ** 6,) * 2, matvec=mv, dtype=float), k=1, which='SA', tol=1e-6, ncv=10); psi2 = U[:, 0].reshape(sh) ** 2
    x = np.fft.fftfreq(Ng, 1.0 / Ng); r2 = x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2
    r12sq = float((psi2.sum(axis=(3, 4, 5)) * r2).sum())                                    # ⟨r₁²⟩, r₁ = x₁ − x₃
    rp = math.sqrt(r12sq / 3) / asq * 0.4485                                                # 1/√σ = 0.4485 фм при √σ = 440 МэВ
    Eb = (w[0] - 3 * c) / asq; M = 3 * mq_s + Eb
    print('Е4-3. три кварка на решётке счёта (окно %d, a√σ = %.2f, m_q = %.2f√σ, α_s = %.2f — руками, как в baryon31): энергия от струны %.3f√σ, масса 3m_q + E = %.3f√σ = %.0f МэВ '
          '(N: 938); √⟨r₁₂²⟩ = %.2f ā, зарядовый радиус протона r_p = √(⟨r₁₂²⟩/3) = %.3f фм (опыт 0.841: %+.0f %%; окно %.1f фм)'
          % (Ng, asq, mq_s, als, Eb, M, M * 440, math.sqrt(r12sq), rp, 100 * (rp / 0.841 - 1), Ng * asq * 0.4485), flush=True)
    return rp, M

def part4(rp_fm=0.8409):
    a0_fm = 52917.72; r = rp_fm / a0_fm; dE = 4 / 3 * r ** 2
    print('Е4-4. атом с собранным протоном: r_p/a₀ = %.2e, поправка к 1s ΔE/E ≈ (4/3)(r_p/a₀)² = %.1e; на решётке атома (a₀ = 4ā) протон = %.1e ā — точечное ядро на узле '
          'следует из разделения масштабов (было [руками])' % (r, dE, 4 * r), flush=True)
    return r

if __name__ == '__main__':
    T0 = time.time(); res = part12(); rp, M = part3(Ng=int(os.environ.get('NGB', '10'))); part4()
    meta = dict(kind='протон (uud) из правила 5 битов', charges={'u': '2/3', 'd': '-1/3'}, Q_p=res['p'][1], Q_n=res['n'][1], mu_ratio=res['p'][2] / res['n'][2], r_p_fm=rp, M_sqrt_sigma=M,
                hand=['m_q', 'α_s', '√σ = 440 МэВ'], made=time.strftime('%Y-%m-%d %H:%M'))
    os.makedirs(os.path.join(E._DIR, 'objects'), exist_ok=True)
    json.dump(meta, open(os.path.join(E._DIR, 'objects', 'proton.json'), 'w'), ensure_ascii=False, indent=1)
    print('предмет «протон» сохранён в хранилище движка (заряды и моменты — из битов; руками: m_q, α_s, √σ)   %.0f с' % (time.time() - T0), flush=True)
