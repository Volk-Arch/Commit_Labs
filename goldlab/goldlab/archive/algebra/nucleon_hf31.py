"""Пункт 11: нуклон и Δ с глюонами — расщепление N − Δ от хромомагнитного (поперечного глюонного) обмена (журнал `track31-doc` §65).
Предмет «протон» Е4 (§63): три кварка из правила 5 битов, ε цвета, Паули ⇒ спин × аромат симметричны. Кулон цвета и струна дали положение; поперечный глюон (магнитная часть того же
поля, как магнетизм из запаздывания в атоме, §21) даёт спин-спиновый член Брейта — Ферми: H_hf = Σ_{i<j} (16π α_s / 9m²) S_i·S_j δ³(r_ij) (для бариона, цвет ε: множитель 2/3 к мезонному).
Σ S_i·S_j = −3/4 (N, S = ½) и +3/4 (Δ, S = 3/2) — из явных состояний спин × аромат (Е4); ⟨δ³(r_ij)⟩ — из волновой функции трёх кварков на решётке счёта (машина baryon31).
M_Δ − M_N = (8π α_s / 3m²)⟨δ³(r₁₂)⟩ против опыта 293 МэВ. Руками — m_q, α_s, √σ = 440 МэВ (как в Е4); контактный член чувствителен к шагу — две решётки.
Масса нуклона в этой машине — ✗ (§63): отсчёт от струны без вакуума щели; здесь считаем только расщепление."""
import os, sys, math, itertools, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import pot_pair
from scipy.sparse.linalg import eigsh, LinearOperator

def three_quarks(Ng, asq, mq_s, als):
    sig = asq ** 2; kap = (4 / 3) * als; m = mq_s * asq
    V, c = pot_pair(Ng, sig / 2, kap / 2)
    p = 2 * np.pi * np.fft.fftfreq(Ng, 1.0); Pg = np.stack(np.meshgrid(p, p, p, indexing='ij'), -1)
    fold = lambda q: (q + np.pi) % (2 * np.pi) - np.pi
    p1 = Pg[:, :, :, None, None, None, :]; p2 = Pg[None, None, None, :, :, :, :]
    En = lambda q2: np.sqrt(q2 + m * m) - m
    T = En((p1 ** 2).sum(-1)) + En((p2 ** 2).sum(-1)) + En((fold(-(p1 + p2)) ** 2).sum(-1))
    i = np.arange(Ng); d = (i[:, None] - i[None, :]) % Ng
    Vt = V[:, :, :, None, None, None] + V[None, None, None, :, :, :] + V[d[:, None, None, :, None, None], d[None, :, None, None, :, None], d[None, None, :, None, None, :]]
    sh = (Ng,) * 6; mv = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(sh))).real + Vt * v.reshape(sh)).ravel()
    w, U = eigsh(LinearOperator((Ng ** 6,) * 2, matvec=mv, dtype=float), k=1, which='SA', tol=1e-6, ncv=10)
    psi2 = U[:, 0].reshape(sh) ** 2; psi2 /= psi2.sum()
    rho13 = psi2.sum(axis=(3, 4, 5))                                                      # распределение r₁ = x₁ − x₃
    delta = rho13[0, 0, 0]                                                                # ⟨δ³(r)⟩ на решётке = |ψ(0)|²/ā³ (в ā⁻³)
    x = np.fft.fftfreq(Ng, 1.0 / Ng); r2 = x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2
    return delta, float((rho13 * r2).sum()), (w[0] - 3 * c)

def spin_factors():
    sx = np.array([[0, 1], [1, 0]]); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1, -1]); I2 = np.eye(2)
    def on(i, X): mats = [I2, I2, I2]; mats[i] = X; return np.kron(np.kron(mats[0], mats[1]), mats[2])
    S = [sum(on(i, s / 2) for i in range(3)) for s in (sx, sy, sz)]; S2 = sum(x @ x for x in S)
    SS = sum(sum(on(i, s / 2) @ on(j, s / 2) for s in (sx, sy, sz)) for i, j in itertools.combinations(range(3), 2))
    ev, V = np.linalg.eigh(S2); out = {}
    for Sval in (0.5, 1.5):
        idx = np.abs(ev - Sval * (Sval + 1)) < 1e-9; Vs = V[:, idx]; out[Sval] = float(np.trace(Vs.conj().T @ SS @ Vs).real / idx.sum())
    return out

if __name__ == '__main__':
    T0 = time.time(); f = spin_factors()
    print('11-1. спин-спиновый множитель Σ S_i·S_j: N (S = ½) %.3f, Δ (S = 3/2) %.3f (разность %.3f)' % (f[0.5], f[1.5], f[1.5] - f[0.5]), flush=True)
    mq_s, als = float(os.environ.get('MQ', '0.76')), float(os.environ.get('ALS', '0.4'))
    for Ng, asq in [tuple(map(float, s.split(':'))) for s in os.environ.get('RUNS', '10:0.8,12:0.65').split(',')]:
        Ng = int(Ng); delta, r2, Eb = three_quarks(Ng, asq, mq_s, als)
        delta_s = delta / asq ** 3                                                         # в √σ³
        dM = (16 * math.pi * als / (9 * mq_s ** 2)) * delta_s * (f[1.5] - f[0.5])         # в √σ
        print('11-2. окно %d, a√σ = %.2f (m_q = %.2f√σ, α_s = %.2f — руками): ⟨δ³(r₁₂)⟩ = %.4f√σ³; M_Δ − M_N = %.3f√σ = %.0f МэВ (опыт 293); '
              'сдвиги: N %+.0f МэВ, Δ %+.0f МэВ   %.0f с' % (Ng, asq, mq_s, als, delta_s, dM, dM * 440, (16 * math.pi * als / (9 * mq_s ** 2)) * delta_s * f[0.5] * 440,
                                                      (16 * math.pi * als / (9 * mq_s ** 2)) * delta_s * f[1.5] * 440, time.time() - T0), flush=True)
    print('   (контактный член на решётке: δ³ → 1/ā³ в узле — растёт при уменьшении шага; в непрерывном пределе нужна размазка δ на масштабе 1/m_q, иначе расходится)', flush=True)
