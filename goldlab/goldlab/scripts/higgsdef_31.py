"""Хиггс как дефект (журнал `track31-doc` §217): тонкий профиль Хиггса — низшие бесцветные (инвариантные по кубу) моды скалярного оператора из порядка L = Σ D_aᵀD_a (счётная координата,
синк), в пространстве 19 типов меток; масса-дефект скаляра (правило 1+1, §50: m² = κρ_глуб) — m_k² ∝ Σ φ²(r_k² − |y′|²)₊²; какая глубина даёт v/M ≈ 4·10⁻¹⁶.
Плюс проверка: коммутируют ли тонкие производные (если да — H² = L ⊗ 1 и башни фермионов и бозонов совпадают)."""
import os, sys, math, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
src = open(os.path.join(_D, 'ovd1c6_31.py'), encoding='utf-8').read(); src = src[:src.index("Hn = sum(")]
exec(compile(src, 'ovd1c6_31.py', 'exec'))
nrm = lambda A: math.sqrt(abs((A.multiply(A.conj())).sum()))
print('‖[D₀, D₁]‖ / √n = %.3f при ‖D₀‖ / √n = %.3f — производные не коммутируют ⇒ башня фермиона ≠ башня скаляра' % (nrm(Ds[0] @ Ds[1] - Ds[1] @ Ds[0]) / math.sqrt(n), nrm(Ds[0]) / math.sqrt(n)), flush=True)
L = sum((Dm.T @ Dm) for Dm in Ds).toarray()
TAU = (1 + 5 ** 0.5) / 2; ab = np.abs(Y)
def typ(r_): return (int((r_ < 1e-6).sum()), int((np.abs(r_ - 1 / TAU) < 1e-6).sum()), int((np.abs(r_ - 1) < 1e-6).sum()), int((np.abs(r_ - TAU) < 1e-6).sum()))
tl = [typ(r_) for r_ in ab]; types = sorted(set(tl)); tid = np.array([types.index(t_) for t_ in tl]); nt = len(types)
B = np.zeros((n, nt)); B[np.arange(n), tid] = 1; B /= np.sqrt(B.sum(0))[None, :]
print('инвариантность L по типам (утечка из подпространства): %.1e' % (np.linalg.norm(L @ B - B @ (B.T @ L @ B)) / np.linalg.norm(L @ B)))
lam, V = la.eigh(B.T @ L @ B); yp2 = (cp[I] ** 2).sum(1)
for j in range(3):
    phi = B @ V[:, j]; p2 = phi ** 2 / (phi ** 2).sum()
    lad = [(p2 * np.clip((r * TAU ** (-k)) ** 2 - yp2, 0, None) ** 2).sum() for k in range(8)]
    m = [math.sqrt(x / lad[0]) for x in lad]
    print('бесцветная мода %d (λ = %.3f; доля в центре %.2e, вершины %.2f): m_H,k/m_H,0 = %s' % (j, lam[j], p2[yp2 < 1e-9].sum(), p2[(np.abs(ab - TAU) < 1e-6).all(1)].sum(), ' '.join('%.1e' % x for x in m)), flush=True)
    if j == 1:
        s = np.log(m[7] / m[6]); k_need = 6 + math.log(4e-16 / m[6]) / s
        print('   глубокий хвост — множитель %.3f на ступень (τ⁻² = %.3f); v/M ≈ 4·10⁻¹⁶ ⇒ глубина k ≈ %.1f' % (math.exp(s), TAU ** -2, k_need))
