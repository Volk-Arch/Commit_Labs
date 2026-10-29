"""B5 / §280: растёт ли наведённая связь с глубиной — поляризация моря тонкого мира каждого подкристалла (идея: связь наводится морем, как G и α у всего мира, §124–130, §205;
у глубокого подкристалла состояний в сотни раз меньше ⇒ море слабее гасит связь ⇒ связь сильнее).
Счёт Сахарова в простейшей форме: 1/α_инд(μ) ∝ S(μ) = Σ_моды ln(Λ / max(|λ_a|, μ)) — каждая мода башни (собственное состояние тонкого оператора порядка мира) с массой |λ_a|
даёт логарифм от своей массы до обрезки Λ (общий шаг решётки меток ⇒ общая Λ — наибольшее |λ| всего мира); заряд спинора у всех мод одинаков (8 = 4 ⊕ 4̄ SU(4)).
Миры — вложенные тонкие подмножества |y′|² < r² (как §226: 5917, 245, 13 и промежуточные); спектр всего мира — из `work/ad_tower.npz` (§205), остальные — плотно.
Калибровка: у всего мира λ = α·C = 0.042 (§215, α из самосогласования башни §205) ⇒ λ_k = 0.042·S₀/S_k; порог конденсации λ_c ≈ 3.5 (§215). Оговорка: это счёт «у подкристалла своя
башня»; по обычному бегу на крупном масштабе гасят все тяжёлые моды, а не только свои."""
import os, sys, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
R0 = r_of_rho(0.24); _, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8; WK = os.path.join(_D, '..', '..', 'work')
def H_of(ls):
    m = len(ls); pos = {l: i for i, l in enumerate(ls)}; key = {tuple(I[l]): l for l in ls}; H = np.zeros((m * d, m * d), complex)
    for a in range(6):
        Dm = np.zeros((m, m)); seen = set()
        for l in ls:
            if l in seen: continue
            v = I[l]; ch = [key[t] for t in (tuple(list(v[:a]) + [s] + list(v[a + 1:])) for s in range(len(c))) if t in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for zz, q in enumerate(ch):
                    if x != zz: Dm[pos[p], pos[q]] = (-1) ** (x - zz) / (x - zz)
        H += np.kron(1j * Dm, G[a])
    return (H + H.conj().T) / 2
sh = sorted(set(np.round(y2, 9)))
spec = {}
lam0 = np.load(os.path.join(WK, 'ad_tower.npz'))['lam']; spec[len(y2)] = lam0; Lam = np.abs(lam0).max()
for s in sh:
    ls = np.where(y2 <= s + 1e-9)[0]
    if len(ls) * d > 12000 or len(ls) == len(y2): continue
    spec[len(ls)] = la.eigvalsh(H_of(ls))
print('обрезка Λ (наибольшее |λ| всего мира) = %.3f' % Lam)
print('мир (меток) | состояний | нулей | медиана |λ| | S(μ = 0.1) | S(0.5) | S(1.0) | λ_инд при μ = 0.5 (×0.042·S₀/S) | до порога 3.5')
S0 = {mu: np.log(Lam / np.maximum(np.abs(lam0), mu)).sum() for mu in (0.1, 0.5, 1.0)}
for m_ in sorted(spec, reverse=True):
    lam = spec[m_]; S = {mu: np.log(Lam / np.maximum(np.abs(lam), mu)).sum() for mu in (0.1, 0.5, 1.0)}; li = 0.042 * S0[0.5] / S[0.5]
    print('%5d | %6d | %d | %.2f | %.0f | %.0f | %.0f | %.3g | %s' % (m_, len(lam), (np.abs(lam) < 1e-8).sum(), np.median(np.abs(lam)), S[0.1], S[0.5], S[1.0], li,
          '✓ выше' if li > 3.5 else '×%.1f' % (3.5 / li)), flush=True)
print('наведённая связь по глубинам: готово')
