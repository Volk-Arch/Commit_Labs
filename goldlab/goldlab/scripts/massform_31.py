"""Какие дираковские массы вообще разрешены поколению 16 (журнал `track31-doc` §212): перебор всех 2¹⁰ произведений гамма-матриц Cl(10) (6 тонких + 4 толстых направления тени);
условия — (1) антикоммутирует со всеми тонкими Γ_a (складывается с тонкой кинетикой в квадратуре — масса, как σ_x в 1+1), (2) антикоммутирует с Γ₁₁ (переводит 16 в 16̄ — дираковский член),
(3) по желанию — бесцветный (коммутирует с SU(4) = Spin(6)). Печать: какие структуры остаются и синглеты ли они по толстым поворотам SU(2) × SU(2) = Spin(4)."""
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from worldgen31 import gammas
G, _ = gammas(10); G = [np.array(g, complex) for g in G]; d = G[0].shape[0]; thin, thick = G[:6], G[6:]
G11 = np.eye(d, dtype=complex)
for g in G: G11 = G11 @ g
G11 = G11 / np.sqrt((G11 @ G11)[0, 0])
gen6 = [thin[a] @ thin[b] / 2 for a in range(6) for b in range(a + 1, 6)]; gen4 = [thick[a] @ thick[b] / 2 for a in range(4) for b in range(a + 1, 4)]
for colourless in (True, False):
    res = []
    for r in range(11):
        for S in itertools.combinations(range(10), r):
            X = np.eye(d, dtype=complex)
            for i in S: X = X @ G[i]
            if not all(np.allclose(X @ g + g @ X, 0) for g in thin): continue
            if not np.allclose(X @ G11 + G11 @ X, 0): continue
            col = all(np.allclose(X @ t - t @ X, 0) for t in gen6)
            if colourless and not col: continue
            res.append((S, sum(1 for i in S if i < 6), col, all(np.allclose(X @ t - t @ X, 0) for t in gen4)))
    print('%s: структур %d' % ('бесцветные' if colourless else 'все', len(res)))
    from collections import Counter
    cnt = Counter((nt, len(S) - nt, col, s4) for S, nt, col, s4 in res)
    for (nt, nk, col, s4), m in sorted(cnt.items()):
        print('   тонких гамм %d, толстых %d: %2d шт.; бесцветна %s; синглет толстых поворотов %s' % (nt, nk, m, col, s4))
# вектор + аксиал (3-форма с тем же индексом, ∝ Γ₅γ): расщепление 16 на две восьмёрки с массами |1 ± c|
import scipy.linalg as la
P16 = (np.eye(d) + G11) / 2; P16b = (np.eye(d) - G11) / 2
for nm, Xa in (('аксиал ⊥ (γ₁γ₂γ₃)', thick[1] @ thick[2] @ thick[3]), ('аксиал ∥ (γ₀γ₁γ₂ ∝ Γ₅γ₃)', thick[0] @ thick[1] @ thick[2])):
    Xa = Xa if np.allclose(Xa, Xa.conj().T) else 1j * Xa
    for cc in (0.3, 0.95, 1.0):
        sv = la.svdvals(P16b @ (thick[0] + cc * Xa) @ P16)[:16]; vals = sorted(set(np.round(sv, 3)))
        print('%s, c = %.2f: массы %s, кратности %s' % (nm, cc, ' '.join('%.3f' % v for v in vals), [int((np.abs(sv - v) < 1e-3).sum()) for v in vals]))
# Хиггс × ориентация вакуума ν^c: J — комплексная структура тонких плоскостей (B − L), B — 2-форма толстой тени ⊥ n (T3R); обе коммутируют с γ₀ ⇒ массы |a + c·β + b·j|
J = sum(1j * thin[2 * j] @ thin[2 * j + 1] / 2 for j in range(3)); Bt = 1j * thick[1] @ thick[2]
def ms(X):
    sv = la.svdvals(P16b @ X @ P16)[:16]; vals = sorted(set(np.round(sv, 3))); return ' '.join('%.2f×%d' % (v, int((np.abs(sv - v) < 1e-3).sum())) for v in vals)
print('собственные J на тонком спиноре:', ' '.join('%.1f' % x for x in np.sort(la.eigvalsh((J + J.conj().T) / 2)[:8])))
for nm, X in (('γ₀(1 + 0.2·J)', thick[0] @ (np.eye(d) + 0.2 * J)), ('γ₀(1 + 0.2·B)', thick[0] @ (np.eye(d) + 0.2 * Bt)), ('γ₀(1 + 0.2·B + 0.2·J)', thick[0] @ (np.eye(d) + 0.2 * Bt + 0.2 * J))):
    print('%s: массы %s' % (nm, ms(X)))
