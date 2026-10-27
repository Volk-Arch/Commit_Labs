"""Масса как дефект 1+1 (dirac-doc §50, §61) в 10D (журнал `track31-doc` §211): частица останавливается только на «глубоких» событиях — полная тень (толстая + тонкая) в шаре r·τ^{−k}
(под-кристалл, тот же закон). Вес остановки −m²/ρ (Джонстон): m² = κ·ρ_глуб. Для семейства из порядка (§192, 8 нулей, профиль P(ℓ) из `ovd1d.npz`) плотность глубоких 4D-событий под меткой ℓ
∝ объёму толстого 4-шара радиуса √(r_k² − |y′_ℓ|²): (r_k² − |y′|²)₊². Фермион (семейство): местная дираковская масса m(ℓ) = √(κρ_k(ℓ)), нуль получает её среднее по профилю: m_k ∝ Σ_ℓ P(ℓ)(r_k² − |y′_ℓ|²)₊ (первый порядок, масса ≪ щели 0.38).
Для сравнения — скалярное правило m_k² ∝ Σ P·(r_k² − |y′|²)₊² и «частица как кристалл». Отношения m_k/m_0 — без свободных чисел (κ общий)."""
import os, sys, math, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set
TAU = (1 + 5 ** 0.5) / 2
r, c, cp, I, w = thin_set(0.24); y2 = (cp[I] ** 2).sum(1)
z = np.load(os.path.join(_D, '..', '..', 'work', 'ovd1d.npz')); P = (np.abs(z['ZR']) ** 2).sum((1, 2)) + (np.abs(z['AU']) ** 2).sum((1, 2)); P /= P.sum()
print('доля нулей семейства по глубине тонкой тени |y′|² (окно r² = %.3f):' % (r * r))
for v in sorted(set(np.round(y2, 3))):
    m = np.abs(y2 - v) < 1e-3; print('  |y′|² = %.3f: меток %4d, доля %.2e' % (v, m.sum(), P[m].sum()))
a = b = a0 = None; Pw = w / w.sum()                                                         # контроль самоподобия: «частица как кристалл» (профиль = густота событий)
for k in range(5):
    rk2 = (r * TAU ** (-k)) ** 2; s2 = (P * np.clip(rk2 - y2, 0, None) ** 2).sum(); s1 = (P * np.clip(rk2 - y2, 0, None)).sum()
    s0 = (Pw * np.clip(rk2 - y2, 0, None) ** 2).sum()
    a = s2 if a is None else a; b = s1 if b is None else b; a0 = s0 if a0 is None else a0
    print('глубина k = %d (r_k² = %.4f): m_k/m_0 = %.3e (скаляр, m² ∝ ⟨ρ⟩) | %.3e (фермион: местная масса √(κρ), среднее) | «как кристалл» %.3e (τ^{−5k} = %.3e)' % (k, rk2, math.sqrt(s2 / a), s1 / b, math.sqrt(s0 / a0), TAU ** (-5 * k)))
print('опыт (для сравнения, не мишень): лептоны 1 : %.4f : %.2e; нижние 1 : %.4f : %.2e; верхние 1 : %.4f : %.2e'
      % (0.10566 / 1.77686, 0.000511 / 1.77686, 0.093 / 4.18, 0.0047 / 4.18, 1.27 / 172.6, 0.0022 / 172.6))
if os.environ.get('EXACT'):                                                                 # проверка первого порядка точным спектром H₀ + a·m_k(ℓ)·Γ₇ (64 сектора, ~3 мин)
    src = open(os.path.join(_D, 'b7p_31.py'), encoding='utf-8').read(); src = src[:src.index("E0, _ = E_of")]
    g_ = {'__file__': os.path.join(_D, 'b7p_31.py'), '__name__': 'b7p'}; exec(compile(src, 'b7p_31.py', 'exec'), g_)
    for k in range(3):
        phi = np.clip((r * TAU ** (-k)) ** 2 - y2, 0, None); mean = (P * phi).sum()
        for target in (0.01, 0.03):
            E, zl = g_['E_of'](phi, target / mean)
            print('точно, k = %d: первый порядок %.4f, наим. |λ| %.4f (отношение %.3f)' % (k, target, zl, zl / target), flush=True)
    import scipy.linalg as la
    for k in range(3):
        m_ = np.clip((r * TAU ** (-k)) ** 2 - y2, 0, None); sv = la.svdvals(np.einsum('l,lya,lyb->ab', m_, z['AU'], z['ZR']))
        print('канал C (L–R), k = %d: сингулярные %s (лептон = три кварка)' % (k, ' '.join('%.2e' % x for x in sv)))
# J (B − L, комплексная структура тонких плоскостей) на нулях семейства: лептон : кварк в канале C
from worldgen31 import gammas as _gm
import scipy.linalg as _la
_G, _ = _gm(6); _G = [np.array(g, complex) for g in _G]; _J = sum(1j * _G[2 * j] @ _G[2 * j + 1] / 2 for j in range(3))
_MR = np.einsum('lya,yx,lxb->ab', z['ZR'].conj(), _J, z['ZR']); print('J на 4 правых нулях:', ' '.join('%.3f' % x for x in np.sort(_la.eigvalsh((_MR + _MR.conj().T) / 2))))
_m = np.clip(r * r - y2, 0, None); print('канал C с J (k = 0): сингулярные', ' '.join('%.4f' % x for x in _la.svdvals(np.einsum('l,lya,yx,lxb->ab', _m, z['AU'], _J, z['ZR']))), '(лептон : кварк = 3)')
