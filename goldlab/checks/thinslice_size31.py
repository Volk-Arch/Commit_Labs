"""Независимая проверка (26 окт., разбор): размер среза t = 0 10D-кристалла в 3-ящике и расслоение тонкого окна по глубине толстой тени |x′|². Запуск: python checks/thinslice_size31.py (из папки goldlab)."""
"""Probe C: how many events a 10D crystal slice t=0 has per unit 3-volume, and in a box; plus the thin-fiber stratification by |x'|^2."""
import sys, math, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'goldlab/scripts')
from goldlab.core import S5
from k10_31 import thin_set, r_of_rho
r, c, cp, I, w = thin_set(0.24); Q = (cp[I] ** 2).sum(1); R2 = r * r
print('R=%.4f R2=%.4f labels=%d' % (r, R2, len(I)))
# density of Z[τ]^3 points per unit 3-volume with |x'|^2 < s2: (4π/3) s^3 / 5^{3/2}
dens = (4 * math.pi / 3) * (R2 - Q) ** 1.5 / S5 ** 1.5
print('events of slice t=0 per unit 3-volume: %.1f (center label alone %.2f)' % (dens.sum(), dens.max()))
for L in (3, 4, 5, 6): print('  box side %d: %.0f events, x32 spinor = %.1fM' % (L, dens.sum() * L ** 3, dens.sum() * L ** 3 * 32 / 1e6))
# stratification: cumulative count of labels available at thick-shadow depth |x'|^2 = s
qs = np.sort(np.unique(np.round(Q, 6)))
print('label types by Q (shadow^2): %d distinct values' % len(qs))
for q in qs[:40]:
    m = np.abs(Q - q) < 1e-6; print('  Q=%.3f: %4d labels, available at |x\'|^2 < %.3f (|x\'| < %.3f), fraction of 4-ball volume %.3f' % (q, m.sum(), R2 - q, math.sqrt(max(R2 - q, 0)), (max(R2 - q, 0) / R2) ** 2))
