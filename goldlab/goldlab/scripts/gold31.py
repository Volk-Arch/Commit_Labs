"""Ш3: два «золотых умножения» мира и что они дают (журнал `track31-doc` §121).
(1) Буст ch η = τ (матрица [[τ, 1], [τ, τ]] в координатах кристалла; a² − τb² = 1) — точная симметрия: мир → мир (`bd6_31`). Скорость v₀ = th η₀ = 1/√τ; повторение — быстрота nη₀, скорость → c.
(2) Растяжение в τ: τ·Мир(r) = Мир(r/τ) ⊂ Мир(r) — точная дискретная масштабная симметрия толстого мира: мир содержит свою копию, увеличенную в τ, из доли τ⁻⁴ событий; плотность в 4D — только единицы.
    Тонкий слой (окно и в мире, и в тени — самодуальный куб) её ломает: τ·A(r) = {|z| ≤ τr, |z′| ≤ r/τ} ≠ A(τr) — единственный масштаб мира задаёт тонкое окно."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.world.core import crystal, r_for_density
from b3_31 import numbers
from scipy.spatial import cKDTree
TAU = (1 + 5 ** 0.5) / 2
if __name__ == '__main__':
    e0 = math.acosh(TAU); print('Ш3-1. золотой буст: η₀ = %.4f, скорость v₀ = %.4f c (1/√τ = %.4f); n бустов: %s' % (e0, math.tanh(e0), TAU ** -0.5, ' '.join('%.4f' % math.tanh(n * e0) for n in range(1, 6))), flush=True)
    r = r_for_density(1.0, 4); X = crystal([(-12, 12)] * 4, r); Y = X * TAU; Y = Y[np.abs(Y).max(1) < 12]; d, _ = cKDTree(X).query(Y); W = crystal([(-12, 12)] * 4, r / TAU)
    print('Ш3-2. растяжение в τ (4D, ρ = 1): образов τ·Мир(r) в ящике %d, из них события Мира(r) — %d; это ровно Мир(r/τ): %d событий; доля %.3f (асимптотически τ⁻⁴ = %.3f)'
          % (len(Y), int((d < 1e-9).sum()), len(W), len(Y) / int((np.abs(X).max(1) < 12).sum()), TAU ** -4), flush=True)
    rr = 1.765; c, cp = numbers(-rr, rr, -rr, rr); A = set(np.round(c, 9)); B = set(np.round(c * TAU, 9)); c2, _ = numbers(-rr * TAU, rr * TAU, -rr * TAU, rr * TAU)
    print('Ш3-3. тонкая ось (самодуальный куб, r = %.3f): алфавит %s; τ·алфавит %s; алфавит при τr — %d значений против %d у τ·алфавита ⇒ тонкое окно ломает масштабную симметрию'
          % (rr, ' '.join('%.3f' % x for x in sorted(A)), ' '.join('%.3f' % x for x in sorted(B)), len(c2), len(B)), flush=True)
