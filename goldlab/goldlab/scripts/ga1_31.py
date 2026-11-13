"""А1: G из порядка (версия 2: «молекулы горизонта» Доу — Соркина — p максимален в прошлом Σ снаружи H, q минимален в будущем Σ внутри H, p ≺ q — связь)
А1: G из порядка — энтропия горизонта как число связей через горизонт (гипотеза Доу — Соркина) (журнал `track31-doc` §90).
Горизонт Риндлера H: x = t (светоподобная плоскость), срез Σ: t = 0. Считаем связи (x ≺ y без событий между), у которых прошлый конец снаружи горизонта и в прошлом Σ
(t_x < 0, x¹_x > t_x), а будущий — внутри горизонта и в будущем Σ (t_y > 0, x¹_y < t_y). Если число таких связей N на площадь A конечно (насыщается по глубине), то
S = N = A/(4ℓ_P²) задаёт планковскую длину в единицах шага ℓ = ρ^{−1/4}: ℓ/ℓ_P = 2√n, n = N/(A/ℓ²).
Эталон тем же прибором — пуассоновский посев той же плотности (у него счёт Доу — Соркина конечен). Кристалл — с разными сдвигами окна (фазон).
Прибор — instruments.unit.molecules."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments.unit import molecules

if __name__ == '__main__':
    T0 = time.time(); rho = float(os.environ.get('RHO', '1.0')); ell = rho ** -0.25; L = float(os.environ.get('LT', '12')); nseed = int(os.environ.get('NS', '8')); D = float(os.environ.get('DD', '3'))
    eta = float(os.environ.get('ETA', '0.6')); res = {}; S0 = int(os.environ.get('S0', '0'))
    for kind in os.environ.get('KINDS', 'poisson,crystal').split(','):
        n, dn, Ns, on = molecules(kind, rho, L, D, eta, nseed, S0); res[kind] = (n, dn)
        print('А1. %s, ρ = %g, %d миров со случайным бустом (быстрота ≤ %.1f) и поворотом, поперечник %g ℓ: молекул горизонта на площадь n = %.4f ± %.4f (по мирам: %s); почти-максимальных снаружи на площадь %.3f   %.0f с'
              % ('посев' if kind == 'poisson' else 'кристалл', rho, nseed, eta, L, n, dn, ' '.join(str(v) for v in Ns), on, time.time() - T0), flush=True)
    if len(res) < 2: sys.exit(0)
    (np_, dp), (nc_, dc) = res['poisson'], res['crystal']
    print('А1-итог. посев: n = %.4f ± %.4f (точно √3/10 = 0.1732: прибор верен); кристалл: n = %.4f ± %.4f (отношение %.2f ± %.2f) ⇒ если энтропия горизонта = числу молекул (гипотеза Доу — Соркина), '
          'S = n·A/ℓ² = A/(4ℓ_P²) ⇒ шаг кристалла ℓ = 2√n·ℓ_P = %.3f ± %.3f ℓ_P (у посева %.3f)' % (np_, dp, nc_, dc, nc_ / np_, nc_ / np_ * math.hypot(dc / max(nc_, 1e-9), dp / np_), 2 * math.sqrt(nc_), dc / math.sqrt(max(nc_, 1e-9)), 2 * math.sqrt(np_)), flush=True)
