"""А1: G из порядка (версия 2: «молекулы горизонта» Доу — Соркина — p максимален в прошлом Σ снаружи H, q минимален в будущем Σ внутри H, p ≺ q — связь)
А1: G из порядка — энтропия горизонта как число связей через горизонт (гипотеза Доу — Соркина) (журнал `track31-doc` §90).
Горизонт Риндлера H: x = t (светоподобная плоскость), срез Σ: t = 0. Считаем связи (x ≺ y без событий между), у которых прошлый конец снаружи горизонта и в прошлом Σ
(t_x < 0, x¹_x > t_x), а будущий — внутри горизонта и в будущем Σ (t_y > 0, x¹_y < t_y). Если число таких связей N на площадь A конечно (насыщается по глубине), то
S = N = A/(4ℓ_P²) задаёт планковскую длину в единицах шага ℓ = ρ^{−1/4}: ℓ/ℓ_P = 2√n, n = N/(A/ℓ²).
Эталон тем же прибором — пуассоновский посев той же плотности (у него счёт Доу — Соркина конечен). Кристалл — с разными сдвигами окна (фазон)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.core import crystal

def r_for(rho, d=4):
    V = math.pi ** (d / 2) / math.gamma(d / 2 + 1); return (rho * 5 ** (d / 2) / V) ** (1 / d)

def world(kind, rho, box, seed):
    if kind == 'crystal':
        rs = np.random.default_rng(seed); r = r_for(rho); v = rs.normal(size=4); sh = v / np.linalg.norm(v) * r * 0.9 * rs.random() ** 0.25
        return crystal(box, r, shift=sh if seed else None)
    rs = np.random.default_rng(seed); vol = np.prod([b - a for a, b in box]); n = rs.poisson(rho * vol)
    return np.column_stack([rs.uniform(a, b, n) for a, b in box])

def count(X, D, L):
    """молекулы горизонта (Бартон и др. 2019): p₋ ≺ p₊; p₋ в прошлом Σ снаружи H; p₊ в прошлом Σ внутри H; p₊ — единственное событие прошлого Σ в будущем p₋.
    Поперечная площадь L × L у пересечения J = Σ ∩ H."""
    t, x = X[:, 0], X[:, 1]; tr = np.abs(X[:, 2:]).max(1); past = np.nonzero(t < 0)[0]; Xp = X[past]
    cand = past[(x[past] > t[past]) & (tr[past] < L / 2) & (t[past] > -D) & (x[past] < D)]; N = 0; ones = 0
    for i in cand:
        d = Xp - X[i]; fut = (d[:, 0] > 0) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 1e-12)
        k = np.count_nonzero(fut)
        if k == 1:
            ones += 1; j = past[np.nonzero(fut)[0][0]]
            if x[j] < t[j]: N += 1
    return N, ones, len(cand)

def lorentz(rs, eta_max):
    """случайный буст (быстрота до eta_max, случайное направление) и случайный поворот — кристалл статистически лоренц-инвариантен, а Σ и H не должны совпадать с его осями и слоями."""
    n = rs.normal(size=3); n /= np.linalg.norm(n); eta = rs.uniform(0, eta_max); ch, sh = math.cosh(eta), math.sinh(eta)
    B = np.eye(4); B[0, 0] = ch; B[0, 1:] = sh * n; B[1:, 0] = sh * n; B[1:, 1:] += (ch - 1) * np.outer(n, n)
    q, _ = np.linalg.qr(rs.normal(size=(3, 3))); R = np.eye(4); R[1:, 1:] = q; return R @ B

if __name__ == '__main__':
    T0 = time.time(); rho = float(os.environ.get('RHO', '1.0')); ell = rho ** -0.25; L = float(os.environ.get('LT', '12')); nseed = int(os.environ.get('NS', '8')); D = float(os.environ.get('DD', '3'))
    eta = float(os.environ.get('ETA', '0.6')); res = {}; S0 = int(os.environ.get('S0', '0'))
    for kind in os.environ.get('KINDS', 'poisson,crystal').split(','):
        Ns, On = [], []
        for s in range(nseed):
            rs = np.random.default_rng(100 + S0 + s); Lam = lorentz(rs, eta); E = math.cosh(eta) + math.sinh(eta); R0 = (L / 2 + D + 2) * E + D * E
            box = [(-R0, R0)] * 4; X = world(kind, rho, box, seed=S0 + s + 1); Y = X @ Lam.T; Y[:, 0] -= rs.uniform(0, 1)       # Σ: t′ = сдвиг (не слой кристалла)
            sel = (Y[:, 0] < 0) & (Y[:, 0] > -D - 0.5) & (np.abs(Y[:, 1]) < D + 1) & (np.abs(Y[:, 2:]).max(1) < L / 2 + D + 1); Y = Y[sel]
            N, ones, nc = count(Y, D, L); Ns.append(N); On.append(ones)
        A = L * L / ell ** 2; n = np.mean(Ns) / A; dn = np.std(Ns) / math.sqrt(nseed) / A; res[kind] = (n, dn)
        print('А1. %s, ρ = %g, %d миров со случайным бустом (быстрота ≤ %.1f) и поворотом, поперечник %g ℓ: молекул горизонта на площадь n = %.4f ± %.4f (по мирам: %s); почти-максимальных снаружи на площадь %.3f   %.0f с'
              % ('посев' if kind == 'poisson' else 'кристалл', rho, nseed, eta, L, n, dn, ' '.join(str(v) for v in Ns), np.mean(On) / A, time.time() - T0), flush=True)
    if len(res) < 2: sys.exit(0)
    (np_, dp), (nc_, dc) = res['poisson'], res['crystal']
    print('А1-итог. посев: n = %.4f ± %.4f (точно √3/10 = 0.1732: прибор верен); кристалл: n = %.4f ± %.4f (отношение %.2f ± %.2f) ⇒ если энтропия горизонта = числу молекул (гипотеза Доу — Соркина), '
          'S = n·A/ℓ² = A/(4ℓ_P²) ⇒ шаг кристалла ℓ = 2√n·ℓ_P = %.3f ± %.3f ℓ_P (у посева %.3f)' % (np_, dp, nc_, dc, nc_ / np_, nc_ / np_ * math.hypot(dc / max(nc_, 1e-9), dp / np_), 2 * math.sqrt(nc_), dc / math.sqrt(max(nc_, 1e-9)), 2 * math.sqrt(np_)), flush=True)
