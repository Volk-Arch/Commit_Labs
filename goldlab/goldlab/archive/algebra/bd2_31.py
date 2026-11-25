"""Ш2б: даламбертиан из порядка с весами, выведенными из самого кристалла (1+1) — и устойчив ли он (журнал `track31-doc` §120).
Бенинкаса — Доукер в 1+1: (Bφ)(x) = 4ρ[−½φ(x) + Σ_{L0}φ − 2Σ_{L1}φ + Σ_{L2}φ]. Веса (1, −2, 1) и местный член −½ выведены для пуассоновского посева. Общий вывод (любой мир с плотностью
пар D_k(v) — пар с k событиями внутри на якорь на единицу объёма ромба v = ρτ²/2 и единицу быстроты): с F(v) = Σ c_k D_k(v)
  B·1 конечно ⟺ ∫F dv = 0;   □ без расходимости ⟺ ∫F v dv = 0;   местный член a = ∫F ln v dv;   коэффициент при □: −(1/2ρ)∫F v ln v dv
(у посева: 0, 0, −½, −1/(4ρ) — веса (1, −2, 1) воспроизводятся). Здесь: меряем D_k(v) на золотом 1+1-кристалле, выводим его веса (они — счёт, не выбор), и пускаем явную схему вперёд по
времени (Клейн — Гордон с точечным источником) с весами посева (в maxwell-doc §12 — рост до 10¹⁷) и с весами кристалла."""
import os, sys, math, time, numpy as np
from scipy.special import j0
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.core import crystal, r_for_density

def world(kind, rho, L, seed=0):
    rs = np.random.default_rng(seed)
    if kind == 'crystal':
        r = r_for_density(rho, 2); sh = None if seed == 0 else rs.uniform(-0.9, 0.9, 2) * r / math.sqrt(2)
        X = crystal([(-L, L), (-L, L)], r, shift=sh)
    else:
        n = rs.poisson(rho * 4 * L * L); X = rs.uniform(-L, L, (n, 2))
    X = X[np.abs(X[:, 0]) + np.abs(X[:, 1]) <= L]; return X[np.argsort(X[:, 0], kind='stable')]

def order_counts(X):
    d = X[None, :, :] - X[:, None, :]
    Cm = (d[..., 0] > np.abs(d[..., 1]) + 1e-12)                                   # Cm[y, x]: y ≺ x
    Cf = Cm.astype(np.float32); N = Cf @ Cf                                       # N[y, x] — событий строго между
    return Cm, N

def measure(kind, rho, L, nw, kmax=4):
    """D_k(v): якоря — все события, чьё прошлое до глубины τ_max·ch η_w целиком внутри ромба мира (|t| + |x| ≤ L); пары с τ ≤ τ_max и |η| ≤ η_w."""
    out_v, out_k, NA = [], [], 0; vmax = float(os.environ.get('VMAX', '14')); tmax = math.sqrt(2 * vmax / rho); eta_w = float(os.environ.get('ETAW', '1.7')); Dn = tmax * math.cosh(eta_w) + 0.3
    for s in range(nw):
        X = world(kind, rho, L, s); Cm, N = order_counts(X); t, x = X[:, 0], X[:, 1]
        A = np.nonzero(2 * Dn - t + np.abs(x) <= L)[0]
        for a in A:
            ys = np.nonzero(Cm[:, a])[0]; dt = t[a] - t[ys]; dx = x[a] - x[ys]; tau2 = dt * dt - dx * dx; eta = np.arctanh(np.clip(dx / dt, -0.999999, 0.999999))
            sel = (np.abs(eta) <= eta_w) & (tau2 <= tmax * tmax)
            out_v.append(rho * tau2[sel] / 2); out_k.append(N[ys[sel], a].astype(int))
        NA += len(A)
    return np.concatenate(out_v), np.concatenate(out_k), NA, 2 * eta_w

def weights(V, K, NA, H, kmax=3):
    """моменты ∫D_k v^j (ln v)^l dv по замеру; веса c (c₀ = 1) из двух условий; местный член и нормировка"""
    mom = lambda k, f: np.sum(f(V[K == k])) / (NA * H)
    m1 = np.array([mom(k, lambda v: np.ones_like(v)) for k in range(kmax)]); m2 = np.array([mom(k, lambda v: v) for k in range(kmax)])
    l1 = np.array([mom(k, np.log) for k in range(kmax)]); l2 = np.array([mom(k, lambda v: v * np.log(v)) for k in range(kmax)])
    A = np.array([m1[1:], m2[1:]]); c12 = np.linalg.solve(A, -np.array([m1[0], m2[0]])); c = np.r_[1.0, c12]
    return c, c @ l1, c @ l2, (m1, m2, l1, l2)

class BDop:
    def __init__(self, X, rho, c, a, norm):
        self.X, self.n, self.rho = X, len(X), rho; Cm, N = order_counts(X); self.lay = []
        for j in range(self.n):
            ys = np.nonzero(Cm[:, j])[0]; k = N[ys, j].astype(int); sel = k < len(c); self.lay.append((ys[sel], np.asarray(c)[k[sel]]))
        self.a, self.norm = a, norm                                                # Bφ = norm·[a φ(x) + Σ c_k Σ_{L_k} φ]
    def solve(self, J, m):
        phi = np.zeros(self.n)
        for j in range(self.n):
            ys, c = self.lay[j]; S = (c * phi[ys]).sum() if len(ys) else 0.0
            phi[j] = (J[j] - self.norm * S) / (m * m + self.norm * self.a)
        return phi

def green_test(op, X, m, t0=None):
    t, x = X[:, 0], X[:, 1]; L = np.abs(t).max(); src = np.argmin((t + 0.75 * L) ** 2 + x ** 2); J = np.zeros(len(X)); J[src] = 1.0
    phi = op.solve(J, m); dt = t - t[src]; dx = x - x[src]; tau2 = dt ** 2 - dx ** 2; ins = (dt > 0) & (tau2 > 1.0)
    g = 0.5 * j0(m * np.sqrt(tau2[ins])); err = np.sqrt(np.mean((phi[ins] - g) ** 2)) / np.sqrt(np.mean(g ** 2))
    return float(np.abs(phi).max()), float(err)

if __name__ == '__main__':
    T0 = time.time(); L = float(os.environ.get('L', '14')); nw = int(os.environ.get('NW', '6'))
    for rho in [float(s) for s in os.environ.get('RHOS', '1,4').split(',')]:
        for kind in ('poisson', 'crystal'):
            V, K, NA, H = measure(kind, rho, L, nw); c, a, l2c, (m1, m2, l1, l2) = weights(V, K, NA, H)
            P = (lambda cc: (cc @ m1, cc @ m2, cc @ l1, -(cc @ l2) / (2 * rho)))(np.array([1., -2., 1.]))
            print('Ш2б-1. %s, ρ = %g: якорей %d, пар %d, окно быстроты %.2f. ∫D_k dv = %s; ∫D_k v dv = %s. Веса посева (1, −2, 1) здесь: ∫F = %+.3f, ∫Fv = %+.3f, местный %.3f (у посева −½), при □ %.4f (у посева −1/4ρ = %.4f). '
                  'Веса из самого мира: (1, %.3f, %.3f), местный член %.3f, при □ %.4f   %.0f с'
                  % ('посев' if kind == 'poisson' else 'кристалл', rho, NA, len(V), H, ' '.join('%.3f' % z for z in m1), ' '.join('%.3f' % z for z in m2), P[0], P[1], P[2], P[3], -1 / (4 * rho),
                     c[1], c[2], a, -l2c / (2 * rho), time.time() - T0), flush=True)
            if kind == 'crystal':
                X = world('crystal', rho, L, 0)                                          # нормировка кристалла: коэффициент при □ — как у оператора посева
                opP = BDop(X, rho, [1., -2., 1.], -0.5, 4 * rho); opC = BDop(X, rho, c, a, 2 * rho / l2c)
                rows = []
                for m in (0.0, 0.5, 1.0):
                    mxP, eP = green_test(opP, X, m); mxC, eC = green_test(opC, X, m)
                    rows.append('m = %.1f: веса посева max|φ| %.1e, ошибка %.2g; веса кристалла max|φ| %.2g, ошибка %.2f' % (m, mxP, eP, mxC, eC))
                print('Ш2б-2. явная схема вперёд по времени на кристалле (ρ = %g, %d событий), отклик на точечный источник против ½J₀(mτ): %s   %.0f с' % (rho, len(X), '; '.join(rows), time.time() - T0), flush=True)
