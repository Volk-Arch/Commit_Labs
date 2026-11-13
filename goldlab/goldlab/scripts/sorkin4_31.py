"""§494 (а): символ запаздывающего даламбертиана Соркина на 4D-кристалле: B φ(x) = (4/√6)·√ρ·[−φ(x) + Σ_{слои} c_n φ(y)], c = 1, −9, 16, −8 по числу событий в интервале n = 0, 1, 2, 3.
Прошлое события x₀ = начало, глубина T. Символ на плоской волне φ = e^{i(−ωt + k·x)}: S(ω, k) = B φ / φ. Сравнение с □ = −∂t² + ∇² → ω² − k²."""
import sys, math, time, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world.core import crystal, r_for_density
C4 = np.array([1.0, -9.0, 16.0, -8.0])
def past(kind, T, rho=1.0, seed=0, shift=None):
    if kind == 'crystal':
        r = r_for_density(rho, 4); rs = np.random.default_rng(seed); v = rs.normal(size=4); sh = v / np.linalg.norm(v) * r * 0.9 * rs.random() ** 0.25 if seed else None
        X = crystal([(-T - 0.5, 0.5)] + [(-T - 0.5, T + 0.5)] * 3, r, shift=sh)
        o = X[np.argmin((X ** 2).sum(1))]; X = X - o                                        # наблюдатель — событие у начала
    else:
        rs = np.random.default_rng(seed); vol = (T + 1) * (2 * T + 1) ** 3; n = rs.poisson(rho * vol); X = np.column_stack([rs.uniform(-T - 0.5, 0.5, n)] + [rs.uniform(-T - 0.5, T + 0.5, n) for _ in range(3)]); X = np.vstack([np.zeros(4), X])
    tau2 = X[:, 0] ** 2 - (X[:, 1:] ** 2).sum(1); P = X[(X[:, 0] < -1e-12) & (tau2 > 1e-12) & (X[:, 0] > -T)]
    return P
def layers(P):
    """n(y, x₀) — событий строго между y и x₀ (все они — в P)"""
    n = len(P); cnt = np.zeros(n, int); CH = 2000
    for s in range(0, n, CH):
        d = P[None, :, :] - P[s:s + CH, None, :]                                          # z − y
        rel = (d[..., 0] > 1e-12) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12)
        cnt[s:s + CH] = rel.sum(1)
    return cnt
def symbol(P, n, ks, rho=1.0):
    sel = n < 4; Y = P[sel]; c = C4[n[sel]]
    out = []
    for k in ks:
        ph = np.exp(1j * (-k[0] * Y[:, 0] + Y[:, 1:] @ k[1:]))                            # φ(y)/φ(x₀), x₀ = 0
        out.append((4 / math.sqrt(6)) * math.sqrt(rho) * (-1 + (c * ph).sum()))
    return np.array(out), np.bincount(n[sel], minlength=4)
if __name__ == '__main__':
    kind = sys.argv[1]; Ts = [float(x) for x in sys.argv[2].split(',')]; seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    q = 0.3; ks = [np.array(v, float) for v in ([0, 0, 0, 0], [q, 0, 0, 0], [0, q, 0, 0], [0, 0, q, 0], [0, q / 3 ** .5, q / 3 ** .5, q / 3 ** .5], [q * 1.25, q * 0.75, 0, 0], [2 * q, 0, 0, 0], [0, 2 * q, 0, 0])]
    lab = ['0', 'ω', 'kx', 'ky', 'k(111)', 'ω,kx (q²=+)', '2ω', '2kx']
    for T in Ts:
        for s in range(seeds):
            t0 = time.time(); P = past(kind, T, seed=s); n = layers(P); S, cnt = symbol(P, n, ks)
            print('%s T = %g, видимое %d событий, слои n=0..3: %s | ' % (kind, T, len(P), cnt.tolist()) + ' '.join('%s %+.3f%+.3fi' % (l, v.real, v.imag) for l, v in zip(lab, S)) + '   %.0f с' % (time.time() - t0), flush=True)
    print('ожидание □: на (ω, k) символ ∝ ω² − k² — ω: +%.3f, kx: −%.3f (с множителем)' % (q * q, q * q))
