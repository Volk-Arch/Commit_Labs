"""Проверка: важна ли структура множества остановок или только его плотность? Тот же κ, та же доля событий: (а) внутренний круг тени (золотой под-кристалл),
(б) круг, сдвинутый в тени (тот же закон, другие события), (в) случайная выборка, (г) кольцо (события с тенью у края окна)."""
import os, math, numpy as np
exec(open('/home/claude/code/algebra/phason_mass.py').read().split("print('эталон")[0])
rng = np.random.default_rng(5); k = int(os.environ.get('KK', '2')); frac = TAU ** (-2 * k)
# тень событий по осям нужна для сдвинутого круга — пересоберём с координатами тени
def crystal_sh2(box, r):
    (tl, th), (xl, xh) = box
    c, cp = numbers(tl / ST, th / ST, -r / SI, r / SI); ct, st = c * ST, cp * SI
    d, dp = numbers(xl, xh, -r, r)
    i, j = np.nonzero(st[:, None] ** 2 + dp[None, :] ** 2 <= r * r); P = np.c_[ct[i], d[j]]; S = np.c_[st[i], dp[j]]
    o = np.argsort(P[:, 0], kind='stable'); return P[o], S[o]
P2, S2 = crystal_sh2([(0.0, T), (-Xh, Xh)], r); assert np.allclose(P2, X)
rk = r * math.sqrt(frac); off = np.array([0.0, r - rk]) * 0.9
sets = {'круг в центре тени': (S2 ** 2).sum(1) <= rk ** 2, 'круг, сдвинутый в тени': ((S2 - off) ** 2).sum(1) <= rk ** 2,
        'случайная выборка': rng.random(n) < frac, 'кольцо у края окна': (S2 ** 2).sum(1) >= r * r * (1 - frac)}
for name, stop in sets.items():
    rk_ = stop.sum() / (T * 2 * Xh); mp = math.sqrt(kap * rk_); w, g, rel = mass_of(stop, -kap, 0.0, mp)
    print('%-26s доля %.4f: предсказание %.4f, частота покоя %.4f (затух. %.3f, невязка %.2f)' % (name, stop.mean(), mp, w, g, rel), flush=True)
