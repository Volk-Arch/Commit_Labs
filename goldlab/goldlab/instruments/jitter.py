"""ДРОЖЬ СЧЁТА И Λ — один прибор для «незнания» наблюдателя (вместо прибора-сценария divergence_31 и копий в jitter_31, lineagecoin_31, paritybit_31, phasejitter_31, phasejitter10_31,
speciesphase_31, lambdaunit_31; журнал track31-doc §445–457).
  1. Мир вместе с тенью (crystal_sh: то же правило, что world.core.crystal, но с тенью каждого события относительно центра окна); «сошлось» — у события есть предок x/τ (converged).
  2. Наблюдатель — событие у случайной точки мира (observer); его причинный ромб назад на время T при быстроте η (diamond) — события, которые он может знать.
  3. Дрожь числа событий в ромбе при незнании своей тени — сдвиг центра окна (count_jitter): ν = σ²/N.
  4. Связь «одна Λ на прошлый конус» с единицей из порядка: α = ½(ℓ_P/ā₄)²/√ν (alpha) и окно данных α = 0.02–0.04 ⇒ нужная дрожь (nu_window)."""
import math
import numpy as np
from goldlab.world.core import numbers, crystal, r_for_density, TAU, ST, SI

def crystal_sh(box, r, shift=None):
    """события в коробке box (мир X) и их тени Y относительно центра окна."""
    (tl, th), *space = box; s = [0.0] * len(box) if shift is None else list(shift)
    c, cp = numbers(tl / ST, th / ST, (s[0] - r) / SI, (s[0] + r) / SI); axes = [(c * ST, cp * SI - s[0])]
    for k, (lo, hi) in enumerate(space, 1):
        c, cp = numbers(lo, hi, s[k] - r, s[k] + r); axes.append((c, cp - s[k]))
    P = np.zeros((1, len(box))); Q = np.zeros((1, len(box)))
    for k, (c, y) in enumerate(axes):
        n = len(P); P = np.repeat(P, len(c), 0); Q = np.repeat(Q, len(c), 0)
        P[:, k] = np.tile(c, n); Q[:, k] = np.tile(y, n); keep = (Q ** 2).sum(1) <= r * r; P, Q = P[keep], Q[keep]
    return P, Q
def converged(Q, r, s):
    """есть предок x/τ: его тень −τ·x′_абс в окне ⟺ |−τ(Q + s) − s| ≤ r."""
    return ((-TAU * (Q + s) - s) ** 2).sum(1) <= r * r
def around(c, half, r):
    """кусок мира вокруг точки c: half — [(назад, вперёд)] по осям."""
    return crystal_sh([(c[k] - half[k][0], c[k] + half[k][1]) for k in range(4)], r)
def observer(rng, r, half=1.0, spread=1e4):
    """наблюдатель — ближайшее событие к случайной точке мира: (событие, его тень) или None, если в кубе 2·half событий нет."""
    c = rng.uniform(-spread, spread, 4); P, Q = crystal_sh([(c[k] - half, c[k] + half) for k in range(4)], r)
    if not len(P): return None
    i = np.argmin(((P - c) ** 2).sum(1)); return P[i], Q[i]
def diamond(po, T, eta, r):
    """причинный ромб наблюдателя po назад на T (быстрота η): (события P, тени Q, маска «внутри ромба», разности d = P − po)."""
    dt, dx = T * math.cosh(eta), T * math.sinh(eta); hw = T / 2 * math.exp(eta) + 0.5
    P, Q = crystal_sh([(po[0] - dt - 0.2, po[0] + 0.2), (po[1] - dx - hw, po[1] + hw), (po[2] - T / 2 - 0.5, po[2] + T / 2 + 0.5), (po[3] - T / 2 - 0.5, po[3] + T / 2 + 0.5)], r)
    d = P - po; return P, Q, inside(d, dt, dx), d
def inside(d, dt, dx):
    """d в прошлом конусе наблюдателя и в будущем конусе точки (−dt, −dx, 0, 0)."""
    e = d + np.array([dt, dx, 0, 0])
    return (d[:, 0] < 0) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 1e-12) & (e[:, 0] > 0) & (e[:, 0] ** 2 - (e[:, 1:] ** 2).sum(1) > 1e-12)
def count_jitter(T, eta, rho=1.0, nobs=100, seed=1):
    """наблюдатель в начале координат не знает своей тени ⇒ случайный сдвиг центра окна (равномерно в шаре r) ⇔ перенос по всему кристаллу; (среднее N, σ)."""
    r = r_for_density(rho, 4); dt, dx = T * math.cosh(eta), T * math.sinh(eta); rng = np.random.default_rng(seed); Ns = []
    lo = np.array([-dt, -dx, 0, 0]); hw = T / 2 * math.exp(eta) + 0.5
    box = [(-dt - 0.2, 0.2), (-dx - hw, hw), (-T / 2 - 0.5, T / 2 + 0.5), (-T / 2 - 0.5, T / 2 + 0.5)]
    for _ in range(nobs):
        while True:
            sh = rng.uniform(-r, r, 4)
            if (sh ** 2).sum() < r * r: break
        X = crystal(box, r, shift=list(sh)); Ns.append(inside(X, dt, dx).sum())
    Ns = np.array(Ns, float); return Ns.mean(), Ns.std()

def a4():
    from goldlab.instruments.unit import unit
    return unit()['a']
def alpha(nu, a=None): return 0.5 / (a4() if a is None else a) ** 2 / math.sqrt(nu)      # α = ½(ℓ_P/ā₄)²/√ν
def nu_window(lo=0.02, hi=0.04, a=None):
    a = a4() if a is None else a; return (0.5 / a ** 2 / hi) ** 2, (0.5 / a ** 2 / lo) ** 2


def _observer_2d(rng, r, spread=1000.0):
    c = rng.uniform(-spread, spread, 2); P, Q = crystal_sh([(c[0] - 1, c[0] + 1), (c[1] - 1, c[1] + 1)], r)
    if not len(P): return None
    i = np.argmin(((P - c) ** 2).sum(1)); return P[i], Q[i]


def _diamond_2d(po, T, eta, r):
    dt, dx = T * math.cosh(eta), T * math.sinh(eta); hw = T / 2 * math.exp(eta) + 0.5
    P, Q = crystal_sh([(po[0] - dt - 0.2, po[0] + 0.2), (po[1] - dx - hw, po[1] + hw)], r)
    d = P - po; e = d + np.array([dt, dx])
    mask = (d[:, 0] < 0) & (d[:, 0] ** 2 - d[:, 1] ** 2 > 1e-12) & (e[:, 0] > 0) & (e[:, 0] ** 2 - e[:, 1] ** 2 > 1e-12)
    return Q, mask


def sign_jitter(T, eta=0.8, rho=1.0, nworlds=200, nseed=60, seed=20261118, k=16, eps=0.02, dim=2):
    """Дисперсия знака-кошки по зёрнам при фиксированном ромбе, затем по местам.
    dim=2 — проверенная геометрия ТЗ; dim=4 — экспериментальный режим, спаривание осей не проверено."""
    from goldlab.world.sign import signs, action_sum
    r = r_for_density(rho, dim); rng = np.random.default_rng(seed); masks = []
    for _ in range(nworlds):
        if dim == 2:
            ob = _observer_2d(rng, r)
            if ob is None: continue
            Q, inside_mask = _diamond_2d(ob[0], T, eta, r)
        else:
            ob = observer(rng, r, spread=1000.0)
            if ob is None: continue
            _, Q, inside_mask, _ = diamond(ob[0], T, eta, r)
        if inside_mask.sum() > 1: masks.append((inside_mask, Q))
    S = [[] for _ in masks]; Ns = [int(mask.sum()) for mask, _ in masks]
    for j in range(nseed):
        for k_, (mask, Q) in enumerate(masks):
            sg = signs(Q, r, seed + 1 + j * len(masks) + k_, k=k, eps=eps)
            S[k_].append(action_sum(sg, mask))
    nu = [np.var(s, ddof=1) / n for s, n in zip(S, Ns)]; sig = [np.std(s, ddof=1) / math.sqrt(n) for s, n in zip(S, Ns)]
    return dict(N=float(np.mean(Ns)), nu=float(np.mean(nu)), sigma=float(np.mean(sig)), observations=sum(map(len, S)),
                seed=seed, worlds=len(masks), assignments=nseed, eta=eta, rho=rho, k=k, eps=eps, dim=dim)
