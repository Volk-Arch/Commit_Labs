"""Д2а: действие ядра золотого дефекта (1+1) — дефект Вольтерры с бустом ch η = τ, порядок на нём и действие из порядка (журнал `track31-doc` §124).
Дефект: из правого клина вырезан клин быстроты W = {x > 0, 0 < t < x·th η₀}, края склеены бустом B (B — точная симметрия кристалла ⇒ шов локально не виден). Порядок в склеенном
пространстве: p ≺ q, если есть причинная кривая — либо прямо (не пересекая шов, или обходя вершину слева, когда вершина внутри ромба (p, q)), либо через шов: p ≺ B⁻¹q с пересечением луча
{t = 0, x > 0}. Проверяем: (1) транзитивность; (2) сколько связей у событий меняет дефект в зависимости от расстояния до вершины (локально ли ядро); (3) действие из порядка
S = Σ_x ℓ²B·1(x) — изменение около вершины против континуума −½∫R = ∓η₀ (наклон по знаку дефекта), веса посева на посеве (контроль) и веса кристалла на кристалле."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.core import crystal, r_for_density
from bd2_31 import measure, weights
TAU = (1 + 5 ** 0.5) / 2; SQ = math.sqrt(TAU); TH = 1 / SQ; ETA0 = math.acosh(TAU)
B = np.array([[TAU, SQ], [SQ, TAU]]); Binv = np.array([[TAU, -SQ], [-SQ, TAU]])

def events(kind, rho, L, seed, k):
    """k золотых бустов дефицита: из правого клина вырезан клин {x > 0, 0 < t < x·th(kη₀)}, края склеены B^k; k = 0 — плоский мир."""
    rs = np.random.default_rng(seed)
    if kind == 'crystal':
        r = r_for_density(rho, 2); X = crystal([(-L, L), (-L, L)], r)
    else:
        n = rs.poisson(rho * 4 * L * L); X = rs.uniform(-L, L, (n, 2))
    X = X[np.abs(X[:, 0]) + np.abs(X[:, 1]) <= L]
    if k > 0:
        th = math.tanh(k * ETA0); X = X[~((X[:, 1] > 0) & (X[:, 0] > 0) & (X[:, 0] < X[:, 1] * th))]
        X = X[~((X[:, 1] > 0) & (np.abs(X[:, 0] - X[:, 1] * th) < 1e-9))]                  # верхний край — те же события, что нижний (y ~ B^k y): дубли убираем
    return X[np.argsort(X[:, 0], kind='stable')]

def relation(X, k):
    t, x = X[:, 0].copy(), X[:, 1]
    if k > 0: t[(np.abs(t) < 1e-12) & (x > 0)] = -1e-9                                     # события на шве — снизу от него
    def prec(ta, xa, tb, xb):
        return (tb - ta) > np.abs(xb - xa) + 1e-12
    T1, X1 = t[:, None], x[:, None]; tq, xq = t[None, :], x[None, :]
    if k == 0:
        return prec(T1, X1, tq, xq)
    def crosses(ta, xa, tb, xb):                                              # отрезок пересекает луч {t = 0, x > 0} снизу вверх
        with np.errstate(divide='ignore', invalid='ignore'):
            s = (0 - ta) / (tb - ta); xc = xa + (xb - xa) * s
        return (ta < 0) & (tb > 0) & (xc > 0)
    def origin_in(ta, xa, tb, xb):
        return (-ta > np.abs(xa)) & (tb > np.abs(xb))
    Bk = np.linalg.matrix_power(Binv, k)
    D = prec(T1, X1, tq, xq) & (~crosses(T1, X1, tq, xq) | origin_in(T1, X1, tq, xq))
    t2 = Bk[0, 0] * t + Bk[0, 1] * x; x2 = Bk[1, 0] * t + Bk[1, 1] * x; t2, x2 = t2[None, :], x2[None, :]
    G = prec(T1, X1, t2, x2) & (crosses(T1, X1, t2, x2) | origin_in(T1, X1, t2, x2))
    return D | G

def bd_profile(X, R, rho, c, a, norm):
    Rf = R.astype(np.float32); N = (Rf @ Rf)                                 # N[y, x] — событий между
    n = len(X); B1 = np.zeros(n)
    for j in range(n):
        ys = np.nonzero(R[:, j])[0]
        if len(ys):
            k = N[ys, j].astype(int); s = 0.0
            for kk, ck in enumerate(c): s += ck * np.count_nonzero(k == kk)
            B1[j] = norm * (a + s)
        else:
            B1[j] = norm * a
    return B1 / rho                                                           # ℓ²B·1

def links(R):
    Rf = R.astype(np.float32); N = Rf @ Rf; return R & (N < 0.5)

if __name__ == '__main__':
    T0 = time.time(); rho = float(os.environ.get('RHO', '4')); L = float(os.environ.get('L', '14')); nseed = int(os.environ.get('NS', '6')); Rc = float(os.environ.get('RC', '5'))
    # веса кристалла при этой плотности (как bd2_31)
    V, K, NA, H = measure('crystal', rho, 20.0 if rho >= 4 else 30.0, 3); cC, aC, l2C, _ = weights(V, K, NA, H); normC = 2 * rho / l2C
    print('Д2а-0. веса кристалла при ρ = %g: (1, %.3f, %.3f), местный %.3f, нормировка %.2f (у посева 4ρ = %.0f)   %.0f с' % (rho, cC[1], cC[2], aC, normC, 4 * rho, time.time() - T0), flush=True)
    for kind, (c, a, norm) in (('poisson', ([1., -2., 1.], -0.5, 4 * rho)), ('crystal', (cC, aC, normC))):
        seeds = range(nseed) if kind == 'poisson' else [0]
        res = {}
        for sign in (0, 1, 2):
            tot = []; chg = None
            for s in seeds:
                X = events(kind, rho, L, 100 + s, sign); R = relation(X, sign)
                if s == seeds[0] and sign != 0:
                    Rf = R.astype(np.int32); trans = int(((Rf @ Rf > 0) & ~R).sum())
                else:
                    trans = None
                B1 = bd_profile(X, R, rho, c, a, norm); rad = np.hypot(X[:, 0], X[:, 1])
                tot.append([B1[rad < rr].sum() for rr in (Rc / 2, Rc, 1.5 * Rc)])
                if kind == 'crystal' and sign != 0:
                    Xf = events(kind, rho, L, 100 + s, 0); Rflat = relation(Xf, 0); Lf = links(Rflat); Ld = links(R)
                    key = {tuple(np.round(p, 9)): i for i, p in enumerate(Xf)}; idx = np.array([key.get(tuple(np.round(p, 9)), -1) for p in X])
                    ok = idx >= 0; diff = np.zeros(len(X))
                    for j in np.nonzero(ok)[0]:
                        lp = set(idx[np.nonzero(Ld[:, j])[0]]); lf = set(np.nonzero(Lf[:, idx[j]])[0]); diff[j] = len(lp ^ lf)
                    bins = [0, 1, 2, 4, 6, 8, 10]; chg = []
                    for lo, hi in zip(bins[:-1], bins[1:]):
                        m = ok & (rad >= lo) & (rad < hi) & (np.abs(X[:, 0]) + np.abs(X[:, 1]) < L - 3)
                        chg.append('%g–%g: %.2f' % (lo, hi, diff[m].mean() if m.any() else np.nan))
            tot = np.array(tot); res[sign] = tot
            print('Д2а. %s, %s: событий %d%s; Σ ℓ²B·1 в кругах радиуса %.1f/%.1f/%.1f: %s%s   %.0f с'
                  % ('посев' if kind == 'poisson' else 'кристалл', {0: 'плоский', 1: 'дефицит η₀', 2: 'дефицит 2η₀'}[sign], len(X),
                     '' if trans is None else ', нарушений транзитивности %d' % trans, Rc / 2, Rc, 1.5 * Rc,
                     ' / '.join('%.2f ± %.2f' % (m, sd) for m, sd in zip(tot.mean(0), tot.std(0) / math.sqrt(len(tot)))),
                     '' if chg is None else '; изменённых связей на событие по радиусу: ' + ', '.join(chg), time.time() - T0), flush=True)
        d1 = res[1].mean(0) - res[0].mean(0); d2 = res[2].mean(0) - res[0].mean(0)
        print('Д2а-итог %s: ΔS(η₀) = %s; ΔS(2η₀) = %s; ΔS(2η₀)/ΔS(η₀) = %s (линейный отклик — 2); континуум: |ΔS| = η₀ = %.3f на дефект'
              % (kind, ' / '.join('%+.2f' % v for v in d1), ' / '.join('%+.2f' % v for v in d2), ' / '.join('%.2f' % (v2 / v1 if abs(v1) > 1e-9 else np.nan) for v1, v2 in zip(d1, d2)), ETA0), flush=True)
