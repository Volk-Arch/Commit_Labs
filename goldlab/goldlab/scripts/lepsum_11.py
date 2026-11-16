"""СДВИГ ЛЕПТОНОВ В СУММЕ ПО ЦЕПОЧКАМ (журнал track31-doc §556, §564). Поворот массы — три элементарных бивектора, по одному на цветовую плоскость (§551); каждый — своя вставка в пропагатор
x → y₁ → y₂ → y₃ → z, и место каждой вставки суммируется по всем событиям мира (вес K = ½J₀(mτ) на сравнимой паре — тот же пропагатор, что у частицы). Решение «плоскость пуста» —
тень события в круге r/τ (§458). λ = вес троек в паре {000, 111} / вес троек в паре {100, 011}. Независимые плоскости дают (p³ + q³)/(pq) → 2/τ.
Контроль: те же три решения на событиях ОДНОЙ цепочки (самая длинная цепочка ромба) через Δ шагов — квазикристалл упорядочен целиком, связь не затухает.
Запуск: python lepsum_11.py."""
import os, sys, math, bisect
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from scipy.special import j0
from goldlab.world.core import crystal, r_for_density
TAU = (1 + 5 ** .5) / 2

def world(h, rho=1.0):
    r = r_for_density(rho, 2); X, S = crystal([(-h, h)] * 2, r, shadow=True); k = np.abs(X[:, 0]) + np.abs(X[:, 1]) < h
    return X[k], np.hypot(S[k, 0], S[k, 1]) < r / TAU

def lam(e):
    f = ~e; k = f.sum(1); l = ((k == 0) | (k == 3)); q = (f[:, 0] & ~f[:, 1] & ~f[:, 2]) | (~f[:, 0] & f[:, 1] & f[:, 2]); return l, q

def independent(pe): return (pe ** 3 + (1 - pe) ** 3) / (pe * (1 - pe))

def chain_sum(h=60.0, m=0.0, batches=40, per=200000, seed=1):
    """три вставки в пропагатор, места — по всему миру: (λ, ошибка складным ножом, λ независимых при доле пустых этого мира)."""
    X, emp = world(h); n = len(X); xs, zs = np.array([-h, 0.0]), np.array([h, 0.0]); rng = np.random.default_rng(seed)
    def K(a, b):
        d = b - a; t2 = d[..., 0] ** 2 - d[..., 1] ** 2; ok = (d[..., 0] > 0) & (t2 > 0); return np.where(ok, 0.5 * j0(m * np.sqrt(np.maximum(t2, 0))), 0.0)
    B = []
    for _ in range(batches):
        I = rng.integers(0, n, (per, 3)); I = np.take_along_axis(I, np.argsort(X[I][:, :, 0], axis=1), 1); Y = X[I]
        w = K(xs, Y[:, 0]) * K(Y[:, 0], Y[:, 1]) * K(Y[:, 1], Y[:, 2]) * K(Y[:, 2], zs); l, q = lam(emp[I]); B.append(((w * l).sum(), (w * q).sum()))
    B = np.array(B); L = B[:, 0].sum() / B[:, 1].sum(); jk = [(B[:, 0].sum() - B[i, 0]) / (B[:, 1].sum() - B[i, 1]) for i in range(len(B))]
    return L, math.sqrt((len(B) - 1) * np.var(jk)), independent(emp.mean())

def one_chain(h=1500.0, Ds=(1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233)):
    """те же три решения на событиях одной (самой длинной) цепочки через Δ шагов: [(Δ, λ)]."""
    X, emp = world(h); u = X[:, 0] + X[:, 1]; v = X[:, 0] - X[:, 1]; o = np.lexsort((-v, u)); tails, tidx = [], []; prev = np.full(len(o), -1)
    for i, y in enumerate(v[o].tolist()):
        k = bisect.bisect_left(tails, y)
        if k > 0: prev[i] = tidx[k - 1]
        if k == len(tails): tails.append(y); tidx.append(i)
        else: tails[k] = y; tidx[k] = i
    ch = []; i = tidx[-1]
    while i >= 0: ch.append(o[i]); i = prev[i]
    e = emp[np.array(ch[::-1])]; out = []
    for D in Ds:
        j = np.arange(len(e) - 2 * D); l, q = lam(np.stack([e[j], e[j + D], e[j + 2 * D]], 1)); out.append((D, l.mean() / q.mean()))
    return out

if __name__ == '__main__':
    for m in (0.0, 0.05):
        L, dL, ind = chain_sum(m=m); print('сумма по цепочкам, m = %.2f: λ = %.4f ± %.4f (независимые %.4f; 2/τ = %.4f)' % (m, L, dL, ind, 2 / TAU), flush=True)
    print('одна цепочка:', ' '.join('Δ=%d: %.2f' % x for x in one_chain()))
