"""МИР ПОТОКОМ — мир не хранится. Кристалл — формула (world.core.crystal): любой кусок строится по запросу; порядок плоского мира — конус по координатам
(i ≺ j ⟺ t_j − t_i > |x_j − x_i|), поэтому матрица порядка (n² бит) не нужна: «раньше/позже», число событий в интервале и самая длинная цепочка считаются на лету,
по кускам, с памятью O(n). Так держали 2·10⁶ событий в 0.04 ГБ ещё в архиве (bigworld/streaming); здесь — то же в ядре.
Мир с массой (world.bent) свой порядок хранит: там «раньше» — путь по изогнутому срезу, а не прямая.
  diamond(H, dim, rho, shift) — события ромба |t| + |x| < H (по времени);
  prec(A, B) — A ≺ B для двух наборов координат (по кускам);
  count_between(X, S, A) — для пар (s ∈ S, a ∈ A), s ≺ a: число событий X строго между ними, без матрицы
     (фильтр: для любого единичного n̂ событие интервала лежит в полосе t − n̂·x ∈ (w_s, w_a); n̂ берётся вдоль пары — полоса тонкая);
  count_many(X, S, A) — то же для многих пар сразу: N = C(S, E)·C(E, A) по кускам мира E (отбор E по t ± |x|; видеокарта — если есть cupy); в сотни раз быстрее (расчётная сессия, `gwzonefast_31`);
  tau_hat(N, rho, dim, a) — интервал из числа событий (3+1: τ̂ = (24(N + a)/(πρ))^{1/4}; 1+1: τ̂ = (2(N + a)/ρ)^{1/2}; a = ½ канон, 0 — без поправки);
  longest(X) — самая длинная цепочка (1+1 — возрастающая подпоследовательность по световым координатам, O(n log n); иначе — ДП по кускам)."""
import math, bisect
import numpy as np
from goldlab.world.core import crystal, r_for_density

def diamond(H, dim=4, rho=1.0, shift=None):
    """события ромба полувысоты H, отсортированные по времени: (X, ρ фактическая)."""
    X = crystal([(-H, H)] * dim, r_for_density(rho, dim), shift=shift); X = X[np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) < H]
    X = np.ascontiguousarray(X[np.argsort(X[:, 0], kind='stable')]); vol = (2 * H * H if dim == 2 else math.pi * (2 * H) ** 4 / 24)
    return X, len(X) / vol

def prec(A, B, chunk=2000):
    """A ≺ B (bool, |A| × |B|) по кускам A."""
    A = np.atleast_2d(A); B = np.atleast_2d(B); out = np.zeros((len(A), len(B)), bool)
    for a in range(0, len(A), chunk):
        d = B[None, :, :] - A[a:a + chunk, None, :]; out[a:a + chunk] = (d[..., 0] > 0) & (d[..., 0] ** 2 > (d[..., 1:] ** 2).sum(-1))
    return out

def count_between(X, S, A, w_sort=None):
    """N[i, j] = #{e ∈ X : S_i ≺ e ≺ A_j} (−1, если S_i не раньше A_j). Для каждого A_j — одна сортировка X по w = t − n̂·x (n̂ — от середины S к A_j),
    для каждой пары — полоса по w и точная проверка на конусах. Память O(|X|)."""
    S = np.atleast_2d(S); A = np.atleast_2d(A); N = -np.ones((len(S), len(A)), int); c = S[:, 1:].mean(0)
    for j, a in enumerate(A):
        n = a[1:] - c; nn = np.linalg.norm(n); n = n / nn if nn > 1e-12 else np.eye(len(n))[0]
        w = X[:, 0] - X[:, 1:] @ n; o = np.argsort(w, kind='stable'); ws = w[o]; wa = a[0] - a[1:] @ n
        for i, s in enumerate(S):
            d = a - s
            if not (d[0] > 0 and d[0] ** 2 > (d[1:] ** 2).sum()): continue
            lo, hi = np.searchsorted(ws, [s[0] - s[1:] @ n + 1e-12, wa - 1e-12]); E = X[o[lo:hi]]
            if len(E) == 0: N[i, j] = 0; continue
            d1 = E - s; d2 = a - E
            N[i, j] = int(((d1[:, 0] > 0) & (d1[:, 0] ** 2 > (d1[:, 1:] ** 2).sum(1)) & (d2[:, 0] > 0) & (d2[:, 0] ** 2 > (d2[:, 1:] ** 2).sum(1))).sum())
    return N

def count_many(X, S, A, step=None):
    """N[i, j] = #{e ∈ X : S_i ≺ e ≺ A_j} для всех пар сразу (0, если S_i не раньше A_j): произведение матриц «раньше» по кускам мира; берутся только события, которые вообще
    могут лежать между S и A (отбор по t − |x| и t + |x|). Кусок — не больше 2²² событий (сумма во float32 точная)."""
    try:
        import cupy as xp; asnp = xp.asnumpy
    except Exception:
        xp = np; asnp = np.asarray
    S = np.atleast_2d(S); A = np.atleast_2d(A); r = np.linalg.norm(X[:, 1:], axis=1); u = X[:, 0] - r; v = X[:, 0] + r
    rS = np.linalg.norm(S[:, 1:], axis=1); rA = np.linalg.norm(A[:, 1:], axis=1)
    E = X[(u > (S[:, 0] - rS).min() - 1e-9) & (v > (S[:, 0] + rS).min() - 1e-9) & (u < (A[:, 0] - rA).max() + 1e-9) & (v < (A[:, 0] + rA).max() + 1e-9)]
    def before(P, Q):
        d = Q[None, :, :] - P[:, None, :]; return (d[..., 0] > 0) & (d[..., 0] ** 2 > (d[..., 1:] ** 2).sum(-1))
    Sg, Ag = xp.asarray(S), xp.asarray(A); N = xp.zeros((len(S), len(A)), dtype=xp.int64); step = step or max(1000, min(1 << 22, int(3e7 // max(len(S), len(A), 1))))
    for i in range(0, len(E), step):
        e = xp.asarray(E[i:i + step]); N += xp.rint(before(Sg, e).astype(xp.float32) @ before(e, Ag).astype(xp.float32)).astype(xp.int64)
    return asnp(N)

def tau_hat(N, rho, dim=4, a=0.5):
    """интервал из числа событий между концами (объём ромба — по счёту): τ̂ = (24(N+a)/(πρ))^{1/4} (3+1) или √(2(N+a)/ρ) (1+1).
    Единый читатель ρ-формы. a — названная поправка счёта (§523): ½ — канон (пары с малым N), 0 — без поправки (часы clock_at, frw31, chainrate).
    Ромб-форма (интервал из высоты и счёта ромба, 2h·((N+a)/n)^{1/d}) — world.propagator.tau_hat: иное чтение, не дубль."""
    N = np.asarray(N, float)
    return (24 * (N + a) / (math.pi * rho)) ** 0.25 if dim == 4 else np.sqrt(2 * (N + a) / rho)

def longest(X):
    """самая длинная цепочка (индексы по порядку). 1+1 — по световым координатам за O(n log n); 3+1 — ДП (события по времени), O(n²) по кускам."""
    X = np.atleast_2d(X); n = len(X)
    if X.shape[1] == 2:
        u = X[:, 0] + X[:, 1]; v = X[:, 0] - X[:, 1]; o = np.lexsort((-v, u)); tails, tid = [], []; prev = np.full(n, -1)
        for i, y in enumerate(v[o].tolist()):
            k = bisect.bisect_left(tails, y)
            if k > 0: prev[i] = tid[k - 1]
            if k == len(tails): tails.append(y); tid.append(i)
            else: tails[k] = y; tid[k] = i
        ch = []; i = tid[-1] if tid else -1
        while i >= 0: ch.append(o[i]); i = prev[i]
        return np.array(ch[::-1], int)
    o = np.argsort(X[:, 0], kind='stable'); Y = X[o]; L = np.ones(n, int); P = -np.ones(n, int)
    for j in range(n):
        d = Y[j] - Y[:j]; pa = np.nonzero((d[:, 0] > 0) & (d[:, 0] ** 2 > (d[:, 1:] ** 2).sum(1)))[0]
        if len(pa): k = pa[np.argmax(L[pa])]; L[j] = L[k] + 1; P[j] = k
    j = int(np.argmax(L)) if n else -1; ch = []
    while j >= 0: ch.append(o[j]); j = P[j]
    return np.array(ch[::-1], int)
