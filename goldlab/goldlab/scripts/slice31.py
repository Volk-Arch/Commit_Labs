"""Трек 3+1, шаг 2б.2–3: срез и координаты на срезе из порядка — тем же кодом, что в 1+1 (журнал `track31-doc` §4). Без формул 3+1:
  • размерность d̂ — доля сравнимых пар (same31.mm_dim);
  • время события — тождество ромбового мира в любой размерности: прошлое P и будущее F события, считанные ОТНОСИТЕЛЬНО МИРА,
    τ_b = 2h(P/n)^{1/d̂}, τ_t = 2h(F/n)^{1/d̂}, t̂ = (τ_b² − τ_t²)/(4h) (τ_b² = (t + h)² − r², τ_t² = (h − t)² − r²);
  • срез — максимальная антицепь, набранная по |t̂| (как slice_order 1+1);
  • проверки (вместо «между», которое есть только на линии): «без дыр» — каждое событие у среза сравнимо хотя бы с одним событием среза (это и есть
    максимальность = срез Коши), «тонкий» — разброс настоящего t на срезе в зёрнах, «ровный» — плотность событий среза по объёму;
  • координаты x̂ на срезе: шкалирование по сравнимым парам с τ̂² = (2h)²((N + ½)/n)^{2/d̂} (интервал счётом относительно мира) + SMACOF,
    размерность вложения — round(d̂) − 1; расстояния между событиями среза — x̂ (далеко) и симметрическая разность прошлых/будущих (коротко)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from goldlab import worlds as Wd
import same31 as S

def counts_time(C, h, d, a=0.5):
    n = len(C); P = C.sum(0).astype(float); F = C.sum(1).astype(float)
    tb2 = (2 * h) ** 2 * ((P + a) / n) ** (2 / d); tt2 = (2 * h) ** 2 * ((F + a) / n) ** (2 / d)
    th = (tb2 - tt2) / (4 * h); rh = np.sqrt(np.maximum((th + h) ** 2 - tb2, 0)); return th, rh

def antichain(C, th, tcut):
    rel = C | C.T; order = np.argsort(np.abs(th)); chosen = []; blocked = np.zeros(len(th), bool)
    for i in order:
        if abs(th[i]) > tcut: break
        if not blocked[i]: chosen.append(i); blocked |= rel[i]; blocked[i] = True
    return np.array(chosen)

def embed(C, th, rh, h, d, dim, iters=200, a=0.5, w_far=0.0, sel=None):
    """x̂: классическое шкалирование (несравнимые — грубо r̂_i² + r̂_j²) + SMACOF по сравнимым парам с N ≥ 1, τ̂ — счётом относительно мира.
    sel — подмножество событий (слой у среза), N считается по всему миру."""
    nw = len(C); Cf = C.astype(np.float32)
    if sel is not None:
        N = Cf[sel] @ Cf[:, sel]; C = C[np.ix_(sel, sel)]; th = th[sel]; rh = rh[sel]
    else: N = Cf @ Cf
    del Cf; n = len(C); rel = C | C.T; Nn = np.where(C, N, N.T); known = rel & (Nn >= 1)
    tau2 = (2 * h) ** 2 * ((Nn + a) / nw) ** (2 / d); dt2 = (th[None, :] - th[:, None]) ** 2
    d2 = np.where(known, np.maximum(dt2 - tau2, 0), rh[:, None] ** 2 + rh[None, :] ** 2); np.fill_diagonal(d2, 0); del N, Nn, tau2, dt2
    J = np.eye(n) - 1.0 / n; Bm = -0.5 * J @ d2 @ J; del J
    from scipy.sparse.linalg import eigsh
    w, V = eigsh(Bm, k=dim, which='LA'); Y = V * np.sqrt(np.maximum(w, 0)); del Bm
    dd = np.sqrt(d2); Wt = known.astype(float) + w_far * (~known); np.fill_diagonal(Wt, 0); del d2
    for it in range(iters):
        diff = Y[:, None, :] - Y[None, :, :]; nr = np.linalg.norm(diff, axis=-1) + 1e-9
        Y = ((Wt[:, :, None] * (Y[None, :, :] + dd[:, :, None] * diff / nr[:, :, None])).sum(1)) / np.maximum(Wt.sum(1), 1)[:, None]
    return Y

def symdiff(C, A):
    """|J⁻(a) △ J⁻(b)| + |J⁺(a) △ J⁺(b)| для событий среза A, нормированное суммой объёмов (как diag31)."""
    Pm = C[:, A].T.astype(np.float32); Fp = C[A, :].astype(np.float32)
    pa = Pm.sum(1); fa = Fp.sum(1); dm = pa[:, None] + pa[None, :] - 2 * Pm @ Pm.T; dp = fa[:, None] + fa[None, :] - 2 * Fp @ Fp.T
    return (dm + dp) / (pa[:, None] + pa[None, :] + fa[:, None] + fa[None, :])

def align(Y, Xs):
    A = Y - Y.mean(0); B = Xs - Xs.mean(0); U, _, Vt = np.linalg.svd(A.T @ B); return A @ (U @ Vt) + Xs.mean(0)

def build(rho, h, tcut=None, shift=None, emb=True):
    X = Wd.gold31(rho, 'diamond', H=2 * h, shift=shift).X; X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X)
    C = S.order_matrix(X); d, _ = S.mm_dim(C); g = rho ** -0.25; tcut = tcut or 1.5 * g
    th, rh = counts_time(C, h, d); A = antichain(C, th, tcut)
    info = {'n': n, 'd': d, 'grain': g}
    Y = embed(C, th, rh, h, d, int(round(d)) - 1) if emb else None
    return X, C, d, th, rh, A, Y, info

if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '2')); h = float(os.environ.get('HH', '6')); T0 = time.time()
    X, C, d, th, rh, A, Y, I = build(rho, h); n = len(X); g = I['grain']; t = X[:, 0]; r = np.linalg.norm(X[:, 1:], axis=1)
    print('мир 3+1 ρ = %g, h = %g: %d событий; d̂ = %.3f; зерно %.3f; время из счёта: ошибка t̂ (внутри, |t| + r < h − 1.5) %.3f   %.0f с'
          % (rho, h, n, d, g, np.abs(th - t)[np.abs(t) + r < h - 1.5].mean(), time.time() - T0), flush=True)
    # срез: внутренняя часть (r < h − 2) — края ромба срезу не принадлежат
    Rin = h - 2.0; Ai = A[r[A] < Rin]; tA = t[Ai]
    near = np.nonzero((np.abs(t) < 1.0 * g) & (r < Rin - g))[0]; rel = C | C.T; hit = rel[np.ix_(near, A)].any(1) | np.isin(near, A)
    vol = 4 * math.pi * Rin ** 3 / 3; nnd = []
    Xa = X[Ai, 1:]; Dt = np.linalg.norm(Xa[:, None] - Xa[None], axis=-1); np.fill_diagonal(Dt, np.inf); nnd = Dt.min(1)
    shells = [((r[Ai] >= lo) & (r[Ai] < lo + 1)).sum() / (4 * math.pi / 3 * ((lo + 1) ** 3 - lo ** 3)) for lo in range(0, int(Rin))]
    print('срез (максимальная антицепь по |t̂| < %.2f): %d событий, внутри r < %.1f — %d (плотность %.3f на ед. объёма; по оболочкам r: %s)'
          % (1.5 * g, len(A), Rin, len(Ai), len(Ai) / vol, ' '.join('%.2f' % v for v in shells)), flush=True)
    print('   тонкий: разброс настоящего t на срезе %.3f (= %.2f зерна), |t| макс %.2f; без дыр: события у среза (|t| < зерна) сравнимы со срезом — %.4f (%d из %d);'
          ' ближайший сосед на срезе %.3f ± %.3f (мин %.3f)' % (tA.std(), tA.std() / g, np.abs(tA).max(), hit.mean(), hit.sum(), len(hit), nnd.mean(), nnd.std(), nnd.min()), flush=True)
    # координаты на срезе
    Ya = align(Y[Ai], X[Ai, 1:]); e = np.linalg.norm(Ya - X[Ai, 1:], axis=1)
    Dh = np.linalg.norm(Y[Ai][:, None] - Y[Ai][None], axis=-1); iu = np.triu_indices(len(Ai), 1); dtru = Dt[iu]; dh = Dh[iu]
    k = np.polyfit(dtru, dh, 1)
    print('   координаты x̂ на срезе: ошибка положения %.3f (%.2f зерна; центр r < 2: %.3f); расстояния σ̂ = %.3f·σ %+.3f, разброс после линейной поправки %.3f (%.2f зерна)   %.0f с'
          % (e.mean(), e.mean() / g, e[r[Ai] < 2].mean(), k[0], k[1], np.std(dh - np.polyval(k, dtru)) / k[0], np.std(dh - np.polyval(k, dtru)) / k[0] / g, time.time() - T0), flush=True)
    sd = symdiff(C, Ai)[iu]
    for lo, hi in [(0, 1.5), (1.5, 3), (3, 6), (6, 12)]:
        s_ = (dtru >= lo) & (dtru < hi)
        if s_.sum() < 20: continue
        k1 = np.polyfit(dtru[s_], dh[s_], 1); k2 = np.polyfit(dtru[s_], sd[s_], 1)
        print('      σ ∈ [%g, %g): пар %d; разброс x̂ %.3f; разброс △ %.3f (в единицах σ)' % (lo, hi, s_.sum(), np.std(dh[s_] - np.polyval(k1, dtru[s_])) / k1[0], np.std(sd[s_] - np.polyval(k2, dtru[s_])) / abs(k2[0])), flush=True)
