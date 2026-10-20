"""Трек 3+1, шаг 1 (разведка): насколько точно порядок даёт интервал и координаты в 3+1 (журнал `track31-doc` §1).
Мир — золотой кристалл 3+1 в ромбе |t| + |x| ≤ h. Только счёты:
  • сравнимые x ≺ y: N = |{z : x ≺ z ≺ y}| = ρ·πτ⁴/24 → τ̂ = (24(N + a)/(πρ))^{1/4};
  • время и радиус события: прошлое события в ромбе — это интервал от нижней вершины до него: P = ρπτ_b⁴/24, τ_b² = (t + h)² − r²;
    будущее — до верхней: τ_t² = (h − t)² − r²  ⇒  t̂ = (τ_b² − τ_t²)/(4h), r̂² = (t̂ + h)² − τ_b²  (тождество объёмов ромбового мира, как в 1+1);
Сверка с настоящими координатами. Главное — почти световые пары: малое τ при большом Δt (в 3+1 вакуум у конуса ~1/s², они весят больше всего)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from goldlab import worlds as Wd

def world(rho, h):
    w = Wd.gold31(rho, 'diamond', H=2 * h); X = w.X; X = X[np.argsort(X[:, 0], kind='stable')]
    dt = X[None, :, 0] - X[:, None, 0]; dx2 = ((X[None, :, 1:] - X[:, None, 1:]) ** 2).sum(-1); s2 = dt * dt - dx2
    C = (dt > 0) & (s2 > 0); return X, C, s2, dt

if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '2')); h = float(os.environ.get('HH', '6')); a = float(os.environ.get('AOFF', '0.5')); T0 = time.time()
    X, C, s2, dt = world(rho, h); n = len(X); Cf = C.astype(np.float32)
    print('мир 3+1: ρ = %g, ромб h = %g: %d событий (ожидалось ρ·2πh⁴/3 = %.0f); сравнимых пар %d; %.0f с' % (rho, h, n, rho * 2 * math.pi * h ** 4 / 3, C.sum(), time.time() - T0), flush=True)
    N = Cf @ Cf; ii, jj = np.nonzero(C); Nij = N[ii, jj]; tau = np.sqrt(s2[ii, jj]); dtij = dt[ii, jj]
    tau_h = (24 * (Nij + a) / (math.pi * rho)) ** 0.25
    print('τ из счёта интервала (сдвиг a = %g): по настоящему τ' % a)
    for lo, hi in [(0, .5), (.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 6), (6, 9)]:
        s = (tau >= lo) & (tau < hi)
        if s.sum() < 10: continue
        r_ = tau_h[s] / tau[s]; e2 = (tau_h[s] ** 2 - tau[s] ** 2)
        print('   τ ∈ [%.1f, %.1f): пар %7d; τ̂/τ = %.3f ± %.3f; ошибка τ² = %+.3f ± %.3f; доля N = 0: %.2f' % (lo, hi, s.sum(), np.median(r_), r_.std(), e2.mean(), e2.std(), np.mean(Nij[s] == 0)), flush=True)
    # почти световые: малое τ при большом Δt (быстрота η = arccosh(Δt/τ))
    eta = np.arccosh(np.maximum(dtij / np.maximum(tau, 1e-9), 1))
    print('почти световые пары (τ < 1.5): ошибка τ² по быстроте η = arccosh(Δt/τ):')
    for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 5)]:
        s = (tau < 1.5) & (eta >= lo) & (eta < hi)
        if s.sum() < 10: continue
        e2 = tau_h[s] ** 2 - tau[s] ** 2
        print('   η ∈ [%g, %g): пар %7d; ошибка τ² = %+.3f ± %.3f (τ² ср. %.3f); доля N = 0: %.2f' % (lo, hi, s.sum(), e2.mean(), e2.std(), (tau[s] ** 2).mean(), np.mean(Nij[s] == 0)), flush=True)
    # время и радиус события из счёта прошлого / будущего
    P = Cf.sum(0); F = Cf.sum(1); tb2 = np.sqrt(24 * (P + a) / (math.pi * rho)); tt2 = np.sqrt(24 * (F + a) / (math.pi * rho))
    th = (tb2 - tt2) / (4 * h); rh = np.sqrt(np.maximum((th + h) ** 2 - tb2, 0)); t, r = X[:, 0], np.linalg.norm(X[:, 1:], axis=1)
    inner = (np.abs(t) + r < h - 1.5)
    print('время и радиус события из счёта (внутренние, |t| + r < h − 1.5: %d событий): ошибка t̂ %.3f (ср. %+.3f), ошибка r̂ %.3f (ср. %+.3f); у центра (r < 1.5): r̂ − r = %+.3f ± %.3f   %.0f с'
          % (inner.sum(), np.abs(th - t)[inner].mean(), (th - t)[inner].mean(), np.abs(rh - r)[inner].mean(), (rh - r)[inner].mean(),
             (rh - r)[inner & (r < 1.5)].mean(), (rh - r)[inner & (r < 1.5)].std(), time.time() - T0), flush=True)

def embed3(X, C, rho, h, iters=150, a=0.5, seed=0):
    """координаты x̂ (3D) из порядка: t̂ — счёты прошлого/будущего; |Δx|² = Δt̂² − τ̂² у сравнимых пар с N ≥ 1 (τ̂ — счёт интервала);
    начало — классическое шкалирование с грубой заменой для несравнимых (r̂_i² + r̂_j²), затем уточнение по сравнимым парам (SMACOF, Якоби)."""
    n = len(X); Cf = C.astype(np.float32); N = Cf @ Cf; P = Cf.sum(0); F = Cf.sum(1)
    rho_eff = n / (2 * math.pi * h ** 4 / 3)
    tb2 = np.sqrt(24 * (P + a) / (math.pi * rho_eff)); tt2 = np.sqrt(24 * (F + a) / (math.pi * rho_eff))
    th = (tb2 - tt2) / (4 * h); rh = np.sqrt(np.maximum((th + h) ** 2 - tb2, 0))
    rel = C | C.T; Nn = np.where(C, N, N.T); known = rel & (Nn >= 1)
    tau2 = np.sqrt(24 * (Nn + a) / (math.pi * rho_eff)); d2 = np.where(known, np.maximum((th[None, :] - th[:, None]) ** 2 - tau2, 0), rh[:, None] ** 2 + rh[None, :] ** 2)
    np.fill_diagonal(d2, 0); J = np.eye(n) - 1.0 / n; Bm = -0.5 * J @ d2 @ J; w, V = np.linalg.eigh(Bm); Y = V[:, -3:] * np.sqrt(np.maximum(w[-3:], 0))
    d = np.sqrt(d2); Wt = known.astype(float)
    for it in range(iters):
        diff = Y[:, None, :] - Y[None, :, :]; nr = np.linalg.norm(diff, axis=-1) + 1e-9
        Y = ((Wt[:, :, None] * (Y[None, :, :] + d[:, :, None] * diff / nr[:, :, None])).sum(1)) / np.maximum(Wt.sum(1), 1)[:, None]
    return th, rh, Y, rho_eff

def align(Y, Xs):
    """лучший поворот/отражение Y к настоящим Xs (Прокруст) — только для сверки."""
    A = Y - Y.mean(0); B = Xs - Xs.mean(0); U, S, Vt = np.linalg.svd(A.T @ B); R = U @ Vt; return A @ R + Xs.mean(0)
