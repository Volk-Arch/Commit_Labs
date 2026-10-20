"""Трек 3+1, шаг 1, диагностики до динамики (журнал `track31-doc` §2). Три вопроса:
 (а) ошибка координат x̂ — систематика или разрешение: гладкое коллективное искажение (объясняется полиномом от x) или белый шум; зависит ли от r и направления;
 (б) таблица оценщиков по классам пар: глубокие временноподобные (N ≥ 10), почти световые (N ≤ 1), пространственноподобные на срезе;
     оценщики: N = |I|, связь (N = 0), цепочки длины 3 (C³), симметрическая разность прошлых |J⁻(a) △ J⁻(b)| и будущих — корреляция с настоящим τ / σ;
 (в) мера конуса по оболочкам связей: число событий на n-м шаге по связям (кратчайший путь в графе связей вперёд) — растёт ли как n² (3+1) или ~const (1+1)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
import interval31 as I31

def corr(a, b): return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float('nan')

if __name__ == '__main__' and os.environ.get('LIGHT', '0') != '1':
    rho = float(os.environ.get('RHO', '1')); h = float(os.environ.get('HH', '5')); T0 = time.time()
    X, C, s2, dt = I31.world(rho, h); n = len(X); g = rho ** -0.25; Cf = C.astype(np.float32); N = Cf @ Cf
    r = np.linalg.norm(X[:, 1:], axis=1); inner = np.abs(X[:, 0]) + r < h - 1.2 * g
    print('мир 3+1 ρ = %g, h = %g: %d событий, зерно %.2f' % (rho, h, n, g), flush=True)
    # (а)
    th, rh, Y, re = I31.embed3(X, C, rho, h, iters=150, a=0.0); Ya = I31.align(Y, X[:, 1:]); R = Ya - X[:, 1:]
    Z = X[inner]; Rr = R[inner]; xs = Z[:, 1:]; feats = [np.ones(len(xs))] + [xs[:, i] for i in range(3)] + [xs[:, i] * xs[:, j] for i in range(3) for j in range(i, 3)] + [Z[:, 0]]
    A = np.stack(feats, 1); cf, *_ = np.linalg.lstsq(A, Rr, rcond=None); smooth = A @ cf; frac = 1 - ((Rr - smooth) ** 2).sum() / (Rr ** 2).sum()
    D = np.linalg.norm(xs[:, None] - xs[None], axis=-1); near = (D < g) & (D > 0)
    rn = np.sum(Rr[:, None, :] * Rr[None, :, :], -1); cn = rn[near].mean() / (Rr ** 2).sum(1).mean()
    ri = r[inner]; e = np.linalg.norm(Rr, axis=1)
    radial = np.abs((Rr * xs).sum(1) / np.maximum(ri, 1e-9)); tang = np.sqrt(np.maximum(e ** 2 - radial ** 2, 0))
    print('(а) ошибка x̂: средняя %.3f (%.2f зерна); гладкая часть (полином 2-й степени по x и t) объясняет %.0f %% дисперсии; корреляция ошибок соседей (< 1 зерна) %.2f;'
          ' у центра (r < 1.5) %.3f, у края (r > %.1f) %.3f; радиальная/поперечная %.3f / %.3f' % (e.mean(), e.mean() / g, 100 * frac, cn, e[ri < 1.5].mean(), h - 2.5, e[ri > h - 2.5].mean() if (ri > h - 2.5).any() else float('nan'), radial.mean(), tang.mean()), flush=True)
    # (б)
    C3 = (Cf @ Cf) @ Cf
    ii, jj = np.nonzero(C & inner[:, None] & inner[None, :]); Nij = N[ii, jj]; tau = np.sqrt(s2[ii, jj]); c3 = C3[ii, jj]; dtij = dt[ii, jj]
    deep = Nij >= 10; nl = Nij <= 1
    print('(б) временноподобные: глубокие (N ≥ 10, %d пар): корр(τ, N^{1/4}) = %.3f, корр(τ, C3^{1/6}) = %.3f;' % (deep.sum(), corr(tau[deep], Nij[deep] ** 0.25), corr(tau[deep], c3[deep] ** (1 / 6))))
    print('    почти световые (N ≤ 1, %d пар, τ ∈ [%.2f, %.2f]): корр(τ, N) = %.3f, корр(τ, C3) = %.3f, корр(τ, Δt) = %.3f; связей (N = 0) %.0f %%'
          % (nl.sum(), tau[nl].min(), tau[nl].max(), corr(tau[nl], Nij[nl]), corr(tau[nl], c3[nl]), corr(tau[nl], dtij[nl]), 100 * np.mean(Nij[nl] == 0)), flush=True)
    sl = inner & (np.abs(X[:, 0]) < 0.6 * g); sp = ~(C | C.T); np.fill_diagonal(sp, False)
    ia, ib = np.nonzero(np.triu(sp & sl[:, None] & sl[None, :])); sig = np.sqrt(-s2[ia, ib])
    Pm = Cf.T; dm = (C[:, ia] ^ C[:, ib]).sum(0); dp = (C[ia, :] ^ C[ib, :]).sum(1)          # |J⁻(a) △ J⁻(b)|, |J⁺(a) △ J⁺(b)|
    Pa = C[:, ia].sum(0); Pb = C[:, ib].sum(0)
    dnorm = (dm + dp) / (Pa + Pb + C[ia, :].sum(1) + C[ib, :].sum(1))
    xh = np.linalg.norm(Y[ia] - Y[ib], axis=1)
    print('    на срезе (%d пар, σ ∈ [%.2f, %.2f]): корр(σ, x̂-расстояние) = %.3f; корр(σ, |△J⁻| + |△J⁺|) = %.3f; корр(σ, нормированная △) = %.3f'
          % (len(sig), sig.min(), sig.max(), corr(sig, xh), corr(sig, dm + dp), corr(sig, dnorm)), flush=True)
    for lo, hi in [(0, 1.5), (1.5, 3), (3, 6)]:
        s = (sig >= lo) & (sig < hi)
        if s.sum() > 10:
            k1 = np.polyfit(sig[s], xh[s], 1); k2 = np.polyfit(sig[s], dnorm[s], 1)
            print('      σ ∈ [%g, %g): разброс x̂-расстояния после линейной поправки %.3f; разброс △-оценки (в единицах σ через наклон) %.3f'
                  % (lo, hi, np.std(xh[s] - np.polyval(k1, sig[s])), np.std(dnorm[s] - np.polyval(k2, sig[s])) / abs(k2[0])), flush=True)
    # глобальная калибровка △-оценки по всем парам среза (одна кривая) и её разброс
    kk = np.polyfit(sig, dnorm, 2); inv = np.interp(dnorm, np.polyval(kk, np.linspace(0, sig.max(), 400)), np.linspace(0, sig.max(), 400))
    print('      △-оценка, одна калибровочная кривая на весь срез: разброс σ̂ − σ = %.3f (x̂: %.3f)' % (np.std(inv - sig), np.std(xh * np.polyfit(xh, sig, 1)[0] + np.polyfit(xh, sig, 1)[1] - sig)), flush=True)
    # (в) оболочки связей
    L = C & (N == 0); c0 = int(np.argmin(np.abs(X[:, 0] + h / 2) + r))             # событие у оси в нижней половине
    dist = np.full(n, -1); dist[c0] = 0; front = [c0]; k = 0; shells = []
    while front and k < 12:
        nxt = np.unique(np.nonzero(L[front].any(0))[0]); nxt = nxt[dist[nxt] < 0]; k += 1; dist[nxt] = k; shells.append(len(nxt)); front = list(nxt)
    print('(в) оболочки по связям от события (t = %.2f, r = %.2f): %s; отношение к n²: %s   %.0f с'
          % (X[c0, 0], r[c0], shells, ' '.join('%.1f' % (s / (i + 1) ** 2) for i, s in enumerate(shells)), time.time() - T0), flush=True)

def light_dispersion(rho, h, Tmax=3.0, bw=0.1, ks=(0.5, 1.0, 1.5, 2.0), dirs=None):
    """(г) свет 3+1 по связям, без вакуума и без масс: G = c·L, c = √ρ/(2π√6) (канон rules31). Обязано ∫d³x G(t, x)e^{−ik·x} = sin(|k|t)/|k| —
    одна и та же частота ω = |k| во всех направлениях и амплитуда 1 (нормировка оболочки). Усреднение по источникам, у которых конус до Tmax внутри мира."""
    X, C, s2, dt = I31.world(rho, h); n = len(X); Cf = C.astype(np.float32); N = Cf @ Cf; L = C & (N == 0); c = math.sqrt(rho) / (2 * math.pi * math.sqrt(6))
    r = np.linalg.norm(X[:, 1:], axis=1); src = np.nonzero(np.abs(X[:, 0]) + r < h - Tmax - 0.3)[0]
    ii, jj = np.nonzero(L[src]); ii = src[ii]; T = X[jj, 0] - X[ii, 0]; ok = T < Tmax; ii, jj, T = ii[ok], jj[ok], T[ok]; DX = X[jj, 1:] - X[ii, 1:]
    nb = int(Tmax / bw); tb = (np.arange(nb) + 0.5) * bw; it = np.minimum((T / bw).astype(int), nb - 1)
    if dirs is None:
        tau = (1 + 5 ** 0.5) / 2; dirs = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1), '(1,1,1)': (1, 1, 1), '(1,τ,0)': (1, tau, 0), '(0,1,τ)': (0, 1, tau)}
    from scipy.optimize import least_squares
    out = {}
    for name, d in dirs.items():
        u = np.array(d, float); u /= np.linalg.norm(u); row = []
        for k in ks:
            ph = np.cos(k * (DX @ u)); g = np.bincount(it, weights=c * ph, minlength=nb) / (rho * bw * len(src))
            f = lambda p: p[0] * np.sin(p[1] * tb) / p[1] - g; best = None
            for wg in np.linspace(0.5 * k, 1.6 * k, 12):
                s_ = least_squares(f, [1.0, wg]);
                if best is None or s_.cost < best.cost: best = s_
            row.append((k, best.x[1], best.x[0], math.sqrt(2 * best.cost) / max(np.linalg.norm(g), 1e-12)))
        out[name] = row
    return n, len(src), len(ii), out

if __name__ == '__main__' and os.environ.get('LIGHT', '0') == '1':
    rho = float(os.environ.get('RHO', '2')); h = float(os.environ.get('HH', '6'))
    n, ns, nl, out = light_dispersion(rho, h, Tmax=float(os.environ.get('TMAX', '3')))
    print('(г) свет по связям: мир %d событий, источников %d, связей в окне %d' % (n, ns, nl))
    for name, row in out.items():
        print('   направление %-8s: ' % name + '; '.join('k = %.1f: ω/k = %.3f, амплитуда %.3f (невязка %.2f)' % (k, w / k, a, rr) for k, w, a, rr in row), flush=True)
