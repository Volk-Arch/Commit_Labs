"""Трек 3+1, шаг 3а: калибровочный тест (Уорд) на свободной частице из порядка — до атома (журнал `track31-doc` §5).
Ядро частицы целиком из порядка (§4): K = c·L + T, L — связи (пустой интервал), T = −mJ1(mτ̂)/(4πτ̂) на сравнимых парах, τ̂ = 2h((N + ½)/n)^{1/d̂}.
Тождество Уорда в простейшем виде: постоянная вставка δ на каждом событии (остановка с весом δ/ρ) — это сдвиг часов; сумма по цепочкам
K_δ = K(I + (δ/ρ)K)⁻¹ обязана дать (□ + m² + δ)⁻¹, т. е. ω²(δ) − ω²(0) = δ ровно. Отклонение — признак неверного ядра (нормировка связей, гребёнка, вершина).
Прибор дисперсии (same31): по парам источник → будущее, cos(k u·Δx)·e^{−zΔt} (настоящие координаты — только прибор чтения); модель A·sin(ωt)/ω.
Три числа: амплитуда A безмассового света (= 1 при верной c), оболочка ω² − k² = m², Уорд (ω²(+δ) − ω²(−δ))/2δ = 1. Нормировка связей c — из Пуассона (контроль)
и из самого Уорда (скан)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from scipy.special import j1
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
from goldlab import worlds as Wd
import same31 as S

GHOST = [None]          # Pauli–Вилларс: тяжёлый полюс Λ со знаком минус (счёт, просуммированный по массам до Λ) — известен, не подгоняется

def model1_z(A, w, z, Tmax, nt=1501, Om=None):
    tf = np.linspace(1e-9, Tmax, nt); y = np.sin(w * tf) / w - (np.sin(Om * tf) / Om if Om else 0.0)
    return np.trapezoid(np.exp(-np.outer(z, tf)) * (A * y), tf, axis=1)

def fit1(z, D, k, m, Tmax):
    w0 = math.sqrt(k * k + m * m); nrm = max(np.linalg.norm(D), 1e-30); best = None
    Om = math.sqrt(k * k + GHOST[0] ** 2 + (m * m if False else 0.0)) if GHOST[0] else None
    def res(q): r = (model1_z(q[0], q[1], z, Tmax, Om=Om) - D) / nrm; return np.r_[r.real, r.imag]
    for wg in np.linspace(0.7 * w0, 1.4 * w0, 8):
        s_ = least_squares(res, [1.0, wg], bounds=([-np.inf, 0.05], [np.inf, 10]))
        if best is None or s_.cost < best.cost: best = s_
    return best.x[0], best.x[1], math.sqrt(2 * best.cost)

if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '2')); h = float(os.environ.get('HH', '7')); m = float(os.environ.get('MM', '0.4')); Tm = float(os.environ.get('TMAX', '4'))
    dl = float(os.environ.get('DL', '0.06')); ks = tuple(float(v) for v in os.environ.get('KS', '1.0,1.5,2.0').split(',')); T0 = time.time()
    X = Wd.gold31(rho, 'diamond', H=2 * h).X; X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X); C = S.order_matrix(X); d_hat, _ = S.mm_dim(C)
    d = round(d_hat) if os.environ.get('DROUND', '1') == '1' else d_hat     # размерность — целое: порядок говорит «≈ 4» (дробная d̂ сдвигает ρ на 17 %)
    rho_e = n / S.vol(d, 2 * h); Cf = C.astype(np.float32); N = Cf @ Cf; del Cf
    L = C & (N == 0); tau = 2 * h * ((N + 0.5) / n) ** (1 / d)
    Nsave = N if os.environ.get('KERN', 'links') == 'pv' else None; del N
    Tt = np.where(C, -m * j1(m * tau) / (4 * math.pi * tau), 0.0).T; del tau      # K[x, y]: y ≺ x (столбец — источник)
    Lt = L.T.astype(float); del L
    cP = math.sqrt(rho_e) / (2 * math.pi * math.sqrt(6))
    r = np.linalg.norm(X[:, 1:], axis=1); src = np.nonzero(np.abs(X[:, 0]) + r < h - Tm - 0.3)[0]
    tgt = np.nonzero(C[src].any(0))[0]
    print('мир 3+1 ρ = %g, h = %g: %d событий, d̂ %.3f → d = %g, ρ из счёта %.3f; связей на событие %.1f; источников %d; c Пуассона %.4f   %.0f с'
          % (rho, h, n, d_hat, d, rho_e, Lt.sum() / n, len(src), cP, time.time() - T0), flush=True)
    z = S.zgrid(); dirs = {'x': (1, 0, 0), '(1,1,1)': (1, 1, 1), '(1,τ,0)': (1, S.TAU, 0)}
    ii, jj = np.nonzero(C[src]); Tp = X[jj, 0] - X[src[ii], 0]; ok = Tp < Tm; ii, jj, Tp = ii[ok], jj[ok], Tp[ok]; DX = X[jj, 1:] - X[src[ii], 1:]; EZ = np.exp(-np.outer(Tp, z))
    def read(Kcols, mm):
        """Kcols[x, s] — ответ в x на источник s; прибор дисперсии по парам (s, x ≻ s)."""
        w = Kcols[jj, ii]; out = {}
        for nm, u in dirs.items():
            u = np.array(u, float); u /= np.linalg.norm(u); pr = DX @ u
            for k in ks:
                D = (w * np.cos(k * pr)) @ EZ / (rho_e * len(src)); out[(nm, k)] = fit1(z, D, k, mm, Tm)
        return out
    kern = os.environ.get('KERN', 'links')
    if kern == 'pv':                                         # свет без связей: счёт, просуммированный по массам 0…Λ: (1/4π)ΛJ1(Λτ̂)/τ̂ на сравнимых парах
        lam = float(os.environ.get('LAM', '3')) / rho ** -0.25; GHOST[0] = lam
        tau = 2 * h * ((Nsave + 0.5) / n) ** (1 / d); Pv = np.where(C, lam * j1(lam * tau) / (4 * math.pi * tau), 0.0).T; del tau
        print('свет — счёт по массам до Λ = %.2f (Λ·зерно = %s); связей не берём' % (lam, os.environ.get('LAM', '3')), flush=True)
    def kernel(cl, mm):
        if kern == 'pv': return cl * Pv + (Tt if mm > 0 else 0.0)
        return cl * Lt + (Tt if mm > 0 else 0.0)
    # (а) безмассовый свет по связям: амплитуда A = c/c_верная
    c0 = 1.0 if kern == 'pv' else cP
    o = read(kernel(c0, 0)[:, src], 0.0)
    A = np.array([v[0] for v in o.values()]); W = np.array([v[1] / k for (nm, k), v in o.items()])
    print('(а) свет (%s): ' % kern + ' амплитуда A = %.3f ± %.3f (по направлениям и k: %s); ω/|k| = %.3f ± %.3f   %.0f с'
          % (A.mean(), A.std(), ' '.join('%.2f' % a for a in A), W.mean(), W.std(), time.time() - T0), flush=True)
    cfac = [float(v) for v in os.environ.get('CF', '1.0,%.4f' % (1 / A.mean())).split(',')]
    for cf in cfac:
        K = kernel(c0 * cf, m); I = np.eye(n)
        res = {}
        for dd in (0.0, -dl, dl):
            Kc = K[:, src] if dd == 0 else solve_triangular(I + (dd / rho_e) * K, K[:, src], lower=True, unit_diagonal=True, check_finite=False)
            res[dd] = read(Kc, math.sqrt(max(m * m + dd, 0)))
        del I
        w0 = np.array([res[0.0][q][1] ** 2 - q[1] ** 2 for q in res[0.0]]); A0 = np.array([res[0.0][q][0] for q in res[0.0]])
        wd = np.array([(res[dl][q][1] ** 2 - res[-dl][q][1] ** 2) / (2 * dl) for q in res[0.0]])
        print('(б) частица m = %g, свет ×%.3f: амплитуда %.3f ± %.3f; ω² − k² = %.4f ± %.4f (m² = %.4f); Уорд (ω²(+δ) − ω²(−δ))/2δ = %.3f ± %.3f (δ = %g; по k: %s)   %.0f с'
              % (m, cf, A0.mean(), A0.std(), w0.mean(), w0.std(), m * m, wd.mean(), wd.std(), dl,
                 ' '.join('%.3f' % np.mean([wd[i] for i, q in enumerate(res[0.0]) if q[1] == k]) for k in ks), time.time() - T0), flush=True)
