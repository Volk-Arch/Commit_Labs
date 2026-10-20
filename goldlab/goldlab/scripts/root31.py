"""Трек 3+1, шаг 3б: свет = корень из счёта, буквально (журнал `track31-doc` §5). В 1+1 свет = счёт (½ на пару). В 3+1 счёт = свет∘свет (§3: кратность 2).
Ищем свет как функцию ТОЛЬКО числа событий в интервале: G[x, y] = f(N(y, x)) для y ≺ x (N = 0 — связи), f — таблица по группам N, такую, что
  (G∘G)[x, y] = Σ_z G[x, z]G[z, y]/ρ = C[x, y]/(8π)  на всех сравнимых парах (8π — та же нормировка счёта, что в same31),
— чистая алгебра порядка: ни координат, ни c Пуассона. Подгонка Гаусса — Ньютона по разреженным индикаторам групп (G∘G квадратична по f).
Потом тот же прибор, что ward31: дисперсия света (A, ω/|k|), частица (свет + хвост −mJ1(mτ̂)/(4πτ̂)), Уорд."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np, scipy.sparse as sp
from scipy.special import j1
from scipy.linalg import solve_triangular
from goldlab import worlds as Wd
import same31 as S
import ward31 as WR

GROUPS = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 7), (8, 12), (13, 20), (21, 32), (33, 55)]

if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '2')); h = float(os.environ.get('HH', '7')); m = float(os.environ.get('MM', '0.4')); Tm = float(os.environ.get('TMAX', '3.5'))
    dl = float(os.environ.get('DL', '0.06')); ks = tuple(float(v) for v in os.environ.get('KS', '1.0,1.5,2.0').split(',')); T0 = time.time()
    X = Wd.gold31(rho, 'diamond', H=2 * h).X; X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X); C = S.order_matrix(X); d_hat, _ = S.mm_dim(C); d = round(d_hat)
    rho_e = n / S.vol(d, 2 * h); Cf = C.astype(np.float32); N = (Cf @ Cf).astype(np.int32); del Cf
    # индикаторы групп, ориентация K[x, y] (y ≺ x): транспонируем
    Ct = C.T; Nt = N.T
    Ind = [sp.csr_matrix((Ct & (Nt >= a) & (Nt <= b)).astype(np.float64)) for a, b in GROUPS]
    r = np.linalg.norm(X[:, 1:], axis=1); inner = np.abs(X[:, 0]) + r < h - 1.0
    # пары для подгонки: сравнимые, оба конца внутри; вес — поровну по группам N (иначе глубокие пары задавят вершину)
    xs = np.nonzero(inner)[0]; rs = np.random.default_rng(0); xs = rs.choice(xs, min(len(xs), int(os.environ.get('NX', '700'))), replace=False)
    Ctx = Ct[xs]; Ntx = Nt[xs]; yy = [np.nonzero(Ctx[i] & inner)[0] for i in range(len(xs))]
    rows = np.concatenate([np.full(len(v), i) for i, v in enumerate(yy)]); cols = np.concatenate(yy); Npair = Ntx[rows, cols]
    target = np.full(len(rows), 1 / (8 * math.pi))
    bins = [(0, 0), (1, 3), (4, 10), (11, 30), (31, 100), (101, 10 ** 9)]
    wts = np.zeros(len(rows))
    for a, b in bins:
        s_ = (Npair >= a) & (Npair <= b); wts[s_] = 1 / max(s_.sum(), 1)
    print('мир ρ = %g, h = %g: %d событий, d = %d (d̂ %.3f), ρ %.3f; пар для подгонки %d (строк %d)   %.0f с' % (rho, h, n, d, d_hat, rho_e, len(rows), len(xs), time.time() - T0), flush=True)
    # (G∘G)[x, y] = Σ_ab f_a f_b (I_a I_b)[x, y]/ρ — предвычисляем Q_ab на выбранных парах
    G_ = len(GROUPS); Q = np.zeros((G_, G_, len(rows)))
    IaX = [I[xs] for I in Ind]
    for a in range(G_):
        for b in range(G_):
            P = (IaX[a] @ Ind[b]).tocsr(); Q[a, b] = P.toarray()[rows, cols] / rho_e
    print('   произведения групп готовы   %.0f с' % (time.time() - T0), flush=True)
    cP = math.sqrt(rho_e) / (2 * math.pi * math.sqrt(6))
    f = np.array([cP] + [0.0] * (G_ - 1))
    def resid(f): return (np.einsum('a,b,abp->p', f, f, Q) - target) * np.sqrt(wts) / (1 / (8 * math.pi))
    def report(tag, f):
        gg = np.einsum('a,b,abp->p', f, f, Q) * 8 * math.pi
        line = ' '.join('N∈[%d,%s]: %.2f' % (a, b if b < 10 ** 8 else '∞', np.mean(gg[(Npair >= a) & (Npair <= b)])) for a, b in bins)
        print('   %s: f = %s; (свет∘свет)/счёт по N: %s' % (tag, ' '.join('%.4f' % v for v in f), line), flush=True)
    report('связи с c Пуассона', f)
    from scipy.optimize import least_squares
    sol = least_squares(resid, f, method='lm'); f = sol.x; report('корень из счёта (подгонка)', f)
    # проверка: тот же прибор, что ward31
    Gl = sum(fa * I for fa, I in zip(f, Ind)).toarray(); del Ind
    tau = 2 * h * ((N + 0.5) / n) ** (1 / d); Tt = np.where(C, -m * j1(m * tau) / (4 * math.pi * tau), 0.0).T; del tau, N
    src = np.nonzero(np.abs(X[:, 0]) + r < h - Tm - 0.3)[0]; z = S.zgrid(); dirs = {'x': (1, 0, 0), '(1,1,1)': (1, 1, 1), '(1,τ,0)': (1, S.TAU, 0)}
    ii, jj = np.nonzero(C[src]); Tp = X[jj, 0] - X[src[ii], 0]; ok = Tp < Tm; ii, jj, Tp = ii[ok], jj[ok], Tp[ok]; DX = X[jj, 1:] - X[src[ii], 1:]; EZ = np.exp(-np.outer(Tp, z))
    def read(Kc, mm):
        w = Kc[jj, ii]; out = {}
        for nm, u in dirs.items():
            u = np.array(u, float); u /= np.linalg.norm(u); pr = DX @ u
            for k in ks: out[(nm, k)] = WR.fit1(z, (w * np.cos(k * pr)) @ EZ / (rho_e * len(src)), k, mm, Tm)
        return out
    o = read(Gl[:, src], 0.0); A = np.array([v[0] for v in o.values()]); W = np.array([v[1] / k for (nm, k), v in o.items()])
    print('(а) свет = корень из счёта: амплитуда A = %.3f ± %.3f; ω/|k| = %.3f ± %.3f (по k: %s)   %.0f с'
          % (A.mean(), A.std(), W.mean(), W.std(), ' '.join('%.3f' % np.mean([o[q][1] / q[1] for q in o if q[1] == k]) for k in ks), time.time() - T0), flush=True)
    K = Gl + Tt; I = np.eye(n); res = {}
    for dd in (0.0, -dl, dl):
        Kc = K[:, src] if dd == 0 else solve_triangular(I + (dd / rho_e) * K, K[:, src], lower=True, unit_diagonal=True, check_finite=False)
        res[dd] = read(Kc, math.sqrt(max(m * m + dd, 0)))
    w0 = np.array([res[0.0][q][1] ** 2 - q[1] ** 2 for q in res[0.0]]); A0 = np.array([res[0.0][q][0] for q in res[0.0]])
    wd = np.array([(res[dl][q][1] ** 2 - res[-dl][q][1] ** 2) / (2 * dl) for q in res[0.0]])
    print('(б) частица m = %g: амплитуда %.3f ± %.3f; ω² − k² = %.4f ± %.4f (m² = %.4f); Уорд = %.3f ± %.3f   %.0f с'
          % (m, A0.mean(), A0.std(), w0.mean(), w0.std(), m * m, wd.mean(), wd.std(), time.time() - T0), flush=True)
