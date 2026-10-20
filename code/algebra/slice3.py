"""Трек 3+1, блоки 0–3 одним проходом: атом на срезе целиком из порядка (журнал `track31-doc` §6). Ни плоских волн по координатам, ни связей, ни формул 3+1.
  0) мир по кускам (без полной n×n): счёты прошлого/будущего P, F; размерность d̂ (доля сравнимых) → d = round(d̂); t̂, r̂ — тождество ромба счётом относительно мира;
     срез — максимальная антицепь по |t̂|; внутренний шар r̂ < R.
  1) моды среза: Q_ab = |J⁺(a) ∩ J⁺(b) ∩ {0 < t̂ ≤ T}| — общее будущее в тонком слое (только порядок); символ — общая формула любой размерности
     s(k) = ∫₀^T t^{2d_s} j_{d_s}(kt)² dt / ∫₀^T t^{2d_s} dt (d_s = d − 1; j — Фурье единичного шара); Q/q₀ = s(k) ⇒ k(λ) по собственным числам;
     h₀ = V·√(k(λ)² + m²)·Vᵀ (оболочка — та, что дал счёт, §3–4). Проверки: закон Вейля N(<K) ∝ K^{d_s} — трёхмерность выходит сама; ⟨φφ⟩ = ½ρ_s h₀⁻¹.
  2) ядро — самая длинная цепочка от нижней вершины мира к центру среза (геодезическая порядка); поле — статический счёт, просуммированный по массам до Λ:
     U(a) = −α Σ_{s ≺ a} ΛJ1(Λτ̂_sa)/τ̂_sa · Δτ_s, τ̂ = 2h((N + ½)/n)^{1/d}, Δτ_s — собственное время на звено цепочки (счётом) → −α(1 − e^{−Λr})/r.
  3) атом: собственные состояния h₀ + U на срезе; эталон — Солпитер √(p² + m²) − α(1 − e^{−Λr})/r, s-волны через мост «3D s-волна = нечётная волна 1D»."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from scipy.special import jv, j1, gamma
from scipy.optimize import brentq
from goldlab import worlds as Wd

def rel_rows(X, rows, cols=None, chunk=800):
    """C[rows][:, cols] (a ≺ b) по кускам."""
    Y = X if cols is None else X[cols]; out = np.zeros((len(rows), len(Y)), bool)
    for a in range(0, len(rows), chunk):
        R = X[rows[a:a + chunk]]; dt = (Y[None, :, 0] - R[:, None, 0]).astype(np.float32)
        s2 = dt * dt - ((Y[None, :, 1:] - R[:, None, 1:]) ** 2).sum(-1).astype(np.float32); out[a:a + chunk] = (dt > 0) & (s2 > 0)
    return out

def world_counts(X, chunk=600):
    n = len(X); P = np.zeros(n, np.int64); F = np.zeros(n, np.int64)
    for a in range(0, n, chunk):
        c = rel_rows(X, np.arange(a, min(n, a + chunk)), chunk=chunk); F[a:a + chunk] = c.sum(1); P += c.sum(0)
    return P, F

def mm_dim_from(P, n):
    r = P.sum() / (n * (n - 1) / 2); f = lambda d: math.exp(math.lgamma(d + 1) + math.lgamma(d / 2) - math.lgamma(1.5 * d)) / 2 - r
    return brentq(f, 1.2, 8.0)

def vol(d, tau): w = math.pi ** ((d - 1) / 2) / gamma((d + 1) / 2); return 2 * w * (tau / 2) ** d / d

def symbol(k, T, ds):
    t = np.linspace(1e-6, T, 3000); x = np.maximum(k * t, 1e-9); j = gamma(ds / 2 + 1) * (2 / x) ** (ds / 2) * jv(ds / 2, x)
    return np.trapezoid(t ** (2 * ds) * j ** 2, t) / (T ** (2 * ds + 1) / (2 * ds + 1))

def symbol_emp(k, tz, ds):
    """символ по настоящему распределению времён событий слоя (t̂ из счёта) — гребёнка кристалла учтена: Σ_z [t^{d_s} j(kt)]² / Σ_z t^{2d_s}."""
    x = np.maximum(k * tz, 1e-9); j = gamma(ds / 2 + 1) * (2 / x) ** (ds / 2) * jv(ds / 2, x); return np.sum(tz ** (2 * ds) * j ** 2) / np.sum(tz ** (2 * ds))

def k_of_lambda(T, ds, kmax, tz=None):
    ks = np.linspace(1e-4, kmax, 1500); sv = np.array([symbol(k, T, ds) if tz is None else symbol_emp(k, tz, ds) for k in ks])
    sv = np.minimum.accumulate(sv); return lambda lam: np.interp(-np.clip(lam, sv[-1], 1.0), -sv, ks)

def longest_chain(Xi, Ci):
    """самая длинная цепочка в интервале (события по времени): ДП L(z) = 1 + max L(y), y ≺ z."""
    n = len(Xi); L = np.ones(n, int); prev = np.full(n, -1)
    for z in range(n):
        ys = np.nonzero(Ci[:, z])[0]
        if len(ys): j = ys[np.argmax(L[ys])]; L[z] = L[j] + 1; prev[z] = j
    z = int(np.argmax(L)); ch = []
    while z >= 0: ch.append(z); z = prev[z]
    return ch[::-1]

def salpeter_s(m, alpha, lam, L=80.0, N=4096, k=3):
    """эталон: √(p² + m²) − α(1 − e^{−Λr})/r, s-волны = нечётные решения на прямой (мост 3D s ↔ 1D)."""
    x = (np.arange(N) - N // 2 + 0.5) * (L / N); p = 2 * np.pi * np.fft.fftfreq(N, L / N); E = np.sqrt(p * p + m * m)
    T = np.fft.ifft(E[:, None] * np.fft.fft(np.eye(N), axis=0), axis=0).real; r = np.abs(x)
    U = -alpha * (1 - np.exp(-lam * r)) / r if lam < 1e8 else -alpha / r
    H = 0.5 * (T + T.T) + np.diag(U); P = np.eye(N)[::-1]; Ho = 0.5 * (H - H @ P)      # нечётная часть: (1 − отражение)/2
    e, V = np.linalg.eigh(H); odd = [i for i in range(N) if np.dot(V[:, i], V[::-1, i]) < -0.5]
    return e[odd][:k]

def salpeter_3d(m, alpha, lam, Rw, wall, Lb=26.0, Ng=64, k=8):
    """эталон в 3D: √(p² + m²) − α(1 − e^{−Λr})/r + та же стенка при r > Rw (решётка Фурье, Ланцош): 1s, 2s, 2p сразу."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    x = (np.arange(Ng) - Ng / 2) * (Lb / Ng); Xg = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1); r = np.linalg.norm(Xg, axis=-1)
    p = 2 * np.pi * np.fft.fftfreq(Ng, Lb / Ng); P2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2; Ek = np.sqrt(P2 + m * m)
    U = -alpha * (1 - np.exp(-lam * r)) / np.maximum(r, 1e-9); U[r < 1e-9] = -alpha * lam; U = U + np.where(r > Rw, wall, 0.0)
    mv = lambda v: (np.fft.ifftn(Ek * np.fft.fftn(v.reshape(Ng, Ng, Ng))).real + U * v.reshape(Ng, Ng, Ng)).ravel()
    e, V = eigsh(LinearOperator((Ng ** 3, Ng ** 3), matvec=mv, dtype=float), k=k, which='SA'); o = np.argsort(e); return e[o], V[:, o], r.ravel()

def grid_levels(Ekin, U, Lb=26.0, Ng=64, k=8):
    """общий эталон на 3D-сетке: кинетика Ekin(p²) (функция), потенциал U (массив Ng³)."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    p = 2 * np.pi * np.fft.fftfreq(Ng, Lb / Ng); P2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2; Ek = Ekin(P2)
    mv = lambda v: (np.fft.ifftn(Ek * np.fft.fftn(v.reshape(Ng, Ng, Ng))).real + U * v.reshape(Ng, Ng, Ng)).ravel()
    e, V = eigsh(LinearOperator((Ng ** 3, Ng ** 3), matvec=mv, dtype=float), k=k, which='SA'); o = np.argsort(e); return e[o], V[:, o]

def grid_xyz(Lb=26.0, Ng=64):
    x = (np.arange(Ng) - Ng / 2) * (Lb / Ng); return np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)

def eri_grid(Vo, alpha, lam, Lb=26.0, Ng=64):
    """(ij|kl) для орбиталей на сетке (столбцы Vo, Σv² = 1) с ядром α(1 − e^{−Λr})/r — свёртка на удвоенной сетке (без периодических зеркал)."""
    nb = Vo.shape[1]; dx = Lb / Ng; dV = dx ** 3; M = 2 * Ng
    q = (np.arange(M) - M // 2) * dx; q = np.fft.ifftshift(q); Rr = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + q[None, None, :] ** 2)
    K = np.where(Rr > 0, alpha * (1 - np.exp(-lam * Rr)) / np.maximum(Rr, 1e-12), alpha * lam); Kf = np.fft.rfftn(K)
    pairs = [(i, j) for i in range(nb) for j in range(i, nb)]; rho = {}; phi = {}
    for i, j in pairs:
        r_ = (Vo[:, i] * Vo[:, j]).reshape(Ng, Ng, Ng); rho[(i, j)] = r_
        pad = np.zeros((M, M, M)); pad[:Ng, :Ng, :Ng] = r_; phi[(i, j)] = np.fft.irfftn(np.fft.rfftn(pad) * Kf, s=(M, M, M), axes=(0, 1, 2))[:Ng, :Ng, :Ng]
    eri = np.zeros((nb, nb, nb, nb))
    for a in pairs:
        for b in pairs:
            v = np.sum(rho[a] * phi[b])
            for (i, j) in {a, a[::-1]}:
                for (k, l) in {b, b[::-1]}: eri[i, j, k, l] = v
    return eri

if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '1')); h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '9')); T = float(os.environ.get('TS', '2'))
    m = float(os.environ.get('MM', '0.6')); alpha = float(os.environ.get('AL', '0.5')); lamg = float(os.environ.get('LAMG', '0.5')); T0 = time.time()
    g = rho ** -0.25; lam = lamg / g
    X = Wd.gold31(rho, 'diamond', H=2 * h).X; X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X); r_true = np.linalg.norm(X[:, 1:], axis=1)
    P, F = world_counts(X); dh = mm_dim_from(P, n); d = round(dh); ds = d - 1; rho_e = n / vol(d, 2 * h)
    tb2 = (2 * h) ** 2 * ((P + 0.5) / n) ** (2 / d); tt2 = (2 * h) ** 2 * ((F + 0.5) / n) ** (2 / d); th = (tb2 - tt2) / (4 * h); rh = np.sqrt(np.maximum((th + h) ** 2 - tb2, 0))
    print('0) мир ρ = %g, h = %g: %d событий; d̂ = %.3f → d = %d; ρ из счёта %.3f; ошибка t̂ (внутри) %.3f   %.0f с'
          % (rho, h, n, dh, d, rho_e, np.abs(th - X[:, 0])[np.abs(X[:, 0]) + r_true < h - 2].mean(), time.time() - T0), flush=True)
    # срез: антицепь по |t̂| среди кандидатов у t̂ = 0 и внутри r̂ < R + 2
    cand = np.nonzero((np.abs(th) < 1.5 * g) & (rh < R + 2))[0]; cand = cand[np.argsort(np.abs(th[cand]))]
    Cc = rel_rows(X, cand, cand); rel = Cc | Cc.T; blocked = np.zeros(len(cand), bool); ch = []
    for i in range(len(cand)):
        if not blocked[i]: ch.append(i); blocked |= rel[i]; blocked[i] = True
    A = cand[np.array(ch)]; A = A[rh[A] < R]; nA = len(A); del Cc, rel
    print('   срез: %d событий в r̂ < %g; настоящее t = %.3f ± %.3f; ρ_среза %.3f (по r̂)   %.0f с' % (nA, R, X[A, 0].mean(), X[A, 0].std(), nA / (4 * math.pi * R ** 3 / 3), time.time() - T0), flush=True)
    # 1) оператор среза из порядка
    slab = np.nonzero((th > 0) & (th <= T) & (rh < R + T + 0.5))[0]; Fm = rel_rows(X, A, slab).astype(np.float32); Q = (Fm @ Fm.T).astype(np.float64); del Fm
    rs = Q.sum(1); core = rh[A] < R - 2 * T - 0.5; q0 = np.median(rs[core])
    if os.environ.get('NORM', 'dm') == 'dm': Dm = 1 / np.sqrt(rs); lamQ, V = np.linalg.eigh(Dm[:, None] * Q * Dm[None, :])   # диффузионная нормировка: флуктуации «степени» уходят
    else: lamQ, V = np.linalg.eigh(Q / q0)
    tz = th[slab][rh[slab] < R]; kf = k_of_lambda(T, ds, 8.0, tz if os.environ.get('SYM', 'emp') == 'emp' else None); kk = kf(lamQ); Kmax = float(os.environ.get('KMAX', '3.0')); kk = np.minimum(kk, Kmax)
    rho_s = nA / (4 * math.pi * R ** 3 / 3); Vs = nA / rho_s
    weyl = [(K, (kk < K).sum(), Vs * K ** ds / (6 * math.pi ** 2)) for K in (0.5, 0.75, 1.0, 1.5, 2.0)]
    print('1) оператор Q (общее будущее в слое T = %g, событий на будущее ~%.1f): собственные числа %.3f … %.3f; закон Вейля N(<K) / ожидаемое V·K³/6π²: %s   %.0f с'
          % (T, Q.diagonal().mean(), lamQ.min(), lamQ.max(), ' '.join('K=%.2f: %d/%.0f = %.2f' % (K, a, b, a / b) for K, a, b in weyl), time.time() - T0), flush=True)
    # полоса разрешения — из самого закона Вейля: последняя K, где N(<K)/ожидаемое в [0.8, 1.25]; моды выше — вне полосы (как полоса Дебая, но измеренная)
    Kg = np.linspace(0.3, 3.0, 28); ratio = np.array([(kk < K).sum() / max(Vs * K ** ds / (6 * math.pi ** 2), 1e-9) for K in Kg])
    expd = np.array([Vs * K ** ds / (6 * math.pi ** 2) for K in Kg]); bad = np.nonzero((expd >= 15) & ((ratio > 1.8) | (ratio < 0.55)))[0]; Kres = Kg[bad[0] - 1] if len(bad) and bad[0] > 0 else Kg[-1]   # проверка только там, где мод достаточно
    if os.environ.get('KRES', ''): Kres = float(os.environ['KRES'])
    inb = kk <= Kres; print('   полоса разрешения по Вейлю: K ≤ %.2f (мод в полосе %d из %d)' % (Kres, inb.sum(), nA), flush=True)
    V = V[:, inb]; kk = kk[inb]
    E = np.sqrt(kk ** 2 + m * m); H0 = (V * E) @ V.T
    # ⟨φφ⟩ на срезе против непрерывной
    from scipy.special import k1 as K1
    W = 0.5 * rho_s * (V / E) @ V.T; xa = X[A, 1:]; D = np.linalg.norm(xa[:, None] - xa[None], axis=-1); inn = rh[A] < R - 3
    iu = np.triu_indices(nA, 1); msk = inn[iu[0]] & inn[iu[1]]; dd = D[iu][msk]; ww = W[iu][msk]
    ref = m * K1(m * dd) / (4 * math.pi ** 2 * dd)
    print('   ⟨φφ⟩ на срезе / непрерывная: %s' % ' '.join('σ∈[%.1f,%.1f): %.3f' % (lo, hi, np.median(ww[(dd >= lo) & (dd < hi)] / ref[(dd >= lo) & (dd < hi)]))
                                                   for lo, hi in [(0.8, 1.5), (1.5, 2.5), (2.5, 4), (4, 6), (6, 9)] if ((dd >= lo) & (dd < hi)).sum() > 10), flush=True)
    # 2) ядро и поле
    c = A[np.argmax((P + F)[A])]; p0 = int(np.argmin(th))
    Iv = np.nonzero(rel_rows(X, np.array([p0]))[0] & rel_rows(X, np.arange(n), np.array([c]))[:, 0])[0]; Iv = np.r_[p0, Iv]
    Ci = rel_rows(X, Iv, Iv); chain = Iv[longest_chain(X[Iv], Ci)]; chain = chain[chain != c]; del Ci
    tau_tot = 2 * h * ((len(Iv) - 1 + 0.5) / n) ** (1 / d); dtau = tau_tot / max(len(chain), 1)
    Cch = rel_rows(X, chain).astype(np.float32); CA = rel_rows(X, np.arange(n), A).astype(np.float32); Nca = Cch @ CA; del CA
    Cs = rel_rows(X, chain, A); tau = 2 * h * ((Nca + 0.5) / n) ** (1 / d); wgt = np.where(Cs, lam * j1(lam * tau) / tau, 0.0)
    U = -alpha * dtau * wgt.sum(0); rA = np.linalg.norm(X[A, 1:] - X[c, 1:], axis=1)
    Uref = -alpha * (1 - np.exp(-lam * rA)) / np.maximum(rA, 1e-9); Uref[rA < 1e-9] = -alpha * lam
    print('2) ядро: цепочка %d событий (собственное время %.2f, на звено %.3f; уход от оси %.2f); поле U / формула −α(1 − e^{−Λr})/r (Λ = %.2f): %s   %.0f с'
          % (len(chain), tau_tot, dtau, np.linalg.norm(X[chain, 1:], axis=1).mean(), lam, ' '.join('r∈[%g,%g): %.3f' % (lo, hi, np.median(U[(rA >= lo) & (rA < hi)] / Uref[(rA >= lo) & (rA < hi)]))
                                                  for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 6), (6, 9)] if ((rA >= lo) & (rA < hi)).sum() > 3), time.time() - T0), flush=True)
    # 3) атом
    # расстояние до ядра из порядка: общее будущее Q_ac события среза a с центром c, нормированное на Q_cc, против объёма пересечения конусов
    # с настоящим распределением слоёв (t̂ событий слоя): f(σ) = Σ_z V∩(t_z, σ)/Σ_z V(t_z) (d_s = 3 — измерено); обращение f → σ̂ (σ < 2T)
    ic = int(np.nonzero(A == c)[0][0])
    # все расстояния на срезе из порядка: ближние — σ̂ по общему будущему (Q_ab/√(Q_aa Q_bb)), дальние — кратчайший путь по ближним (σ̂ < 2T − 2)
    from scipy.sparse.csgraph import shortest_path
    from scipy.sparse import csr_matrix
    Qn_ = Q / np.sqrt(np.outer(Q.diagonal(), Q.diagonal()))
    lens = lambda t, sg: np.where(sg < 2 * t, math.pi * (4 * t + sg) * (2 * t - sg) ** 2 / 12, 0.0)
    sgg = np.linspace(0, 2 * T, 400); fz = np.array([lens(tz, q).sum() for q in sgg]) / lens(tz, 0.0).sum()
    Sn = np.interp(-Qn_, -fz, sgg); near_ = (Qn_ > 0) & (Sn < 2 * T - 2.0); np.fill_diagonal(near_, False)
    Dord = shortest_path(csr_matrix(np.where(near_, Sn, 0.0)), method='D', directed=False); del Qn_
    xa_ = X[A, 1:]; Dtr = np.linalg.norm(xa_[:, None] - xa_[None], axis=-1); iu_ = np.triu_indices(nA, 1); okd = np.isfinite(Dord[iu_])
    sig0 = Dord[:, ic]; cal = (rh[A] > 2) & (rh[A] < R - 1) & np.isfinite(sig0) & (sig0 > 0)
    scl = np.median(rh[A][cal] / sig0[cal]); Dord *= scl                # масштаб — по радиусу из счёта r̂ (тождество ромба), не по линейке
    print('   масштаб расстояний по r̂ из счёта: ×%.3f; после: σ̂/σ %s' % (scl, ' '.join('%.3f' % np.median(Dord[iu_][okd & (Dtr[iu_] >= lo) & (Dtr[iu_] < hi)] / Dtr[iu_][okd & (Dtr[iu_] >= lo) & (Dtr[iu_] < hi)]) for lo, hi in [(1, 3), (3, 6), (6, 10), (10, 18)])), flush=True)
    sig_o = Dord[:, ic]; far = ~np.isfinite(sig_o); Qa = Q[:, ic] / Q[ic, ic]
    print('   все расстояния на срезе из порядка (ближние + кратчайший путь): σ̂/σ по настоящему: %s'
          % ' '.join('σ∈[%g,%g): %.3f ± %.3f' % (lo, hi, np.median(Dord[iu_][okd & (Dtr[iu_] >= lo) & (Dtr[iu_] < hi)] / Dtr[iu_][okd & (Dtr[iu_] >= lo) & (Dtr[iu_] < hi)]),
                                                     np.std(Dord[iu_][okd & (Dtr[iu_] >= lo) & (Dtr[iu_] < hi)] / Dtr[iu_][okd & (Dtr[iu_] >= lo) & (Dtr[iu_] < hi)])) for lo, hi in [(1, 3), (3, 6), (6, 10), (10, 18)]), flush=True)
    print('   расстояние до ядра из порядка σ̂ (общее будущее): против настоящего r: %s; дальше %.0f — нет общего будущего (%d событий)'
          % (' '.join('r∈[%g,%g): %.2f ± %.2f' % (lo, hi, np.mean(sig_o[(rA >= lo) & (rA < hi) & ~far] - rA[(rA >= lo) & (rA < hi) & ~far]), np.std(sig_o[(rA >= lo) & (rA < hi) & ~far] - rA[(rA >= lo) & (rA < hi) & ~far]))
                    for lo, hi in [(0.3, 1.5), (1.5, 3), (3, 4.5), (4.5, 6)] if ((rA >= lo) & (rA < hi) & ~far).sum() > 3), 2 * T, far.sum()), flush=True)
    WW = float(os.environ.get('WALL', '5.0')); Rw = R - float(os.environ.get('WALLW', '1.0')); wall = np.where(rh[A] > Rw, WW, 0.0)
    Cs_ = Cs; dtau_ = dtau
    for st in os.environ.get('SETS', '%g,%g,%g' % (m, alpha, lamg)).split(';'):
        m_, a_, lg_ = map(float, st.split(',')); lam_ = lg_ / g
        E_ = np.sqrt(kk ** 2 + m_ * m_)
        tauc = 2 * h * ((Nca + 0.5) / n) ** (1 / d)
        # плавное включение ядра по его собственному времени (счёт вдоль цепочки от рождения): у резкого старта сумма J1 осциллирует
        tr = float(os.environ.get('RAMP', '5')); sk = np.arange(len(chain)) * dtau_; ramp = np.where(sk < tr, np.sin(0.5 * math.pi * sk / tr) ** 2, 1.0) if tr > 0 else np.ones(len(chain))
        U_ = -a_ * dtau_ * (ramp[:, None] * np.where(Cs_, lam_ * j1(lam_ * tauc) / tauc, 0.0)).sum(0)
        Ur_ = -a_ * (1 - np.exp(-lam_ * rA)) / np.maximum(rA, 1e-9); Ur_[rA < 1e-9] = -a_ * lam_
        so = np.where(far, np.nanmax(np.where(far, np.nan, sig_o)), sig_o); Uo_ = -a_ * (1 - np.exp(-lam_ * so)) / np.maximum(so, 1e-9); Uo_[so < 1e-9] = -a_ * lam_   # закон 1/r руками, расстояние — из порядка
        fr = ' '.join('%.2f' % np.median(U_[(rA >= lo) & (rA < hi)] / Ur_[(rA >= lo) & (rA < hi)]) for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 6), (6, 9)] if ((rA >= lo) & (rA < hi)).sum() > 3)
        print('3) атом m = %g, α = %g, Λ·зерно = %g (Λ = %.2f): поле из счёта / формула по r (0–1, 1–2, 2–4, 4–6, 6–9): %s' % (m_, a_, lg_, lam_, fr), flush=True)
        for tag, UU in [('поле из счёта', U_ + wall), ('закон 1/r на расстоянии из порядка', Uo_ + wall), ('закон 1/r на настоящем r (контроль)', Ur_ + wall)]:
            Hb = V.T @ (np.diag(UU) @ V) + np.diag(E_); ev, EVb = np.linalg.eigh(Hb); EV = V @ EVb; nb = int((ev < m_).sum())
            rr_ = [(EV[:, q] ** 2 * rA).sum() for q in range(min(nb, 6))]
            print('   на срезе, %s: E − m = %s; ⟨r⟩ = %s' % (tag, ' '.join('%.4f' % (v - m_) for v in ev[:min(nb, 6)]), ' '.join('%.2f' % v for v in rr_)), flush=True)
        e3, V3, r3 = salpeter_3d(m_, a_, lam_, Rw, WW); rr3 = (V3 ** 2 * r3[:, None]).sum(0)
        print('   эталон 3D (то же поле и стенка): E − m = %s; ⟨r⟩ = %s   %.0f с' % (' '.join('%.4f' % (v - m_) for v in e3[:6]), ' '.join('%.2f' % v for v in rr3[:6]), time.time() - T0), flush=True)
    if os.environ.get('HE', ''):
        import fci as FC
        m_, a_, lg_, Z, nb = [float(v) for v in os.environ['HE'].split(',')]; nb = int(nb); lam_ = lg_ / g; E_ = np.sqrt(kk ** 2 + m_ * m_)
        so = np.where(far, np.nanmax(np.where(far, np.nan, sig_o)), sig_o)
        law = lambda dd: np.where(dd > 1e-9, a_ * (1 - np.exp(-lam_ * dd)) / np.maximum(dd, 1e-9), a_ * lam_)
        Dd = np.where(np.isfinite(Dord), Dord, np.nanmax(np.where(np.isfinite(Dord), Dord, np.nan)))
        out = {}
        for tag, Ue, Vee in [('из порядка (закон 1/r на σ̂)', -Z * law(so), law(Dd)), ('настоящие r (контроль)', -Z * law(rA), law(Dtr))]:
            Hb = V.T @ (np.diag(Ue + wall) @ V) + np.diag(E_); ev, EVb = np.linalg.eigh(Hb); Orb = V @ EVb[:, :nb]
            R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1); eri = (R_ @ Vee @ R_.T).reshape(nb, nb, nb, nb)
            eHe = FC.fci(ev[:nb], eri, 2, Sz2=0, nroots=2)[0]; e1 = ev[0]
            out[tag] = (eHe, e1)
            print('5) «гелий» Z = %g на срезе, %s: E(2e) − 2m = %s; 1s иона − m = %.4f; энергия отрыва = %.4f   %.0f с'
                  % (Z, tag, ' '.join('%.4f' % (v - 2 * m_) for v in np.atleast_1d(eHe)[:2]), e1 - m_, (e1 + m_) - np.atleast_1d(eHe)[0], time.time() - T0), flush=True)
        e3, V3, r3 = salpeter_3d(m_, Z * a_, lam_, Rw, WW, k=nb); eri3 = eri_grid(V3, a_, lam_)
        eHe3 = FC.fci(e3, eri3, 2, Sz2=0, nroots=2)[0]
        print('   эталон 3D (те же поле, отталкивание, стенка, %d орбиталей): E(2e) − 2m = %s; 1s иона − m = %.4f; энергия отрыва = %.4f   %.0f с'
              % (nb, ' '.join('%.4f' % (v - 2 * m_) for v in np.atleast_1d(eHe3)[:2]), e3[0] - m_, (e3[0] + m_) - np.atleast_1d(eHe3)[0], time.time() - T0), flush=True)
    lawf = lambda a_, lam_: (lambda dd: np.where(dd > 1e-9, a_ * (1 - np.exp(-lam_ * dd)) / np.maximum(dd, 1e-9), a_ * lam_))
    Dd = np.where(np.isfinite(Dord), Dord, np.nanmax(np.where(np.isfinite(Dord), Dord, np.nan)))
    if os.environ.get('H2', ''):
        import fci as FC
        par, Rs = os.environ['H2'].split(':'); m_, a_, lg_, nb = [float(v) for v in par.split(',')]; nb = int(nb); lam_ = lg_ / g; law = lawf(a_, lam_); E_ = np.sqrt(kk ** 2 + m_ * m_)
        Gx = grid_xyz(); rg0 = np.linalg.norm(Gx, axis=-1)
        # атом H тем же способом (срез и сетка) — для энергии связи
        Hb = V.T @ (np.diag(-law(Dd[:, ic]) + wall) @ V) + np.diag(E_); eH = np.linalg.eigvalsh(Hb)[0]
        eHg = grid_levels(lambda P2: np.sqrt(P2 + m_ * m_), -law(rg0) + np.where(rg0 > Rw, WW, 0.0), k=2)[0][0]
        print('5б) H₂: m = %g, α = %g, Λ = %.2f, %d орбиталей; атом H: срез %.4f, сетка %.4f (E − m)' % (m_, a_, lam_, nb, eH - m_, eHg - m_), flush=True)
        for Rt in [float(v) for v in Rs.split(';')]:
            cand_b = np.nonzero(np.isfinite(Dord[:, ic]) & (np.abs(Dord[:, ic] - Rt) < 0.25))[0]
            if len(cand_b) == 0: continue
            b_ = cand_b[np.argmin(np.abs(Dord[cand_b, ic] - Rt))]; Ro = Dd[ic, b_]; Rtr = np.linalg.norm(X[A[b_], 1:] - X[c, 1:])
            Ue = -law(Dd[:, ic]) - law(Dd[:, b_]) + wall; Hb = V.T @ (np.diag(Ue) @ V) + np.diag(E_); ev, EVb = np.linalg.eigh(Hb); Orb = V @ EVb[:, :nb]
            R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1); eri = (R_ @ law(Dd) @ R_.T).reshape(nb, nb, nb, nb)
            w2 = FC.fci(ev[:nb], eri, 2, Sz2=0, nroots=2)[0]; Emol = w2[0] + float(law(np.array(Ro)))
            # сетка: ядра в 0 и (Rtr, 0, 0), стенка вокруг первого
            rB = np.linalg.norm(Gx - np.array([Rtr, 0, 0]), axis=-1)
            eg, Vg = grid_levels(lambda P2: np.sqrt(P2 + m_ * m_), -law(rg0) - law(rB) + np.where(rg0 > Rw, WW, 0.0), k=nb)
            wg = FC.fci(eg, eri_grid(Vg, a_, lam_), 2, Sz2=0, nroots=2)[0]; Emg = wg[0] + float(law(np.array(Rtr)))
            print('   R из порядка %.2f (настоящее %.2f): связь E(H₂) − 2E(H) = %+.4f (срез) против %+.4f (сетка); нижний возбуждённый (триплет) %+.4f / %+.4f   %.0f с'
                  % (Ro, Rtr, Emol - 2 * eH, Emg - 2 * eHg, w2[1] + float(law(np.array(Ro))) - 2 * eH, wg[1] + float(law(np.array(Rtr))) - 2 * eHg, time.time() - T0), flush=True)
    if os.environ.get('QQ', ''):
        mq, als, sig_, lg_ = [float(v) for v in os.environ['QQ'].split(',')]; lam_ = lg_ / g; law = lawf(4 * als / 3, lam_); E_ = 2 * np.sqrt(kk ** 2 + mq * mq)
        # конфайнмент из счёта: число событий антикварка (цепочки) в прошлом конусе события среза — (возраст − r)/Δτ; r_счёт = (N(c) − N(a))·Δτ
        Npast = Cs.sum(0).astype(float); r_cnt = (Npast[ic] - Npast + 0.5 * (Npast < Npast[ic])) * dtau          # средняя точка: граница конуса внутри звена равномерно
        Gx = grid_xyz(); rg0 = np.linalg.norm(Gx, axis=-1); wl = np.where(rg0 > Rw, WW, 0.0)
        eg = grid_levels(lambda P2: 2 * np.sqrt(P2 + mq * mq), -law(rg0) + sig_ * rg0 + wl, k=8)[0]
        print('6) кварконий: m_q = %g, α_s = %g, σ = %g (Корнелл, кинетика 2√(k² + m²)); эталон 3D: M − 2m = %s' % (mq, als, sig_, ' '.join('%.4f' % (v - 2 * mq) for v in eg[:6])), flush=True)
        for tag, Ue in [('конфайнмент из счёта (события антикварка в прошлом конусе)', -law(Dd[:, ic]) + sig_ * r_cnt), ('σ·r на расстоянии из порядка', -law(Dd[:, ic]) + sig_ * Dd[:, ic])]:
            ev = np.linalg.eigvalsh(V.T @ (np.diag(Ue + wall) @ V) + np.diag(E_))
            print('   на срезе, %s: M − 2m = %s   %.0f с' % (tag, ' '.join('%.4f' % (v - 2 * mq) for v in ev[:6]), time.time() - T0), flush=True)
