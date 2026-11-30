"""РЕЗОЛЬВЕНТА ИЗ ПОРЯДКА — ТОЧНЫЙ СТАЦИОНАРНЫЙ ЧИТАТЕЛЬ (прибор, не динамика).

Поле/уровни из мод оператора «общее будущее» Q, построенного ИЗ ПРИЧИННОГО ПОРЯДКА на окне-антицепи.
Антицепь — набор попарно несравнимых событий (пространственноподобных, причинно не связанных) = «пространство
в один момент», определённое ТОЛЬКО отношением порядка (законное окно чтения, не костыль и не срез-динамика).
Резольвента лапласиана K⁻²=(V/k²)@Vᵀ — матрица Green конечного окна (шар Неймана), БЕЗ расстояния и без 1/r руками;
поле = точное (1s/точное=1.001, §7/§660–662). Короткое расстояние регулирует полоса мод Kres (физическое разрешение).

УПАКОВКА (§773): ядро мод lives здесь, в слое приборов — переживает вырезку срезовой ДИНАМИКИ и перенос world→worldorder.
`world.slice.slice_build` — тонкая обёртка (вызывает modes + добавляет Dord/кэш/QT). Динамика обмена — отдельный
бессрезовый модуль `rules31.ExchangeWorld` (марш); этот прибор — точное статическое чтение для экспериментов.
Зависит только от фундамента порядка `world.order` (не от срезовых скриптов)."""
import os, math
import numpy as np
from scipy.special import jv, gamma
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh
from goldlab.world.order import _NB, _anti_nb, _incidence, rel_rows, world_counts, mm_dim_from_fraction


def mm_dim_from(P, n):
    return mm_dim_from_fraction(P.sum() / (n * (n - 1) / 2))


def vol(d, tau):
    w = math.pi ** ((d - 1) / 2) / gamma((d + 1) / 2); return 2 * w * (tau / 2) ** d / d


def modes(rho, h, R, T, X=None, full=False, dist=True):
    """Ядро мод из порядка: антицепь-окно A → оператор Q (инцидентность A→будущий слой) → собственные моды V/k по символу.
    Возвращает (out, aux): out — словарь мод (XA/rhA/V/kk/ic/nA/rho_s/Kres/…); aux — промежуточные для Dord/QT/full (Q/tz/th/rh/A/X/P/F/d/slab/Qraw).
    Точный код прежнего slice_build (бит-в-бит); dist выбирает драйвер eigh (evd хранит Q для Dord, evr — рабочий O(n))."""
    if X is None:
        from goldlab.world import regions as Wd
        X = Wd.gold31(rho, 'diamond', H=2 * h).X
    if getattr(X, 'bits', None) is None: X = X[np.argsort(X[:, 0], kind='stable')]
    if getattr(X, 'diamond', False): h = brentq(lambda q: rho * vol(4, 2 * q) - len(X), 1e-3, 1e3)
    flat = _NB and X.shape[1] == 4 and getattr(X, 'bits', None) is None
    n = len(X); g = rho ** -0.25
    P, F = world_counts(X); dh = mm_dim_from(P, n); d = 4 if X.shape[1] >= 4 else X.shape[1]; ds = d - 1
    tb2 = (2 * h) ** 2 * ((P + 0.5) / n) ** (2 / d); tt2 = (2 * h) ** 2 * ((F + 0.5) / n) ** (2 / d); th = (tb2 - tt2) / (4 * h); rh = np.sqrt(np.maximum((th + h) ** 2 - tb2, 0))
    cand = np.nonzero((np.abs(th) < 1.5 * g) & (rh < R + 2))[0]; cand = cand[np.argsort(np.abs(th[cand]))]
    if flat:
        blocked = np.zeros(len(cand), bool); ch = np.empty(len(cand), np.int64)
        nch = _anti_nb(np.ascontiguousarray(X[cand]), blocked, ch); A = cand[ch[:nch]]
    else:
        Cc = rel_rows(X, cand, cand); rel = Cc | Cc.T; blocked = np.zeros(len(cand), bool); ch = []
        for i in range(len(cand)):
            if not blocked[i]: ch.append(i); blocked |= rel[i]; blocked[i] = True
        A = cand[np.array(ch)]; del Cc, rel
    A = A[rh[A] < R]; nA = len(A)
    slab = np.nonzero((th > 0) & (th <= T) & (rh < R + T + 0.5))[0]
    wp = float(os.environ.get('WP', '0')); wz = np.maximum(th[slab], 0.05) ** (-wp)
    sp = flat and wp == 0.0
    if sp:
        Fs = _incidence(X, A, slab); Q = np.asfortranarray((Fs @ Fs.T).toarray(), dtype=np.float64); del Fs
    else:
        Fm = rel_rows(X, A, slab).astype(np.float32)
        Q = np.asfortranarray((Fm * wz[None, :].astype(np.float32)) @ Fm.T, dtype=np.float64); del Fm
    tzp = None
    if os.environ.get('SYMT', '0') == '1':
        slp = np.nonzero((th < 0) & (th >= -T) & (rh < R + T + 0.5))[0]
        if sp:
            Ps = _incidence(X, slp, A).T.tocsr(); Q += (Ps @ Ps.T).toarray().astype(np.float64); del Ps
        else:
            Pm = rel_rows(X, slp, A).T.astype(np.float32); Q += (Pm @ Pm.T).astype(np.float64); del Pm
        tzp = -th[slp][rh[slp] < R]
    rs = Q.sum(1); keep = rs > 1e-12
    if not keep.all():                                                  # изолированные события антицепи (нет связей со слоем) — вне базиса (иначе 1/√0 → nan, §818)
        Q = Q[np.ix_(keep, keep)]; A = A[keep]; nA = len(A); rs = rs[keep]
    Dm = 1 / np.sqrt(rs)
    Qraw = Q.copy() if os.environ.get('KEEPQ', '0') == '1' else None
    Q *= Dm[:, None]; Q *= Dm[None, :]
    from scipy.linalg import eigh as _eigh
    if dist: lamQ, V = _eigh(Q, check_finite=False, driver='evd')
    else: lamQ, V = _eigh(Q, overwrite_a=True, check_finite=False, driver='evr')
    tz = th[slab][rh[slab] < R]; tz = tz if tzp is None else np.r_[tz, tzp]
    def sym_w(k):
        x = np.maximum(k * tz, 1e-9); j = gamma(ds / 2 + 1) * (2 / x) ** (ds / 2) * jv(ds / 2, x); ww = np.maximum(tz, 0.05) ** (-wp)
        return np.sum(ww * tz ** (2 * ds) * j ** 2) / np.sum(ww * tz ** (2 * ds))
    ksg = np.linspace(1e-4, 8.0, 1500); svv = np.minimum.accumulate(np.array([sym_w(q) for q in ksg]))
    kk = np.minimum(np.interp(-np.clip(lamQ, svv[-1], 1.0), -svv, ksg), 3.0)
    rho_s = nA / (4 * math.pi * R ** 3 / 3); Vs = nA / rho_s
    Kg = np.linspace(0.3, 3.0, 28); ratio = np.array([(kk < K).sum() / (Vs * K ** ds / (6 * math.pi ** 2)) for K in Kg]); expd = np.array([Vs * K ** ds / (6 * math.pi ** 2) for K in Kg])
    bad = np.nonzero((expd >= 15) & ((ratio > 1.8) | (ratio < 0.55)))[0]; Kres = Kg[bad[0] - 1] if len(bad) and bad[0] > 0 else Kg[-1]
    c = A[np.argmax((P + F)[A])]; ic = int(np.nonzero(A == c)[0][0])
    out = dict(XA=X[A], xc=X[c], rhA=rh[A], V=V, kk=kk, lamQ=lamQ, ic=ic, nA=nA, rho_s=rho_s, Kres=Kres, weyl=np.c_[Kg, ratio], n=n, dh=dh, R=R, g=g,
               tA=X[A, 0], terr=np.abs(th - X[:, 0])[np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) < h - 2].mean())
    aux = dict(Q=Q, tz=tz, th=th, rh=rh, A=A, X=X, P=P, F=F, d=d, slab=slab, Qraw=Qraw)
    return out, aux


def _band(W):
    inb = W['kk'] <= float(W['Kres']); return W['V'][:, inb], W['kk'][inb]


def green(W):
    """K⁻² — резольвента лапласиана порядка (моды/k из Q): Green конечного окна (шар Неймана), БЕЗ расстояния (= точное поле, §660–662)."""
    Vb, k = _band(W); nz = k > 0.05
    return (Vb[:, nz] / k[nz] ** 2) @ Vb[:, nz].T


def field(W, coupling):
    """Точное поле ядра на событиях окна: −4π·coupling·ρ_s·K⁻²[:,ic] (без расстояния, без Λ)."""
    return -4 * np.pi * coupling * float(W['rho_s']) * green(W)[:, int(W['ic'])]


def levels(W, m, U=None, wall=5.0, wallw=1.0, nlev=8, rate=None):
    """Уровни частицы массы m в полосе мод: H=√N·diag(√(k²+m²))·√N + Vᵀ(U+стенка)V (при rate=None N=1).
    Возвращает (E−m, ⟨r⟩, состояния). nlev=None → все моды полосы. rate=1+Φ — гравитация темпом событий (G28)."""
    Vb, k = _band(W); E = np.sqrt(k ** 2 + m * m)
    rA = np.linalg.norm(W['XA'][:, 1:] - W['xc'][1:], axis=1)
    Uw = np.where(W['rhA'] > float(W['R']) - wallw, wall, 0.0) + (0 if U is None else U)
    if rate is None:
        Hb = Vb.T @ (Uw[:, None] * Vb) + np.diag(E)
    else:
        S = Vb.T @ (np.sqrt(np.maximum(np.asarray(rate, float), 0.05))[:, None] * Vb)
        Hb = S @ (E[:, None] * S) + Vb.T @ (Uw[:, None] * Vb)
    ev, EV = np.linalg.eigh(Hb)
    k_take = len(ev) if nlev is None else min(int(nlev), len(ev))
    EV = Vb @ EV[:, :k_take]
    return ev[:k_take] - m, (EV ** 2 * rA[:, None]).sum(0), EV


def evolve(W, m, psi0, ts, U=None, wall=5.0, wallw=1.0, nlev=8, rate=None):
    """ЭВОЛЮЦИЯ НА МОДАХ РЕЗОЛЬВЕНТЫ ψ(t)=Σ cₙ e^{−iEₙt}φₙ — чтение + эволюция на ФИКСИРОВАННЫХ модах окна-антицепи.
    НЕ срез-динамика: окно читается один раз и не перестраивается из вещества (перенос механизма mir.evolve в кристалл-читатель;
    срез-как-динамика §723/§770 остаётся отвергнутым). Дёшево: эволюционируются коэффициенты мод, не N³-буфер; фон фиксирован.
    nlev=None → все моды полосы (точный пролёт пакета в полосе). Возвращает ψ(t), shape (len(ts), nA)."""
    ev, _, EV = levels(W, m, U, wall, wallw, nlev, rate=rate)
    c = EV.conj().T @ np.asarray(psi0, complex)
    ts = np.asarray(ts, float)
    return np.exp(-1j * np.outer(ts, ev)) @ (EV * c).T


def yukawa(W, g_pot, mu, Kmax=None):
    """Поле Юкавы прямо из мод порядка (без расстояния σ̂): 4π·g·ρ_s·(K² + μ²)⁻¹[:, ic] (в полосе k ≤ Kmax)."""
    Vb, k = _band(W)
    if Kmax is not None:
        sel = k <= Kmax; Vb, k = Vb[:, sel], k[sel]
    return 4 * np.pi * g_pot * float(W['rho_s']) * ((Vb / (k ** 2 + mu * mu)) @ Vb[int(W['ic'])])


def pair_levels(W, m1, m2, coupling=0.0, kappa=0.0, Kmax=1.5, nlev=1, U1=None, U2=None, wall=5.0, wallw=1.0, backend=None):
    """ДВЕ ЧАСТИЦЫ СТАЦИОНАРНО НА РЕЗОЛЬВЕНТЕ (БЕЗ расстояния Dord, GPU/CPU matrix-free, G28 §898):
    одна амплитуда C(мода₁×мода₂) в полосе k ≤ Kmax; парный потенциал — точный Green порядка K⁻² со сдвигом нулевой моды
    Phi_pair = −4π(ρ_s·K⁻² + m₀). При kappa=0: заряд U = coupling·Phi_pair; при kappa>0: гравитация темпом
    N₁ = 1 + ½κm₂·Phi_pair, N₂ = 1 + ½κm₁·Phi_pair, H = √N₁·h₁·√N₁ + √N₂·h₂·√N₂.
    Возвращает (уровни − m₁ − m₂, число мод M)."""
    from goldlab.instruments.slice import gC_mean
    from goldlab.world.compute import resolve_backend
    Vb, k = _band(W); sel = k <= Kmax; Vbp = Vb[:, sel]; kp = k[sel]; Mp = Vbp.shape[1]
    wl = np.where(W['rhA'] > float(W['R']) - wallw, wall, 0.0)
    h1_np = Vbp.T @ ((wl + (0 if U1 is None else U1))[:, None] * Vbp) + np.diag(np.sqrt(kp ** 2 + m1 * m1))
    h2_np = Vbp.T @ ((wl + (0 if U2 is None else U2))[:, None] * Vbp) + np.diag(np.sqrt(kp ** 2 + m2 * m2))
    G1 = green(W); rho_s = float(W['rho_s']); m0 = gC_mean(float(W['Kres']), float(W['R']))
    Phi = -4 * np.pi * (rho_s * G1 + m0)
    use_gpu = resolve_backend(backend, fast='gpu') == 'gpu'
    if use_gpu:
        import cupy as cp
        Vbg = cp.asarray(Vbp, cp.float32); Phig = cp.asarray(Phi, cp.float32)
        h1 = cp.asarray(h1_np, cp.float32); h2 = cp.asarray(h2_np, cp.float32)
        if not kappa:
            Ug = cp.float32(coupling) * Phig
            def mv(v):
                C = cp.asarray(v.reshape(Mp, Mp), cp.float32)
                out = h1 @ C + C @ h2.T + Vbg.T @ (Ug * (Vbg @ C @ Vbg.T)) @ Vbg
                return cp.asnumpy(out.ravel()).astype(np.float64)
        else:
            s1 = cp.sqrt(cp.maximum(1.0 + cp.float32(0.5 * kappa * m2) * Phig, 0.05))
            s2 = cp.sqrt(cp.maximum(1.0 + cp.float32(0.5 * kappa * m1) * Phig, 0.05))
            Ug = cp.float32(coupling) * Phig if coupling else None
            def mv(v):
                C = cp.asarray(v.reshape(Mp, Mp), cp.float32); S = Vbg @ C @ Vbg.T
                X1 = Vbg.T @ (s1 * S) @ Vbg; X2 = Vbg.T @ (s2 * S) @ Vbg
                out = Vbg.T @ (s1 * (Vbg @ (h1 @ X1) @ Vbg.T) + s2 * (Vbg @ (X2 @ h2.T) @ Vbg.T)) @ Vbg
                if Ug is not None: out += Vbg.T @ (Ug * S) @ Vbg
                return cp.asnumpy(out.ravel()).astype(np.float64)
    else:
        E_ = lambda C: Vbp @ C @ Vbp.T; P_ = lambda S: Vbp.T @ S @ Vbp
        if not kappa:
            U = coupling * Phi
            def mv(v): C = v.reshape(Mp, Mp); return (h1_np @ C + C @ h2_np.T + P_(U * E_(C))).ravel()
        else:
            s1 = np.sqrt(np.maximum(1.0 + 0.5 * kappa * m2 * Phi, 0.05))
            s2 = np.sqrt(np.maximum(1.0 + 0.5 * kappa * m1 * Phi, 0.05))
            U = coupling * Phi if coupling else None
            def mv(v):
                C = v.reshape(Mp, Mp); S = E_(C)
                out = P_(s1 * E_(h1_np @ P_(s1 * S))) + P_(s2 * E_(P_(s2 * S) @ h2_np.T))
                if U is not None: out = out + P_(U * S)
                return out.ravel()
    ev = eigsh(LinearOperator((Mp * Mp, Mp * Mp), matvec=mv, dtype=float), k=nlev, which='SA', tol=1e-7)[0]
    return np.sort(ev) - m1 - m2, Mp



def pair_evolve(W, m1, m2, coupling, x1, k1, x2, k2, ts, Kmax=1.5, w1=1.6, w2=1.0,
                U1=None, U2=None, kappa=None, wall=5.0, wallw=1.0, dens=False, progress=None, backend=None):
    """ДВЕ ЧАСТИЦЫ ВО ВРЕМЕНИ НА ФИКСИРОВАННЫХ МОДАХ АНТИЦЕПИ (GPU/CPU, БЕЗ Dord и БЕЗ Lab31, G28 §902):
    ψ(t) = e^{−iHt}ψ₀ (ряд Чебышёва), парный потенциал — точная резольвента порядка K⁻² со сдвигом нулевой моды
    Phi_pair = −4π(ρ_s·K⁻² + m₀). Поддерживает заряд (coupling) и гравитацию темпом (kappa).
    На GPU работает в FP32 за ~5–15 с вместо ~50 мин на CPU (Lab31.pair_evolve)."""
    from goldlab.instruments.slice import gC_mean
    from goldlab.world.compute import resolve_backend
    from goldlab.world.mir import cheb, c_exp
    Vb, k = _band(W); sel = k <= Kmax; Vbp = Vb[:, sel]; kp = k[sel]; Mp = Vbp.shape[1]
    xa = W['XA'][:, 1:] - W['xc'][1:]
    wl = np.where(W['rhA'] > float(W['R']) - wallw, wall, 0.0)
    h1_np = Vbp.T @ ((wl + (0 if U1 is None else U1))[:, None] * Vbp) + np.diag(np.sqrt(kp ** 2 + m1 * m1) - (0.0 if kappa else m1))
    h2_np = Vbp.T @ ((wl + (0 if U2 is None else U2))[:, None] * Vbp) + np.diag(np.sqrt(kp ** 2 + m2 * m2) - (0.0 if kappa else m2))
    G1 = green(W); rho_s = float(W['rho_s']); m0 = gC_mean(float(W['Kres']), float(W['R']))
    Phi = -4 * np.pi * (rho_s * G1 + m0)
    def _pk(x0, k0, w):
        f = Vbp.T @ np.exp(-((xa - np.asarray(x0, float)) ** 2).sum(1) / (4 * w * w) + 1j * (xa @ np.asarray(k0, float)))
        return f / np.linalg.norm(f)
    C0 = np.outer(_pk(x1, k1, w1), _pk(x2, k2, w2))
    R = float(np.abs(np.linalg.eigvalsh(h1_np - (m1 * np.eye(Mp) if kappa else 0))).max()
              + np.abs(np.linalg.eigvalsh(h2_np - (m2 * np.eye(Mp) if kappa else 0))).max()
              + abs(coupling) * np.abs(Phi).max()) * 1.05
    if kappa:
        R += 1.05 * (m1 + m2) * abs(kappa) * max(m1, m2) * float(np.abs(Phi).max())
    use_gpu = resolve_backend(backend, fast='gpu') == 'gpu'
    out = []; D_ = []; t = 0.0
    if use_gpu:
        import cupy as cp
        Vbg = cp.asarray(Vbp, cp.float32); Phig = cp.asarray(Phi, cp.float32)
        h1 = cp.asarray(h1_np, cp.float32); h2 = cp.asarray(h2_np, cp.float32)
        C = cp.asarray(C0, cp.complex64); xa_g = cp.asarray(xa, cp.float32)
        if not kappa:
            Ug = cp.float32(coupling) * Phig
            def mv(A):
                return h1 @ A + A @ h2.T + Vbg.T @ (Ug * (Vbg @ A @ Vbg.T)) @ Vbg
        else:
            s1 = cp.sqrt(cp.maximum(1.0 + cp.float32(0.5 * kappa * m2) * Phig, 0.05))
            s2 = cp.sqrt(cp.maximum(1.0 + cp.float32(0.5 * kappa * m1) * Phig, 0.05))
            Ug = cp.float32(coupling) * Phig if coupling else None
            sh_m = cp.float32(m1 + m2)
            def mv(A):
                S = Vbg @ A @ Vbg.T; X1 = Vbg.T @ (s1 * S) @ Vbg; X2 = Vbg.T @ (s2 * S) @ Vbg
                res = Vbg.T @ (s1 * (Vbg @ (h1 @ X1) @ Vbg.T) + s2 * (Vbg @ (X2 @ h2.T) @ Vbg.T)) @ Vbg
                if Ug is not None: res += Vbg.T @ (Ug * S) @ Vbg
                return res - sh_m * A
        def _cheb_g(dt_):
            cc = c_exp(R, dt_); invR = cp.float32(1.0 / R)
            t0 = C; t1 = mv(C) * invR
            acc = cp.complex64(cc[0]) * t0 + cp.complex64(cc[1]) * t1
            for k_ in range(2, len(cc)):
                t2 = cp.float32(2.0) * mv(t1) * invR - t0
                acc += cp.complex64(cc[k_]) * t2
                t0, t1 = t1, t2
            return acc
        for tt in ts:
            if tt > t + 1e-12: C = _cheb_g(tt - t); t = tt
            S = Vbg @ C @ Vbg.T; q = cp.abs(S) ** 2; nrm = float(q.sum())
            d1 = q.sum(1) / nrm; d2 = q.sum(0) / nrm
            out.append(np.stack([cp.asnumpy(d1 @ xa_g), cp.asnumpy(d2 @ xa_g)]))
            if dens: D_.append((cp.asnumpy(d1), cp.asnumpy(d2)))
            if progress and progress(len(out) / len(ts)) is False: break
    else:
        E_ = lambda A: Vbp @ A @ Vbp.T; P_ = lambda S: Vbp.T @ S @ Vbp
        if not kappa:
            U = coupling * Phi
            def mv(A): return h1_np @ A + A @ h2_np.T + P_(U * E_(A))
        else:
            s1 = np.sqrt(np.maximum(1.0 + 0.5 * kappa * m2 * Phi, 0.05))
            s2 = np.sqrt(np.maximum(1.0 + 0.5 * kappa * m1 * Phi, 0.05))
            U = coupling * Phi if coupling else None
            def mv(A):
                S = E_(A); res = P_(s1 * E_(h1_np @ P_(s1 * S))) + P_(s2 * E_(P_(s2 * S) @ h2_np.T))
                if U is not None: res = res + P_(U * S)
                return res - (m1 + m2) * A
        C = C0
        for tt in ts:
            if tt > t + 1e-12: C = cheb(mv, R, c_exp(R, tt - t), C); t = tt
            S = E_(C); q = np.abs(S) ** 2; nrm = float(q.sum())
            d1 = q.sum(1) / nrm; d2 = q.sum(0) / nrm
            out.append(np.stack([d1 @ xa, d2 @ xa]))
            if dens: D_.append((d1, d2))
            if progress and progress(len(out) / len(ts)) is False: break
    return (np.array(out), D_) if dens else np.array(out)


def _field_grad(W, coupling, U=None, smooth=False, a_core=0.5, nb=60):
    """Радиальное поле и его градиент на событиях окна: (rA, U, dUdr). smooth — аналитическое U=−α/√(r²+a²) (без бинного
    градиента, изолирует механизм от осцилляций count-поля §768); иначе count-поле (U=None→field) с бинным радиальным градиентом."""
    xA = W['XA'][:, 1:] - W['xc'][1:]; rA = np.linalg.norm(xA, axis=1)
    if smooth:
        U = -coupling / np.sqrt(rA ** 2 + a_core ** 2); dUdr = coupling * rA / (rA ** 2 + a_core ** 2) ** 1.5
    else:
        if U is None: U = field(W, coupling)
        rb = np.linspace(1e-6, rA.max(), nb + 1); ib = np.clip(np.digitize(rA, rb) - 1, 0, nb - 1); rc = 0.5 * (rb[:-1] + rb[1:])
        Ub = np.array([U[ib == j].mean() if (ib == j).any() else np.nan for j in range(nb)])
        gok = ~np.isnan(Ub); Ub = np.interp(rc, rc[gok], Ub[gok]); dUdr = np.interp(rA, rc, np.gradient(Ub, rc))
    return rA, U, dUdr


def spin_orbit(W, m, coupling, U=None, wall=5.0, wallw=1.0, nb=60, smooth=False, a_core=0.5):
    """СПИН-СДВИГ СТАЦИОНАРНО, 2-й порядок Паули (§818/G13, «кирпич спина» §38): поправка члена Паули σ·∇U во втором
    порядке — ΔE = Σ_j ⟨0|U'(r)·r̂_j·G'(E₀)·U'(r)·r̂_j|0⟩, G' — приведённая резольвента (собственные моды без состояния 0,
    знаменатель E₀−E_n). Угловой фактор r̂_x·r̂_y = cos θ между событиями (§38: cos θ из порядка радаром, корр 0.949; здесь
    r̂ из координат окна резольвенты — согласованно с её модами). БЕЗ частотного предела pencil (§771). Возвращает (ΔE, E₀−m).
    **smooth=True** — гладкое аналитическое поле U=−coupling/√(r²+a_core²), U'=coupling·r/(r²+a_core²)^1.5: изолирует
    спин-механизм от осцилляций count-поля (§768) и даёт ЧИСТУЮ сходимость (ρ=4 R=5/7 → −0.051/−0.050, несэкранированно);
    count-поле (U=None, экранированное ~90% Λ) даёт физическое кристаллическое ~0.006 как марш single(pauli).
    Знак — конвенция (ΔE<0 = уровень ниже = сильнее связан = марш |ω| выше); спин-орбита 2p½/2p3/2 — расщепление по j."""
    Vb, k = _band(W)
    rA, U, dUdr = _field_grad(W, coupling, U, smooth, a_core, nb)
    xA = W['XA'][:, 1:] - W['xc'][1:]
    Uw = np.where(W['rhA'] > float(W['R']) - wallw, wall, 0.0) + U
    Hb = Vb.T @ (Uw[:, None] * Vb) + np.diag(np.sqrt(k ** 2 + m * m))
    ev, EVm = np.linalg.eigh(Hb); EV = Vb @ EVm; E0 = ev[0]; psi0 = EV[:, 0]
    rh = xA / np.maximum(rA, 1e-9)[:, None]; mask = np.arange(len(ev)) != 0; denom = E0 - ev[mask]
    dE = 0.0
    for j in range(3):
        Mn = EV[:, mask].T @ (dUdr * rh[:, j] * psi0)
        dE += float(np.sum(np.abs(Mn) ** 2 / denom))
    return dE, float(E0 - m)


def p_split(W, m, coupling, U=None, wall=5.0, wallw=1.0, nb=60, smooth=False, a_core=0.5, deg_tol=2e-3):
    """2p j-РАСЩЕПЛЕНИЕ СТАЦИОНАРНО, ведущий спин-орбитальный член (§652/§820, G13): H_SO=(1/2m²)(U'/r)·L·S.
    p-многообразие = первый 3-кратный квазивырожденный кластер выше основного с p-характером (малая плотность у ядра, ψ∝r);
    вырождение триплета на иррегулярном порядке = статистическая изотропия кристалла (симметрия сохраняется).
    ⟨L·S⟩=+½ (j=3/2), −1 (j=½) → расщепление E(2p3/2)−E(2p½) = (3/4m²)⟨U'/r⟩_2p > 0. Угловая алгебра SU(2) универсальна;
    радиальное ⟨U'/r⟩ — из модов резольвенты (иррегулярный порядок, без оператора импульса §653). Возвращает (split, E_2p−m, ⟨r⟩_2p).
    КОНЕЧНЫЙ МИР: протяжённый 2p (⟨r⟩~5a₀, a₀=1/(mα)) требует R≫5a₀ — на R≤12 пережат коробкой (⟨r⟩~R/2), абсолют сходится
    ~1/R³ к Дираку mα⁴/32 лишь при R~18–20 (непосильно); ЗНАК и СТРУКТУРА (j=3/2 выше j=½) робастны уже на малом мире.
    Канонический точный читатель тонкой структуры — no-pair dirac_full_crystal31 (равномерная решётка счёта); это — иррегулярный путь."""
    Vb, k = _band(W)
    rA, U, dUdr = _field_grad(W, coupling, U, smooth, a_core, nb)
    Uw = np.where(W['rhA'] > float(W['R']) - wallw, wall, 0.0) + U
    Hb = Vb.T @ (Uw[:, None] * Vb) + np.diag(np.sqrt(k ** 2 + m * m))
    ev, EVm = np.linalg.eigh(Hb); EV = Vb @ EVm
    ip = None
    for i in range(1, len(ev) - 2):
        if ev[i + 2] - ev[i] < deg_tol:
            core = sum((EV[:, j] ** 2)[rA < 0.5].sum() for j in (i, i + 1, i + 2)) / 3
            if core < 0.02: ip = i; break
    if ip is None: return float('nan'), float('nan'), float('nan')
    Upr = dUdr / np.maximum(rA, 1e-9)
    vals = [(EV[:, j] ** 2 * Upr).sum() for j in (ip, ip + 1, ip + 2)]
    split = 3.0 / (4 * m * m) * float(np.mean(vals))
    r2p = float(np.mean([(EV[:, j] ** 2 * rA).sum() for j in (ip, ip + 1, ip + 2)]))
    return split, float(ev[ip] - m), r2p


def binding(W, m, coupling, U=None, nlev=8):
    """Энергия связи ОТ ПОРОГА нулевой моды (§668, согласование конвенции с маршем §775). Резольвента K⁻² исключает нулевую
    моду → потенциал нуль-средний, сдвинут на +4π·coupling·m0 (m0=gC_mean(Kres,R) — среднее функции Грина по шару); уровни и порог
    сдвинуты одинаково, поэтому связь = 4π·coupling·m0 − (E−m), а НЕ −(E−m) (от μ — питфолл порога, ложное «не связан»).
    Марш читает связь от свободной моды (порога) — эта формула приводит резольвенту к той же конвенции. Возвращает (B, e, r)."""
    from goldlab.instruments.slice import gC_mean
    if U is None: U = field(W, coupling)
    e, r, _ = levels(W, m, U=U, nlev=nlev)
    shift = 4 * np.pi * coupling * gC_mean(float(W['Kres']), float(W['R']))
    return shift - e[0], e, r


def baryon_binding(W, mq, alpha_s, K=5, CFqq=2.0 / 3, nlev=4):
    """БАРИОН 3q цветной синглет — стационарное чтение энергии в модах антицепи (§804, C3).
    3 кварка в пространственных модах резольвенты (ИЗ ПОРЯДКА), парный цветной кулон V=−CFqq·α_s/r
    (qq-пара в цветовом синглете CFqq=2/3, не 4/3 как q-q̄), регуляция короткого расстояния зерном кристалла g.
    КВ в базисе K низших мод: цветной синглет ε_{abc} антисимметричен → пространство симметрично (нижняя мода),
    H=Σ√(k²+m²)+Σ_{i<j}V_ij, диагонализация → E3; B=3mq−E3 (порог 3 свободных кварка). Кристалл-нативно:
    НЕ марш P³ (OOM на мире R≥8, Бор радиус qq~7.5) и НЕ pencil (предел π/H §771) — энергия локализованного
    состояния; вершина выведенная (gluon_vtx), моды из антицепи, регуляция зерном g (не названный вход).
    Возвращает (B, уровни−порог). Спин (протон/Δ) — baryon_spin_split поверх той же волновой функции."""
    H, _ = _baryon_H(W, mq, alpha_s, K, CFqq)
    ev = np.linalg.eigvalsh(H)
    return 3 * mq - ev[0], ev[:nlev] - 3 * mq


def _baryon_eri(W, mq, alpha_s, K=5, CFqq=2.0 / 3, eri=True):
    """ОБЩИЕ строительные блоки бариона 3q (переиспользуются _baryon_H и baryon_spin_split, без дубля):
    моды Vb (nA,K), кинетика T=√(k²+m²), парный цветной кулон V=−CFqq·α_s/√(r²+(g/2)²) (qq-синглет, зерно g).
    eri=True → ERI-тензор K⁴ через einsum (быстрое применение, но память K⁴); eri=False → Vpot (nA,nA) вместо ERI
    (для matrix-free потенциала: применение через координаты, память nA², годится для всей полосы K)."""
    Vb, k = _band(W)
    sel = np.argsort(k)[:K]
    Vb = np.ascontiguousarray(Vb[:, sel]); k = k[sel]
    XA = W['XA'][:, 1:]
    r = np.linalg.norm(XA[:, None, :] - XA[None, :, :], axis=-1)
    g = float(W['g'])
    Vpot = -CFqq * alpha_s / np.sqrt(r * r + (0.5 * g) ** 2)
    T = np.sqrt(k * k + mq * mq)
    if not eri:
        return Vb, T, Vpot
    Bbd = np.einsum('xy,yb,yd->bdx', Vpot, Vb, Vb, optimize=True)
    ERI = np.einsum('xa,xc,bdx->abcd', Vb, Vb, Bbd, optimize=True)
    return Vb, T, ERI


def _baryon_H(W, mq, alpha_s, K=5, CFqq=2.0 / 3):
    """Плотный H бариона 3q в базисе K³ (для baryon_binding — нужны уровни), строится из _baryon_eri.
    H=Σ√(k²+m²)+Σ_{i<j}V_ij. Для больших K — baryon_spin_split (matrix-free, без плотной K⁶). Возвращает (H, Vb)."""
    Vb, T, ERI = _baryon_eri(W, mq, alpha_s, K, CFqq)
    H = np.zeros((K ** 3, K ** 3))
    for a in range(K):
        for b in range(K):
            for c in range(K):
                row = a * K * K + b * K + c
                H[row, row] += T[a] + T[b] + T[c]
                for a2 in range(K):
                    for b2 in range(K):
                        H[a2 * K * K + b2 * K + c, row] += ERI[a2, b2, a, b]   # V12
                for a2 in range(K):
                    for c2 in range(K):
                        H[a2 * K * K + b * K + c2, row] += ERI[a2, c2, a, c]   # V13
                for b2 in range(K):
                    for c2 in range(K):
                        H[a * K * K + b2 * K + c2, row] += ERI[b2, c2, b, c]   # V23
    return H, Vb


def _magnetic_contact_factor(W):
    """ДИПОЛЬНЫЙ КОНТАКТНЫЙ ФАКТОР ИЗ ПОЛЯ КРИСТАЛЛА (A6, §893) — поперечное угловое усреднение, НЕ названное 2/3.
    Магнитное поле момента спина μ из функции Грина G=K⁻² (той же, что даёт кулон): B=∇×(μ×∇G), контактная часть
    B=(2/3)μδ³. Фактор 2/3 = 1 − ⟨k̂_x²⟩, где ⟨k̂_a k̂_b⟩=δ_ab/3 — угловое усреднение поперечного обмена (изотропия 3D).
    Изотропия МЕДЯЕТСЯ из кристалла: ⟨r̂_x²⟩ по парам событий антицепи (статистическая изотропия окна, off-diag~1e-19).
    Возвращает 1−⟨r̂_x²⟩≈2/3 — контактный фактор из структуры поля. Универсальное число, но из поля, не вставка руками."""
    XA = W['XA'][:, 1:]
    dx = XA[:, 0][:, None] - XA[:, 0][None, :]
    d2 = dx * dx
    for c in (1, 2):
        dc = XA[:, c][:, None] - XA[:, c][None, :]
        d2 += dc * dc
    mask = d2 > 1e-12
    ratio = np.zeros_like(d2)
    np.divide(dx * dx, d2, out=ratio, where=mask)
    iso_xx = float(ratio.sum() / mask.sum())
    return 1.0 - iso_xx


def baryon_spin_split(W, mq, alpha_s, K=5, CFqq=2.0 / 3, mf_pot=False, backend=None):
    """СПИН-СПИН РАСЩЕПЛЕНИЕ N/Δ БАРИОНА — цветной магнитный контакт (поперечный глюон, §65/A6) поверх ТОЙ ЖЕ
    волновой функции baryon_binding (переиспользует _baryon_eri, не новый решатель). Основной уровень — MATRIX-FREE
    Ланцош (H применяется свёртками с ERI, плотная K⁶ не хранится) → масштабируется на большие K для сходимости контакта.
    mf_pot=True → потенциал ТОЖЕ matrix-free (без ERI K⁴, через координаты, память nA²) — вся полоса K влезает, но медленнее (§891).
    Спин-спиновый член Брейта—Ферми
    H_ss=Σ_{i<j}(8π/3)·CFqq·α_s/mq²·S_i·S_j·δ³(r_ij) (цветной фактор qq-синглет CFqq=2/3 → 16π/9 как §65).
    Спиновая алгебра ТОЧНА: ⟨Σ_{i<j}S_i·S_j⟩=(S_tot(S_tot+1)−3·3/4)/2 = −3/4 (N, S=½) / +3/4 (Δ, S=3/2) → разность 3/2.
    Контактная плотность ⟨δ³(r₁₂)⟩ ИЗ волновой функции кристалла: основное состояние c_{abc} (пространство симметрично,
    цвет антисимметричен), P₁₂=Σ_{x,c}|Σ_{ab}c_{abc}φ_a(x)φ_b(x)|² — вероятность кварков 1,2 на одном событии;
    ⟨δ³⟩=P₁₂·rho_s (rho_s — плотность антицепи, перевод дискретной плотности в физическую, как в поле/ERI; зерновая
    регуляция короткого расстояния — та же, что у кулона baryon_binding). Пространственная волновая функция симметрична →
    ⟨δ³⟩ одинакова для всех трёх пар. Возвращает (M_Δ−M_N, ⟨δ³⟩, B): знак Δ тяжелее, величина в единицах mq.
    НЕ спин-орбита (spin_orbit/p_split — другое взаимодействие); марш бариона OOM (§804), поэтому стационарная резольвента.
    КОЭФФИЦИЕНТ ИЗ ПОЛЯ (A6, §893): магнитный контакт = поле момента спина из функции Грина K⁻² (той же, что даёт кулон),
    B=∇×(μ×∇G), контактная часть (2/3)μδ³. Коэффициент = _magnetic_contact_factor(W)·4π·CFqq·α_s/mq², где фактор
    (1−⟨r̂_x²⟩)=2/3 ИЗМЕРЕН из изотропии кристалла (пары событий антицепи, ⟨r̂_a r̂_b⟩=δ_ab/3), 4π — нормировка связи
    (та же, что у кулона field). Число универсально (8π/3 как Брейт—Ферми), но обмен — ЧТЕНИЕ поля, не вставка руками;
    прежний геометрический «вывод» 4π·trace(δ−n̂n̂)/3 (тождество trace=2) отклонён §888 — здесь фактор мерян, не тождество.
    Контактная плотность сходится по K лишь при большом K: matrix-free Ланцош поднимает K до ~120+ (§890), контакт растёт к
    пределу ~0.0027 (на K=5 был 0.00079 — занижен втрое); остаток полного континуума/зерна → A4. Знак/механизм робастны."""
    if mf_pot:
        # потенциал ТОЖЕ matrix-free: без ERI K⁴. V_ij в координатах = умножение на Vpot; применяем
        # пара -> координаты (Vb @ c @ Vb.T), * Vpot, обратно (Vb.T @ p @ Vb). Память nA², не K⁴ → вся полоса K.
        # backend='gpu' → cupy float32 (матмулы ~15× быстрее CPU, точность контакта ~5e-7, §891); иначе numpy float64.
        Vb, T, Vpot = _baryon_eri(W, mq, alpha_s, K, CFqq, eri=False)
        from goldlab.world.compute import resolve_backend
        if resolve_backend(backend, fast='cpu') == 'gpu':
            import cupy as cp
            Vbg = cp.asarray(Vb, dtype=cp.float32); Vpg = cp.asarray(Vpot, dtype=cp.float32); Tg = cp.asarray(T, dtype=cp.float32)
            def mv(cf):
                c = cp.asarray(cf.reshape(K, K, K), dtype=cp.float32)
                out = (Tg[:, None, None] + Tg[None, :, None] + Tg[None, None, :]) * c
                for cp_ in range(K):                                  # V12
                    p = Vbg @ c[:, :, cp_] @ Vbg.T; p *= Vpg; out[:, :, cp_] += Vbg.T @ p @ Vbg
                for b in range(K):                                    # V13
                    p = Vbg @ c[:, b, :] @ Vbg.T; p *= Vpg; out[:, b, :] += Vbg.T @ p @ Vbg
                for a in range(K):                                    # V23
                    p = Vbg @ c[a, :, :] @ Vbg.T; p *= Vpg; out[a, :, :] += Vbg.T @ p @ Vbg
                return cp.asnumpy(out.ravel()).astype(np.float64)
        else:
            def mv(cf):
                c = cf.reshape(K, K, K)
                out = (T[:, None, None] + T[None, :, None] + T[None, None, :]) * c
                for cp in range(K):                                   # V12: (a,b), зритель c
                    p = Vb @ c[:, :, cp] @ Vb.T; p *= Vpot; out[:, :, cp] += Vb.T @ p @ Vb
                for b in range(K):                                    # V13: (a,c), зритель b
                    p = Vb @ c[:, b, :] @ Vb.T; p *= Vpot; out[:, b, :] += Vb.T @ p @ Vb
                for a in range(K):                                    # V23: (b,c), зритель a
                    p = Vb @ c[a, :, :] @ Vb.T; p *= Vpot; out[a, :, :] += Vb.T @ p @ Vb
                return out.ravel()
    else:
        Vb, T, ERI = _baryon_eri(W, mq, alpha_s, K, CFqq)
        E = ERI.reshape(K * K, K * K)
        def mv(cf):
            c = cf.reshape(K, K, K)
            out = (T[:, None, None] + T[None, :, None] + T[None, None, :]) * c
            out += (E @ c.reshape(K * K, K)).reshape(K, K, K)                                          # V12
            out += (E @ c.transpose(0, 2, 1).reshape(K * K, K)).reshape(K, K, K).transpose(0, 2, 1)    # V13
            out += (E @ c.transpose(1, 2, 0).reshape(K * K, K)).reshape(K, K, K).transpose(2, 0, 1)    # V23
            return out.ravel()
    ev, evec = eigsh(LinearOperator((K ** 3,) * 2, matvec=mv, dtype=float), k=1, which='SA', tol=1e-8, return_eigenvectors=True)
    c = evec[:, 0].reshape(K, K, K)
    Txc = np.einsum('xa,xb,abc->xc', Vb, Vb, c, optimize=True)
    P12 = float(np.sum(np.abs(Txc) ** 2))
    contact = P12 * float(W['rho_s'])
    coef = _magnetic_contact_factor(W) * 4 * math.pi * CFqq * alpha_s / (mq * mq)   # фактор из поля (изотропия) × 4π (нормировка связи как у кулона)
    split = coef * contact * 1.5
    return split, contact, 3 * mq - ev[0]


def atom_fci(W, m, alpha, Z, N, nb=10, nroots=2, wall=5.0, wallw=1.0, hierarchy=False, ncore=2):
    """МНОГОЭЛЕКТРОННЫЙ АТОМ — точное чтение энергии FCI в модах антицепи (§805, G5b перенос FCI из slice4 MANY).
    N электронов + ядро Z: орбитали из H=diag(√(k²+m²))+Vᵀ(Z·field+стенка)V (резольвента из порядка),
    e–e отталкивание ТЕМ ЖЕ Green K⁻² (eri=R_@(4πα·ρ_s·G1)@R_.T — кристалл-нативно, не названное 1/r),
    полная КВ в детерминантах со спином (physics/fci.fci, Sz2=N%2). НЕ марш P×P/P³ (механизм) и НЕ pencil
    (предел π/H) — стационарная энергия локализованного состояния, робастно. Связь от порога нулевой моды (§775):
    B = 4πα·m0·(N·Z − N(N−1)/2) − (E−N·m) (ядерный сдвиг N·Z на электрон, e–e нуль-средний −N(N−1)/2 на пару;
    при N=1,Z=1 сводится к binding). Возвращает (B, уровни−N·m). He: Z=2,N=2; Li: Z=3,N=3.
    hierarchy=True (§852): ЗАМОРОЖЕННЫЙ ОСТОВ ncore электронов (ncore//2 дважды занятых орбиталей, 1s²) как фон,
    валентные N−ncore в Хартри−обмен поле остова (кристалл-нативный eri, без расходимости 1/dist); чистые собственные
    состояния резольвенты (не маршевый пакет). Li ncore=2: B=2.348 vs полный FCI 2.382 (Δ−1.4% — корреляция остов-валентный).
    Полный FCI (hierarchy=False) остаётся для сверки. Параметр эксперимента: оба режима доступны."""
    from goldlab.physics import fci as FC
    from goldlab.instruments.slice import gC_mean
    Vb, k = _band(W)
    G1 = green(W); rho_s = float(W['rho_s'])
    E_ = np.sqrt(k ** 2 + m * m)
    Uw = np.where(W['rhA'] > float(W['R']) - wallw, wall, 0.0) + Z * field(W, alpha)
    ev, EVb = np.linalg.eigh(Vb.T @ (Uw[:, None] * Vb) + np.diag(E_))
    Orb = Vb @ EVb[:, :nb]
    R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1)
    eri = (R_ @ (4 * np.pi * alpha * rho_s * G1) @ R_.T).reshape(nb, nb, nb, nb)
    if hierarchy:   # §852: ЗАМОРОЖЕННЫЙ ОСТОВ — nc дважды занятых орбиталей (1s²) фон, валентные в Хартри−обмен поле остова
        nc = ncore // 2; core = range(nc); Nval = N - ncore; nv = nb - nc
        E_core = 2 * sum(ev[c] for c in core) + sum(2 * eri[c, c, d, d] - eri[c, d, d, c] for c in core for d in core)
        hv = np.diag(ev[nc:nb]).astype(complex if np.iscomplexobj(eri) else float)   # валентный h = кинетика+ядро + поле остова
        for i in range(nv):
            for j in range(nv):
                hv[i, j] += sum(2 * eri[nc + i, nc + j, c, c] - eri[nc + i, c, c, nc + j] for c in core)   # Хартри−обмен остова (кристалл-нативный eri)
        if Nval <= 0:
            E_val = 0.0
        elif Nval == 1:
            E_val = float(np.linalg.eigh(0.5 * (hv + hv.conj().T))[0][0])   # 1 валентный — чистое собственное состояние
        else:
            E_val = FC.fci(hv, eri[nc:nb, nc:nb, nc:nb, nc:nb], Nval, Sz2=Nval % 2, nroots=1)[0][0]
        Es = np.array([E_core + E_val])
    else:
        Es = FC.fci(ev[:nb], eri, N, Sz2=N % 2, nroots=nroots)[0] if N > 1 else ev[:nroots]
    m0 = gC_mean(float(W['Kres']), float(W['R']))
    shift = 4 * np.pi * alpha * m0 * (N * Z - N * (N - 1) / 2)
    return shift - (Es[0] - N * m), Es - N * m


def green4(W):
    """K⁻⁴ — бигармоническая резольвента (конфайнмент, §6 K⁻⁴=(−Δ)⁻²): (V/k⁴)@Vᵀ в полосе, нулевая мода убрана."""
    Vb, k = _band(W); nz = k > 0.05
    return (Vb[:, nz] / k[nz] ** 4) @ Vb[:, nz].T


def h2_states(W, m, alpha, Rsep, nb=8, nroots=2, wall=5.0, wallw=1.0):
    """МОЛЕКУЛА H₂ — ВОЛНОВАЯ ФУНКЦИЯ для показа (§869, G28): та же FCI, что h2_binding (ОДИН расчёт на прибор+показ),
    но отдаёт орбитали/CI-вектор/детерминанты + состояния атомов H у каждого ядра — из них строятся плотности/связь/корреляция
    (h2show_crystal31). Второе ядро — событие антицепи на пространственном разносе ~Rsep от центра (локализация, не поле).
    Энергии — h2_binding поверх этого. Кристалл-нативно (моды/Green из порядка)."""
    from goldlab.physics import fci as FC
    Vb, k = _band(W)
    G1 = green(W); rho_s = float(W['rho_s']); ic = int(W['ic'])
    d = np.linalg.norm(W['XA'][:, 1:] - W['XA'][ic, 1:], axis=1)
    cand = np.nonzero((d > 0.5) & (W['rhA'] < float(W['R']) - wallw))[0]
    b = int(cand[np.argmin(np.abs(d[cand] - Rsep))])
    E_ = np.sqrt(k ** 2 + m * m); wl = np.where(W['rhA'] > float(W['R']) - wallw, wall, 0.0)
    def atom(j):
        Uj = wl - 4 * np.pi * alpha * rho_s * G1[:, j]
        evj, EVj = np.linalg.eigh(Vb.T @ (Uj[:, None] * Vb) + np.diag(E_))
        return float(evj[0]), Vb @ EVj[:, 0]
    eA, oA = atom(ic); eB, oB = atom(b)
    Ue = wl - 4 * np.pi * alpha * rho_s * (G1[:, ic] + G1[:, b])
    ev, EVb = np.linalg.eigh(Vb.T @ (Ue[:, None] * Vb) + np.diag(E_))
    Orb = Vb @ EVb[:, :nb]
    R_ = np.einsum('xi,xj->ijx', Orb, Orb).reshape(nb * nb, -1)
    eri = (R_ @ (4 * np.pi * alpha * rho_s * G1) @ R_.T).reshape(nb, nb, nb, nb)
    w2, c2, dets = FC.fci(ev[:nb], eri, 2, Sz2=0, nroots=nroots)
    Vnn = 4 * np.pi * alpha * rho_s * G1[ic, b]
    return dict(ic=ic, b=b, Rsep=float(d[b]), ev=ev, Orb=Orb, eri=eri, w2=w2, c2=c2, dets=dets,
                Vnn=float(Vnn), eA=eA, oA=oA, eB=eB, oB=oB)


def h2_binding(W, m, alpha, Rsep, nb=10, nroots=2, wall=5.0, wallw=1.0):
    """МОЛЕКУЛА H₂ — 2 ядра + 2 электрона, точное чтение FCI резольвентой (§807, G25, порт slice4 H2).
    Второе ядро — событие антицепи на пространственном разносе ~Rsep от центра (ic); поле 2 центров
    Ue=−4πα·ρ_s·(G1[:,ic]+G1[:,b]), e–e тем же K⁻², отталкивание ядер Vnn=4πα·ρ_s·G1[ic,b].
    FCI 2e (Sz2=0, синглет/триплет). Возвращает (E(H₂)−2E(H) синглет, триплет, R) — энергия диссоциации
    (отрицательная = связана); E(H) — тот же прибор, одно ядро. Расчёт — h2_states (один на прибор+показ §869)."""
    s = h2_states(W, m, alpha, Rsep, nb=nb, nroots=nroots, wall=wall, wallw=wallw)
    return s['w2'][0] + s['Vnn'] - 2 * s['eA'], s['w2'][1] + s['Vnn'] - 2 * s['eA'], s['Rsep']


def qq_binding(W, mq, alpha_s, sigma, nb=8, wall=5.0, wallw=1.0):
    """КВАРКОНИЙ q-q̄ — Корнелл одним оператором порядка (§807, G25, порт slice4 QQ): кулон K⁻² (C_F·α_s)
    + конфайнмент K⁻⁴ (σ), кинетика 2√(k²+mq²). U=−4π·ρ_s·((4α_s/3)·G1[:,ic]+2σ·G2[:,ic])+стенка.
    Возвращает уровни M−2mq (статический кварконий; марш pair_color — динамический механизм, qqengine31)."""
    Vb, k = _band(W)
    G1 = green(W); G2 = green4(W); rho_s = float(W['rho_s']); ic = int(W['ic'])
    E_ = 2 * np.sqrt(k ** 2 + mq * mq)
    U = np.where(W['rhA'] > float(W['R']) - wallw, wall, 0.0) - 4 * np.pi * rho_s * ((4 * alpha_s / 3) * G1[:, ic] + 2 * sigma * G2[:, ic])
    ev = np.linalg.eigvalsh(Vb.T @ (U[:, None] * Vb) + np.diag(E_))
    return ev[:nb] - 2 * mq
