"""СРЕЗ — «сейчас» мира 3+1, целиком из порядка (журнал track31-doc §6; перенесено из instruments/slice.py, §514): часть мира, а не прибор.
Счёты прошлого и будущего P, F (без полной n×n) → размерность d̂ → t̂, r̂ тождеством ромба; срез — максимальная антицепь по |t̂|; оператор «общее будущее» Q
в слое T; моды среза и k(λ) по символу любой размерности (энергия моды √(k² + m²) — оболочка из счёта, §3–4); расстояния на срезе из порядка (σ̂).
Самая длинная цепочка — мировая линия (ядро атома, вставленная частица)."""
import os, math, numpy as np
from scipy.special import jv, gamma
from scipy.optimize import brentq

def rel_rows(X, rows, cols=None, chunk=800):
    """C[rows][:, cols] (a ≺ b) по кускам."""
    if getattr(X, 'bits', None) is not None:                                   # мир с массой: порядок — путь по срезу (world.bent.Ordered, §527)
        if not X.ok(): raise ValueError('порядок мира не совпадает с массивом (выборка или перестановка событий)')
        from goldlab.world.bent import rel_bits
        cols = np.arange(len(X)) if cols is None else np.asarray(cols); out = np.zeros((len(rows), len(cols)), bool)
        for b in range(0, len(cols), 4000): out[:, b:b + 4000] = rel_bits(X.bits, len(X), np.asarray(rows), cols[b:b + 4000])
        return out
    if X.shape[1] > 4: raise ValueError('события на изогнутом срезе без порядка мира: порядок — путь по срезу (world.bent.world_on_cut), а не прямая в объемлющем')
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

def slice_build(rho, h, R, T, cache=None, X=None, full=False):
    """[порядок] мир ядра (gold31, ромб высоты 2h) → счёты P, F; d̂ → d; t̂, r̂ счётом; срез — максимальная антицепь по |t̂|; оператор «общее будущее» Q в слое T;
    моды и k(λ) по символу; расстояния из порядка (обращение Q через объём линзы + кратчайший путь). Кэш — по пути cache."""
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); return {k: z[k] for k in z.files}
    if X is None: X = _Wd().gold31(rho, 'diamond', H=2 * h).X                # мир ядра; X может прийти и готовым (изогнутый срез — bent_world), столбцы: t, затем все пространственные
    if getattr(X, 'bits', None) is None: X = X[np.argsort(X[:, 0], kind='stable')]                # мир с порядком (Ordered) уже по времени
    else:                                                                    # мир с массой: ромб — интервал его собственного порядка (первое ≺ x ≺ последнее), а не ромб координат вложения;
        X = X.interval(); h = brentq(lambda q: rho * vol(4, 2 * q) - len(X), 1e-3, 1e3)   # полувысота — из числа событий (собственный 4-объём), §536
    n = len(X); g = rho ** -0.25
    P, F = world_counts(X); dh = mm_dim_from(P, n); d = 4 if X.shape[1] >= 4 else X.shape[1]; ds = d - 1     # размерность — свойство мира (3+1), d̂ — только для сверки (§536)
    tb2 = (2 * h) ** 2 * ((P + 0.5) / n) ** (2 / d); tt2 = (2 * h) ** 2 * ((F + 0.5) / n) ** (2 / d); th = (tb2 - tt2) / (4 * h); rh = np.sqrt(np.maximum((th + h) ** 2 - tb2, 0))
    cand = np.nonzero((np.abs(th) < 1.5 * g) & (rh < R + 2))[0]; cand = cand[np.argsort(np.abs(th[cand]))]
    Cc = rel_rows(X, cand, cand); rel = Cc | Cc.T; blocked = np.zeros(len(cand), bool); ch = []
    for i in range(len(cand)):
        if not blocked[i]: ch.append(i); blocked |= rel[i]; blocked[i] = True
    A = cand[np.array(ch)]; A = A[rh[A] < R]; nA = len(A); del Cc, rel
    slab = np.nonzero((th > 0) & (th <= T) & (rh < R + T + 0.5))[0]; Fm = rel_rows(X, A, slab).astype(np.float32)
    wp = float(os.environ.get('WP', '0')); wz = np.maximum(th[slab], 0.05) ** (-wp)          # вес события слоя t^{−p}: ближние к срезу несут разрешение
    Q = ((Fm * wz[None, :].astype(np.float32)) @ Fm.T).astype(np.float64); del Fm
    tzp = None
    if os.environ.get('SYMT', '0') == '1':                                  # симметрично во времени: + общее прошлое в слое той же толщины
        slp = np.nonzero((th < 0) & (th >= -T) & (rh < R + T + 0.5))[0]; Pm = rel_rows(X, slp, A).T.astype(np.float32); Q += (Pm @ Pm.T).astype(np.float64); del Pm
        tzp = -th[slp][rh[slp] < R]
    rs = Q.sum(1); Dm = 1 / np.sqrt(rs); lamQ, V = np.linalg.eigh(Dm[:, None] * Q * Dm[None, :])
    tz = th[slab][rh[slab] < R]; tz = tz if tzp is None else np.r_[tz, tzp]
    from scipy.special import jv, gamma
    def sym_w(k):
        x = np.maximum(k * tz, 1e-9); j = gamma(ds / 2 + 1) * (2 / x) ** (ds / 2) * jv(ds / 2, x); ww = np.maximum(tz, 0.05) ** (-wp)
        return np.sum(ww * tz ** (2 * ds) * j ** 2) / np.sum(ww * tz ** (2 * ds))
    ksg = np.linspace(1e-4, 8.0, 1500); svv = np.minimum.accumulate(np.array([sym_w(q) for q in ksg]))
    kk = np.minimum(np.interp(-np.clip(lamQ, svv[-1], 1.0), -svv, ksg), 3.0)
    rho_s = nA / (4 * math.pi * R ** 3 / 3); Vs = nA / rho_s
    Kg = np.linspace(0.3, 3.0, 28); ratio = np.array([(kk < K).sum() / (Vs * K ** ds / (6 * math.pi ** 2)) for K in Kg]); expd = np.array([Vs * K ** ds / (6 * math.pi ** 2) for K in Kg])
    bad = np.nonzero((expd >= 15) & ((ratio > 1.8) | (ratio < 0.55)))[0]; Kres = Kg[bad[0] - 1] if len(bad) and bad[0] > 0 else Kg[-1]
    # расстояния на срезе из порядка (для H₂: где второе ядро; и для проверок)
    from scipy.sparse.csgraph import shortest_path
    from scipy.sparse import csr_matrix
    lens = lambda t, sg: np.where(sg < 2 * t, math.pi * (4 * t + sg) * (2 * t - sg) ** 2 / 12, 0.0)
    sgg = np.linspace(0, 2 * T, 400); fz = np.array([lens(tz, q).sum() for q in sgg]) / lens(tz, 0.0).sum()
    Qn = Q / np.sqrt(np.outer(Q.diagonal(), Q.diagonal())); Sn = np.interp(-Qn, -fz, sgg); near = (Qn > 0) & (Sn < 2 * T - 2.0); np.fill_diagonal(near, False); del Qn
    Dord = shortest_path(csr_matrix(np.where(near, Sn, 0.0)), method='D', directed=False); del Sn
    c = A[np.argmax((P + F)[A])]; ic = int(np.nonzero(A == c)[0][0])
    s0 = Dord[:, ic]; cal = (rh[A] > 2) & (rh[A] < R - 1) & np.isfinite(s0) & (s0 > 0); Dord *= np.median(rh[A][cal] / s0[cal])
    out = dict(XA=X[A], xc=X[c], rhA=rh[A], V=V, kk=kk, lamQ=lamQ, Dord=Dord, ic=ic, nA=nA, rho_s=rho_s, Kres=Kres, weyl=np.c_[Kg, ratio], n=n, dh=dh, R=R, g=g,
               tA=X[A, 0], terr=np.abs(th - X[:, 0])[np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) < h - 2].mean())
    if os.environ.get('KEEPQ') == '1': out['Q'] = Q                         # оператор «общее будущее» целиком (для чтения его ядра на решётке счёта, блок Д)
    for tq in [v for v in os.environ.get('QT', '').split(',') if v]:              # тот же срез, оператор в более тонких слоях (блок Д: разрешение оператора порядка)
        sl2 = np.nonzero((th > 0) & (th <= float(tq)) & (rh < R + float(tq) + 0.5))[0]; F2 = rel_rows(X, A, sl2).astype(np.float32); out['Q_' + tq] = (F2 @ F2.T).astype(np.float64)
        if os.environ.get('KEEPF') == '1': out['F_' + tq] = F2; out['XF_' + tq] = X[sl2]      # сама инцидентность «узел среза → событие слоя» (блок Д2б); места — только для сверки
        if os.environ.get('KEEPL') == '1':                                              # только СВЯЗИ порядка: узел ≺ событие и между ними нет событий (блок Д2б)
            Cs_ = rel_rows(X, sl2, sl2).astype(np.float32); thr_ = (F2 @ Cs_) > 0; out['L_' + tq] = (F2 > 0) & ~thr_; del Cs_
        if os.environ.get('KEEPP') == '1':                                              # то же для прошлого слоя: событие под срезом → узел (блок Д2б, «прошлое + будущее»)
            sp2 = np.nonzero((th < 0) & (th >= -float(tq)) & (rh < R + float(tq) + 0.5))[0]; out['P_' + tq] = rel_rows(X, sp2, A).T.astype(np.float32)
    if full: out.update(X=X, P=P, F=F, th=th, rh=rh, A=A, d=d)              # весь кусок мира: события и счёты (для файла мира, world.store)
    if cache: np.savez(cache, **out)
    return out


def _Wd():
    from goldlab.world import regions as Wd
    return Wd
