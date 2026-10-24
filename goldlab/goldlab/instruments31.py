"""ПРИБОРЫ 3+1 — способы смотреть на мир ядра, собранные функциями (журнал `track31-doc` §1–17; правило — `СТАРТ.md`, «ядро / приборы / прогоны»).

Ядро (`core.py`) — это весь мир: событие есть ⟺ тень в шаре; i раньше j ⟺ j − i в конусе. Здесь ничего про мир не добавляется — только чтение.
Каждая функция помечена, к какому слою она относится:
  [порядок]  — читает только отношение «раньше» и счёт событий (срез-антицепь, расстояния из счёта, координата счёта);
  [решётка]  — операторы решётки счёта: после координаты счёта срез — ровная кубическая решётка шага ā = ρ_s^{−1/3}, а −Δ, (−Δ)⁻¹, (−Δ)⁻²,
               импульс — её собственные (точный импульс решётки = Фурье, полоса — куб |p_i| < π/ā);
  [решатель] — линейная алгебра без физики (Ланцош, резольвента, сопряжённые градиенты, точная эволюция мод);
  [эталон]   — непрерывные формулы и численные решения — ТОЛЬКО для сверки, в физику прогона не входят.
Подгоночных параметров нет: всё, что задаётся, — условия опыта (масса, связь, окно, размер мира) и перечислено в experiments.HAND.
Прогоны (`scripts/*.py`) только задают условия, вызывают эти функции и печатают; опыты (`experiments.py`) запускают прогоны и сравнивают с эталоном."""
import os, sys, math, numpy as np
import scipy.fft as sf
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh, minres, cg
from scipy.linalg import eigh_tridiagonal
from scipy.special import spherical_jn, spherical_yn, eval_legendre
from numpy.polynomial.legendre import leggauss
_SCR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scripts')
if _SCR not in sys.path: sys.path.insert(0, _SCR)
W = int(os.environ.get('WORKERS', '2')); CF = 4 / 3
K_OUT = 0.336872   # [решётка] (1/π²)∫_вне зоны d³q/q⁴: (−Δ)⁻² решётки = σr − K·σā вдали
I_C = 2.4427       # [решётка] (1/2π²)∫_зона d³q/q²: (−Δ)⁻¹ решётки в нуле, G(0) = I/ā

# =============================== [порядок] ===============================
def slice_from_order(rho, h, R, T=3.0, cache=None):
    """[порядок] срез-антицепь из мира ядра: события среза, расстояния из счёта (общее будущее + кратчайший путь), плотность ρ_s (= slice_build)."""
    return slice_build(rho, h, R, T, cache or '')

def count_sites(B):
    """[порядок] координата счёта (count3d): шкалирование расстояний из порядка → оптимальное сопоставление узлам Z³·ā."""
    nA = int(B['nA']); ic = int(B['ic']); rho_s = float(B['rho_s']); D = B['Dord']
    D = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, np.nan))); J = np.eye(nA) - 1.0 / nA; Bm = -0.5 * J @ (D ** 2) @ J
    w, U = np.linalg.eigh(Bm); xh = U[:, ::-1][:, :3] * np.sqrt(np.maximum(w[::-1][:3], 0)); xh -= xh[ic]
    a = rho_s ** (-1 / 3); M = int(math.ceil(float(B['R']) / a)) + 3; gr = np.arange(-M, M + 1)
    S = np.stack(np.meshgrid(gr, gr, gr, indexing='ij'), -1).reshape(-1, 3); S = S[np.argsort(np.linalg.norm(S, axis=1), kind='stable')][:nA]
    ri, cj = linear_sum_assignment(((xh[:, None, :] - a * S[None, :, :]) ** 2).sum(-1)); site = np.empty((nA, 3), int); site[ri] = S[cj]; site -= site[ic]
    return site, a

def lattice_check(z):
    """[порядок + прибор сверки] качество решётки счёта: спектр шкалирования, сдвиг до узлов, соседство; настоящие места — только для сверки."""
    nA = int(z['nA']); ic = int(z['ic']); rho_s = float(z['rho_s']); D = z['Dord'].copy(); R = float(z['R'])
    D = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, np.nan))); J = np.eye(nA) - 1.0 / nA; Bm = -0.5 * J @ (D ** 2) @ J
    w, U = np.linalg.eigh(Bm); w = w[::-1]; U = U[:, ::-1]; xh = U[:, :3] * np.sqrt(np.maximum(w[:3], 0)); xh -= xh[ic]
    a = rho_s ** (-1 / 3); M = int(math.ceil(R / a)) + 3; gr = np.arange(-M, M + 1)
    S = np.stack(np.meshgrid(gr, gr, gr, indexing='ij'), -1).reshape(-1, 3); S = S[np.argsort(np.linalg.norm(S, axis=1), kind='stable')][:nA]
    ri, cj = linear_sum_assignment(((xh[:, None, :] - a * S[None, :, :]) ** 2).sum(-1)); site = np.empty((nA, 3), int); site[ri] = S[cj]; site -= site[ic]
    disp = np.linalg.norm(xh - a * site, axis=1) / a
    Dn = D + np.diag(np.full(nA, np.inf)); near = np.argsort(Dn, axis=1)[:, :6]
    lat = (np.abs(site[:, None, :] - site[None, :, :]).sum(-1) == 1)
    inner = np.linalg.norm(site, axis=1) * a < R - 1.5                                         # вдали от края (у края соседей меньше)
    fid = np.mean([lat[i, near[i]].sum() / max(lat[i].sum(), 1) for i in np.nonzero(inner)[0]])
    X = z['XA'][:, 1:] - z['xc'][1:]; Y = a * site.astype(float)                               # прибор: настоящие места (только здесь)
    Uu, Sg, Vt = np.linalg.svd(Y.T @ X); Rot = Uu @ Vt; dev = np.linalg.norm(Y @ Rot - X, axis=1) / a
    sc = Sg.sum() / (Y ** 2).sum(); dev2 = np.linalg.norm(sc * Y @ Rot - X, axis=1) / a                       # с масштабом: гладкая часть (шкала) отделена
    nb = np.argwhere(np.triu(lat)); rel = np.linalg.norm((X[nb[:, 0]] - X[nb[:, 1]]), axis=1) / a                # соседи по решётке: настоящее расстояние, в ā
    return dict(sc=sc, dev2=(np.sqrt((dev2 ** 2).mean()), np.sqrt((dev2[inner] ** 2).mean())), nbd=(rel.mean(), rel.std()),n=nA, R=R, rho=rho_s, a=a, w=w[:5] / w[0], disp=(disp.mean(), disp.max()), fid=fid, dev=(np.sqrt((dev ** 2).mean()), np.sqrt((dev[inner] ** 2).mean()), dev.max()))

# --------------------------- чтение порядка: счёт, размерность, срез, моды среза (из scripts/slice3.py, slice4.py) ---------------------------

from scipy.special import jv, j1, gamma, sici
from scipy.optimize import brentq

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

def slice_build(rho, h, R, T, cache=None, X=None):
    """[порядок] мир ядра (gold31, ромб высоты 2h) → счёты P, F; d̂ → d; t̂, r̂ счётом; срез — максимальная антицепь по |t̂|; оператор «общее будущее» Q в слое T;
    моды и k(λ) по символу; расстояния из порядка (обращение Q через объём линзы + кратчайший путь). Кэш — по пути cache."""
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); return {k: z[k] for k in z.files}
    if X is None: X = _Wd().gold31(rho, 'diamond', H=2 * h).X                # мир ядра; X может прийти и готовым (изогнутый срез — bent_world), столбцы: t, затем все пространственные
    X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X); g = rho ** -0.25
    P, F = world_counts(X); dh = mm_dim_from(P, n); d = round(dh); ds = d - 1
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
    if cache: np.savez(cache, **out)
    return out

def ball_mean(f, R):
    """[эталон] шар Неймана — только сверка."""
    r = np.linspace(1e-6, R, 20001); return np.trapezoid(f(r) * r * r, r) / np.trapezoid(r * r, r)

def gC_ref(K, R):
    """[эталон] шар Неймана — только сверка."""
    f = lambda r: sici(K * r)[0] / (2 * math.pi ** 2 * np.maximum(r, 1e-9)) + r * r / (8 * math.pi * R ** 3)
    m0 = ball_mean(f, R); return lambda r: np.where(r > 1e-9, f(np.maximum(r, 1e-9)), K / (2 * math.pi ** 2) + 0.0) - m0

def g2_ref(R):
    """[эталон] шар Неймана — только сверка."""
    f = lambda r: -r / (8 * math.pi) - r ** 4 / (160 * math.pi * R ** 3) + 3 * r * r / (40 * math.pi * R)
    m0 = ball_mean(f, R); return lambda r: f(r) - m0

def bent_world(M, r0, h, rho, seed=0, omega=0.4, cut=None):
    """[мир] тот же кристалл, срез изогнут: Σ — внешность Шварцшильда, вложенная в объемлющее R^{1,7} следа золотой решётки (вариант Фронсдала с поворотом,
    `bentcut-doc`, goldlab/ext/blackcut.py): T = t, (x, y, z) = r n̂, x′ + iy′ = A(r)e^{iωt}, z′ = B(r) — индуцированная метрика точно Шварцшильд (M — условие опыта).
    Событие есть ⟺ нормальное смещение от Σ и T′ в шаре окна (как в ядре); положение — проекция на Σ. Мир — ромб |t| + |x − c| ≤ h около c = (0, r0, 0, 0).
    Возвращает события в объемлющих координатах (T, x, y, z, x′, y′, z′): порядок — то же правило «разность в конусе», но в объемлющем пространстве (хорда);
    при M = 0 это ровно ядро 3+1. Ось x — радиальная через центр мира."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ext')); os.environ.setdefault('OMEGA', str(omega))
    import blackcut as BC
    from gold4 import r_for_density as rfd
    hole = (BC.Hole(M, omega) if M > 0 else BC.Hole(0.0, omega)) if cut is None else _TabHole(cut, omega); rs = np.random.default_rng(seed)
    c = np.array([0.0, r0, 0.0, 0.0])
    def pref(Xa, mg): return np.abs(Xa[:, 0]) + np.linalg.norm(Xa[:, 1:] - c[1:], axis=1) <= h + mg
    Lm = BC.lattice_iso(rs); sh = np.concatenate([rs.uniform(0, 400, 4), rs.uniform(-3, 3, 4)])
    Xa = BC.gen_points_frame(hole, c, h, np.eye(4), Lm, sh, rfd(rho), pref, disp=(0.75 if M > 0 else 0.05))
    return hole.surf(Xa[:, 0], Xa[:, 1:4]) if (M > 0 or cut is not None) else np.concatenate([Xa, np.zeros((len(Xa), 3))], 1)

def rt_cut(M, omega, dA, r_in=1.8, r_out=16.0, n=700):
    """[мир] срез по закону Редже — Тейтельбойма (экстремум действия по форме, вакуум): винтовой класс, начальные данные Шварцшильда при r_in с отклонением
    δA/A (материя вложения — свободная функция, `slice-doc` §2–6); интегрирование наружу (goldlab/ext/rt_ode.py). Возвращает таблицу r, A, A′, B′, B, f, h."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ext')); import rt_ode as RT
    A, Ap, Bp, App, Bpp = RT.schw(r_in, M, omega); st = np.array([A * (1 + dA), Ap, Bp]); guess = np.array([App, Bpp])
    rs = np.linspace(r_in, r_out, n); hh = rs[1] - rs[0]; tab = [(r_in, *st)]
    for r in rs[:-1]:
        def der(rr, ss, g):
            acc, _ = RT.step_acc(rr, ss, omega, g); return np.array([ss[1], acc[0], acc[1]]), acc
        k1, acc = der(r, st, guess); guess = acc; k2, _ = der(r + hh / 2, st + hh / 2 * k1, guess); k3, _ = der(r + hh / 2, st + hh / 2 * k2, guess); k4, _ = der(r + hh, st + hh * k3, guess)
        st = st + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4); tab.append((r + hh, *st))
    T = np.array(tab); Bc = np.concatenate([[0.0], np.cumsum(0.5 * (T[1:, 3] + T[:-1, 3]) * np.diff(T[:, 0]))])
    f = 1 - omega ** 2 * T[:, 1] ** 2; h = 1 + T[:, 2] ** 2 + T[:, 3] ** 2
    return dict(r=T[:, 0], A=T[:, 1], Ap=T[:, 2], Bp=T[:, 3], B=Bc, f=f, h=h, M=M, dA=dA)

def split_cut(Mf, Mh, omega=0.4, r_in=1.8, r_out=16.0, n=1400):
    """[мир, калибровка прибора] развязанный срез: ход часов f = 1 − 2M_f/r и пространство h = 1/(1 − 2M_h/r) задаются НЕЗАВИСИМО (вложение винтом:
    A = √(1 − f)/ω, B′ = √(h − 1 − A′²)). Не решение уравнений — мир для проверки, что видит каждый прибор (Φ и Ψ порознь)."""
    r = np.linspace(r_in, r_out, n); f = 1 - 2 * Mf / r; h = 1 / (1 - 2 * Mh / r); A = np.sqrt(1 - f) / omega; Ap = np.gradient(A, r)
    Bp = np.sqrt(np.maximum(h - 1 - Ap ** 2, 0)); B = np.concatenate([[0.0], np.cumsum(0.5 * (Bp[1:] + Bp[:-1]) * np.diff(r))])
    assert (h - 1 - Ap ** 2).min() > 0, 'вложение невозможно: A′² > h − 1'
    return dict(r=r, A=A, Ap=Ap, Bp=Bp, B=B, f=1 - omega ** 2 * A ** 2, h=1 + Ap ** 2 + Bp ** 2, M=max(Mf, Mh), dA=None)

class _TabHole:
    """срез из таблицы (rt_cut) — тот же интерфейс, что Hole в goldlab/ext/blackcut.py."""
    def __init__(s, cut, w): s.c = cut; s.w = w; s.M = cut['M']
    def A(s, r): return np.interp(r, s.c['r'], s.c['A'])
    def Ap(s, r): return np.interp(r, s.c['r'], s.c['Ap'])
    def Bp(s, r): return np.interp(r, s.c['r'], s.c['Bp'])
    def B(s, r): return np.interp(r, s.c['r'], s.c['B'])
    def surf(s, t, X):
        r = np.linalg.norm(X, axis=-1); A = s.A(r)
        return np.concatenate([t[..., None], X, (A * np.cos(s.w * t))[..., None], (A * np.sin(s.w * t))[..., None], s.B(r)[..., None]], -1)
    def tangents(s, t, X):
        r = np.linalg.norm(X, axis=-1); nh = X / r[..., None]; A, Ap, Bp = s.A(r), s.Ap(r), s.Bp(r); c, sn = np.cos(s.w * t), np.sin(s.w * t)
        D = np.zeros((len(t), 4, 7)); D[:, 0, 0] = 1; D[:, 0, 4] = -A * s.w * sn; D[:, 0, 5] = A * s.w * c
        for i in range(3):
            D[:, 1 + i, 1 + i] = 1; D[:, 1 + i, 4] = Ap * nh[:, i] * c; D[:, 1 + i, 5] = Ap * nh[:, i] * sn; D[:, 1 + i, 6] = Bp * nh[:, i]
        return D

def _Wd():
    from goldlab import worlds as Wd
    return Wd

# --------------------------- одно правило счёта: сумма по сравнимым парам (из scripts/same31.py, `track31-doc` §3–4) ---------------------------
from scipy.special import j0
from scipy.optimize import least_squares

def order_matrix(X, chunk=1500):
    n = len(X); C = np.zeros((n, n), bool)
    for a in range(0, n, chunk):
        dt = X[None, :, 0] - X[a:a + chunk, None, 0]; s2 = dt * dt - ((X[None, :, 1:] - X[a:a + chunk, None, 1:]) ** 2).sum(-1)
        C[a:a + chunk] = (dt > 0) & (s2 > 0)
    return C

def mm_dim_matrix(C):
    """Мирхейм–Мейер: доля сравнимых пар в ромбе → d."""
    n = len(C); r = C.sum() / (n * (n - 1) / 2); f = lambda d: math.exp(math.lgamma(d + 1) + math.lgamma(d / 2) - math.lgamma(1.5 * d)) / 2 - r
    return brentq(f, 1.2, 8.0), r

def A_d(d): return 2 ** (d - 1) * math.pi ** (d / 2 - 1) * gamma(d / 2)

def count_model(p, t):
    A, w, al = p; nu = al - 0.5; return A * math.sqrt(math.pi) / gamma(al) * (t / (2 * w)) ** nu * jv(nu, w * t)

def count_model_cum(p, Te):
    """накопленное ∫₀^T g dt — гребёнка кристалла (время квантовано и в 1+1) читается только накопленным, как её и интегрирует динамика."""
    tf = np.linspace(0, Te[-1], 3001); y = count_model(p, np.maximum(tf, 1e-12)); c = np.r_[0, np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(tf))]
    return np.interp(Te, tf, c)

def count_cum_ratio(tb, g, p, fr=(0.25, 0.5, 0.75, 1.0)):
    """проверка ровности по времени: (накопленное данных − накопленное кривой)/размах кривой при T = доли окна (у связей 3+1 тут был недобор 0.06…0.7)."""
    bw = tb[1] - tb[0]; Te = tb + bw / 2; G = np.cumsum(g) * bw; Gm = count_model_cum(p, Te)
    sc = np.abs(Gm).max(); return [(G[int(round(f * len(tb))) - 1] - Gm[int(round(f * len(tb))) - 1]) / sc for f in fr]

def count_fit(tb, g, k, m, al_fix=None):
    """подгонка по бинам: гребёнка — шум вокруг гладкой кривой, несмещённо (накопленная подгонка — скоррелированные ошибки, хуже)."""
    w0 = math.sqrt(k * k + m * m); best = None; nrm = max(np.linalg.norm(g), 1e-30)
    for wg in np.linspace(0.6 * w0, 1.5 * w0, 10):
        for ag in ([al_fix] if al_fix else [1.0, 1.5, 2.0, 2.5]):
            if al_fix:
                f = lambda q: (count_model((q[0], q[1], al_fix), tb) - g) / nrm; x0 = [1.0, wg]
                lo, hi = [-np.inf, 0.05], [np.inf, 10]
            else:
                f = lambda q: (count_model(q, tb) - g) / nrm; x0 = [1.0, wg, ag]; lo, hi = [-np.inf, 0.05, 0.55], [np.inf, 10, 3.5]
            try:
                s = least_squares(f, x0, bounds=(lo, hi))
            except Exception:
                continue
            if best is None or s.cost < best.cost: best = s
    p = list(best.x) + ([al_fix] if al_fix else []); return p, math.sqrt(2 * best.cost)

def count_zgrid(Omax=5.0, sig=(0.5, 0.8, 1.2), nO=26):
    return np.array([sg - 1j * Om for sg in sig for Om in np.linspace(0, Omax, nO)])

def count_model_z(p, z, Tmax, nt=1501):
    """∫₀^Tmax g(t) e^{−zt} dt — обрезка окна та же, что у данных."""
    tf = np.linspace(1e-9, Tmax, nt); y = count_model(p, tf); E = np.exp(-np.outer(z, tf)) * y; return np.trapezoid(E, tf, axis=1)

def count_fit_z(z, D, k, m, Tmax, al_fix=None):
    """подгонка комплексного преобразования Лапласа счёта: без бинов по времени (гребёнка — на частотах ~2π/0.25, далеко от полюса)."""
    w0 = math.sqrt(k * k + m * m); best = None; nrm = max(np.linalg.norm(D), 1e-30)
    def res(q):
        p = (q[0], q[1], al_fix if al_fix else q[2]); r = (count_model_z(p, z, Tmax) - D) / nrm; return np.r_[r.real, r.imag]
    for wg in np.linspace(0.6 * w0, 1.5 * w0, 5):
        for ag in ([None] if al_fix else [1.0, 1.5, 2.0, 2.5]):
            x0 = [1.0, wg] + ([] if al_fix else [ag]); lo = [-np.inf, 0.05] + ([] if al_fix else [0.55]); hi = [np.inf, 10] + ([] if al_fix else [3.5])
            try: s_ = least_squares(res, x0, bounds=(lo, hi))
            except Exception: continue
            if best is None or s_.cost < best.cost: best = s_
    p = list(best.x) + ([al_fix] if al_fix else []); return p, math.sqrt(2 * best.cost)

def count_model_tail_z(A, w, k, z, Tmax, nt=1501):
    tf = np.linspace(1e-9, Tmax, nt); y = A * (np.sin(w * tf) / w - np.sin(k * tf) / k); return np.trapezoid(np.exp(-np.outer(z, tf)) * y, tf, axis=1)

def count_fit_tail(z, D, k, m, Tmax):
    """разность частиц G_m − G_0: кратность 1, безмассовый полюс известен (|k|) — свободны A и ω."""
    w0 = math.sqrt(k * k + m * m); best = None; nrm = max(np.linalg.norm(D), 1e-30)
    A = 8 * math.pi                                       # нормировка счёта — та же, что у «1 на пару» (§3: A/A_d ≈ 1); свободна только частота
    def res(q): r = (count_model_tail_z(A, q[0], k, z, Tmax) - D) / nrm; return np.r_[r.real, r.imag]
    for wg in np.linspace(max(k * 1.001, 0.7 * w0), 1.6 * w0, 9):
        s_ = least_squares(res, [wg], bounds=([k * 1.0001], [10]))
        if best is None or s_.cost < best.cost: best = s_
    r0 = np.linalg.norm(res([w0]))                         # невязка точного предсказания ω₀ = √(k² + m²) без подгонки
    return [A, best.x[0], r0], math.sqrt(2 * best.cost)

def count_collect(X, C, h, d, Tmax, ms, dirs, ks, bw, z, acc, a=0.5):
    """накопить по парам (источник → будущее до Tmax): бины по t (для проверки ровности) и Σ w·cos(k u·Δx)·e^{−zΔt} (для подгонки).
    Интервал пары — счётом относительно всего мира: τ̂ = 2h·((N + a)/n)^{1/d̂} (ромб: V(τ)/V(2h) = (τ/2h)^d — ни ρ, ни формулы объёма)."""
    n = len(X); r = np.linalg.norm(X[:, 1:], axis=1); src = np.nonzero(np.abs(X[:, 0]) + r < h - Tmax - 0.3)[0]
    ii, jj = np.nonzero(C[src]); T = X[jj, 0] - X[src[ii], 0]; ok = T < Tmax; ii, jj, T = ii[ok], jj[ok], T[ok]
    tau = None
    if any(m > 0 for m in ms) or os.environ.get('KERNEL', 'count') == 'tail':
        Cf = C.astype(np.float32); Ns = (Cf[src] @ Cf)[ii, jj]; del Cf; tau = 2 * h * ((Ns + a) / n) ** (1.0 / d)
    DX = X[jj, 1:] - X[src[ii], 1:]; nb = int(round(Tmax / bw)); it = np.minimum((T / bw).astype(int), nb - 1); EZ = np.exp(-np.outer(T, z))
    acc['nsrc'] += len(src); acc['npair'] += len(T)
    tail = os.environ.get('KERNEL', 'count') == 'tail'
    for m in ms:
        if tail: w = -2 * m * j1(m * tau) / tau          # хвост частицы: ∫_{m²}^∞ dμ счёт(√μ) без конусного предела, ×8π; = 8π(G_m − G_0) на паре
        else: w = j0(m * tau) if m > 0 else np.ones(len(T))
        for name, u in dirs.items():
            u = np.array(u, float)[:DX.shape[1]]; u /= np.linalg.norm(u); pr = DX @ u
            for k in ks:
                wc = w * np.cos(k * pr); key = (m, name, k)
                acc['bin'][key] = acc['bin'].get(key, 0) + np.bincount(it, weights=wc, minlength=nb)
                acc['z'][key] = acc['z'].get(key, 0) + wc @ EZ
    return acc

# --------------------------- ранний срез (SMACOF, slice31) и чтение Уорда (ward31) — `track31-doc` §2–5 ---------------------------
from scipy.special import j1

def slice31_counts_time(C, h, d, a=0.5):
    n = len(C); P = C.sum(0).astype(float); F = C.sum(1).astype(float)
    tb2 = (2 * h) ** 2 * ((P + a) / n) ** (2 / d); tt2 = (2 * h) ** 2 * ((F + a) / n) ** (2 / d)
    th = (tb2 - tt2) / (4 * h); rh = np.sqrt(np.maximum((th + h) ** 2 - tb2, 0)); return th, rh

def slice31_antichain(C, th, tcut):
    rel = C | C.T; order = np.argsort(np.abs(th)); chosen = []; blocked = np.zeros(len(th), bool)
    for i in order:
        if abs(th[i]) > tcut: break
        if not blocked[i]: chosen.append(i); blocked |= rel[i]; blocked[i] = True
    return np.array(chosen)

def slice31_embed(C, th, rh, h, d, dim, iters=200, a=0.5, w_far=0.0, sel=None):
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

def slice31_symdiff(C, A):
    """|J⁻(a) △ J⁻(b)| + |J⁺(a) △ J⁺(b)| для событий среза A, нормированное суммой объёмов (как diag31)."""
    Pm = C[:, A].T.astype(np.float32); Fp = C[A, :].astype(np.float32)
    pa = Pm.sum(1); fa = Fp.sum(1); dm = pa[:, None] + pa[None, :] - 2 * Pm @ Pm.T; dp = fa[:, None] + fa[None, :] - 2 * Fp @ Fp.T
    return (dm + dp) / (pa[:, None] + pa[None, :] + fa[:, None] + fa[None, :])

def slice31_align(Y, Xs):
    A = Y - Y.mean(0); B = Xs - Xs.mean(0); U, _, Vt = np.linalg.svd(A.T @ B); return A @ (U @ Vt) + Xs.mean(0)

def slice31_build(rho, h, tcut=None, shift=None, emb=True):
    X = _Wd().gold31(rho, 'diamond', H=2 * h, shift=shift).X; X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X)
    C = order_matrix(X); d, _ = mm_dim_matrix(C); g = rho ** -0.25; tcut = tcut or 1.5 * g
    th, rh = slice31_counts_time(C, h, d); A = slice31_antichain(C, th, tcut)
    info = {'n': n, 'd': d, 'grain': g}
    Y = slice31_embed(C, th, rh, h, d, int(round(d)) - 1) if emb else None
    return X, C, d, th, rh, A, Y, info

def ward_model1_z(A, w, z, Tmax, nt=1501, Om=None):
    tf = np.linspace(1e-9, Tmax, nt); y = np.sin(w * tf) / w - (np.sin(Om * tf) / Om if Om else 0.0)
    return np.trapezoid(np.exp(-np.outer(z, tf)) * (A * y), tf, axis=1)

def ward_fit1(z, D, k, m, Tmax):
    w0 = math.sqrt(k * k + m * m); nrm = max(np.linalg.norm(D), 1e-30); best = None
    Om = math.sqrt(k * k + GHOST[0] ** 2 + (m * m if False else 0.0)) if GHOST[0] else None
    def res(q): r = (ward_model1_z(q[0], q[1], z, Tmax, Om=Om) - D) / nrm; return np.r_[r.real, r.imag]
    for wg in np.linspace(0.7 * w0, 1.4 * w0, 8):
        s_ = least_squares(res, [1.0, wg], bounds=([-np.inf, 0.05], [np.inf, 10]))
        if best is None or s_.cost < best.cost: best = s_
    return best.x[0], best.x[1], math.sqrt(2 * best.cost)

# =============================== [решётка] ===============================
def W_per(Lp, Ng, kind):
    """[решётка] (−Δ)⁻² (kind 's', знак −8π/q⁴) или (−Δ)⁻¹ ('c', −4π/q²) периодической решётки Lp, отсчёт от нуля, в окне Ng (минимальные образы)."""
    p = 2 * np.pi * np.fft.fftfreq(Lp); P2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2; P2s = np.maximum(P2, 1e-30)
    Vq = np.where(P2 > 0, -8 * math.pi / P2s ** 2 if kind == 's' else -4 * math.pi / P2s, 0.0); V = np.fft.ifftn(Vq).real; W = V - V[0, 0, 0]
    i = np.fft.fftfreq(Ng, 1.0 / Ng).astype(int) % Lp; return W[np.ix_(i, i, i)]

_cache = {}
def pot_pair(Ng, sig, kap, Lp=256):
    """[решётка] поле пары на узлах окна (ā = 1): σ·Wσ + κ·W_C − κI; возвращает V и сдвиг струны c = −Kσ (вычитается из энергии)."""
    if Ng not in _cache:
        _cache[Ng] = (2 * W_per(Lp, Ng, 's') - W_per(Lp // 2, Ng, 's'), (8 * W_per(Lp, Ng, 'c') - W_per(Lp // 2, Ng, 'c')) / 7)   # поправки периода: σ — 1/L, Кулон — r²/L³
    Ws, Wc = _cache[Ng]; return sig * Ws + kap * (Wc - I_C), -K_OUT * sig

def coulomb(Ng, Lp=256):
    """[решётка] G(r) решётки счёта (бесконечной) в окне Ng: Ричардсон по периоду; G(0) = I."""
    return I_C - (8 * W_per(Lp, Ng, 'c') - W_per(Lp // 2, Ng, 'c')) / 7            # W_C = V_C − V_C(0) при κ = 1 (V_C = −G) ⇒ G = I − W_C; поправка периода ∝ r²/L³

def kgrid(Ng):
    p = 2 * np.pi * np.fft.fftfreq(Ng, 1.0); return np.stack(np.meshgrid(p, p, p, indexing='ij'), -1)

def kin(Ng):
    p = 2 * np.pi * np.fft.fftfreq(Ng, 1.0); return p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2

def h2_nuc_rep(Ng, k):
    return coulomb(max(Ng, 2 * k + 2))[k, 0, 0]

def moving_charge(Ng, v, x0, t, sw=1.5, q=1.0):
    """[решётка + решатель] поле между срезами: φ̈ = Δφ + 4πρ, Ä = ΔA + 4πJ точно по модам (ω = |k|). Заряд-гаусс ширины sw покоился в x0 и в t = 0 тронулся со скоростью v
    вдоль x (Б); плюс установившееся поле равномерного движения с зарядом, сферическим в своей системе (А), и статическое поле тем же прибором."""
    p = 2 * np.pi * np.fft.fftfreq(Ng); KX, KY, KZ = np.meshgrid(p, p, p, indexing='ij'); k2 = KX ** 2 + KY ** 2 + KZ ** 2; k = np.sqrt(k2); k2s = np.where(k2 > 0, k2, 1.0); ks = np.where(k > 0, k, 1.0)
    rho0 = q * np.exp(-1j * KX * x0 - 0.5 * k2 * sw * sw); rho0[0, 0, 0] = 0
    D = np.where(k2 > 0, k2 - (KX * v) ** 2, 1.0); ph = np.exp(-1j * KX * v * t)
    phi = 4 * math.pi * rho0 * (ph / D + (1 / k2s - 1 / D) * np.cos(k * t) + 1j * KX * v / (ks * D) * np.sin(k * t))
    dphi = 4 * math.pi * rho0 * (-1j * KX * v * ph / D - (1 / k2s - 1 / D) * k * np.sin(k * t) + 1j * KX * v / D * np.cos(k * t))
    A = 4 * math.pi * v * rho0 * (ph / D - np.cos(k * t) / D + 1j * KX * v / (ks * D) * np.sin(k * t))
    dA = 4 * math.pi * v * rho0 * (-1j * KX * v * ph / D + k * np.sin(k * t) / D + 1j * KX * v / D * np.cos(k * t))
    for a in (phi, dphi, A, dA): a[0, 0, 0] = 0
    re = lambda f: sf.ifftn(f, workers=W).real; xq = x0 + v * t; gam = 1 / math.sqrt(1 - v * v)
    rc = q * np.exp(-1j * KX * xq - 0.5 * (KX ** 2 / gam ** 2 + KY ** 2 + KZ ** 2) * sw * sw); rc[0, 0, 0] = 0
    ph_u = 4 * math.pi * rc / D; ph_u[0, 0, 0] = 0; A_u = v * ph_u; dA_u = -1j * KX * v * A_u
    st = 4 * math.pi * q * np.exp(-1j * KX * xq - 0.5 * k2 * sw * sw) / k2s; st[0, 0, 0] = 0
    st0 = 4 * math.pi * rho0 / k2s; st0[0, 0, 0] = 0
    return dict(lorenz=np.abs(dphi + 1j * KX * A).max() / max(np.abs(dphi).max(), 1e-300), xq=xq,
                Ex=re(-1j * KX * phi - dA), Ey=re(-1j * KY * phi), By=re(1j * KZ * A), Bz=re(-1j * KY * A),
                Exu=re(-1j * KX * ph_u - dA_u), Eyu=re(-1j * KY * ph_u), Bzu=re(-1j * KY * A_u),
                Eys=re(-1j * KY * st), Exs=re(-1j * KX * st), Eys0=re(-1j * KY * st0))


# =============================== [решатель] ===============================
def lowest(n, mv, tol=1e-7):
    return eigsh(LinearOperator((n, n), matvec=mv, dtype=float), k=1, which='SA', return_eigenvectors=False, tol=tol, ncv=8)[0]

def groups(e, tol):
    out = []; i = 0
    while i < len(e):
        j = i
        while j + 1 < len(e) and e[j + 1] - e[i] < tol: j += 1
        out.append((float(np.mean(e[i:j + 1])), j - i + 1)); i = j + 1
    return out

def meson(Ng, sig, kap, m, rel):
    """[решатель] кварк — антикварк на решётке счёта (относительная координата), поле пары σ, κ; энергия от струны σr."""
    V, c = pot_pair(Ng, sig, kap); P2 = kin(Ng); T = (2 * np.sqrt(P2 + m * m) - 2 * m) if rel else P2 / m              # μ = m/2
    mv = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(Ng, Ng, Ng))).real + V * v.reshape(Ng, Ng, Ng)).ravel()
    return lowest(Ng ** 3, mv) - c

def baryon(Ng, sig, kap, m, rel):
    """r1 = x1 − x3, r2 = x2 − x3 (сопряжены p1, p2; p3 = −p1 − p2 в зоне); V = V(r1) + V(r2) + V(r1 − r2), пара — σ/2, κ/2."""
    V, c = pot_pair(Ng, sig / 2, kap / 2)
    p = 2 * np.pi * np.fft.fftfreq(Ng, 1.0); Pg = np.stack(np.meshgrid(p, p, p, indexing='ij'), -1)
    fold = lambda q: (q + np.pi) % (2 * np.pi) - np.pi
    p1 = Pg[:, :, :, None, None, None, :]; p2 = Pg[None, None, None, :, :, :, :]
    E = (lambda q2: np.sqrt(q2 + m * m) - m) if rel else (lambda q2: q2 / (2 * m))
    T = E((p1 ** 2).sum(-1)) + E((p2 ** 2).sum(-1)) + E((fold(-(p1 + p2)) ** 2).sum(-1))
    i = np.arange(Ng); d = (i[:, None] - i[None, :]) % Ng
    Vt = V[:, :, :, None, None, None] + V[None, None, None, :, :, :] + V[d[:, None, None, :, None, None], d[None, :, None, None, :, None], d[None, None, :, None, None, :]]
    sh = (Ng,) * 6
    mv = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(sh))).real + Vt * v.reshape(sh)).ravel()
    return lowest(Ng ** 6, mv, 1e-6) - 3 * c

def baryon_Y(Ng, sig, m):
    """[эталон-сравнение, не из порядка]: закон Y — струна с узлом, V = σ·L_Штейнера (решёточная КХД на больших r); нерелятивистски, на тех же узлах."""
    x = np.fft.fftfreq(Ng, 1.0 / Ng); X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)
    r1 = X[:, :, :, None, None, None, :]; r2 = X[None, None, None, :, :, :, :]; d12 = (r1 - r2 + Ng / 2) % Ng - Ng / 2
    a = np.linalg.norm(r1, axis=-1); b = np.linalg.norm(r2, axis=-1); c = np.linalg.norm(d12, axis=-1); del d12
    s = (a + b + c) / 2; area = np.sqrt(np.maximum(s * (s - a) * (s - b) * (s - c), 0))
    LY = np.sqrt(np.maximum((a * a + b * b + c * c) / 2 + 2 * math.sqrt(3) * area, 0))
    mx = np.maximum(np.maximum(a, b), c); cos_big = (a * a + b * b + c * c - 2 * mx * mx) / np.maximum(2 * (a * b * c) / np.maximum(mx, 1e-12), 1e-12)
    LY = np.where(cos_big <= -0.5, a + b + c - mx, LY)                                                          # угол ≥ 120° — узел в вершине
    p = 2 * np.pi * np.fft.fftfreq(Ng, 1.0); Pg = np.stack(np.meshgrid(p, p, p, indexing='ij'), -1); fold = lambda q: (q + np.pi) % (2 * np.pi) - np.pi
    p1 = Pg[:, :, :, None, None, None, :]; p2 = Pg[None, None, None, :, :, :, :]
    T = ((p1 ** 2).sum(-1) + (p2 ** 2).sum(-1) + (fold(-(p1 + p2)) ** 2).sum(-1)) / (2 * m); Vt = sig * LY; sh = (Ng,) * 6
    mv = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(sh))).real + Vt * v.reshape(sh)).ravel()
    return lowest(Ng ** 6, mv, 1e-6)

def hydrogen(Ng, m, kap, k=14):
    """[решатель] атом на решётке счёта: ядро — узел 0, поле −κG, кинетика p²/2m; нижние k уровней."""
    G = coulomb(Ng); P = kgrid(Ng); T = (P ** 2).sum(-1) / (2 * m); V = -kap * G
    mv = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(Ng, Ng, Ng))).real + V * v.reshape(Ng, Ng, Ng)).ravel()
    return np.sort(eigsh(LinearOperator((Ng ** 3,) * 2, matvec=mv, dtype=float), k=k, which='SA', return_eigenvectors=False, tol=1e-10))

SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.array([[1, 0], [0, -1]], complex)

def dirac_pauli(Ng, m, kap, Es, idx, k=10, tol=1e-9):
    """полный Дирак без складывания: малая компонента исключена точно — (E − m − V)φ = σ·p [1/(E + m − V)] σ·p φ (форма Паули, энергия внутри).
    λ_i(E) почти линейна (dλ/dE ~ κ²): спектр K(E) при трёх E — квадратичная интерполяция и самосогласование E = λ_i(E) для каждого уровня i из idx.
    Моря нет: исключение малой компоненты и есть «знак спектра» для связанных уровней."""
    G = coulomb(Ng); P = kgrid(Ng); V = -kap * G
    sp = np.stack([np.stack([P[..., 2], P[..., 0] - 1j * P[..., 1]], -1), np.stack([P[..., 0] + 1j * P[..., 1], -P[..., 2]], -1)], -2)   # σ·p, 2×2
    def K(E):
        w = 1.0 / (E + m - V)
        def mv(v):
            f = np.fft.fftn(v.reshape(2, Ng, Ng, Ng), axes=(1, 2, 3)); f = np.einsum('xyzij,jxyz->ixyz', sp, f); g = np.fft.ifftn(f, axes=(1, 2, 3)) * w
            f = np.fft.fftn(g, axes=(1, 2, 3)); f = np.einsum('xyzij,jxyz->ixyz', sp, f); return (np.fft.ifftn(f, axes=(1, 2, 3)) + (V + m) * v.reshape(2, Ng, Ng, Ng)).ravel()
        return np.sort(eigsh(LinearOperator((2 * Ng ** 3,) * 2, matvec=mv, dtype=complex), k=k, which='SA', return_eigenvectors=False, tol=tol).real)
    L = np.array([K(E) for E in Es]); out = []
    for i in idx:
        c = np.polyfit(Es, L[:, i], 2); r = np.roots(c - np.array([0, 1, 0])); r = r[np.isreal(r)].real
        out.append(float(r[np.argmin(np.abs(r - L[1, i]))]))
    return out

def dirac_pauli_B(Ng, m, kap, Bz, Es, idx, k=10, tol=1e-10, q=1.0):
    """[решатель] то же, что dirac_pauli, в однородном магнитном поле B вдоль z: π = p − qA, A = (B/2)(−y, x, 0) (симметричная калибровка, ядро — узел 0);
    (E − m − V)φ = σ·π [1/(E + m − V)] σ·π φ. Импульс — точный импульс решётки (Фурье), A — умножение в узлах; спин и орбита связаны полем сами (Паули — без руки)."""
    G = coulomb(Ng); V = -kap * G; P = kgrid(Ng); x = np.fft.fftfreq(Ng, 1.0 / Ng); X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)
    Ax, Ay = -0.5 * Bz * X[..., 1], 0.5 * Bz * X[..., 0]
    def pi(v, i):
        f = np.fft.ifftn(P[..., i] * np.fft.fftn(v)); return f - q * (Ax if i == 0 else Ay if i == 1 else 0.0) * v
    def spi(u):                                                                                                 # σ·π на 2-спиноре u (2, Ng, Ng, Ng)
        a, b = u; px = [pi(a, i) for i in range(3)]; pb = [pi(b, i) for i in range(3)]
        return np.stack([px[2] + pb[0] - 1j * pb[1], px[0] + 1j * px[1] - pb[2]])
    def K(E):
        w = 1.0 / (E + m - V)
        mv = lambda v: (spi(w * spi(v.reshape(2, Ng, Ng, Ng))) + (V + m) * v.reshape(2, Ng, Ng, Ng)).ravel()
        return np.sort(eigsh(LinearOperator((2 * Ng ** 3,) * 2, matvec=mv, dtype=complex), k=k, which='SA', return_eigenvectors=False, tol=tol).real)
    L = np.array([K(E) for E in Es]); out = []
    for i in idx:
        c = np.polyfit(Es, L[:, i], 2); r = np.roots(c - np.array([0, 1, 0])); r = r[np.isreal(r)].real
        out.append(float(r[np.argmin(np.abs(r - L[1, i]))]))
    return out

def one_electron(Ng, m, nuc):
    """один электрон: nuc — [(узел, Z)]."""
    G = coulomb(Ng); x = np.arange(Ng); V = np.zeros((Ng,) * 3)
    for (s, Z) in nuc: V -= Z * G[np.ix_((x - s[0]) % Ng, (x - s[1]) % Ng, (x - s[2]) % Ng)]
    p = 2 * np.pi * np.fft.fftfreq(Ng); T = (p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2) / (2 * m)
    mv = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(Ng, Ng, Ng))).real + V * v.reshape(Ng, Ng, Ng)).ravel()
    return eigsh(LinearOperator((Ng ** 3,) * 2, matvec=mv, dtype=float), k=1, which='SA', return_eigenvectors=False, tol=1e-10)[0], V

def two_electron(Ng, m, nuc, vec=False, sym=0):
    """два электрона, 6D: V(r1) + V(r2) + G(r1 − r2); float32, rfft по 6 осям. vec=True — вернуть и ψ(r1, r2) (Ng⁶).
    sym = +1 / −1: искать только в симметричных / антисимметричных по r1 ↔ r2 (спин-синглет / триплет по Паули); 0 — без ограничения (нижнее само симметрично)."""
    e1, V1 = one_electron(Ng, m, nuc); G = coulomb(Ng).astype(np.float32); V1 = V1.astype(np.float32)
    i = np.arange(Ng); d = (i[:, None] - i[None, :]) % Ng
    Vt = V1[:, :, :, None, None, None] + V1[None, None, None, :, :, :] + G[d[:, None, None, :, None, None], d[None, :, None, None, :, None], d[None, None, :, None, None, :]]
    p = (2 * np.pi * np.fft.fftfreq(Ng)).astype(np.float32); pr = (2 * np.pi * np.fft.rfftfreq(Ng)).astype(np.float32)
    q2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2; q2r = p[:, None, None] ** 2 + p[None, :, None] ** 2 + pr[None, None, :] ** 2
    T = ((q2[:, :, :, None, None, None] + q2r[None, None, None, :, :, :]) / (2 * m)).astype(np.float32); sh = (Ng,) * 6
    def mv0(v):
        v = v.reshape(sh).astype(np.float32, copy=False)
        return (sf.irfftn(T * sf.rfftn(v, workers=W), s=sh, workers=W) + Vt * v).ravel()
    def P(v): v = v.reshape(sh); return (0.5 * (v + sym * v.transpose(3, 4, 5, 0, 1, 2))).ravel()
    mv = mv0 if sym == 0 else (lambda v: P(mv0(P(v))))
    if sym != 0:                                                                                               # чужая симметрия — сдвинуть вверх, чтобы не мешала
        mv1 = mv; mv = lambda v: mv1(v) + 10.0 * (v - P(v))
    if vec:
        e, U = eigsh(LinearOperator((Ng ** 6,) * 2, matvec=mv, dtype=np.float32), k=1, which='SA', tol=1e-6, ncv=8)
        return float(e[0]), e1, U[:, 0].reshape(sh)
    e = eigsh(LinearOperator((Ng ** 6,) * 2, matvec=mv, dtype=np.float32), k=1, which='SA', return_eigenvectors=False, tol=1e-6, ncv=8)[0]
    return float(e), e1

def atom_setup(Ng, m, kap):
    G = coulomb(Ng); P = kgrid(Ng); T = (P ** 2).sum(-1) / (2 * m); V = -kap * G; sh = (Ng,) * 3
    H = lambda v: (np.fft.ifftn(T * np.fft.fftn(v.reshape(sh))) + V * v.reshape(sh)).ravel()
    pop = lambda v, i: np.fft.ifftn(P[..., i] * np.fft.fftn(v.reshape(sh)))                                     # p_i ψ (точный импульс решётки)
    x = np.fft.fftfreq(Ng, 1.0 / Ng); X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)                         # минимальные образы; ядро — узел 0
    return H, pop, X, V, sh

def atom_states(Ng, m, kap, k=5):
    H, pop, X, V, sh = atom_setup(Ng, m, kap)
    w, U = eigsh(LinearOperator((Ng ** 3,) * 2, matvec=lambda v: H(v).real, dtype=float), k=k, which='SA', tol=1e-11)
    o = np.argsort(w); return w[o], U[:, o], H, pop, X, sh

def fib_dirs(n):
    i = np.arange(n) + 0.5; th = np.arccos(1 - 2 * i / n); ph = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)

def decay_2p(Ng, m, kap, ndir=200):
    w, U, H, pop, X, sh = atom_states(Ng, m, kap, 4); E1 = w[0]; E2 = np.mean(w[1:4]); om = E2 - E1
    s1 = U[:, 0].reshape(sh); p2 = U[:, 1].reshape(sh)                                                              # любой из тройки 2p (Γ от m не зависит)
    pp = [pop(p2, i) for i in range(3)]
    dr = np.array([np.vdot(s1, X[..., i] * p2) for i in range(3)]); dp = np.array([np.vdot(s1, pp[i]) for i in range(3)])
    Gl = 4 * kap * om ** 3 / 3 * np.sum(np.abs(dr) ** 2); Gv = 4 * kap * om / (3 * m * m) * np.sum(np.abs(dp) ** 2)
    acc = 0.0; D = fib_dirs(ndir)
    for n in D:
        e1 = np.cross(n, [0.3, 0.5, 0.81]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); ph = np.exp(-1j * om * (X @ n))   # испускание: e^{−ik·r}
        for e in (e1, e2):
            acc += abs(np.vdot(s1, ph * sum(e[i] * pp[i] for i in range(3)))) ** 2
    Gf = kap * om / (2 * math.pi * m * m) * acc * 4 * math.pi / ndir
    return om, Gl, Gv, Gf, w

def bethe_log(Ng, m, kap, n=0, nk=36):
    w, U, H, pop, X, sh = atom_states(Ng, m, kap, 6 if n else 1); E = w[n]; psi = U[:, n].reshape(sh)
    if n:                                                                                                       # 2s — одиночный среди n = 2
        e2 = w[1:5]; d = [np.sum(np.abs(e2 - v) < 1e-6 * abs(v)) for v in e2]; j = 1 + int(np.nonzero(np.array(d) == 1)[0][0]); E = w[j]; psi = U[:, j].reshape(sh)
    Ry = m * kap * kap / 2; Dn = 2 * math.pi * kap * abs(psi[0, 0, 0]) ** 2
    ps = [pop(psi, i).ravel() for i in range(3)]; Hm = lambda v: H(v) - E * v
    ps = [q - np.vdot(psi.ravel(), q) * psi.ravel() for q in ps]; hq = [Hm(q) for q in ps]                       # без самого уровня
    Dl = sum(np.vdot(q, h).real for q, h in zip(ps, hq))                                                       # Σ|p|²Δ = ⟨p(H − E)p⟩ точно
    Emax = 3 * math.pi ** 2 / (2 * m) + 3; K = 1e4 * Emax; ks = np.logspace(math.log10(Ry * 1e-3), math.log10(K), nk)
    f = []
    for kq in ks:                                                                                               # f(k) = ⟨(H − E)p| (H − E + k)⁻¹ |p⟩ — без вычитания больших чисел
        A = LinearOperator((Ng ** 3,) * 2, matvec=lambda v: Hm(v) + kq * v, dtype=complex); s = 0.0
        for q, h in zip(ps, hq):
            x, info = minres(A, q, rtol=1e-10, maxiter=6000) if n else cg(A, q, rtol=1e-11, maxiter=6000)
            s += np.vdot(h, x).real
        f.append(s)
    f = np.array(f); I = np.trapezoid(f * ks, np.log(ks)) + f[0] * ks[0]
    num = Dl * math.log(K) - I; return num / Dl - math.log(Ry), Dl, Dn, E / Ry

def quark_vacuum(Ng, sig_s, m, Nv=None):
    """вакуум — свойство бесконечной решётки: щель на большой периодической решётке Nv того же шага. Одетая энергия кварка (ветвь Π = +1):
    E(p) = E_полн(p) − (C_F/2)V(0) — конечна при p ≠ 0 (сходится по Nv), при p → 0 интегрируемо уходит вниз (~ −σ/p); на узле окна p = 0 берётся
    среднее по ячейке окна (|p_i| < π/(Ng ā)), p ≠ 0 — по |p| (радиальное среднее, интерполяция). sinφ(p) — так же."""
    Nv = Nv or Ng; Pi, cond, Ms, P, h0, Vx, d = gap(Nv, sig_s / CF, m)
    hf = h0 + sigma_of(Pi, Vx); E = np.linalg.eigvalsh(hf)[..., -1].real - (CF / 2) * Vx[0, 0, 0]
    s = np.clip(Ms, -1, 1); k = np.linalg.norm(P, axis=-1); kf = k.ravel(); Ef = E.ravel(); sf_ = s.ravel()
    kb = np.linspace(0, kf.max(), 120); hw = 0.5 * kb[1]; Eb = np.full(120, np.nan); Sb = np.full(120, np.nan)
    for i in range(1, 120):
        msk = (kf >= kb[i] - hw) & (kf < kb[i] + hw)
        if msk.any(): Eb[i] = Ef[msk].mean(); Sb[i] = sf_[msk].mean()
    cell = np.all(np.abs(P) < math.pi / Ng, axis=-1) & (k > 0)                                                  # ячейка окна вокруг p = 0 (без самой точки 0)
    Eb[0] = E[cell].mean(); Sb[0] = s[cell].mean(); ok = np.isfinite(Eb)
    p = 2 * np.pi * np.fft.fftfreq(Ng); kw = np.sqrt(p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2)
    Ew = np.interp(kw, kb[ok], Eb[ok]); Sw = np.interp(kw, kb[ok], Sb[ok]); Ew[0, 0, 0] = Eb[0]; Sw[0, 0, 0] = Sb[0]
    return Ew, Sw, cond, d

def nucleon_build(Ng, sig_s, m, Nv=None, bare=False):
    E, sphi, cond, d = quark_vacuum(Ng, sig_s, m, Nv)
    if bare:                                                                    # контроль машины: голый кварк √(p² + m²) − m, вершина без спина ⇒ `baryon31`
        p = 2 * np.pi * np.fft.fftfreq(Ng); kw2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2; E = np.sqrt(kw2 + m * m) - m; sphi = np.ones_like(E)
    p = 2 * np.pi * np.fft.fftfreq(Ng); Pg = np.stack(np.meshgrid(p, p, p, indexing='ij'), -1)
    fold = lambda q: (q + np.pi) % (2 * np.pi) - np.pi; idx = lambda q: np.round(q * Ng / (2 * np.pi)).astype(int) % Ng
    P1 = Pg[:, :, :, None, None, None, :]; P2 = Pg[None, None, None, :, :, :, :]; P3 = fold(-(P1 + P2))
    def fields(Pq, full):
        ii = idx(Pq); e = E[ii[..., 0], ii[..., 1], ii[..., 2]]; sp = sphi[ii[..., 0], ii[..., 1], ii[..., 2]]
        A = np.sqrt((1 + sp) / 2); B = np.sqrt(np.maximum((1 - sp) / 2, 0)); n = np.linalg.norm(Pq, axis=-1)
        nh = np.where(n[..., None] > 0, Pq / np.maximum(n, 1e-12)[..., None], 0.0)
        return [x.astype(np.complex64 if k > 1 else np.float32) for k, x in enumerate([e, A, B * nh[..., 2], B * (nh[..., 0] - 1j * nh[..., 1]), B * (nh[..., 0] + 1j * nh[..., 1])])]
    F = [fields(P1, False), fields(P2, False), fields(P3, True)]
    T = (F[0][0] + F[1][0] + F[2][0]).astype(np.float32)
    V, c = pot_pair(Ng, sig_s / 2, 0.0); V = V.astype(np.float32)
    i = np.arange(Ng); dd = (i[:, None] - i[None, :]) % Ng
    Wr = {(0, 2): V[:, :, :, None, None, None], (1, 2): V[None, None, None, :, :, :],
          (0, 1): V[dd[:, None, None, :, None, None], dd[None, :, None, None, :, None], dd[None, None, :, None, None, :]]}
    return F, T, Wr, c, E, sphi, cond, d

def opB(Phi, f, ax):
    """B σ·p̂ на спиновой оси ax (0, 1, 2) массива (2,2,2, 6D)."""
    a0 = np.take(Phi, 0, axis=ax); a1 = np.take(Phi, 1, axis=ax); nz, nm, npl = f[2], f[3], f[4]
    return np.stack([nz * a0 + nm * a1, npl * a0 - nz * a1], axis=ax)

def make_mv(Ng, F, T, Wr):
    sh = (2, 2, 2) + (Ng,) * 6; ax6 = tuple(range(3, 9))
    fft = lambda x: sf.fftn(x, axes=ax6, workers=W); ifft = lambda x: sf.ifftn(x, axes=ax6, workers=W)
    def O(Phi, q, kind): return Phi * F[q][1] if kind == 0 else opB(Phi, F[q], q)
    def mv(v):
        Pk = fft(v.reshape(sh).astype(np.complex64)); out = T * Pk
        for (i, j), Wij in Wr.items():
            for a in (0, 1):
                for b in (0, 1):
                    Phi = O(O(Pk, i, a), j, b); Phi = fft(ifft(Phi) * Wij); out += O(O(Phi, j, b), i, a)
        return ifft(out).ravel()
    return mv, sh

def perms(Ng):
    i = np.arange(Ng); N = lambda a: a % Ng
    I1 = [N(-i)[:, None, None, None, None, None], N(-i)[None, :, None, None, None, None], N(-i)[None, None, :, None, None, None]]
    J = [N(i[None, None, None, :, None, None] - i[:, None, None, None, None, None]), N(i[None, None, None, None, :, None] - i[None, :, None, None, None, None]),
         N(i[None, None, None, None, None, :] - i[None, None, :, None, None, None])]
    P12 = lambda X: np.transpose(X, (1, 0, 2, 6, 7, 8, 3, 4, 5))
    P13 = lambda X: np.transpose(X[:, :, :, I1[0], I1[1], I1[2], J[0], J[1], J[2]], (2, 1, 0, 3, 4, 5, 6, 7, 8))   # x1 ↔ x3: r1 → −r1, r2 → r2 − r1; спины 1 ↔ 3
    return P12, P13

def S2(X):
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1., -1.]).astype(complex)
    out = 2.25 * X
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        for s in (sx, sy, sz):
            Y = np.moveaxis(np.tensordot(s, np.moveaxis(X, a, 0), axes=(1, 0)), 0, a); Y = np.moveaxis(np.tensordot(s, np.moveaxis(Y, b, 0), axes=(1, 0)), 0, b)
            out = out + 0.5 * Y                                                                                     # 2 S_a·S_b = ½ σ_a·σ_b
    return out

def scatter_packet(Ng, m, g, mu, k0, s_par, s_perp, z0, dt=0.1, nbins=12, nframes=0):
    """[решётка + решатель] время на срезе: гаусс-пакет (импульс k₀ вдоль z) на решётке счёта, поле — Юкава того же оператора g·4π/(q² + μ²) у узла 0;
    расщепление по времени (кинетика точна). Рассеянная часть ψ − ψ_своб после пролёта: полное сечение P_s·2πσ_⊥², угловое — по направлениям импульса."""
    x = np.fft.fftfreq(Ng, 1.0 / Ng); p = 2 * np.pi * np.fft.fftfreq(Ng)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij'); PX, PY, PZ = np.meshgrid(p, p, p, indexing='ij'); P2 = PX ** 2 + PY ** 2 + PZ ** 2
    V = g * sf.ifftn(4 * math.pi / (P2 + mu * mu), workers=W).real
    psi = np.exp(-(X ** 2 + Y ** 2) / (4 * s_perp ** 2) - (Z - z0) ** 2 / (4 * s_par ** 2) + 1j * k0 * Z); psi /= np.sqrt((np.abs(psi) ** 2).sum())
    psi0 = psi.copy(); Tk = P2 / (2 * m); v = k0 / m; ns = int(round(2 * abs(z0) / v / dt)); eV = np.exp(-0.5j * dt * V); eT = np.exp(-1j * dt * Tk)
    frames, every = [], max(1, ns // nframes) if nframes else 0
    for it in range(ns):
        if every and it % every == 0: frames.append((it * dt, np.abs(psi) ** 2))
        psi = eV * sf.ifftn(eT * sf.fftn(eV * psi, workers=W), workers=W)
    pf = sf.ifftn(np.exp(-1j * Tk * ns * dt) * sf.fftn(psi0, workers=W), workers=W); ps = psi - pf; Ps = (np.abs(ps) ** 2).sum(); flu = 1 / (2 * math.pi * s_perp ** 2)
    if every: frames.append((ns * dt, np.abs(psi) ** 2)); frames.append((-1.0, np.abs(ps) ** 2))                     # последний кадр — рассеянная часть ψ − ψ_своб
    F = np.abs(sf.fftn(ps, workers=W)) ** 2; F /= F.sum(); kk = np.sqrt(P2); th = np.arccos(np.clip(np.where(kk > 0, PZ / np.maximum(kk, 1e-12), 1.0), -1, 1))
    edges = np.linspace(0, math.pi, nbins + 1); band = (kk > 0.3 * k0) & (kk < 1.7 * k0); dOm = 2 * math.pi * (np.cos(edges[:-1]) - np.cos(edges[1:]))
    dP = np.array([F[band & (th >= edges[i]) & (th < edges[i + 1])].sum() for i in range(nbins)]) * Ps
    return dict(sigma=Ps / flu, dsig=dP / dOm / flu, edges=edges, dOm=dOm, norm=(np.abs(psi) ** 2).sum(), steps=ns, time=ns * dt, frames=frames)

def two_slit(Nx, Ny, Nz, m, k0, d, w, hgt, z_wall, z_screen, s_perp, s_par, z0, V0=60.0, dt=0.05, absorb=10, nframes=0, open_=(1, 1), wall_t=2, marker=None):
    """[решётка + решатель] двухщелевой опыт на решётке счёта: пакет (импульс k₀ вдоль z) идёт на стенку z ∈ [z_wall, z_wall + wall_t) высоты V₀ (точный импульс решётки нелокален — сквозь тонкую стенку «прыгает»: толщина — условие опыта) с двумя
    прямоугольными щелями (ширина w по x, высота hgt по y, центры x = ±d/2). Кинетика — точный импульс решётки, шаг — расщепление; на краях окна — поглощающий
    слой −iη (ширина absorb, условие опыта: экран бесконечен). Экран — плоскость z_screen: копим поток j_z = Im(ψ* ∂_zψ)/m по всему времени ⇒ картина I(x, y).
    open_ = (левая, правая): 1 — щель открыта (контроль: одна щель — полос нет). Возвращает картину, кадры |ψ|², прошедшую долю.
    marker = θ: «наблюдатель» — у частицы спин (метка пути), в левой щели поле поворачивает его вокруг x на угол θ (Ω = θv/толщина, время пролёта щели);
    правая щель метку не трогает. Тогда на экране копится матрица потока F_ab(x, y) (a, b — компоненты спина): картина без чтения метки — tr F,
    с чтением метки в базисе e — e†Fe (стиратель: метку читают вдоль y)."""
    x = np.arange(Nx) - Nx // 2; y = np.arange(Ny) - Ny // 2; z = np.arange(Nz) - Nz // 2
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    px = 2 * np.pi * np.fft.fftfreq(Nx); py = 2 * np.pi * np.fft.fftfreq(Ny); pz = 2 * np.pi * np.fft.fftfreq(Nz)
    Tk = (px[:, None, None] ** 2 + py[None, :, None] ** 2 + pz[None, None, :] ** 2) / (2 * m)
    wall = (Z >= z_wall) & (Z < z_wall + wall_t); hole = (((np.abs(X + d / 2) <= w / 2) & bool(open_[0])) | ((np.abs(X - d / 2) <= w / 2) & bool(open_[1]))) & (np.abs(Y) <= hgt / 2)
    V = np.where(wall & ~hole, V0, 0.0).astype(complex)
    def ramp(c, N):                                                                                             # поглощение у краёв окна
        e = np.maximum(0, np.abs(c) - (N // 2 - absorb)) / absorb; return e ** 2
    eta = 2.0 * (ramp(X, Nx) + ramp(Y, Ny) + ramp(Z, Nz)); V = V - 1j * eta
    psi = np.exp(-(X ** 2 + Y ** 2) / (4 * s_perp ** 2) - (Z - z0) ** 2 / (4 * s_par ** 2) + 1j * k0 * Z); psi /= np.sqrt((np.abs(psi) ** 2).sum())
    eV = np.exp(-0.5j * dt * V); eT = np.exp(-1j * dt * Tk); v = k0 / m; ns = int(round((z_screen - z0 + 3 * s_par + 10) / v / dt))
    iz = int(np.argmin(np.abs(z - z_screen))); I = np.zeros((Nx, Ny)); frames = []; every = max(1, ns // nframes) if nframes else 0
    if marker is not None:                                                                                      # спинор: метка пути
        Ml = (wall & (np.abs(X + d / 2) <= w / 2) & (np.abs(Y) <= hgt / 2)).astype(float); a = dt * (marker * v / wall_t) / 4
        cM, sM = np.cos(a * Ml), np.sin(a * Ml); ps = np.stack([psi, np.zeros_like(psi)]); F = np.zeros((Nx, Ny, 2, 2), complex)
        def half(q): q = eV * q; return np.stack([cM * q[0] - 1j * sM * q[1], cM * q[1] - 1j * sM * q[0]])        # e^{−i dt/2 (V + (Ω/2)σ_x M)}
        for it in range(ns):
            if every and it % every == 0: frames.append((it * dt, (np.abs(ps) ** 2).sum(0)))
            ps = half(ps); ps = np.stack([sf.ifftn(eT * sf.fftn(q, workers=W), workers=W) for q in ps]); ps = half(ps)
            sl = ps[:, :, :, iz]; dz = np.stack([sf.ifft(1j * pz[None, None, :] * sf.fft(q, axis=2, workers=W), axis=2, workers=W)[:, :, iz] for q in ps])
            F += (np.einsum('axy,bxy->xyab', sl.conj(), dz) - np.einsum('axy,bxy->xyab', dz.conj(), sl)) / (2j * m) * dt
        if every: frames.append((ns * dt, (np.abs(ps) ** 2).sum(0)))
        I = np.einsum('xyaa->xy', F).real
        return dict(I=I, F=F, x=x, y=y, frames=frames, through=float(I.sum()), left=float((np.abs(ps) ** 2).sum()), steps=ns, wall=(wall & ~hole))
    for it in range(ns):
        if every and it % every == 0: frames.append((it * dt, np.abs(psi) ** 2))
        psi = eV * sf.ifftn(eT * sf.fftn(eV * psi, workers=W), workers=W)
        dz = sf.ifft(1j * pz[None, None, :] * sf.fft(psi, axis=2, workers=W), axis=2, workers=W)[:, :, iz]          # ∂_z точным импульсом
        I += (np.conj(psi[:, :, iz]) * dz).imag / m * dt
    if every: frames.append((ns * dt, np.abs(psi) ** 2))
    return dict(I=I, x=x, y=y, frames=frames, through=float(I.sum()), left=float((np.abs(psi) ** 2).sum()), steps=ns, wall=(wall & ~hole))

def line_packet(N, m, Vb, wb, x0, k0, s, t, dt=0.05, snaps=None):
    """[решётка + решатель] одна частица на прямой решётки счёта (ось среза): пакет из x0 с импульсом k₀ через барьер высоты Vb ширины wb у x = 0
    (делитель пучка — условие опыта), кинетика — точный импульс решётки, шаг — расщепление. Возвращает x и ψ(x, t). Двухчастичная задача без взаимодействия
    собирается из одночастичных: ψ(x1, x2) = u_A(x1)u_B(x2) ± u_B(x1)u_A(x2) (обмен — симметрия по перестановке, бозоны «+», фермионы «−»)."""
    x = np.arange(N) - N // 2; p = 2 * np.pi * np.fft.fftfreq(N); V = np.where(np.abs(x) < wb / 2, Vb, 0.0)
    psi = np.exp(-(x - x0) ** 2 / (4 * s * s) + 1j * k0 * x).astype(complex); psi /= np.linalg.norm(psi)
    eV = np.exp(-0.5j * dt * V); eT = np.exp(-1j * dt * p * p / (2 * m)); n = int(round(t / dt))
    want = {int(round(ts / dt)): ts for ts in (snaps or [])}; out = []                              # snaps — моменты, в которые сохранить ψ
    for it in range(n + 1):
        if it in want: out.append(psi.copy())
        if it < n: psi = eV * np.fft.ifft(eT * np.fft.fft(eV * psi))
    return (x, psi, out) if snaps is not None else (x, psi)

def stern_gerlach(Ng, m, n, F, s, T, dt=0.05):
    """[решётка + решатель] прибор Штерна — Герлаха на решётке счёта: частица со спином (две компоненты), поле прибора — вдоль n с градиентом вдоль n
    (идеализация: H = p²/2m − F (n·r)(σ·n), сила ±F вдоль n у спина ±n; направление n — условие опыта, в т.ч. не по осям решётки). Пакет в покое (ширина s),
    время T; счётчики — полупространства n·r > 0 / < 0. Возвращает элементы измерения M₊, M₋ (2×2, в базисе z): M_ab = Σ_{r ∈ счётчик} ψ^(a)(r)†ψ^(b)(r),
    где ψ^(a) — эволюция начального спина a. Идеальный прибор: M± = (1 ± σ·n)/2."""
    n = np.asarray(n, float); n = n / np.linalg.norm(n); x = np.fft.fftfreq(Ng, 1.0 / Ng); X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)
    p = 2 * np.pi * np.fft.fftfreq(Ng); Tk = (p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2) / (2 * m)
    sn = n[0] * np.array([[0, 1], [1, 0]]) + n[1] * np.array([[0, -1j], [1j, 0]]) + n[2] * np.array([[1, 0], [0, -1]])
    ev, Q = np.linalg.eigh(sn); u = X @ n                                                                       # σ·n = Q diag(ev) Q†
    eT = np.exp(-1j * dt * Tk); g0 = np.exp(-(X ** 2).sum(-1) / (4 * s * s)); g0 /= np.linalg.norm(g0); out = []
    for a in range(2):
        c = Q.conj().T[:, a]                                                                                    # начальный спин a (базис z) в собственном базисе σ·n
        comps = []
        for k in range(2):                                                                                      # в собственном базисе σ·n уравнения расцепляются
            q = c[k] * g0.astype(complex); e2 = np.exp(0.5j * dt * F * u * ev[k])
            for _ in range(int(round(T / dt))): q = e2 * sf.ifftn(eT * sf.fftn(e2 * q, workers=W), workers=W)
            comps.append(q)
        psi = np.einsum('ak,kxyz->axyz', Q, np.array(comps)); out.append(psi)                                 # назад в базис z
    side = u > 0; M = []
    for msk in (side, ~side):
        M.append(np.array([[np.vdot(out[a][:, msk], out[b][:, msk]) for b in range(2)] for a in range(2)]))
    return M[0], M[1]

def bethe_lanczos(Ng, m, kap, n=0, steps=300):
    """[решатель] бетевский логарифм через Ланцоша (квадратура Гаусса спектральной меры pψ): Σ|p_nm|²Δ ln Δ без резольвенты; ln k₀ = N/D − ln Ry."""
    w, U, H, pop, X, sh = atom_states(Ng, m, kap, 6 if n else 1); j = 0
    if n:
        e2 = w[1:5]; d = [np.sum(np.abs(e2 - v) < 1e-6 * abs(v)) for v in e2]; j = 1 + int(np.nonzero(np.array(d) == 1)[0][0])
    E = w[j]; psi = U[:, j].reshape(sh); Ry = m * kap * kap / 2; N = 0.0; D = 0.0
    for i in range(3):
        q = pop(psi, i).ravel(); q = q - np.vdot(psi.ravel(), q) * psi.ravel(); nq = np.linalg.norm(q); v = q / nq; vp = np.zeros_like(v); b = 0.0; al = []; be = []
        for _ in range(steps):
            wv = H(v); a = np.vdot(v, wv).real; wv = wv - a * v - b * vp; b = np.linalg.norm(wv); al.append(a); be.append(b)
            if b < 1e-12: break
            vp, v = v, wv / b
        T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1); th, Z = np.linalg.eigh(T); wt = nq * nq * Z[0] ** 2; dl = np.maximum(th - E, 1e-300)
        ok = th - E > 1e-9; N += np.sum(wt[ok] * dl[ok] * np.log(dl[ok])); D += np.sum(wt[ok] * dl[ok])
    return N / D - math.log(Ry), D, E / Ry

# --------------------------- щель и мезоны лёгких кварков (перенесено из scripts/gap31.py) ---------------------------

g0 = np.eye(4, dtype=complex); beta = np.diag([1, 1, -1, -1]).astype(complex)
sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.array([[1, 0], [0, -1]], complex); z2 = np.zeros((2, 2))
alph = [np.block([[z2, s], [s, z2]]) for s in (sx, sy, sz)]; g5 = np.block([[z2, np.eye(2)], [np.eye(2), z2]]).astype(complex)

def gap_setup(Ng, sig, m):
    """[решётка] Дирак на периодической решётке счёта (точный импульс), конфайнмент — символ (−Δ)⁻²: Ṽ = 8πσ/q⁴ (σ здесь — σ_g, мезонная струна C_Fσ_g)."""
    p = 2 * np.pi * np.fft.fftfreq(Ng, 1.0); P = np.stack(np.meshgrid(p, p, p, indexing='ij'), -1)            # ā = 1; синк: импульс = p точно
    if os.environ.get('KIN', 'exact') == 'wilson':                                  # локальная кинетика: sin p и масса Вильсона r·Σ(1 − cos p) (блок 7, §37: проверка на локальной схеме)
        rW = float(os.environ.get('RW', '1')); h0 = sum(np.sin(P[..., i])[..., None, None] * alph[i] for i in range(3)) + (m + rW * (3 - np.cos(P).sum(-1)))[..., None, None] * beta
    else: h0 = sum(P[..., i, None, None] * alph[i] for i in range(3)) + m * beta
    q2 = (P ** 2).sum(-1); Vq = np.where(q2 > 0, 8 * math.pi * sig / np.maximum(q2, 1e-30) ** 2, 0.0)
    Vx = np.fft.ifftn(Vq).real * 1.0                                                                  # V(x) = (1/(N a³))Σ_q Ṽ e^{iqx}, a = 1
    return P, h0, Vx

def sigma_of(Pi, Vx, CF=4 / 3, reg=False):
    """Σ(p) = (C_F/2)∫Ṽ(p − q)[Π(q) − Π(p)]: инфракрасно-расходящаяся часть c·Π(p) (бесконечная масса одиночного кварка) вычтена — она коммутирует
    с ρ(p, t) (c(1 − 2ρ) и ρ) и на знак моря и динамику бесцветных мезонов не влияет; без вычета TDHF теряет точность на огромных частотах."""
    Pix = np.fft.ifftn(Pi, axes=(0, 1, 2)); S = np.fft.fftn(Vx[..., None, None] * Pix, axes=(0, 1, 2))
    return (CF / 2) * (S - Vx[0, 0, 0] * Pi if reg else S)        # в щели — полная Σ (она решает, что занято); в динамике — без c·Π (коммутирует с ρ)

def sign_h(h):
    e, U = np.linalg.eigh(h); return np.einsum('...ij,...j,...kj->...ik', U, np.sign(e), U.conj())

def gap(Ng, sig, m, it=400, mix=0.5, tol=1e-9, Pi0=None):
    """[решатель] уравнение щели: Π = sign(h₀ + Σ[Π]), смешивание до невязки tol; конденсат на цвет и киральный угол sinφ(p)."""
    P, h0, Vx = gap_setup(Ng, sig, m); Pi = sign_h(h0 + 0.3 * beta) if Pi0 is None else Pi0
    for k in range(it):
        Pn = sign_h(h0 + sigma_of(Pi, Vx)); d = np.abs(Pn - Pi).max(); Pi = mix * Pn + (1 - mix) * Pi
        if d < tol: break
    Pi = sign_h(h0 + sigma_of(Pi, Vx)); cond = -0.5 * np.real(np.einsum('ij,...ji->...', beta, Pi)).mean()          # ⟨ψ̄ψ⟩ на цвет на ячейку (a = 1)
    Ms = 0.25 * np.real(np.einsum('ij,...ji->...', beta, Pi))                                                     # sin φ(p) — киральный угол
    return Pi, cond, Ms, P, h0, Vx, d

def tdhf_mesons(Pi, h0, Vx, kick, T=60.0, dt=0.05, eps=1e-4):
    """мезоны в покое: ρ = (1 − Π)/2, пинок e^{iεΓ}, ρ̇ = −i[h[ρ], ρ] (средняя точка); отклик tr(Γρ)."""
    G = 1j * beta @ g5 if kick == 'ps' else beta                                                                  # ψ̄iγ5ψ: ψ†βiγ5ψ; ψ̄ψ: ψ†βψ
    Gh = 0.5 * (G + G.conj().T); e, U = np.linalg.eigh(Gh); Uk = U @ np.diag(np.exp(1j * eps * e)) @ U.conj().T
    rho = 0.5 * (np.eye(4) - Pi); rho = Uk @ rho @ Uk.conj().T
    def H(r): return h0 + sigma_of(np.eye(4) - 2 * r, Vx, reg=True)
    def step(r, h, tau):
        e_, V_ = np.linalg.eigh(h); Ut = np.einsum('...ij,...j,...kj->...ik', V_, np.exp(-1j * tau * e_), V_.conj()); return Ut @ r @ np.conj(np.swapaxes(Ut, -1, -2))
    ts, sg = [], []
    for s in range(int(T / dt)):
        ts.append(s * dt); sg.append(np.real(np.einsum('ij,...ji->...', Gh, rho)).sum()); rm = step(rho, H(rho), dt / 2); rho = step(rho, H(rm), dt)
    ts = np.array(ts); sg = np.array(sg); sg -= np.polyval(np.polyfit(ts, sg, 1), ts)
    om = np.linspace(0.02, 6, 6000); S = np.abs(np.exp(-1j * np.outer(om, ts)) @ (sg * np.hanning(len(ts)))); S /= S.max()
    pk = [(om[i], S[i]) for i in range(1, len(om) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > 0.08]
    return sorted(pk)[:4]

def pion_mass(Pi0, Ng, sig, mq, T, dt=0.1):
    """масса пиона: аксиальный пинок e^{iεγ5} (поворот конденсата), отклик ψ̄iγ5ψ(t), низшая частота; при m → 0 — Голдстоун, при малых m — m_π ∝ √m (ГОР)."""
    Pm, cm, Ms, P, h0, Vx, d = gap(Ng, sig, mq, Pi0=Pi0)
    e, U = np.linalg.eigh(g5); Uk = U @ np.diag(np.exp(1j * 1e-4 * e)) @ U.conj().T; rho = Uk @ (0.5 * (np.eye(4) - Pm)) @ Uk.conj().T
    H = lambda r: h0 + sigma_of(np.eye(4) - 2 * r, Vx, reg=True)
    def step(r, h, tau):
        e_, V_ = np.linalg.eigh(h); Ut = np.einsum('...ij,...j,...kj->...ik', V_, np.exp(-1j * tau * e_), V_.conj()); return Ut @ r @ np.conj(np.swapaxes(Ut, -1, -2))
    ts, sg = [], []
    for s_ in range(int(T / dt)):
        ts.append(s_ * dt); sg.append(np.real(np.einsum('ij,...ji->...', 1j * beta @ g5, rho)).sum()); rm = step(rho, H(rho), dt / 2); rho = step(rho, H(rm), dt)
    ts = np.array(ts); sg = np.array(sg) - np.mean(sg); om = np.linspace(0.002, 1.2, 4000); S = np.abs(np.exp(-1j * np.outer(om, ts)) @ (sg * np.hanning(len(ts))))
    return om[int(np.argmax(S))]

# --------------------------- Дирак на узлах счёта и синк-производная (из scripts/spin31.py, count3d.py) ---------------------------

def d2_slac(dj, a):
    """−∂² синк (SLAC) на ровной цепочке: символ k² во всей зоне |k| < π/a."""
    return np.where(dj == 0, math.pi ** 2 / (3 * a * a), 2 * (-1.0) ** dj / (np.where(dj == 0, 1, dj) ** 2 * a * a))

def lattice_ops(site, a):
    n = len(site); dn = site[:, None, :] - site[None, :, :]; L = np.zeros((n, n)); P = []
    for ax in range(3):
        o1, o2 = [q for q in range(3) if q != ax]; same = (dn[..., o1] == 0) & (dn[..., o2] == 0); dj = dn[..., ax]
        L += np.where(same, d2_slac(dj, a), 0.0)
        D1 = np.where(same & (dj != 0), (-1.0) ** dj / (np.where(dj == 0, 1, dj) * a), 0.0); P.append(-1j * D1)        # p = −i∂, символ k во всей зоне
    return L, P

def levels_groups(e, tol=2e-4):
    out = []; i = 0
    while i < len(e):
        j = i
        while j + 1 < len(e) and e[j + 1] - e[i] < tol: j += 1
        out.append((float(np.mean(e[i:j + 1])), j - i + 1)); i = j + 1
    return out

def dirac_np_grid(m, U, Kb, Lb=26.0, Ng=64, k=14, scalar=False):
    """эталон: 2-спинор положительной частоты в импульсах; H = E_p + A†·U·A, A = N(1; σ·p/(E + m)), полоса |p| ≤ K."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    p = 2 * np.pi * np.fft.fftfreq(Ng, Lb / Ng); PX, PY, PZ = np.meshgrid(p, p, p, indexing='ij'); P2 = PX ** 2 + PY ** 2 + PZ ** 2
    E = np.sqrt(P2 + m * m); inb = P2 <= Kb ** 2; Nn = np.sqrt((E + m) / (2 * E)); f = Nn / (E + m)
    def mv(v):
        v = v.reshape(2, Ng, Ng, Ng) * inb; a1, a2 = v
        c = [Nn * a1, Nn * a2, f * (PZ * a1 + (PX - 1j * PY) * a2), f * ((PX + 1j * PY) * a1 - PZ * a2)]
        u = [np.fft.fftn(U * np.fft.ifftn(q, norm='ortho'), norm='ortho') for q in c]
        o1 = Nn * u[0] + f * (PZ * u[2] + (PX - 1j * PY) * u[3]); o2 = Nn * u[1] + f * ((PX + 1j * PY) * u[2] - PZ * u[3])   # A† (σ·p эрмитова)
        out = np.stack([np.where(inb, E * a1 + o1, 50.0 * v[0]), np.where(inb, E * a2 + o2, 50.0 * v[1])]); return out.ravel()
    if scalar:
        mv1 = lambda v: (np.where(inb, E, 50.0) * np.fft.fftn(v.reshape(Ng, Ng, Ng), norm='ortho') if False else None)
        def mvs(v):
            vf = np.fft.fftn(v.reshape(Ng, Ng, Ng), norm='ortho'); vk = vf * inb
            t1 = np.fft.ifftn(np.where(inb, E * vf, 50.0 * vf), norm='ortho'); t2 = np.fft.ifftn(np.fft.fftn(U * np.fft.ifftn(vk, norm='ortho'), norm='ortho') * inb, norm='ortho')
            return (t1 + t2).ravel()
        e = eigsh(LinearOperator((Ng ** 3, Ng ** 3), matvec=mvs, dtype=complex), k=k // 2, which='SA', return_eigenvectors=False); return np.sort(e.real)
    e = eigsh(LinearOperator((2 * Ng ** 3, 2 * Ng ** 3), matvec=mv, dtype=complex), k=k, which='SA', return_eigenvectors=False); return np.sort(e.real)

# --------------------------- Янг — Миллс SU(3) на решётке счёта (блок 11) ---------------------------
# [решётка + решатель] связи U_μ(x) ∈ SU(3) на рёбрах решётки счёта (3 оси среза + ось слоёв), действие Вильсона S = β Σ (1 − ⅓ Re tr U_□).
# Самодействие глюонов — в некоммутативности U; ничего про конфайнмент не задаётся (сравни: в `gap31`/`baryon31` струна — символ (−Δ)⁻² из счёта).

def ym_cold(L):
    return np.broadcast_to(np.eye(3, dtype=complex), (4, L, L, L, L, 3, 3)).copy()

def _dag(A): return np.conj(np.swapaxes(A, -1, -2))

def ym_staples(U, mu):
    """сумма скобок A_μ(x): Re tr(U_μ(x) A) — локальное действие связи."""
    A = np.zeros_like(U[0])
    for nu in range(4):
        if nu == mu: continue
        Un_xmu = np.roll(U[nu], -1, axis=mu); Um_xnu = np.roll(U[mu], -1, axis=nu)
        A += Un_xmu @ _dag(Um_xnu) @ _dag(U[nu])
        Un_b = np.roll(Un_xmu, 1, axis=nu); Um_b = np.roll(U[mu], 1, axis=nu); Un_bb = np.roll(U[nu], 1, axis=nu)
        A += _dag(Un_b) @ _dag(Um_b) @ Un_bb
    return A

def _kp_sample(a, rng):
    """Кеннеди — Пендлтон: x₀ с плотностью √(1 − x₀²) e^{a x₀} (векторно, отбор по маске)."""
    x0 = np.empty_like(a); todo = np.ones(a.shape, bool)
    while todo.any():
        n = todo.sum(); r1, r2, r3, r4 = rng.random((4, n)); aa = a[todo]
        d = -(np.log(r1) + np.cos(2 * np.pi * r2) ** 2 * np.log(r3)) / aa
        ok = r4 ** 2 <= 1 - d / 2; idx = np.flatnonzero(todo)
        x0[idx[ok]] = 1 - d[ok]; todo[idx[ok]] = False
    return x0

def _su2_random(x0, rng):
    n = x0.shape; v = rng.normal(size=n + (3,)); v /= np.linalg.norm(v, axis=-1, keepdims=True); r = np.sqrt(np.maximum(1 - x0 ** 2, 0))[..., None] * v
    return x0, r

def _cm_link(Uu, A, beta, rng):
    """одно обновление связей Uu (n×3×3) тепловой ванной Кабиббо — Маринари при заданных скобках A (три подгруппы SU(2), Кеннеди — Пендлтон)."""
    for (i, j) in ((0, 1), (0, 2), (1, 2)):
        Wm = Uu @ A; w11, w12, w21, w22 = Wm[:, i, i], Wm[:, i, j], Wm[:, j, i], Wm[:, j, j]
        a0 = 0.5 * (w11 + w22).real; a3 = 0.5 * (w11 - w22).imag; a2 = 0.5 * (w12 - w21).real; a1 = 0.5 * (w12 + w21).imag
        k = np.sqrt(a0 ** 2 + a1 ** 2 + a2 ** 2 + a3 ** 2); k = np.maximum(k, 1e-12)
        V = np.stack([a0, a1, a2, a3], -1) / k[:, None]                                     # V = v0 + i v·σ
        x0 = _kp_sample(2 * beta / 3 * k, rng); x0, xv = _su2_random(x0, rng)
        X = np.concatenate([x0[:, None], xv], -1)                                          # X = R V ⇒ R = X V†
        x0_, x1, x2, x3 = X.T; v0, v1, v2, v3 = V.T                                        # кватернионное умножение X ∘ V†  (V† = v0 − i v·σ)
        r0 = x0_ * v0 + x1 * v1 + x2 * v2 + x3 * v3
        r1 = -x0_ * v1 + x1 * v0 - (x2 * v3 - x3 * v2); r2 = -x0_ * v2 + x2 * v0 - (x3 * v1 - x1 * v3); r3 = -x0_ * v3 + x3 * v0 - (x1 * v2 - x2 * v1)
        R2 = np.empty((len(r0), 2, 2), complex)
        R2[:, 0, 0] = r0 + 1j * r3; R2[:, 0, 1] = r2 + 1j * r1; R2[:, 1, 0] = -r2 + 1j * r1; R2[:, 1, 1] = r0 - 1j * r3
        R3 = np.broadcast_to(np.eye(3, dtype=complex), (len(r0), 3, 3)).copy(); R3[:, i, i] = R2[:, 0, 0]; R3[:, i, j] = R2[:, 0, 1]; R3[:, j, i] = R2[:, 1, 0]; R3[:, j, j] = R2[:, 1, 1]
        Uu = R3 @ Uu
    return Uu

def ym_heatbath(U, beta, rng, freeze_even=None):
    """один проход тепловой ванны Кабиббо — Маринари (три подгруппы SU(2)), шахматно по чётности узлов.
    freeze_even = ось слоёв: пространственные связи на чётных слоях не трогаются (границы слоёв для многоуровневого чтения)."""
    L = U.shape[1]; idx = np.indices((L,) * 4); g = idx.sum(0) % 2
    for mu in range(4):
        for par in (0, 1):
            msk = g == par
            if freeze_even is not None and mu != freeze_even: msk = msk & (idx[freeze_even] % 2 == 1)
            A = ym_staples(U, mu)[msk]
            U[mu][msk] = _cm_link(U[mu][msk], A, beta, rng)
    return U

def ym_multihit(U, beta, rng, nhit=10, t_axis=3):
    """[прибор чтения] каждая связь по оси слоёв заменена средним по своему условному распределению (скобки — из остальных связей, фиксированы):
    nhit шагов тепловой ванны от текущего значения, среднее. Для петель, где временные линии не соседи (R ≥ 2; барион — √2R), ⟨W⟩ не меняется, шум — падает
    (Паризи — Петронцио — Рапуано). Возвращает U с заменённой осью слоёв (не унитарные матрицы)."""
    A = ym_staples(U, t_axis).reshape(-1, 3, 3); Uu = U[t_axis].reshape(-1, 3, 3).copy(); S = np.zeros_like(Uu)
    for _ in range(nhit): Uu = _cm_link(Uu, A, beta, rng); S += Uu
    V = U.copy(); V[t_axis] = (S / nhit).reshape(U[t_axis].shape); return V

def ym_multilevel(U, beta, rng, Rs, n_inner=40, stride=2, t_axis=3, nape=12, alpha=0.5, nhit=0):
    """[прибор чтения] многоуровневое чтение петель (Люшер — Вайс): мир разбит на слои толщины 2 по оси слоёв; пространственные связи на чётных слоях —
    границы (фиксированы), внутри слоёв — n_inner проходов тепловой ванны; при фиксированных границах слои независимы ⇒ среднее произведения временных
    линий по слою (тензор: барион — T₁⊗T₂⊗T₃, 27×27; пара — T̄₁⊗T₂, 9×9) усредняется внутри слоя, потом слои перемножаются. Шум падает экспоненциально по T.
    Концы — сглаженные пространственные линии на границах (APE, только пространственные скобки). Узлы-соединения — подрешётка с шагом stride.
    nhit > 0: внутри слоя временные связи ещё и усреднены по окружению (multihit; линии не соседи при R ≥ 2).
    Возвращает W3[R, n], Wq[R, n] для T = 2n (n = 1 … L/2 − 1), средние по узлам и слоям-началам."""
    assert t_axis == 3
    L = U.shape[1]; ns = L // 2; Us = ym_smear(U, nape, alpha); sl = slice(0, L, stride); nj = (L // stride) ** 3
    E27 = np.zeros(27, complex)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                E27[9 * a + 3 * b + c] = {(0, 1, 2): 1, (1, 2, 0): 1, (2, 0, 1): 1, (0, 2, 1): -1, (2, 1, 0): -1, (1, 0, 2): -1}.get((a, b, c), 0)
    I3 = np.broadcast_to(np.eye(3, dtype=complex), U[0].shape)
    Sl = {ax: [I3.copy()] for ax in range(3)}                                                # пространственные линии из каждого узла длины R
    for ax in range(3):
        for R in range(1, max(Rs) + 1): Sl[ax].append(Sl[ax][-1] @ np.roll(Us[ax], -(R - 1), axis=ax))
    def J(A): return A[sl, sl, sl][..., 0::2, :, :].reshape(nj, ns, 3, 3)                      # узлы-соединения × слои-границы (чётные t)
    lB, rB, lQ, rQ = {}, {}, {}, {}
    for R in Rs:
        S = [J(Sl[ax][R]) for ax in range(3)]                                                   # [nj, ns, 3, 3]: линия на границе 2s
        K = np.einsum('...ad,...be,...cf->...abcdef', S[0], S[1], S[2]).reshape(nj, ns, 27, 27)
        lB[R] = np.einsum('i,...ij->...j', E27, K); rB[R] = np.einsum('i,...ij->...j', E27, K.conj())
        lQ[R] = [J(Sl[ax][R]).reshape(nj, ns, 9) for ax in range(3)]; rQ[R] = [J(Sl[ax][R]).conj().reshape(nj, ns, 9) for ax in range(3)]
    accB = {R: np.zeros((nj, ns, 27, 27), complex) for R in Rs}; accQ = {R: np.zeros((3, nj, ns, 9, 9), complex) for R in Rs}
    V = U.copy()
    for k in range(n_inner):
        V = ym_heatbath(V, beta, rng, freeze_even=t_axis); Vt = ym_multihit(V, beta, rng, nhit)[3] if nhit > 0 else V[3]   # nhit: временные связи — среднее по окружению
        tau = Vt[..., 0::2, :, :] @ Vt[..., 1::2, :, :]                                     # [L, L, L, ns, 3, 3]: две временные связи слоя s
        for R in Rs:
            Tq = [np.roll(tau, -R, axis=ax)[sl, sl, sl].reshape(nj, ns, 3, 3) for ax in range(3)]
            accB[R] += np.einsum('...ad,...be,...cf->...abcdef', Tq[0], Tq[1], Tq[2]).reshape(nj, ns, 27, 27)
            T0 = tau[sl, sl, sl].reshape(nj, ns, 3, 3).conj()
            for ax in range(3): accQ[R][ax] += np.einsum('...ad,...bc->...abdc', T0, Tq[ax]).reshape(nj, ns, 9, 9)
    W3 = np.full((max(Rs) + 1, ns), np.nan); Wq = np.full((max(Rs) + 1, ns), np.nan)
    for R in Rs:
        TB = accB[R] / n_inner; TQ = accQ[R] / n_inner
        for n in range(1, ns):
            vb, vq = 0.0, 0.0
            for s0 in range(ns):
                P = TB[:, s0]; Q = TQ[:, :, s0]
                for j in range(1, n): P = P @ TB[:, (s0 + j) % ns]; Q = Q @ TQ[:, :, (s0 + j) % ns]
                s1 = (s0 + n) % ns
                vb += np.einsum('ni,nij,nj->', lB[R][:, s0], P, rB[R][:, s1]).real / 6 / nj
                vq += sum(np.einsum('ni,nij,nj->', lQ[R][ax][:, s0], Q[ax], rQ[R][ax][:, s1]).real for ax in range(3)) / 3 / 3 / nj
            W3[R, n] = vb / ns; Wq[R, n] = vq / ns
    return W3, Wq

def ym_reunit(U):
    Q, Rr = np.linalg.qr(U); d = np.diagonal(Rr, axis1=-2, axis2=-1); Q = Q * (d / np.abs(d))[..., None, :]
    det = np.linalg.det(Q); return Q / det[..., None, None] ** (1 / 3)

def ym_plaquette(U):
    s = 0.0; c = 0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            P = U[mu] @ np.roll(U[nu], -1, axis=mu) @ _dag(np.roll(U[mu], -1, axis=nu)) @ _dag(U[nu]); s += np.trace(P, axis1=-2, axis2=-1).real.mean() / 3; c += 1
    return s / c

def ym_wilson(U, Rmax, Tmax, t_axis=3):
    """петли Вильсона W(R, T): R — вдоль осей среза, T — вдоль оси слоёв; среднее по узлам и трём осям."""
    W = np.zeros((Rmax + 1, Tmax + 1)); 
    for ax in [a for a in range(4) if a != t_axis]:
        Ls = [np.broadcast_to(np.eye(3, dtype=complex), U[0].shape).copy()]                        # линия по ax длины R из каждого узла
        for R in range(1, Rmax + 1): Ls.append(Ls[-1] @ np.roll(U[ax], -(R - 1), axis=ax))
        Lt = [np.broadcast_to(np.eye(3, dtype=complex), U[0].shape).copy()]
        for T in range(1, Tmax + 1): Lt.append(Lt[-1] @ np.roll(U[t_axis], -(T - 1), axis=t_axis))
        for R in range(1, Rmax + 1):
            for T in range(1, Tmax + 1):
                P = Ls[R] @ np.roll(Lt[T], -R, axis=ax) @ _dag(np.roll(Ls[R], -T, axis=t_axis)) @ _dag(Lt[T])
                W[R, T] += np.trace(P, axis1=-2, axis2=-1).real.mean() / 3 / 3
    return W

def ym_smear(U, n=10, alpha=0.5, t_axis=3):
    """сглаживание пространственных связей (APE) для чтения петель — только прибор чтения; связи по оси слоёв не трогаются."""
    Us = U.copy()
    for _ in range(n):
        new = Us.copy()
        for mu in range(4):
            if mu == t_axis: continue
            S = np.zeros_like(Us[mu])
            for nu in range(4):
                if nu in (mu, t_axis): continue
                S += np.roll(Us[nu], 0, axis=0) @ np.roll(Us[mu], -1, axis=nu) @ _dag(np.roll(Us[nu], -1, axis=mu))
                S += _dag(np.roll(Us[nu], 1, axis=nu)) @ np.roll(Us[mu], 1, axis=nu) @ np.roll(np.roll(Us[nu], 1, axis=nu), -1, axis=mu)
            new[mu] = ym_reunit((1 - alpha) * Us[mu] + alpha / 4 * S)
        Us = new
    return Us

# =============================== [эталон] — только сверка ===============================
AIRY1 = 2.33811          # первый нуль Ai: мезон E = (σ²/2μ)^{1/3}·2.33811
HE_EXACT = -2.903724     # гелий, бесконечная масса ядра
H2_E14 = -1.174475       # H₂, R = 1.4011 (Пахуцкий 2010)
H2_DE = 0.174475
BETHE_1S, BETHE_2S = 2.984129, 2.811770
YM_PLAQ = {5.7: 0.5491, 6.0: 0.5937}       # решёточная КХД (чистая SU(3), бесконечный объём): ⟨P⟩
YM_SIGMA = {5.7: 0.159, 6.0: 0.0476}      # σa² (Баллы, Хюбер; Неккер — Зоммер), порядок величины

def meson_cont(sig, kap, m, N=20000):
    """непрерывная s-волна, μ = m/2: −u''/2μ + (σr − κ/r)u."""
    Rm = 30 / (m * sig) ** (1 / 3); h = Rm / N; r = (np.arange(N) + 1) * h
    return eigh_tridiagonal(1 / (m / 2 * h * h) + sig * r - kap / r, -0.5 / (m / 2 * h * h) * np.ones(N - 1), select='i', select_range=(0, 0))[0][0]

def baryon_cont(sig, kap, m, nmc=400000, seed=1, N=12000):
    """гиперсферы K = 0: ρ = (r1 − r2)/√2, λ = (r1 + r2 − 2r3)/√6, T = (p_ρ² + p_λ²)/2m; V₀(R) = (σ/2)c₁R − (κ/2)c₋₁/R (средние по S⁵); верхняя граница."""
    rs = np.random.default_rng(seed); n = rs.normal(size=(nmc, 6)); n /= np.linalg.norm(n, axis=1)[:, None]; a, b = n[:, :3], n[:, 3:]
    d = [math.sqrt(2) * np.linalg.norm(a, axis=1), np.linalg.norm(a / math.sqrt(2) + math.sqrt(1.5) * b, axis=1), np.linalg.norm(-a / math.sqrt(2) + math.sqrt(1.5) * b, axis=1)]
    c1 = np.mean(sum(d)); cm1 = np.mean(sum(1 / x for x in d))
    Rm = 40 / (m * sig) ** (1 / 3); h = Rm / N; R = (np.arange(N) + 1) * h
    main = 1 / (m * h * h) + (15 / 4) / (2 * m * R ** 2) + 0.5 * sig * c1 * R - 0.5 * kap * cm1 / R
    return eigh_tridiagonal(main, -0.5 / (m * h * h) * np.ones(N - 1), select='i', select_range=(0, 0))[0][0]

def g_dirac(n, kD, kap):
    """[эталон] g-фактор уровня Дирака (n, κ_D): g = κ_D(2κ_D E/m − 1)/(2j(j + 1)), j = |κ_D| − ½ (1s: Брейт; 2p½: κ_D = +1; 2p3/2: κ_D = −2)."""
    j = abs(kD) - 0.5; d = j + 0.5 - math.sqrt((j + 0.5) ** 2 - kap * kap); E = 1 / math.sqrt(1 + (kap / (n - d)) ** 2)
    return kD * (2 * kD * E - 1) / (2 * j * (j + 1))

def g_breit(kap, n=1):
    """[эталон] g-фактор связанного электрона 1s½ по Брейту (1928): g = (2/3)(1 + 2√(1 − κ²))."""
    return 2 / 3 * (1 + 2 * math.sqrt(1 - kap * kap))

def dirac_ref(n, j, m, kap):
    d = j + 0.5 - math.sqrt((j + 0.5) ** 2 - kap * kap); return m / math.sqrt(1 + (kap / (n - d)) ** 2)

def full_ratio(ka, nr=200, nt=48, nph=48, ndir=60):
    """непрерывная (a₀ = 1): Γ_полн/Γ_диполь для 2p → 1s при k·a₀ = 3κ/8 (вне диполя — эффект сильной связи, не решётки)."""
    # a0 = 1; ψ1s = e^{-r}/√π; ψ2p_z = z e^{-r/2}/√(32π); amplitude ⟨1s|e^{-ik·r} ε·∇|2p_z⟩
    r = np.linspace(1e-4, 40, nr * 10); wr = np.gradient(r)
    x, wt = leggauss(nt); th = np.arccos(x); ph = np.linspace(0, 2 * np.pi, nph, endpoint=False); wp = 2 * np.pi / nph
    R, TH, PH = np.meshgrid(r, th, ph, indexing='ij'); W = (wr[:, None, None] * wt[None, :, None] * wp) * R ** 2
    X = R * np.sin(TH) * np.cos(PH); Y = R * np.sin(TH) * np.sin(PH); Z = R * np.cos(TH)
    s1 = np.exp(-R) / math.sqrt(math.pi); N = 1 / math.sqrt(32 * math.pi); e = np.exp(-R / 2)
    g = [N * (-X * Z / (2 * R)) * e, N * (-Y * Z / (2 * R)) * e, N * (1 - Z * Z / (2 * R)) * e]           # ∇(z e^{-r/2})
    i = np.arange(ndir) + 0.5; tt = np.arccos(1 - 2 * i / ndir); pp = math.pi * (1 + 5 ** 0.5) * i
    acc = 0.0; acc0 = 0.0
    for a, b in zip(tt, pp):
        n = np.array([math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)]); e1 = np.cross(n, [0.3, 0.5, 0.81]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        phs = np.exp(-1j * ka * (n[0] * X + n[1] * Y + n[2] * Z))
        for ev in (e1, e2):
            f = sum(ev[j] * g[j] for j in range(3)) * s1 * W
            acc += abs((phs * f).sum()) ** 2; acc0 += abs(f.sum()) ** 2
    return acc / acc0

def partial_waves(k, m, g, mu, lmax=30, R=60.0):
    """фазы δ_l для −u''/2m + [l(l+1)/2mr² + V]u = k²/2m u (Нумеров по r до R, сшивка с j_l, y_l)."""
    N = 24000; r = np.linspace(R / N, R, N); h = r[1] - r[0]; V = g * np.exp(-mu * r) / r; out = []
    for l in range(lmax + 1):
        f = 2 * m * V + l * (l + 1) / r ** 2 - k * k; u = np.zeros(N); u[0] = r[0] ** (l + 1); u[1] = r[1] ** (l + 1)
        for i in range(1, N - 1):
            u[i + 1] = (2 * u[i] * (1 + 5 * h * h * f[i] / 12) - u[i - 1] * (1 - h * h * f[i - 1] / 12)) / (1 - h * h * f[i + 1] / 12)
            if abs(u[i + 1]) > 1e200: u[:i + 2] /= 1e200
        r1, r2 = r[-200], r[-1]; u1, u2 = u[-200], u[-1]
        j1, j2, y1, y2 = k * r1 * spherical_jn(l, k * r1), k * r2 * spherical_jn(l, k * r2), k * r1 * spherical_yn(l, k * r1), k * r2 * spherical_yn(l, k * r2)
        den = j1 * y2 - j2 * y1; a = (u1 * y2 - u2 * y1) / den; b = (j1 * u2 - j2 * u1) / den; out.append(math.atan(-b / a))   # u ∝ ĵ cosδ − n̂ sinδ
    return np.array(out)

def f_theta(k, d, th):
    l = np.arange(len(d)); c = (2 * l + 1) * np.exp(1j * d) * np.sin(d) / k
    return np.array([np.sum(c * eval_legendre(l, math.cos(t))) for t in th])

def heaviside_E(q, v, X, rho):
    """[эталон] поле равномерно движущегося точечного заряда (вдоль x): (E∥, E⊥) = q(1 − v²)(X, ρ)/[X² + (1 − v²)ρ²]^{3/2}."""
    g2 = 1 - v * v; d = (X * X + g2 * rho * rho) ** 1.5; return q * g2 * X / d, q * g2 * rho / d


def scatter_ref(m, g, mu, k0, s_par, edges, dOm):
    """[эталон] парциальные волны (Нумеров), |f|² усреднён по импульсам пакета вдоль пучка (гаусс σ_k = 1/2σ_∥): полное и угловое сечение."""
    ks = k0 + np.linspace(-3, 3, 13) / (2 * s_par); wk = np.exp(-0.5 * ((ks - k0) * 2 * s_par) ** 2); wk /= wk.sum()
    tg = np.linspace(0, math.pi, 721); fs = []; stot = 0.0
    for kq, wq in zip(ks, wk):
        d = partial_waves(kq, m, g, mu); fs.append(wq * np.abs(f_theta(kq, d, tg)) ** 2); stot += wq * 4 * math.pi / kq ** 2 * np.sum((2 * np.arange(len(d)) + 1) * np.sin(d) ** 2)
    fa = np.sum(fs, 0); nb = len(dOm)
    ds = np.array([np.trapezoid(fa[(tg >= edges[i]) & (tg <= edges[i + 1])] * np.sin(tg[(tg >= edges[i]) & (tg <= edges[i + 1])]), tg[(tg >= edges[i]) & (tg <= edges[i + 1])]) * 2 * math.pi / dOm[i] for i in range(nb)])
    return stot, ds
