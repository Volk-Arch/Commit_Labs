"""ЕДИНИЦА И НАВЕДЁННЫЕ СИЛЫ — одна цепочка «шаг кристалла в планковских длинах и зерно» (вместо сценариев ga1_31, ga2_31, b3_31, g2_31, g3_31, k10_31, k10b_31, sec6_31 и ядра adcolor_31;
журнал track31-doc §90, §97–105, §115, §205, §361, §400, §468, §484).
  1. Статистика тонких меток (stats): алфавит, число меток, отношение ⟨x′²⟩/⟨y′²⟩, ā₄ и ā (Калуца — Клейн).
  2. Молекулы горизонта на 4D-кристалле (Доу — Соркин; Бартон и др. 2019): count, lorentz, molecules — n на ā²; N_MOL = 0.1219 ± 0.0014 (§468).
  3. Единица и зерно без вакуума (§544): unit() — ā₄/ℓ_P из молекул (каждая метка свой вид, §400); grain() — верх лестницы M = 1/(√2·a_c) из пропагатора.
  4. Башня мод — оператор порядка на тонких метках (thin_families.thin_H, секторы поворотов на 90°): |λ|, ⟨Γ₇⟩ и вес каждой моды по (класс метки, компонента спинора) — tower(),
     кэш work/adcolor_tower.npz (первый счёт ~4 мин).
  5. (вакуумная картина, для λ_L до замены, §543) Наведённые α⁻¹ и G от набора мод и самосогласование α_инд(s) = α₄,бег(M(s)) (бег Пати — Салама — physics.sm_running): induced(); зерно по орбитам цепочки 2 + 6
     (бесцветные 000, 111 и цветные; чтение 2 §361 — «каждая группа наводит себе зерно сама»): orbit_grains(); их отношение — LAMBDA_L (§484)."""
import math, os
import numpy as np
from scipy.optimize import brentq
from goldlab.world.core import numbers, crystal
from goldlab.world.iterate import r_window
from goldlab.instruments import thin_families as TF
from goldlab.physics import sm_running as SM

# ---------- 1. статистика тонких меток ----------
def stats(rho, k=6):
    r = TF.r_of_rho(rho); c, cp = numbers(-r, r, -r, r); m = len(c); I = np.indices((m,) * k).reshape(k, -1).T
    Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; R2 = r * r - Q[ok]; V = R2 ** 2; Z = V.sum()
    x2 = (V * R2).sum() / 6 / Z; y2 = (V[:, None] * cp[I] ** 2).sum() / k / Z
    rho4 = (math.pi ** 2 / 2) * Z / 25; rho_l = (math.pi ** 2 / 2) * r ** 4 / 25
    return dict(r=r, alph=np.sort(np.round(c, 3)), labels=len(I), ratio=x2 / y2, y2=y2, a4=rho4 ** -0.25, a=rho_l ** -0.25, Neff=rho4 / rho_l)

# ---------- 2. молекулы горизонта ----------
N_MOL, DN_MOL = 0.1219, 0.0014          # §468: molecules('crystal', 1.0, L=12, D=3) на сидах 0–1999 (+ D = 4 и L = 16 по 400 миров), среднее с весами
def r4(rho): return r_window(rho, 4)
from goldlab.world.regions import shifted as world          # кусок мира со сдвигом окна (или пуассоновский для сравнения) — строит мир, не прибор (world/regions)
def count(X, D, L):
    """молекулы горизонта: p₋ ≺ p₊; p₋ в прошлом Σ снаружи H; p₊ в прошлом Σ внутри H; p₊ — единственное событие прошлого Σ в будущем p₋. Поперечная площадь L × L."""
    t, x = X[:, 0], X[:, 1]; tr = np.abs(X[:, 2:]).max(1); past = np.nonzero(t < 0)[0]; Xp = X[past]
    cand = past[(x[past] > t[past]) & (tr[past] < L / 2) & (t[past] > -D) & (x[past] < D)]; N = 0; ones = 0
    for i in cand:
        d = Xp - X[i]; fut = (d[:, 0] > 0) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 1e-12); k = np.count_nonzero(fut)
        if k == 1:
            ones += 1; j = past[np.nonzero(fut)[0][0]]
            if x[j] < t[j]: N += 1
    return N, ones, len(cand)
def count_edge(X, T, D):
    """молекулы через кромку ромба высоты T (низ — (−T/2, 0), срез Σ: t = 0, кромка — сфера r = T/2): p₋ ≺ p₊ в прошлом Σ; p₋ снаружи (r > t + T/2),
    p₊ внутри (r < t + T/2); p₊ — единственное событие прошлого Σ в будущем p₋. Кандидаты p₋ — на глубину D под Σ и в слое D за конусом."""
    t = X[:, 0]; r = np.sqrt((X[:, 1:] ** 2).sum(1)); past = np.nonzero(t < 0)[0]; Xp = X[past]
    cand = past[(r[past] > t[past] + T / 2) & (t[past] > -D) & (r[past] < t[past] + T / 2 + D)]; N = 0
    for i in cand:
        d = Xp - X[i]; fut = (d[:, 0] > 0) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 1e-12)
        if np.count_nonzero(fut) == 1:
            j = past[np.nonzero(fut)[0][0]]
            if r[j] < t[j] + T / 2: N += 1
    return N
def molecules_edge(T=8.0, D=2.5, eta=0.6, nseed=20, S0=0, rho=1.0):
    """n на кромке ромба (сфера радиуса T/2) — на ā²: (n, ошибка, счёт по мирам). Кристалл с той же процедурой, что molecules (сдвиг окна, буст, поворот)."""
    ell = rho ** -0.25; Ns = []
    for s in range(nseed):
        rs = np.random.default_rng(700 + S0 + s); Lam = lorentz(rs, eta); E = math.cosh(eta) + math.sinh(eta); R0 = (T / 2 + D + 1) * E + D * E
        X = world('crystal', rho, [(-R0, R0)] * 4, seed=S0 + s + 1); Y = X @ Lam.T; Y[:, 0] -= rs.uniform(0, 1)
        rr = np.sqrt((Y[:, 1:] ** 2).sum(1)); sel = (Y[:, 0] < 0) & (Y[:, 0] > -D - 0.5) & (rr < T / 2 + D + 0.5)
        Ns.append(count_edge(Y[sel], T, D))
    A = math.pi * T * T / ell ** 2; return np.mean(Ns) / A, np.std(Ns) / math.sqrt(nseed) / A, Ns
def lorentz(rs, eta_max):
    """случайный буст (быстрота до eta_max) и поворот — Σ и H не совпадают с осями кристалла."""
    n = rs.normal(size=3); n /= np.linalg.norm(n); eta = rs.uniform(0, eta_max); ch, sh = math.cosh(eta), math.sinh(eta)
    B = np.eye(4); B[0, 0] = ch; B[0, 1:] = sh * n; B[1:, 0] = sh * n; B[1:, 1:] += (ch - 1) * np.outer(n, n)
    q, _ = np.linalg.qr(rs.normal(size=(3, 3))); R = np.eye(4); R[1:, 1:] = q; return R @ B
def molecules(kind='crystal', rho=1.0, L=12.0, D=3.0, eta=0.6, nseed=8, S0=0):
    """n = молекул на площадь ā² (горизонт Риндлера, срез t′ = сдвиг): (n, ошибка, счёт по мирам, почти-максимальных на площадь)."""
    ell = rho ** -0.25; Ns, On = [], []
    for s in range(nseed):
        rs = np.random.default_rng(100 + S0 + s); Lam = lorentz(rs, eta); E = math.cosh(eta) + math.sinh(eta); R0 = (L / 2 + D + 2) * E + D * E
        X = world(kind, rho, [(-R0, R0)] * 4, seed=S0 + s + 1); Y = X @ Lam.T; Y[:, 0] -= rs.uniform(0, 1)
        sel = (Y[:, 0] < 0) & (Y[:, 0] > -D - 0.5) & (np.abs(Y[:, 1]) < D + 1) & (np.abs(Y[:, 2:]).max(1) < L / 2 + D + 1)
        N, ones, nc = count(Y[sel], D, L); Ns.append(N); On.append(ones)
    A = L * L / ell ** 2; return np.mean(Ns) / A, np.std(Ns) / math.sqrt(nseed) / A, Ns, np.mean(On) / A

# ---------- 3. единица и зерно — без вакуума (§544) ----------
def unit(rho=0.24, w=None, n4=N_MOL, dn4=DN_MOL):
    """ā₄/ℓ_P из молекул горизонта на нашем порядке: (ā₄/ℓ_P)² = 4n·Σ√ρ_y/√(Σρ_y) по тонким меткам y — каждая метка свой вид (§400, §468, §544).
    Вход вне порядка — одно правило: молекула горизонта — единица его энтропии, S = A/4G (Доу — Соркин; без вакуума). 'grain' — зерно масс (ГэВ, grain())."""
    r = r_window(rho); w = 2 * r if w is None else w; c, cp = numbers(-w / 2, w / 2, -r, r); m = len(c)
    I = np.indices((m,) * 6).reshape(6, -1).T; Y2 = (cp[I] ** 2).sum(1); Rr = r * r - Y2[Y2 < r * r]; ry = (math.pi ** 2 / 2) * Rr ** 2 / 25
    S = np.sqrt(ry).sum() / np.sqrt(ry.sum()); x = math.sqrt(4 * n4 * S)
    return dict(r=r, alph=m, labels=len(Rr), neff=S * S, a=x, da=x * 0.5 * dn4 / n4, a4=ry.sum() ** -0.25, grain=SM.MP * math.sqrt(2) / (x * A_C / AB))
def grain(rho=0.24):
    """зерно масс (ГэВ) — верх лестницы, остановка на каждом шаге: в пропагаторе шаг весит ½, остановка — m²/ρ ⇒ m² = ρ/2 на плоскости движения цепочки (§395),
    ρ = 1/a_c² у событий одного вида (шаг слоя a_c = A_C) ⇒ M = 1/(√2·a_c) = M_P·ℓ_P·√2/A_C (§544; вакуумное самосогласование давало s* = 0.7082 ≈ 1/√2)."""
    return unit(rho)['grain']

# ---------- 4. башня мод ----------
WORK = TF.WORK; LEP, QRK = [0, 7], [1, 2, 3, 4, 5, 6]                                   # компоненты спинора s = 4b₁ + 2b₂ + b₃: бесцветные 000 и 111, цветные — остальные
AB = 0.178
_w = (TF.R2 - TF.y2) ** 2; _w = _w / _w.sum()
WK, CLS = np.unique(np.round(_w / _w.max(), 10), return_inverse=True)                     # классы меток по весу
A_C = AB * (_w.sum() / _w.max()) ** 0.25; AL0 = A_C * (1 / WK) ** 0.25
def tower(fresh=False):
    """спектр башни: |λ| мод, ⟨Γ₇⟩ и вес P8[класс метки, компонента, мода]."""
    import scipy.linalg as la, scipy.sparse as sp
    fn = os.path.join(WORK, 'adcolor_tower.npz')
    if os.path.exists(fn) and not fresh and not os.environ.get('FRESH'):
        z = np.load(fn); return z['lam'], z['chi'], z['P8'].astype(float)
    ls = np.arange(TF.n); H = TF.thin_H(ls); G7 = sp.kron(sp.identity(TF.n, format='csr'), sp.csr_matrix(TF.G7), format='csr'); d = TF.d
    Agg = sp.csr_matrix((np.ones(TF.n), (CLS, np.arange(TF.n))), shape=(len(WK), TF.n)); lam, chi, PP = [], [], []
    for kk, B in TF.sectors(ls, H).items():
        h = (B.conj().T @ (H @ B)).toarray(); g = (B.conj().T @ (G7 @ B)).toarray(); e, U = la.eigh((h + h.conj().T) / 2); ch = np.real(np.einsum('ik,ij,jk->k', U.conj(), g, U))
        for c0 in range(0, U.shape[1], 128):
            V = (np.abs(B @ U[:, c0:c0 + 128]) ** 2).reshape(TF.n, d, -1)
            PP.append(np.stack([Agg @ V[:, q, :] for q in range(d)], axis=1)); lam.append(np.abs(e[c0:c0 + 128])); chi.append(ch[c0:c0 + 128])
    P8 = np.concatenate(PP, axis=2); lam = np.concatenate(lam); chi = np.concatenate(chi)
    np.savez_compressed(fn, lam=lam, chi=chi, P8=P8, wk=WK); return lam, chi, P8

# ---------- 5. наведённые α и G ----------
_MV = np.array([0.4, 0.5, 0.8, 1, 1.5, 2, 3, 4, 6, 10]); _PV = np.array([0.01510, 0.01141, 0.00683, 0.00495, 0.00259, 0.00154, 0.00067, 0.00035, 0.00012, 0.00003])   # 4D-регуляторы (§205)
def piD(mu):
    """вклад моды массы μ (в единицах шага) в наведённую α⁻¹ — поляризация на 4D-решётке счёта."""
    mu = np.asarray(mu, float); lo = _PV[0] + np.log(_MV[0] / np.maximum(mu, 1e-9)) / (6 * math.pi ** 2)
    hi = np.exp(np.interp(np.minimum(mu, 10), _MV, np.log(_PV))) * np.where(mu > 10, (10 / np.maximum(mu, 1e-9)) ** 2, 1)
    return np.where(mu < _MV[0], lo, hi)
_MF = np.array([0.05, 0.5, 1, 1.5, 2, 3, 4, 6, 10]); _CF = np.array([0.362, 0.2353, 0.1492, 0.1019, 0.0733, 0.0422, 0.0267, 0.0128, 0.0044])
def cfun(mu):
    """вклад моды массы μ в наведённую G⁻¹ — жёсткость конуса."""
    mu = np.asarray(mu, float); return np.where(mu <= 10, np.exp(np.interp(mu, _MF, np.log(_CF))), _CF[-1] * (10 / np.maximum(mu, 1e-9)) ** 2)
_RUN = {}
def a4run(M):
    """α₄⁻¹(M) по цепочке Пати — Салама D (триплеты ломки, §113) — physics.sm_running."""
    if 'a4' not in _RUN: _RUN['a4'], _RUN['aL'], _RUN['M'] = SM.ps_runner(SM.PS_SETS['D'])
    return _RUN['a4'](M)
def aLrun(M): a4run(M); return _RUN['aL'](M)
def induced(lam, mur=None, pis=1.0, cs=1.0, run=a4run):
    """прибор наведённых сил на спектре lam: tower(s, W) → (α⁻¹, ā₄/ℓ_P) при масштабе s; grain(W, ka, kg) → (s*, α⁻¹, ā₄/ℓ_P, зерно ГэВ) с самосогласованием.
    W[класс, мода] — веса мод; mur — склейка (по умолчанию MUR = kk, §205: нулевые моды на масштабе своего класса); ka, kg — множители вкладов в α и в G."""
    mur = (AL0 / A_C)[:, None] * (lam < 1e-8)[None, :] if mur is None else mur
    def tw(s, W):
        al = s * AL0; mu = lam[None, :] * al[:, None]; pi = pis * (W * piD(np.maximum(mu, mur))).sum(); g = cs * 0.5 * (W * cfun(mu) * (AB / al[:, None]) ** 2).sum()
        return math.pi / 4 * pi, math.sqrt(g)
    def gr(W, ka=1.0, kg=1.0):
        def f(s): a, rr = tw(s, W); return ka * a - run(SM.MP / (math.sqrt(kg) * rr * s * A_C / AB))
        ss = np.geomspace(0.03, 4.0, 28); sg = [f(s) for s in ss]
        for i in range(len(ss) - 1):
            if sg[i] * sg[i + 1] < 0:
                s = brentq(f, ss[i], ss[i + 1], xtol=1e-7); a, rr = tw(s, W); return s, ka * a, math.sqrt(kg) * rr, SM.MP / (math.sqrt(kg) * rr * s * A_C / AB)
        return None
    return tw, gr
def orbit_grains():
    """зёрна (ГэВ): всех мод, бесцветной орбиты (000, 111) и цветной — каждая группа сама и в α, и в G (чтение 2 §361)."""
    lam, chi, P8 = tower(); _, gr = induced(lam)
    return gr(P8.sum(1))[3], gr(P8[:, LEP, :].sum(1))[3], gr(P8[:, QRK, :].sum(1))[3]
def _lambda_L():
    fn, ft = os.path.join(WORK, 'orbit_grains.npz'), os.path.join(WORK, 'adcolor_tower.npz')
    if not os.path.exists(ft): tower()
    z = np.load(fn) if os.path.exists(fn) and os.path.getmtime(fn) >= os.path.getmtime(ft) else None
    if z is not None and 'full' in z.files: return z['g'], z['full']
    lam, chi, P8 = tower(); _, gr = induced(lam); r = gr(P8.sum(1)); full = np.array([r[2], r[3]])
    g = np.array(orbit_grains()) if z is None else z['g']; np.savez(fn, g=g, full=full); return g, full
def lambda_L():
    """сдвиг лептонов без вакуума (§550): масса — встреча с нитями мира (§395); поворот массы переворачивает три цветовых бита (Γ_c₁Γ_c₂Γ_c₃Γ_w₁, §383), каждый — на встрече с нитью
    своей плоскости, это три разных события ⇒ плоскости независимы. Бит плоскости заполнен ⟺ её тень вне круга r/τ (§458): в круге доля 1 − 1/τ² = 1/τ, p(1 − p) = τ⁻³.
    Лептон поворачивает в паре {000, 111}, кварк — в паре {100, 011} (и её цветных копиях): мест у пары лептона p³ + (1 − p)³ = 1 − 3τ⁻³, у пары кварка p(1 − p) = τ⁻³ ⇒
    λ_L = (1 − 3τ⁻³)/τ⁻³ = τ³ − 3 = 2/τ = √5 − 1 = 1.23607 (вакуумная машина на таблицах Вильсона давала 1.23388, §543)."""
    t = (1 + math.sqrt(5)) / 2; x = t ** -3; return (1 - 3 * x) / x
LAMBDA_L = lambda_L()                                                                                  # 2/τ (§550)
def _vacuum_lambda_L():                                                                                # для сверки: прежнее чтение «каждая орбита наводит зерно сама» (§361)
    g, _ = _lambda_L(); return float(g[1] / g[2])

