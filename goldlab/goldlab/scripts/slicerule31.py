"""Закон среза из самого порядка — ПРАВИЛО ВАКУУМА (golden-doc, horizon-two-doc §2, oneformula-doc; журнал track31-doc §512; перенесено из архива `ext/vacuum.py`).
Правило: вне вещества малый причинный ромб любой ориентации содержит столько событий, сколько плоский той же собственной высоты.
По Гиббонсу — Солодухину δ = −Rτ²/180 + R_uu·τ²/30; снаружи тела R = 0, а R_uu = (γ−1)·γ_v²v²·∂²Φ у ромба с бустом: вдоль радиуса ∂²Φ = −2M/r³, поперёк +M/r³.
Анизотропия δ(вдоль) − δ(поперёк) = −(γ−1)·γ_v²v²·3M/r³·τ²/30 обращается в нуль только при γ = 1 (Эйнштейн); Нордстрём γ = −1, «свет не гнётся».
Семейство слабых полей ds² = −(1+2Φ)dt² + (1−2γΦ)dx², Φ = −M/r: «кто есть» — густота ∝ √−g, «кто раньше» — время света первого порядка (tilt-doc).
Правило выбирает из семейства, но не порождает его (порождение — экстремум действия порядка, сигнал ~10⁻⁵ на зерно, §23).

MODE=metric (по умолчанию) — пуассоновские миры по метрике семейства, как в архиве (там: γ* = 1.34 ± 0.30, Нордстрём отвергнут на 7.8σ).
  §512 (3 × 5000 ромбов на строку, M = 0.1): наклон по γ −0.00055 ± 0.00007 при теории −0.00064 ✓; нуль γ* = 2.07 ± 0.25 — сдвиг от сдвига при γ = 1 (+0.0007 ± 0.0002),
  который растёт со вторым порядком по M (M = 0.2: +0.0024 ± 0.0002, ×3.3) — погрешность самого построения (время света и густота — первый порядок), не правила.
  Чтобы проверить правило лучше 1σ, нужны миры с точной причинностью Шварцшильда. MM — масса (0.1), SEED — серия.
MODE=crystal — тот же кристалл на изогнутом срезе (world.bent), «развязанные» срезы f = 1 − 2M_f/r, h = 1/(1 − 2M_h/r), γ = M_h/M_f.
  На винтовом вложении порядок — хорда в R^{1,7}; на масштабе ~1/ω она не совпадает с собственной причинностью среза. Найдено (§512): при ω = 0.6, r = 5,
  τ = 2.5 общий сдвиг δ ≈ 0.08–0.19 и анизотропия −0.07 ± 0.035 уже при γ = 1 — в 100 раз больше сигнала (7·10⁻⁴). Проверка правила на кристалле
  требует вложения без винта на масштабе ромба (ωτ ≪ 1 при выполнимом h − 1 ≥ A′²) — пока недостижимо на малом мире.
Запуск: python slicerule31.py   (NDIA = 300 ромбов на строку; MODE=crystal: RHO, HH, R0, MF, MHS, TAU, V, OMEGA, NDIA, SEEDS)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
MODE = os.environ.get('MODE', 'metric'); ND = int(os.environ.get('NDIA', '300')); T0 = time.time()

def fit_zero(gs, ds_, es):
    gs, ds_, es = map(np.array, (gs, ds_, es)); w = 1 / es ** 2
    A = np.vstack([np.ones_like(gs), gs]).T; cov = np.linalg.inv(A.T @ (A * w[:, None])); a, b = cov @ (A.T @ (w * ds_))
    gstar = -a / b; egs = abs(gstar) * math.sqrt(cov[0, 0] / a ** 2 + cov[1, 1] / b ** 2 - 2 * cov[0, 1] / (a * b)); return a, b, gstar, egs

if MODE == 'metric':
    M, RC, TAU, V, RHO0 = float(os.environ.get('MM', '0.1')), 10.0, 6.0, 0.8, 30.0; G = 1 / math.sqrt(1 - V * V)
    def Phi(X): return -M / np.linalg.norm(X, axis=-1)
    def later(a, X, gam, sign=1):
        """a ≺ x (sign = 1) или x ≺ a (sign = −1): Δt > |Δx| + (1+γ)·M·ln((r_a+r_x+D)/(r_a+r_x−D))."""
        d = sign * (X - a); D = np.linalg.norm(d[:, 1:], axis=1); ra = np.linalg.norm(a[1:]); rx = np.linalg.norm(X[:, 1:], axis=1)
        return d[:, 0] > D + (1 + gam) * M * np.log((ra + rx + D) / np.maximum(ra + rx - D, 1e-12))
    def proper(p, q, gam, k=200):
        s = (np.arange(k) + 0.5) / k; pts = p[None] + s[:, None] * (q - p)[None]; ph = Phi(pts[:, 1:]); dt = q[0] - p[0]; dx2 = ((q[1:] - p[1:]) ** 2).sum()
        return np.mean(np.sqrt((1 + 2 * ph) * dt * dt - (1 - 2 * gam * ph) * dx2))
    def boost(n, v):
        g = 1 / math.sqrt(1 - v * v); B = np.eye(4); B[0, 0] = g; B[0, 1:] = g * v * n; B[1:, 0] = g * v * n; B[1:, 1:] += (g - 1) * np.outer(n, n); return B
    def one(gam, kind, rs):
        nh = rs.normal(size=3); nh /= np.linalg.norm(nh); c = np.concatenate([[0.0], RC * nh])
        if kind == 'покой': n, v = np.array([1.0, 0, 0]), 0.0
        elif kind == 'вдоль r': n, v = nh, V
        else: w = np.cross(nh, rs.normal(size=3)); n, v = w / np.linalg.norm(w), V
        B = boost(n, v); u = B[:, 0].copy(); ph = -M / RC; u[0] /= math.sqrt(1 + 2 * ph); u[1:] /= math.sqrt(1 - 2 * gam * ph)
        p = c - TAU * u / 2; q = c + TAU * u / 2; H = 1.06 * TAU
        sqmax = 1 + abs(1 - 3 * gam) * M / (RC - 0.55 * H * (G * V + 1)); npt = rs.poisson(RHO0 * sqmax * (math.pi / 24) * H ** 4); Z = []
        while sum(len(z) for z in Z) < npt:
            Y = rs.uniform(-H / 2, H / 2, (8 * npt + 100, 4)); Z.append(Y[np.abs(Y[:, 0]) + np.linalg.norm(Y[:, 1:], axis=1) <= H / 2])
        X = np.concatenate(Z)[:npt] @ B.T + c; X = X[rs.random(len(X)) < (1 + (1 - 3 * gam) * Phi(X[:, 1:])) / sqmax]
        N = (later(p, X, gam) & later(q, X, gam, -1)).sum(); V0 = RHO0 * math.pi / 24 * proper(p, q, gam) ** 4
        return N / V0 - 1
    print(f'r = {RC:g}M, Φ = {-M / RC:g}, высота ромба τ = {TAU:g}, буст v = {V:g}; ромбов на строку {ND}')
    res = {}
    for gam in (-1.0, 0.0, 1.0, 2.0):
        for kind in ('вдоль r', 'поперёк'):
            rs = np.random.default_rng(int(1000 * (gam + 3)) + {'вдоль r': 2, 'поперёк': 3}[kind] + 100 * int(os.environ.get('SEED', '0'))); d = np.array([one(gam, kind, rs) for _ in range(ND)])
            res[(gam, kind)] = (d.mean(), d.std(ddof=1) / math.sqrt(len(d)))
        a_, c_ = res[(gam, 'вдоль r')], res[(gam, 'поперёк')]; diff, err = a_[0] - c_[0], math.hypot(a_[1], c_[1]); th = (gam - 1) * (G * V) ** 2 * (-3 * M / RC ** 3) * TAU ** 2 / 30
        res[gam] = (diff, err); print(f'   γ = {gam:+.0f}: δ(вдоль) − δ(поперёк) = {diff:+.5f} ± {err:.5f}  ({diff / err:+.1f}σ)   теория {th:+.5f}   [{time.time() - T0:.0f} с]', flush=True)
    gs = [-1.0, 0.0, 1.0, 2.0]; a, b, gstar, egs = fit_zero(gs, [res[g][0] for g in gs], [res[g][1] for g in gs])
    print(f'ИТОГ: анизотропия = {a:+.5f} {b:+.5f}·γ; обращается в нуль при γ* = {gstar:.2f} ± {egs:.2f}  (Эйнштейн 1; Нордстрём −1 отвергнут на {abs(-1 - gstar) / egs:.1f}σ)')
else:
    from goldlab.instruments import bent as IB
    from goldlab.world import bent as WB
    rho = float(os.environ.get('RHO', '8')); h = float(os.environ.get('HH', '4.5')); r0 = float(os.environ.get('R0', '5')); Mf = float(os.environ.get('MF', '0.5'))
    MHS = [float(v) for v in os.environ.get('MHS', '0.25,0.5,0.75').split(',')]; tau = float(os.environ.get('TAU', '2.5')); v = float(os.environ.get('V', '0.6')); om = float(os.environ.get('OMEGA', '0.6'))
    seeds = [int(s) for s in os.environ.get('SEEDS', '0').split(',')]
    rs = np.random.default_rng(11); res = {}

    for Mh in MHS:
        tab = IB.split(Mf, Mh, om, r_in=max(2.2 * max(Mf, Mh), r0 - h - 0.5), r_out=r0 + h + 6); cut = WB.Cut(tab, om); al, ac = [], []
        for s in seeds:
            X = IB.world(tab, om, np.array([0.0, r0, 0, 0]), h, rho, seed=s)
            for _ in range(ND):
                nh = rs.normal(size=3); nh /= np.linalg.norm(nh); x0 = np.array([r0, 0, 0]) + rs.uniform(-0.6, 0.6, 3); t0 = rs.uniform(-0.5, 0.5); rh = x0 / np.linalg.norm(x0)
                w = np.cross(rh, nh); w /= np.linalg.norm(w)
                al.append(IB.diamonds(X, cut, [(t0, x0)], tau, rho, boost=(v, rh))[0, 1]); ac.append(IB.diamonds(X, cut, [(t0, x0)], tau, rho, boost=(v, w))[0, 1])
            print('   M_h = %g (γ = %.2f), мир %d: ромбов %d — δ вдоль %.4f, поперёк %.4f   %.0f с' % (Mh, Mh / Mf, s, len(al), np.mean(al), np.mean(ac), time.time() - T0), flush=True)
        a, c = np.array(al), np.array(ac); d = a - c; res[Mh] = (d.mean(), d.std(ddof=1) / math.sqrt(len(d)))
        th = 3 * Mf / r0 ** 3 * (Mh / Mf - 1) * (v * v / (1 - v * v)) * tau ** 2 / 30     # первый порядок: R_uu(вдоль) − R_uu(поперёк) = −(γ − 1)·γ_v²v²·3M/r³ (знак — по horizon-two-doc)
        print('== γ = %.2f: анизотропия %+.4f ± %.4f (порядок первого порядка %.4f)' % (Mh / Mf, *res[Mh], abs(th)), flush=True)
    g = np.array([m / Mf for m in res]); y = np.array([res[m][0] for m in res]); e = np.array([res[m][1] for m in res])
    if len(g) >= 2:
        w = 1 / e ** 2; A = np.stack([np.ones_like(g), g], 1); cov = np.linalg.inv(A.T @ (A * w[:, None])); co = cov @ (A.T @ (w * y)); gs = -co[0] / co[1]
        dg = abs(gs) * math.sqrt(cov[0, 0] / co[0] ** 2 + cov[1, 1] / co[1] ** 2 - 2 * cov[0, 1] / (co[0] * co[1]))
        print('ИТОГ: анизотропия обращается в нуль при γ* = %.2f ± %.2f (Эйнштейн — 1)' % (gs, dg))
