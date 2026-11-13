"""[pair_nopair11: А2 после Швингера — вакуум заполнен (вариант 3): каждая частица идёт только положительной частью, K₊ = c·W₊·θ(Δt) (SJ), без смешанной ветви и без световой ступеньки.]
Трек 1+1, шаг А2: ядро — не трубка, а частица. Две частицы с массой «из глубины окна» при ОДНОМ κ: ядро — k = 0 (останавливается на всех событиях),
«электрон» — k = 2 (только на глубоких): массы 1 и τ^{−2} = 0.382. Притяжение — ковариантная вершина из порядка (F/2)·[события несравнимы]·4m₁m₂/ρ²
(maxwell-doc §26; в статике — потенциал F|x₁ − x₂|). Пара — на P×P лестницей по слоям (как «гелий» 1+1). Сверка тем же кристаллом и прибором:
одна частица массы m_e и одна частица приведённой массы μ в поле F|x| — сдвиг пары должен лечь у μ (отдача ядра)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, os, math, time, numpy as np
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
from goldlab.world import regions as Wd
from goldlab.physics import johnston as Pr
from goldlab.world.core import numbers, ST, SI, TAU, r_for_density
from scipy.linalg import solve_triangular
from goldlab.instruments.spectra import fit_modes
L = float(os.environ.get('LL', '20')); rho = float(os.environ.get('RHO', '4')); kap = 0.25; F = float(os.environ.get('FF', '0.06')); kE = int(os.environ.get('KE', '2')); MODE = os.environ.get('MODE', 'geo'); T0 = time.time()
if os.environ.get('WORLD') == 'grid':   # контроль: равномерная сетка (срезы времени через DT0, по x через 1/(ρ·DT0)), тот же ромб
    DT0 = float(os.environ.get('DT0', '0.5')); DX0 = 1 / (rho * DT0); tg_ = np.arange(-L, L + 1e-9, DT0); xg_ = np.arange(-L, L + 1e-9, DX0) + 0.5 * DX0 * float(os.environ.get('SHX', '0'))
    TT, XX = np.meshgrid(tg_, xg_, indexing='ij'); P_ = np.c_[TT.ravel(), XX.ravel()]; P_ = P_[np.abs(P_[:, 0]) + np.abs(P_[:, 1]) <= L]
    class _W: pass
    w = _W(); w.X = P_
else: w = Wd.gold11(rho, L)
X = w.X; o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
r = r_for_density(rho, 2); c, cp = numbers(-L / ST, L / ST, -r / SI, r / SI); d, dp = numbers(-L, L, -r, r)
tw = {round(a, 9): (b * SI) ** 2 for a, b in zip(c * ST, cp)}; xw = {round(a, 9): b ** 2 for a, b in zip(d, dp)}
Wsh = np.array([tw.get(round(a, 9), 0.0) + xw.get(round(b, 9), 0.0) for a, b in zip(t, x)])
deepE = Wsh <= (r * TAU ** (-kE)) ** 2
mN, mE = math.sqrt(kap * rho), math.sqrt(kap * rho * deepE.mean())
if os.environ.get('MN'): mN = float(os.environ['MN'])
if os.environ.get('ME'): mE = float(os.environ['ME'])
mu = mN * mE / (mN + mE)
if MODE == 'geo':  bN, bE = -kap * np.ones(n), np.where(deepE, -kap, 0.0)
else:              bN, bE = -mN ** 2 / rho * np.ones(n), -mE ** 2 / rho * np.ones(n)
Phi = np.zeros((n, n))
for i0 in range(0, n, 1000):
    dt = t[None, :] - t[i0:i0 + 1000, None]; dx = x[None, :] - x[i0:i0 + 1000, None]; Phi[i0:i0 + 1000] = 0.5 * ((dt > 1e-12) & (dt * dt - dx * dx > 1e-12))
inc = (Phi == 0) & (Phi.T == 0); np.fill_diagonal(inc, False)
def Kof(b):  # K[источник, цель] = Φ + ΦbΦ + … = (I − Φ·b)⁻¹Φ;  Φ строго верхнетреугольная (по времени)
    return solve_triangular(np.eye(n) - Phi * b[None, :], Phi, lower=False, unit_diagonal=True, check_finite=False)
KN, KE = Kof(bN), Kof(bE)
fwd = t[None, :] > t[:, None] + 1e-12; WPS = []
def wframe(mm):
    """контроль (не из порядка): вакуумная функция Минковского на событиях — W₊ = K0(mσ)/2π вне конуса, −¼Y0(mτ) ± (i/4)J0(mτ) внутри."""
    from scipy.special import k0, y0, j0
    dtm = t[None, :] - t[:, None]; dxm = x[None, :] - x[:, None]; s2 = dxm ** 2 - dtm ** 2; Wf = np.zeros((n, n), complex)
    sp = s2 > 1e-12; tl = s2 < -1e-12; Wf[sp] = k0(mm * np.sqrt(s2[sp])) / (2 * np.pi); tau = np.sqrt(-s2[tl])
    Wf[tl] = -0.25 * y0(mm * tau) + 0.25j * np.sign(dtm[tl]) * j0(mm * tau); return Wf
CNT = []
def pos(K, mm=None):
    if os.environ.get('WORDER') and mm is not None:   # вакуум из порядка: W₊ как функция интервала, интервал — счётом (§56)
        sys.path.insert(0, _HERE); from order_vacuum import wplus_order, counts
        Cb = Phi > 0
        if not CNT: CNT.append(counts(Cb))
        Wp = wplus_order(Cb, rho, mm, float(os.environ.get('OA', '1')), CNT[0], K.real); WPS.append(Wp); print('   W₊ — вакуум из порядка (счёт интервалов), m = %.3f' % mm, flush=True); return -1j * Wp * fwd
    if os.environ.get('WFRAME') and mm is not None:
        Wp = wframe(mm); WPS.append(Wp); print('   W₊ — вакуум Минковского (контроль), m = %.3f' % mm, flush=True); return -1j * Wp * fwd
    lam, V = np.linalg.eigh(1j * (K - K.T)); s_ = lam > 0; Wp = (V[:, s_] * lam[s_]) @ V[:, s_].conj().T; Wm = Wp - 1j * (K - K.T)   # W₊ − W₋ = iΔ
    a = K[fwd]; b = (Wp - Wm)[fwd]; c_ = (b.conj() @ a) / (b.conj() @ b); print('   c = %.4f%+.4fi, невязка K ≈ c(W₊ − W₋) вперёд: %.3f' % (c_.real, c_.imag, np.linalg.norm(a - c_ * b) / np.linalg.norm(a)), flush=True)
    del V; WPS.append(Wp); return c_ * Wp * fwd
KN, KE = pos(KN, mN), pos(KE, mE)
print('мир 1+1 L=%g, %d событий; режим %s; m_N = %.3f (k=0), m_e = %.3f (k=%d), μ = %.3f; F = %.3f   %.0f с' % (L, n, MODE, mN, mE, kE, mu, F, time.time() - T0), flush=True)
lv, inv = np.unique(np.round(t, 9), return_inverse=True); layers = [np.nonzero(inv == j)[0] for j in range(len(lv))]
VTX = os.environ.get('VTX', 'inc'); READ = os.environ.get('READ', 'prod'); SR = float(os.environ.get('SR', '3')); dtl = np.gradient(lv)   # толщина среза — половина суммы соседних промежутков
ts = -L + 6; src = np.abs(t - ts) < 0.45; gN = np.exp(-(x / 2.5) ** 2); gE = np.exp(-(x / 3.0) ** 2)
fN, fE = np.where(src, gN, 0.0), np.where(src, gE, 0.0)
rd = (t > ts + 2) & (t < L - 5) & (np.abs(x) < L - 8)
def scanfit(tt, s, known, lo, hi):
    best = None
    for Om in np.linspace(lo, hi, 1401):
        fr = [Om, -Om] + [v for k_ in known for v in (k_, -k_)] + [0.0]; A_ = np.c_[np.exp(-1j * np.outer(tt, fr)), tt]
        cf = np.linalg.lstsq(A_, s, rcond=None)[0]; rr = np.linalg.norm(A_ @ cf - s) / np.linalg.norm(s)
        if best is None or rr < best[0]: best = (rr, Om, abs(cf[0]) + abs(cf[1]))
    return best
def read1(phi, g, guess):
    ok = [j for j in range(len(lv)) if (rd[layers[j]]).any()]; tt = lv[ok]; s = np.array([(g[layers[j]] * phi[layers[j]] * rd[layers[j]]).sum() for j in ok])
    if np.iscomplexobj(s) and np.abs(s.imag).max() > 1e-9 * np.abs(s).max():
        b_ = scanfit(tt, s, [], 0.5 * guess, 1.6 * guess); return b_[1], b_[0]
    om, ga, amp, rel = fit_modes(tt, s[None, :], [guess, -guess, 0.0], bound_g=0.3); i = int(np.argmax(np.where(np.abs(om) > 0.05, amp, 0))); return abs(om[i]), rel
wN, _ = read1(KN.T @ fN, gN, mN); wE, _ = read1(KE.T @ fE, gE, mE)
print('свободные частоты покоя (тот же прибор): ядро %.4f, электрон %.4f' % (wN, wE), flush=True)
# одна частица в статическом поле F|x| (уголок + вставка −iU′ = КГ, канон 1+1) — массы m_e и μ (масса — обычная на всех событиях, для эталона)
Uf = lambda tt, xx: F * np.abs(xx); dU = F * np.sign(x)
def one_body(m_):
    phi = Pr.corner_respond_general(X, Uf, dU, m_, rho, fE, 1, 1.0); return read1(phi, gE, m_ + 0.2)
eE, _ = one_body(mE); eM, _ = one_body(mu); fE0, _ = read1(KE.T @ fE, gE, mE); fM0, _ = read1(Kof(-mu ** 2 / rho * np.ones(n)).T @ fE, gE, mu)
print('одна частица в F|x|: масса m_e — уровень %.4f (над массой %.4f); масса μ — %.4f (над массой %.4f)   %.0f с' % (eE, eE - fE0, eM, eM - fM0, time.time() - T0), flush=True)
def reemit(Kp, phi, om):
    """вес слоя по самому порядку: Σ_{i∈l} K₊(i, ·)φ(i) = R_l·ρ·dt_l·(−i/2ω)·φ — Уорд (Z₁ = Z₂): у вершины на каждую ногу 1/R_l."""
    tgt = (t > ts + 4) & (t < L - 6) & (np.abs(x) < 4); R = np.ones(len(lv))
    for j in range(len(lv)):
        Zc = (inv == j) & (np.abs(x) < L - abs(lv[j]) - 1)
        if Zc.sum() < 2 or lv[j] > L - 8: continue
        tg2 = tgt & (t > lv[j] + 1.5)
        if tg2.sum() < 5: continue
        lhs = (Kp[Zc][:, tg2] * phi[Zc][:, None]).sum(0); rhs = rho * dtl[j] * (-1j / (2 * om)) * phi[tg2]
        R[j] = ((rhs.conj() @ lhs) / (rhs.conj() @ rhs)).real
    return R
if os.environ.get('WARD'):
    RN = reemit(KN, KN.T @ fN, wN); RE = reemit(KE, KE.T @ fE, wE)
    print('   переизлучение слоёв: ядро R = %.3f ± %.3f, электрон R = %.3f ± %.3f' % (RN.mean(), RN.std(), RE.mean(), RE.std()), flush=True)
else: RN = RE = np.ones(len(lv))
Wv = 4 * mN * mE * (F / 2) / rho ** 2 / float(os.environ.get('WS', '1')); VF = complex(os.environ.get('VF', '1j'))   # без пар: у пары два K₊ (по −i каждый) — вершине нужен множитель i (правила Фейнмана); у запаздывающих K он давал разгон смешанных ветвей (§45)
def pair(on):
    A = np.zeros((n, n), complex); H = np.zeros((n, n), complex); ss = []
    for j, Zl in enumerate(layers):
        A[Zl] = KN[:, Zl].T @ H
        G = np.outer(fN[Zl], fE).astype(complex)
        if on and VTX == 'eq':   # мгновенная вершина на одном срезе: тот же статический закон F|x|, счёт «несравнимых» 2|Δx| заменён толщиной среза
            G[:, Zl] = G[:, Zl] - VF * Wv * (2 * np.abs(x[Zl][:, None] - x[Zl][None, :]) / (dtl[j] * RN[j] * RE[j])) * A[Zl][:, Zl]
        elif on and VTX == 'one':   # контроль машины пары: вставка только частице 1 (как у одной частицы), партнёр — любой момент
            G = G + (2 * mN * float(os.environ.get('V0', '0.05')) / rho) * A[Zl]
        elif on and VTX in ('constw', 'eqw'):   # δ(t₁ − t₂) размазана окном |Δt| ≤ HW (несколько золотых слоёв), вес 1/(2·HW): пары разных слоёв усредняют «переизлучение» слоя
            HW = float(os.environ.get('HW', '1.0')); win = np.abs(t[None, :] - lv[j]) <= HW + 1e-9   # партнёр j в окне вокруг слоя частицы 1
            Vij = float(os.environ.get('V0', '0.05')) if VTX == 'constw' else F * np.abs(x[Zl][:, None] - x[None, :])
            G = G - VF * (4 * mN * mE / (rho * rho * 2 * HW)) * (Vij * win) * A[Zl] * np.ones((len(Zl), 1))
        elif on and VTX == 'const':   # проверка нормы: постоянный V0 на одном срезе обязан сдвинуть пару ровно на V0 (·m₁m₂/ω₁ω₂)
            G[:, Zl] = G[:, Zl] - VF * (4 * mN * mE * float(os.environ.get('V0', '0.05')) / (rho * rho * dtl[j] * RN[j] * RE[j])) * A[Zl][:, Zl]
        elif on and VTX == 'constc':   # то же, мера слоя — счётом: (ρ·dt)² → n_l/(ширина)·(ρ·dt)
            dens = len(Zl) / (2 * (L - abs(lv[j])))
            G[:, Zl] = G[:, Zl] - VF * (4 * mN * mE * float(os.environ.get('V0', '0.05')) * dtl[j] / (dens * dens)) * A[Zl][:, Zl]
        elif on and VTX == 'eqt':   # трапеция: равновременный блок решается неявно с ½·(тот же слой) — шаг Кэли вместо явного Эйлера
            from scipy.sparse.linalg import LinearOperator, gmres
            cc = Wv * (2 * np.abs(x[Zl][:, None] - x[Zl][None, :]) / dtl[j]); MN_ = -1j * WPS[0][np.ix_(Zl, Zl)]; ME_ = -1j * WPS[1][np.ix_(Zl, Zl)]
            rhs = A[Zl][:, Zl].copy(); sh = rhs.shape
            op = lambda v: (v.reshape(sh) - 0.5 * (MN_.T @ (-VF * cc * v.reshape(sh)) @ ME_)).ravel()
            sol, info = gmres(LinearOperator((rhs.size, rhs.size), matvec=op, dtype=complex), rhs.ravel(), rtol=1e-9, restart=80, maxiter=300)
            A[Zl][:, Zl] = sol.reshape(sh); Ablk = A[Zl]; Ablk[:, Zl] = sol.reshape(sh); A[Zl] = Ablk
            G[:, Zl] = G[:, Zl] - VF * cc * A[Zl][:, Zl]
        elif on and VTX == 'eqc':   # то же, но плотность слоя — счётом событий слоя, а не ρ·dt (у золотых слоёв разброс ±25 %)
            dens = len(Zl) / (2 * (L - abs(lv[j]))); cc = 4 * mN * mE * F * dtl[j] / dens ** 2
            G[:, Zl] = G[:, Zl] - VF * cc * np.abs(x[Zl][:, None] - x[Zl][None, :]) * A[Zl][:, Zl]
        elif on and VTX == 'phase':   # вершина как фаза: за срез пара набирает e^{−iF|Δx|·dt} (а не 1 − iF|Δx|dt — явный шаг Эйлера разгоняется при F|Δx|dt ≳ 1)
            th = F * np.abs(x[Zl][:, None] - x[Zl][None, :]) * dtl[j]; Nn = 4 * mN * mE / (rho * dtl[j]) ** 2
            G[:, Zl] = G[:, Zl] + Nn * (np.exp(-1j * th) - 1) * A[Zl][:, Zl]
        elif on: G = G - VF * Wv * inc[Zl] * A[Zl]          # КГ (второй порядок): вставка вещественная, как −2EU у одной частицы
        if np.any(G): H[Zl] = G @ KE
        if rd[Zl].any():
            if READ == 'rel':   # центр масс проинтегрирован (P = 0), вес — только по относительной координате
                Wr = np.exp(-(x[Zl][:, None] - x[Zl][None, :]) ** 2 / (2 * SR * SR)) * np.outer(rd[Zl], rd[Zl]); ss.append((lv[j], (Wr * A[Zl][:, Zl]).sum() / Wr.sum()))
            else: ss.append((lv[j], (gN[Zl] * rd[Zl]) @ A[Zl][:, Zl] @ (gE[Zl] * rd[Zl]) / ((gN[Zl] * rd[Zl]).sum() * (gE[Zl] * rd[Zl]).sum())))   # норма среза: гребёнка Фибоначчи   # равное время: обе частицы на одном срезе
    return np.array([a for a, b in ss]), np.array([b for a, b in ss])
def scanfit(tt, s, known, lo, hi):
    best = None
    for Om in np.linspace(lo, hi, 1401):
        fr = [Om, -Om] + [v for k_ in known for v in (k_, -k_)] + [0.0]; A_ = np.c_[np.exp(-1j * np.outer(tt, fr)), tt]
        cf = np.linalg.lstsq(A_, s, rcond=None)[0]; rr = np.linalg.norm(A_ @ cf - s) / np.linalg.norm(s)
        if best is None or rr < best[0]: best = (rr, Om, abs(cf[0]) + abs(cf[1]))
    return best
for on in [int(v) for v in os.environ.get('ONS', '0,1').split(',')]:
    tt, s = pair(on); M0 = wN + wE; np.save('pair_nopair11_%s_on%d_%s.npy' % (MODE, on, os.environ.get('VF', '1j')), np.c_[tt, s.real, s.imag])
    rr, Om, am = scanfit(tt, s.astype(complex), [], M0 - 0.25, M0 + 0.6)
    b2 = None
    for O2 in np.linspace(M0 - 0.25, M0 + 0.8, 351):
        r2_ = scanfit(tt, s.astype(complex), [O2], M0 - 0.25, M0 + 0.6) if False else None
    # две моды: перебор пары частот (ниже — основная)
    best2 = None; grid = np.linspace(M0 - 0.25, M0 + 0.8, 211)
    for a1 in grid:
        for a2 in grid[grid > a1 + 0.08]:
            A_ = np.c_[np.exp(1j * np.outer(tt, [a1, a2])), np.ones_like(tt), tt]; cf = np.linalg.lstsq(A_, s, rcond=None)[0]; r_ = np.linalg.norm(A_ @ cf - s) / np.linalg.norm(s)
            if best2 is None or r_ < best2[0]: best2 = (r_, a1, a2, abs(cf[0]), abs(cf[1]))
    print('   две моды: %.4f (%+.4f, ампл. %.3g) и %.4f (%+.4f, ампл. %.3g), невязка %.3f' % (best2[1], best2[1] - M0, best2[3], best2[2], best2[2] - M0, best2[4], best2[0]), flush=True)
    b1 = None
    for Om in np.linspace(M0 - 0.25, M0 + 0.6, 1701):
        A_ = np.c_[np.exp(1j * Om * tt), np.ones_like(tt)]; cf = np.linalg.lstsq(A_, s, rcond=None)[0]; r_ = np.linalg.norm(A_ @ cf - s) / np.linalg.norm(s)
        if b1 is None or r_ < b1[0]: b1 = (r_, Om)
    print('   одна мода e^{+iΩt} + const: %.4f (%+.4f), невязка %.3f' % (b1[1], b1[1] - M0, b1[0]), flush=True)
    print('пара %s: частота пары %.4f (невязка %.3f, амплитуда %.3g) → над суммой свободных масс %+.4f   %.0f с' % ('с притяжением' if on else 'без взаимодействия', Om, rr, am, Om - M0, time.time() - T0), flush=True)
print('ИТОГ (%s): сдвиг пары против одной частицы μ (%.4f) и m_e (%.4f)' % (MODE, eM - fM0, eE - fE0), flush=True)
