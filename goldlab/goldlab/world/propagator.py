"""ПРОПАГАТОР НА ЧИСТОМ ПОРЯДКЕ — частица как вес на каждую сравнимую пару (журнал track31-doc §3–§4; канон «частица», «алгебра порядка»). Ни нитей, ни среза.
  Цепочки 1+1: ½ за шаг, −m²/ρ за остановку ⇒ K = Φ(I + (m²/ρ)Φ)⁻¹ = ½·J0(mτ) на сравнимой паре.
  Одно правило для всех d: Σ_{сравнимые пары} J0(mτ̂) = A_d·(□ + m²)^{−d/2} — полюс (оболочка массы) один, размерность — только его кратность d/2.
  3+1: частица = счёт, просуммированный по массам: ∫_{m²}^∞ dμ J0(√μ τ)/8π = G_ret; конус — безмассовый предел (связи), масса — хвост:
       8π·(G_m − G_0) = −2m·J1(mτ̂)/τ̂ на сравнимой паре (конус сокращается).
  Интервал пары — счётом: N = |{z : x ≺ z ≺ y}|; в мире-ромбе высоты 2h с n событиями τ̂ = 2h·((N + a)/n)^{1/d̂}; d̂ — из доли сравнимых пар (Мирхейм — Мейер).
  Поле: фаза e^{i∫U} вдоль светового уголка пары (corner_phase, corner_respond) — вставка поля в ту же сумму по цепочкам (бывший physics/johnston, §500).
  Масса — остановки на глубоких событиях (канон «частица»): это наш пропагатор, а не принесённый готовым (у Джонстона та же формула, масса задана руками)."""
import math
import numpy as np
from scipy.special import j0, j1, gamma
from goldlab.world.order import causal

def mm_dim(C):
    """размерность по доле сравнимых пар в ромбе: r = Γ(d+1)Γ(d/2)/(2Γ(3d/2)); (d̂, r). Единый читатель — order.mm_dim_from_fraction."""
    from goldlab.world.order import mm_dim_from_fraction
    n = len(C); r = C.sum() / (n * (n - 1) / 2)
    return mm_dim_from_fraction(r), r
def A_d(d): return 2 ** (d - 1) * math.pi ** (d / 2 - 1) * gamma(d / 2)
def pairs(X, C, src, Tmax):
    """сравнимые пары источник → будущее до Tmax: (номер источника в src, номер события, Δt)."""
    ii, jj = np.nonzero(C[src]); T = X[jj, 0] - X[src[ii], 0]; ok = T < Tmax; return ii[ok], jj[ok], T[ok]
def tau_hat(C, src, ii, jj, n, h, d=4, a=0.5):
    """интервал счётом: τ̂ = 2h·((N + a)/n)^{1/d}, N — событий строго между (n событий в ромбе высоты 2h). d = 4 — размерность ядра, она известна точно
    (оценка по доле пар d̂ = 4.07–4.14 — только проверка; с d̂ вместо 4 ω² − k² меняется на ≤ 1 %, §523). a = ½ — названная поправка для пар с малым N:
    у самого кристалла ⟨ρV⟩ − N = +0.26 при N = 0 и ≈ −0.55 при N ≥ 3; с a = 0 закон ω² − k² уходит ещё на 3 % (§523)."""
    Cf = C.astype(np.float32); N = (Cf[src] @ Cf)[ii, jj]; return 2 * h * ((N + a) / n) ** (1.0 / d)
def weight(tau, m, kind='count'):
    """вес пары: 'count' — J0(mτ̂) (1 на пару при m = 0); 'tail' — −2mJ1(mτ̂)/τ̂ = 8π(G_m − G_0) в 3+1."""
    if kind == 'tail': t = np.maximum(tau, 1e-12); return np.where(tau > 0, -2 * m * j1(m * t) / t, -m * m)
    return j0(m * tau) if m > 0 else np.ones(len(tau))

# ---------- сумма по цепочкам (любая d) и поле на уголках (1+1) ----------
def chain_sum(C, m, rho):
    """K = Φ(I + (m²/ρ)Φ)⁻¹, Φ = ½·C (C[i, j] = i ≺ j, события по времени): ½ за шаг, −m²/ρ за остановку; в 1+1 K = ½J0(mτ) на сравнимой паре."""
    from scipy.linalg import solve_triangular
    n = C.shape[0]; Phi = 0.5 * C.astype(float); return solve_triangular(np.eye(n) + (m * m / rho) * Phi, Phi, lower=False, unit_diagonal=True)
def corner_phase_general(Ufun, ty, xy, tx, xx, side=1, k=6):
    """∫U dt вдоль светового уголка y → c → x для U(t, x) общего вида (Гаусс–Лежандр по k точек на каждом луче).
    side = 1: c = (u_x, v_y) — сначала влево; side = −1: c = (u_y, v_x)."""
    if side == 1: tc = 0.5 * ((ty + xy) + (tx - xx)); xc = 0.5 * ((ty + xy) - (tx - xx))
    else: tc = 0.5 * ((tx + xx) + (ty - xy)); xc = 0.5 * ((tx + xx) - (ty - xy))
    gx, gw = np.polynomial.legendre.leggauss(k); tot = 0.0
    for (a0, b0, a1, b1) in ((ty, xy, tc, xc), (tc, xc, tx, xx)):
        for g, wg in zip(gx, gw):
            q = 0.5 * (g + 1); tot = tot + 0.5 * wg * Ufun(a0 + q * (a1 - a0), b0 + q * (b1 - b0)) * (a1 - a0)
    return tot

def corner_respond_general(X, Ufun, dUev, m, rho, f, side=1, ins=1.0, k=6):
    """как corner_respond, но поле U(t, x) любое (вектор-функция), вставка −i·ins·U′ по значениям dUev в событиях."""
    t, x = X[:, 0], X[:, 1]; n = len(X); phi = np.zeros(n, complex); src = np.asarray(f, complex).copy()
    B = -(m * m - 1j * ins * np.asarray(dUev)) / rho
    for j in range(n):
        idx = np.nonzero(t[j] - t[:j] > np.abs(x[j] - x[:j]) + 1e-12)[0]
        if len(idx): phi[j] = 0.5 * (np.exp(1j * corner_phase_general(Ufun, t[idx], x[idx], t[j], x[j], side, k)) * src[idx]).sum()
        src[j] = src[j] + B[j] * phi[j]
    return phi


# ---------- вакуум из порядка: Соркин — Джонстон (SJ) на нашем пропагаторе ----------
def interval_tau(C, n, h, d, a=0.5):
    """τ̂ на всех сравнимых парах (0 вне): τ̂ = 2h·((N + a)/n)^{1/d}, N = (C·C) — событий строго между (float32, память n²)."""
    Cf = C.astype(np.float32); N = Cf @ Cf; del Cf
    return np.where(C, (2 * h * ((N + a) / n) ** (1.0 / d)).astype(np.float32), np.float32(0))
def sj_wightman(C, n, h, d, m, a=0.5, rows=None, tau=None, gpu=False):
    """Вакуум Соркина — Джонстона на нашем пропагаторе: W₊ = положительная часть i(K − Kᵀ), K — счёт J0(mτ̂) на сравнимой паре
    (= A_d·(□ + m²)^{−d/2} запаздывающий), τ̂ — счётом. В 3+1 ожидание вне конуса: W = K0(mσ)/π — без свободных чисел (§502).
    Счёт через вещественную матрицу: A = K − Kᵀ антисимметрична ⇒ Re W = ½·√(AᵀA), Im W = ½·A — одно разложение вещественной симметричной
    матрицы вместо комплексной (вчетверо дешевле). rows — номера событий, для которых нужен W (подматрица rows × rows); иначе весь.
    gpu=True — cupy (float64), если есть. Память ~ 4·n²·8 байт."""
    if tau is None: tau = interval_tau(C, n, h, d, a)
    A = np.where(C, j0(m * tau.astype(np.float64)), 0.0); A = A - A.T
    if gpu:
        import cupy as cp
        Ag = cp.asarray(A); del A; S = Ag.T @ Ag; w, V = cp.linalg.eigh(S); del S
        w = cp.sqrt(cp.maximum(w, 0)); Vr = V if rows is None else V[cp.asarray(rows)]
        Re = 0.5 * cp.asnumpy((Vr * w) @ Vr.T); Im = 0.5 * cp.asnumpy(Ag if rows is None else Ag[cp.ix_(cp.asarray(rows), cp.asarray(rows))])
        return Re + 1j * Im
    S = A.T @ A; w, V = np.linalg.eigh(S); del S; w = np.sqrt(np.maximum(w, 0)); Vr = V if rows is None else V[rows]
    Re = 0.5 * (Vr * w) @ Vr.T; Im = 0.5 * (A if rows is None else A[np.ix_(rows, rows)])
    return Re + 1j * Im

# ---------- обе ветви времени (фейнмановский пропагатор на порядке): море = замкнутые петли ----------
def both_tau(C, tau):
    """интервал на ОБЕИХ ветвях: обратная (античастица) несёт тот же τ̂, что прямая (interval_tau заполняет только прямую)."""
    return np.where(C, tau, tau.T)
def feynman_count(C, n, h, d, m, a=0.5, tau=None):
    """Двухветвевой (прямая+обратная) счётный пропагатор: J0(mτ̂) на каждой сравнимой паре в ОБЕ стороны.
    Запаздывающий (только C) даёт нулевые замкнутые петли (моря нет, порядок ацикличен); обе ветви — ненулевые (море)."""
    if tau is None: tau = interval_tau(C, n, h, d, a)
    w = weight(both_tau(C, tau), m, 'count')
    return np.where(C | C.T, w, 0.0)
def closed_loop(K):
    """замкнутая 2-петля (простейшее море): trace K². Запаздывающий =0 (ацикличен), двухветвевой >0."""
    return float(np.trace(K @ K))

# ---------- фермионная статистика и детерминант на порядке (море как замкнутые петли с знаком −) ----------
def dirac_kernel(C, tau, m):
    """антисимметричное ядро Дирака на порядке A=K−Kᵀ (обе ветви). M=m+A → det M=Π(m²+λ²)>0 (фермионный детерминант, знак-проблемы нет при μ=0)."""
    K = np.where(C, weight(tau, m, 'count'), 0.0); return K - K.T
def fermion_loops(A, m, tol=1e-12, jmax=400):
    """log det(m+A) по замкнутым петлям с ФЕРМИОННЫМ знаком: n·log m − Σ_j tr(A^{2j})/(2j·m^{2j}). Сходится при m>‖A‖; иначе прямой det."""
    n = A.shape[0]; T = A / m; P = T @ T; acc = 0.0; j = 0
    for j in range(1, jmax + 1):
        term = np.trace(P) / (2 * j); acc -= term
        if abs(term) < tol: break
        P = P @ T @ T
    return n * np.log(m) + acc, j
def fermion_det(C, n, h, d, m, m0=None, a=0.5, tau=None):
    """фермионный детерминант моря на порядке: (sign, logdet, конденсат tr M⁻¹/n, A). M=m+A, A=dirac_kernel(m0)."""
    if tau is None: tau = interval_tau(C, n, h, d, a)
    A = dirac_kernel(C, tau, m0 if m0 is not None else m)
    M = m * np.eye(n) + A
    sd, ld = np.linalg.slogdet(M)
    cond = float(np.trace(np.linalg.inv(M)) / n)
    return sd, ld, cond, A
