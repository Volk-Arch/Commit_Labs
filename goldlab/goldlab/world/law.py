"""ВЗАИМОДЕЙСТВИЕ — один закон: поле = счёт событий источника в его прошлом конусе (журнал track31-doc §4, §6, §463, §514).
Электрическое: каждое событие заряда q даёт ±½ на событие точки (1+1: установившаяся часть −½·g·q₁q₂·|x₁ − x₂|; 3+1: сумма по цепочке источника
с весом пропагатора ΛJ₁(Λτ̂)/τ̂ на интервале τ̂ из счёта → −α(1 − e^{−Λr})/r).
Тяготение — тот же счёт, но источник — все события массы (повороты), знак один у всех, и действует он как ТЕМП: всё, что происходит в месте, идёт
с темпом N = 1 + Φ (и перескоки, и повороты — события), H = √N·H₀·√N (§467). Φ — счёт массы источника: 1+1 Φ = κ·M·|x − X| (+ постоянная), 3+1 −κM(1 − e^{−Λr})/r.
Ничего не задаётся руками, кроме вставленных частиц (их сорт → заряд, масса) и констант связи g, α, κ."""
import math
import numpy as np
from scipy.special import j1

# ---------- 1+1 ----------
def coulomb11(x, q1, q2, g):
    """энергия пары зарядов по счёту: −½·g·q₁q₂·|x₁ − x₂| на (место⊗спин)² (одноимённые расталкиваются, разноимённые стянуты нитью)."""
    return np.kron(-0.5 * g * q1 * q2 * np.abs(x[:, None] - x[None, :]), np.ones((2, 2)))

def colour11(x, cas, gs):
    """цвет в 1+1 — метка на вершине (§ статьи 6): пара цветных частиц в состоянии с казимиром cas стянута нитью ½·g²·cas·|x₁ − x₂| (кварк и антикварк в синглете cas = 4/3,
    два кварка в антитриплете 2/3); у бесцветных cas = 0."""
    return np.kron(0.5 * gs * gs * cas * np.abs(x[:, None] - x[None, :]), np.ones((2, 2)))

def rate11(x, X, M, kappa):
    """темп событий от массы M в месте X (1+1): N(x) = 1 + κ·M·|x − X| — у массы часы медленнее всего."""
    return 1.0 + kappa * M * np.abs(x - X)

def pair_rates11(x, M1, M2, kappa):
    """темпы для пары: частица 1 в месте i чувствует массу 2 в месте j и наоборот — матрицы N₁[i, j], N₂[i, j] на (место⊗спин)².
    Пара событий считается один раз (как ½ у электрического счёта): каждой частице — половина, N₁ = 1 + ½κM₂|x₁ − x₂|, N₂ = 1 + ½κM₁|x₁ − x₂|;
    вместе энергия пары ≈ κM₁M₂|x₁ − x₂| — по Ньютону 1+1, a₁ = κM₂, a₂ = κM₁ (третий закон)."""
    d = np.abs(x[:, None] - x[None, :]); one = np.ones((2, 2))
    return np.kron(1.0 + 0.5 * kappa * M2 * d, one), np.kron(1.0 + 0.5 * kappa * M1 * d, one)

# ---------- 3+1: счёт по цепочке источника ----------
def count_field31(W, chain, n_int, coupling, lamg=0.5, ramp=5.0):
    """поле на событиях среза от источника, идущего по цепочке chain (индексы событий мира W = store.load('мир31'); n_int — событий в её интервале):
    U(a) = −coupling·Δτ·Σ_{s ≺ a} ΛJ₁(Λτ̂_sa)/τ̂_sa (τ̂ — из числа событий в интервале), включение плавное по собственному времени источника."""
    from goldlab.world.slice import rel_rows
    X = W['X']; A = W['A']; n = len(X); h = float(W['h']); d = int(W['d']); g = float(W['g']); lam = lamg / g
    tau_tot = 2 * h * ((n_int + 0.5) / n) ** (1 / d); dtau = tau_tot / max(len(chain), 1)
    Cch = rel_rows(X, chain).astype(np.float32); CA = rel_rows(X, np.arange(n), A).astype(np.float32); Nca = Cch @ CA; del CA
    Cs = rel_rows(X, chain, A); tau = 2 * h * ((Nca + 0.5) / n) ** (1 / d)
    sk = np.arange(len(chain)) * dtau; rp = np.where(sk < ramp, np.sin(0.5 * math.pi * sk / ramp) ** 2, 1.0) if ramp > 0 else np.ones(len(chain))
    return -coupling * dtau * (rp[:, None] * np.where(Cs, lam * j1(lam * tau) / tau, 0.0)).sum(0)

def static31(sigma, coupling, lamg, g):
    """установившаяся часть того же счёта на расстоянии σ (из порядка): −coupling·(1 − e^{−Λσ})/σ."""
    lam = lamg / g; s = np.maximum(sigma, 1e-9); U = -coupling * (1 - np.exp(-lam * s)) / s
    return np.where(sigma < 1e-9, -coupling * lam, U)

# ---------- 3+1: форма среза от вставленной массы — пространственная часть тяготения (канон 09, журнал §21–§23, §124–§130, §512, §517) ----------
def slice_shape(M, Rs, omega=0.25, r_out=20.0, n=4000):
    """форма среза, которую задаёт масса M, размазанная шаром радиуса Rs (тело постоянной плотности): закон среза, который читает порядок, — Эйнштейн
    (правило вакуума §512 выбирает его из семейства; slicelaw31), G — жёсткость, которую платит вакуум (§127–§130, на кристалле до 3 %); здесь M в единицах G = 1.
    Решение — внутренний и внешний Шварцшильд: m(r) = M·r³/Rs³ внутри, h = 1/(1 − 2m/r), √f = 3/2·√(1 − 2M/Rs) − 1/2·√(1 − 2Mr²/Rs³) внутри и √(1 − 2M/r) снаружи.
    Возвращает таблицу вложения среза винтом в R^{1,7} (world.bent.embed): по ней строится сам мир — события на изогнутом срезе (world.bent.world_on_cut)."""
    from goldlab.world.bent import embed
    r = np.linspace(0.0, r_out, n); rr = np.maximum(r, 1e-12); m = np.where(r < Rs, M * r ** 3 / Rs ** 3, M); h = 1 / (1 - 2 * m / rr); h[0] = 1.0
    sf = np.where(r < Rs, 1.5 * math.sqrt(1 - 2 * M / Rs) - 0.5 * np.sqrt(np.clip(1 - 2 * M * r ** 2 / Rs ** 3, 0, None)), np.sqrt(np.maximum(1 - 2 * M / rr, 0))) if M > 0 else np.ones_like(r)
    tab = embed(r, sf ** 2, h, omega, M); tab['m'] = m; tab['Rs'] = Rs; return tab

# ---------- рождение пар — вершина, без моря (журнал track31-doc §490, §509, §514) ----------
def pair_vertex(step, H_of, legs, phis, window, every=1, progress=None):
    """событие забирает квант поля и выпускает два: амплитуда пары (частица p, античастица q̄) — ⟨u_p(Φ)|U|v_q⟩, сумма по вершинам на всём пути ноги.
    Ноги — состояния отрицательной частоты, которые поле может перевернуть за время опыта (без «дна»: дальние ноги вершин не дают); заполненного моря нет.
    step(v, Φ) — шаг ноги при потоке Φ; H_of(Φ) — оператор (2N × 2N); phis — потоки по шагам; window — окно энергий частиц над щелью; every — читать каждые столько шагов.
    Возвращает [(шаг, число пар, где частицы — плотность по событиям)]."""
    v = legs; out = []; n = len(phis)
    for k, ph in enumerate(phis):
        v = step(v, ph)
        if k % every == 0 or k == n - 1:
            e, W = np.linalg.eigh(H_of(ph)); up = (e > 0) & (e < window); A = W[:, up].conj().T @ v.reshape(len(e), -1)
            out.append((k, float((np.abs(A) ** 2).sum()), (np.abs(W[:, up] @ A) ** 2).sum(1).reshape(-1, 2).sum(1)))
            if progress and progress((k + 1) / n) is False: break
    return out
