"""ЕДИНИЦА — шаг кристалла в планковских длинах, зерно масс и сдвиг лептонов; без вакуума (журнал track31-doc §90, §400, §468, §544, §550, §551).
  1. Статистика тонких меток (stats): алфавит, число меток, отношение ⟨x′²⟩/⟨y′²⟩, ā₄ и ā.
  2. Молекулы горизонта на 4D-кристалле (Доу — Соркин; Бартон и др. 2019): count, lorentz, molecules — n на ā²; N_MOL = 0.1219 ± 0.0014 (§468).
  3. Единица и зерно (§544): unit() — ā₄/ℓ_P из молекул (каждая метка свой вид, §400; правило S = A/4G); grain() — верх лестницы M = 1/(√2·a_c) из пропагатора.
  4. Шаг слоя a_c и сдвиг лептонов λ_L = τ³ − 3 = 2/τ (§550).
Вакуумная машина (башня мод, наведённые α и G, таблицы цены моды Вильсона) убрана целиком (§551): вакуума в модели нет (§517)."""
import math, os
import numpy as np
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
    """зерно масс (ГэВ) — верх лестницы, поворот на каждом событии: M = k4/a_c, k4 — событий на единицу собственного времени у самой длинной цепочки одного вида
    (события одной метки — 4D-кристалл; на кристалле k4 = 1.37…1.49 ≈ √2, опыт `chainrate31`, §561) ⇒ M = √2/a_c = M_P·ℓ_P·√2/A_C.
    ↺ §544: вывод «m² = ρ/2» давал 1/(√2·a_c) — вдвое меньше того, что здесь стоит; формула всегда была √2/a_c."""
    return unit(rho)['grain']

# ---------- 4. шаг слоя и сдвиг лептонов ----------
LEP, QRK = [0, 7], [1, 2, 3, 4, 5, 6]                                   # компоненты спинора s = 4b₁ + 2b₂ + b₃: бесцветные 000 и 111, цветные — остальные
AB = 0.178                                                              # ā₄ — шаг всех событий 4D (ед. мира, stats(0.24)['a4'])
_w = (TF.R2 - TF.y2) ** 2; _w = _w / _w.sum()
A_C = AB * (_w.sum() / _w.max()) ** 0.25                                # a_c — шаг событий одного вида (одной тонкой метки) = ā₄·N_eff^{1/4}, N_eff = Σw/max w = 520
def lambda_L():
    """сдвиг лептонов без вакуума (§550): масса = угол × частота поворотов (канон 02); поворот массы переворачивает три цветовых бита (Γ_c₁Γ_c₂Γ_c₃Γ_w₁, §383) — три элементарных
    бивектора, каждый на своём событии ⇒ плоскости независимы (§551; данные: 1.236 против 1.486 у одного события). Бит плоскости заполнен ⟺ её тень вне круга r/τ (§458): в круге доля 1 − 1/τ² = 1/τ, p(1 − p) = τ⁻³.
    Лептон поворачивает в паре {000, 111}, кварк — в паре {100, 011} (и её цветных копиях): частота поворотов (мест) у пары лептона p³ + (1 − p)³ = 1 − 3τ⁻³, у пары кварка p(1 − p) = τ⁻³ ⇒
    λ_L = (1 − 3τ⁻³)/τ⁻³ = τ³ − 3 = 2/τ = √5 − 1 = 1.23607 (прежняя наведённая машина давала 1.2339, §543; убрана, §551)."""
    t = (1 + math.sqrt(5)) / 2; x = t ** -3; return (1 - 3 * x) / x
LAMBDA_L = lambda_L()                                                   # 2/τ (§550)
