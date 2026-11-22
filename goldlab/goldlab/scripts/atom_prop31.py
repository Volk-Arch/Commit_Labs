"""Атом на пропагаторе 3+1 — БЕЗ СРЕЗА, БЕЗ НИТЕЙ, БЕЗ СИМВОЛА И ПОЛОСЫ (G1/C8, §679).
Поле — счёт связей из порядка (instruments.field.field_links, закон 1/r сверен §24); ядро — трубка событий (nucleus).
Движение — пропагатор на сравнимых парах: хвост −2m·J1(mτ̂)/τ̂ = 8π(G_m−G_0), τ̂ — из числа событий между (канон stream.tau_hat).
Вставка поля — фаза exp(−i∫U dτ) вдоль прямого времениподобного отрезка пары (геодезическая; Гаусс–Лежандр), U(r) — интерполяция
поля из порядка по радиусу (как GridField в 1+1 orderatom). Отклик φ(y)=Σ_x w·фаза·источник(x); спектр — чтение по событиям
(instruments.spectra, окно Тьюки), как orderatom в 1+1. Сверки: U=0 → пик на m; постоянный U₀ → пик на m+U₀; кулон → уровень ниже m.
Запуск: python atom_prop31.py [RHO=2] [HH=7.5] [ALPHA=0.8] [MM=1.0] [MODE=coulomb|free|const]."""
import os, sys, math, time
import numpy as np
from scipy.special import j1
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world import regions as Wd
from goldlab.world.order import causal
from goldlab.world.stream import tau_hat
from goldlab.world.propagator import pairs
from goldlab.instruments.field import field_links, nucleus, links
from goldlab.instruments import spectra as Sp

T0 = time.time(); g_ = lambda k, d: float(os.environ.get(k, d))
rho = g_('RHO', 2.0); h = g_('HH', 7.5); alpha = g_('ALPHA', 0.8); m = g_('MM', 1.0)
mode = os.environ.get('MODE', 'coulomb'); r_n = g_('RN', 1.0); Tmax = g_('TMAX', 10.0)
W = Wd.gold31(rho, 'diamond', H=2 * h); X = W.X[np.argsort(W.X[:, 0], kind='stable')]
n = len(X); t = X[:, 0]; r = np.linalg.norm(X[:, 1:], axis=1)
vol4 = 2 * (math.pi ** 1.5 / math.gamma(2.5)) * h ** 4 / 4; rho_e = n / vol4
C = causal(X)
print('мир ρ=%g h=%g: %d событий, ρ измеренная %.4f; связей…   %.0f с' % (rho, h, n, rho_e, time.time() - T0), flush=True)
lc = links(X, rho_e)
gch, nuc = nucleus(X, r_n)
U = field_links(X, rho_e, gch, alpha, links_csr=lc)
print('ядро: %d событий в трубке r<%.1f; поле из порядка посчитано   %.0f с' % (nuc.sum(), r_n, time.time() - T0), flush=True)
# U(r) — интерполяция по радиусу вне трубки; ноль энергии — на большом r
sel = (r > r_n + 0.5) & (r < h - 1.0)
rb = np.linspace(r_n + 0.5, h - 1.0, 40); Ub = np.array([np.median(U[sel & (np.abs(r - q) < 0.4)]) if (sel & (np.abs(r - q) < 0.4)).sum() > 3 else np.nan for q in rb])
ok = np.isfinite(Ub); rb, Ub = rb[ok], Ub[ok]
U0 = float(np.median(Ub[-3:])) if len(Ub) >= 3 else 0.0
Ur = lambda qq: np.interp(qq, rb, Ub - U0, left=Ub[0] - U0, right=0.0)
A_eff = None
if len(Ub) > 4:
    ss = (rb > r_n + 1.0) & (rb < h - 2.0)
    if ss.sum() > 3:
        cf = np.polyfit(1.0 / rb[ss], Ub[ss] - U0, 1); A_eff = float(-cf[0])
        print('   поле U(r) ≈ %.4f/r %+.4f (наклон по 1/r; ожидание −α_eff/r)   %.0f с' % (cf[0], cf[1], time.time() - T0), flush=True)
        # чтение измеренного закона 1/r (§24): константа — ноль энергии, не часть поля (как калибровка al·t+be в orderatom)
        Ur = lambda qq: -A_eff / np.maximum(np.asarray(qq, float), r_n)
if mode == 'free': Ur = lambda qq: np.zeros_like(np.asarray(qq, float))
if mode == 'const': Ur = lambda qq: np.full_like(np.asarray(qq, float), 0.3)
# источник — локализованный пакет событий на t≈ts
ts = -h + 3.0; s_src = (np.abs(t - ts) < 0.6) & (r < 1.6); src = np.nonzero(s_src)[0]
amp = np.exp(-r[src] ** 2 / 2.0)
ii, jj, T = pairs(X, C, src, Tmax)
Nm = (C.astype(np.float32)[src] @ C.astype(np.float32))[ii, jj]
tau = tau_hat(Nm, rho_e, 4, 0.5)
w = np.where(tau > 0, -2 * m * j1(m * np.maximum(tau, 1e-12)) / np.maximum(tau, 1e-12), -m * m)
# фаза поля вдоль геодезической пары: ∫U dτ = τ̂·∫₀¹U(r(x+sΔ))ds (Гаусс–Лежандр 6)
gx, gw = np.polynomial.legendre.leggauss(6); gs = 0.5 * (gx + 1); gw = 0.5 * gw
DX = X[jj] - X[src[ii]]; rr = np.linalg.norm(X[src[ii], 1:][:, None, :] + gs[None, :, None] * DX[:, None, 1:], axis=2)
phase = tau * (Ur(rr) @ gw)
INSERT = os.environ.get('INSERT', 'dyson')
if INSERT == 'phase':
    phi = np.zeros(n, complex); np.add.at(phi, jj, w * np.exp(-1j * phase) * amp[ii])
    print('источник %d событий на t≈%.1f, пар %d; отклик ОДИНОЧНЫМ проходом (квенченно)   %.0f с' % (len(src), ts, len(ii), time.time() - T0), flush=True)
else:
    # НЕ-КВЕНЧЕННО: уравнение Дайсона G_U = G₀ − G₀·V·G_U (поле меняет само распространение, многократное рассеяние).
    # На порядке: φ[j] = Σ_{i≺j} w(τ̂_ij)·src[i], src[i] = f[i] − (U[i]/ρ)·φ[i]; 1/ρ — мера ∫d⁴z → (1/ρ)Σ событий.
    # w — ТОТ ЖЕ вес пропагатора, что сверен §495 (хвост); при U=0 сводится к одиночному проходу (сверка free).
    Cf = C.astype(np.float32); Nall = Cf @ Cf; del Cf
    tau_all = np.where(C, tau_hat(Nall, rho_e, 4, 0.5).astype(np.float32), np.float32(0)); del Nall
    tt = np.maximum(tau_all, 1e-12)
    w_all = np.where(C, (-2 * m * j1(m * tt) / tt).astype(np.float32), np.float32(0)); del tau_all, tt
    f = np.zeros(n, complex); f[src] = amp
    Uev = Ur(r)                       # мера 1/ρ уже в весе пары (G₀ = ρ·w): φ[j]=Σ w·(f+U·φ) — без лишнего 1/ρ
    phi = np.zeros(n, complex); srcv = f.copy()
    for j in range(n):
        idx = np.nonzero(C[:j, j])[0]
        if len(idx): phi[j] = np.sum(w_all[idx, j] * srcv[idx])
        srcv[j] = f[j] + float(os.environ.get('SIGN', '1')) * Uev[j] * phi[j]
    print('источник %d событий на t≈%.1f; ДАЙСОН G_U=G₀+G₀VG_U (не-квенченно), вес хвоста §495   %.0f с' % (len(src), ts, time.time() - T0), flush=True)
rd = (t > ts + 1.5) & (t < ts + Tmax - 0.5) & (r < 2.5)
om = np.linspace(m - 0.9, m + 0.9, 3601)
# вес пропагатора вещественный (обе ветви частоты); физическая частица — положительная частота e^{−iEt},
# её ловит сопряжённое чтение (иначе спектр берёт ветвь m−U вместо m+U — сверено режимом const)
S = Sp.spectrum(t[rd], np.conj(phi[rd]) * np.exp(-r[rd] ** 2 / 2.0), om); S /= max(S.max(), 1e-30)
pk = Sp.peaks(om, S, 0.08)
print('режим %s: чтение %d событий, пик(и): %s   %.0f с' % (mode, rd.sum(), ' '.join('ω=%.4f (%.2f)' % p for p in pk[:5]), time.time() - T0), flush=True)
if pk:
    wp = max(pk, key=lambda z: z[1])[0]; print('   главный пик ω=%.4f → E−m=%+.4f (ожидание: free 0, const +0.3, кулон <0)' % (wp, wp - m), flush=True)
    if A_eff: print('   сверка: A_eff=%.4f, порог сверхкритичности 2/π=%.4f (%s); Дирак 1s E−m=m(√(1−A²)−1)=%+.4f, Шрёдингер −mA²/2=%+.4f'
                    % (A_eff, 2 / math.pi, 'сверхкритично — коллапс' if A_eff > 2 / math.pi else 'подкритично', m * (math.sqrt(max(1 - A_eff ** 2, 0)) - 1), -m * A_eff ** 2 / 2), flush=True)
print('атом на пропагаторе 3+1: готово', flush=True)
