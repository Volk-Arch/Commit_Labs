"""Атом на пропагаторе 3+1 — БЕЗ СРЕЗА, БЕЗ НИТЕЙ, БЕЗ СИМВОЛА И ПОЛОСЫ (G1/C8, §682).
Механизм — проверенный §45 (`two_body_wc.single`, Вик–Каткоски, обмен по связям; сверка B_пары/B_μ = 0.980):
  G[x,y] = −m·J1(mτ̂)/(4πτ̂) на сравнимых парах (хвост/(8π))  ПЛЮС  G[связь] += c, c=√ρ/(2π√6) — безмассовая конусная часть;
  не-квенченная обратная связь: φ[x]=Σ_{y≺x}G[x,y]·src[y], src[x]=f[x]+B[x]·φ[x],  B = −2m·U/ρ —
  ВЕКТОРная связь ((ω−U)²≈ω²−2ωU при ω≈m; сдвиг U, а не скалярный U/2m — §680);
  поле U — счёт связей из порядка (`field_links`, 1/r сверен §24), ядро — трубка (`nucleus`);
  τ̂ — из числа событий между (`stream.tau_hat`, a=½, d=4), без координат;
  чтение — каналы радиус×время + гармоническая инверсия (`hinv.pencil`);
  **энергия связи B = ω_free − ω_coupled** (разность, как §45; связанная мода — долгоживущая, малое γ), а не ω−m.
Мир — цилиндр (§45: сечение постоянно во времени, уровень живёт долго; ромб даёт распад отклика).
Запуск: python atom_prop31.py [RHO=1] [ALPHA=0.6] [MM=0.5] [HC=12] [RC=5] [MODE=coulomb|const]."""
import os, sys, math, time
import numpy as np
from scipy.special import j1
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world import regions as Wd
from goldlab.world.order import causal
from goldlab.world.stream import tau_hat
from goldlab.instruments.field import field_links, nucleus, links
from goldlab.instruments import hinv as Hv

T0 = time.time(); g_ = lambda k, d: float(os.environ.get(k, d))
rho = g_('RHO', 1.0); alpha = g_('ALPHA', 0.6); m = g_('MM', 0.5)
HC = g_('HC', 12.0); RC = g_('RC', 5.0); r_n = g_('RN', 1.0); mode = os.environ.get('MODE', 'coulomb')
W = Wd.gold31(rho, 'cylinder', H=HC, Rc=RC, Rs=50.0)
X = W.X[np.argsort(W.X[:, 0], kind='stable')]; n = len(X)
t = X[:, 0] - X[:, 0].min(); r = np.linalg.norm(X[:, 1:], axis=1)
rho_e = n / (math.pi * RC ** 2 * HC)
rho_use = rho                                   # §45 использует НОМИНАЛЬНУЮ ρ (вход), не измеренную
print('   ρ измеренная по объёму цилиндра %.4f, в счёт идёт номинальная %.2f (как §45)' % (rho_e, rho_use), flush=True)
C = causal(X)
lc = links(X, rho_use); gch, nuc = nucleus(X, r_n)
U = field_links(X, rho_use, gch, alpha, links_csr=lc)
print('мир цилиндр ρ=%g H=%g Rc=%g: %d событий (ρ=%.4f), ядро %d; U·r у r∈[2,3] = %.3f (α=%.2f)   %.0f с'
      % (rho, HC, RC, n, rho_e, nuc.sum(), float(np.mean((U * r)[(r > 2) & (r < 3) & (t > 4)])), alpha, time.time() - T0), flush=True)
if mode == 'const': U = np.full(n, 0.3)
# пропагатор §45: хвост/(8π) на парах + безмассовая часть c на СВЯЗЯХ; ориентация G[x,y] при y≺x (строка x)
Cf = C.astype(np.float32); Nall = Cf @ Cf; del Cf
Lk = C & (Nall == 0)
if os.environ.get('TAUMODE', 'exact') == 'exact':
    dX = X[:, None, :] - X[None, :, :]
    tau_all = np.sqrt(np.maximum(dX[..., 0] ** 2 - (dX[..., 1:] ** 2).sum(-1), 0)).astype(np.float32); del dX
    print('   интервал ТОЧНЫЙ TAU=√(dt²−dx²) (как §45; координатное чтение)', flush=True)
else:
    tau_all = np.where(C, tau_hat(Nall, rho_use, 4, 0.5).astype(np.float32), np.float32(0))
    print('   интервал СЧЁТОМ τ̂ (чистый порядок, без координат)', flush=True)
del Nall
tt = np.maximum(tau_all, 1e-12); c_l = math.sqrt(rho_use) / (2 * math.pi * math.sqrt(6))
G = np.where(C, (-m * j1(m * tt) / (4 * math.pi * tt)).astype(np.float32), np.float32(0)); G[Lk] += c_l
G = np.ascontiguousarray(G.T)                      # G[x,y] при y≺x → строка x, столбцы-предшественники
del tau_all, tt, Lk
f = np.zeros(n, complex); s_src = (t < 0.45); f[s_src] = np.exp(-alpha * m * r[s_src])   # §45: все события t<0.45, без фильтра r
dtb = g_('DTB', 0.5); Rmax = 5.0; nsh = 5; sh = np.linspace(0, Rmax, nsh + 1)
rd = (r < Rmax); tr = t[rd]; rr = r[rd]                     # биннинг от t=0 по всему времени, как §45; пропуск k0 отсчётов при чтении
nb = int(t.max() / dtb) + 1; kb = np.minimum((tr / dtb).astype(int), nb - 1); bch = np.digitize(rr, sh) - 1
okk = (bch >= 0) & (bch < nsh); vols = (4 / 3 * np.pi * (sh[1:] ** 3 - sh[:-1] ** 3))[:, None]

def run(B):
    phi = np.zeros(n, complex); srcv = f.copy()
    for j in range(n):
        phi[j] = G[j, :j] @ srcv[:j]
        srcv[j] = f[j] + B[j] * phi[j]
    Y = np.zeros((nsh, nb), complex); Cn = np.zeros((nsh, nb))
    np.add.at(Y, (bch[okk], kb[okk]), phi[rd][okk]); np.add.at(Cn, (bch[okk], kb[okk]), 1)
    Y = Y / np.maximum(Cn, 1) * vols
    Y = Y[np.linalg.norm(Y, axis=1) > 0]
    k0 = int(1.5 / dtb)
    for K in (10, 8, 6, 4):
        try: return Hv.pencil(Y[:, k0:-1], dtb, K)
        except np.linalg.LinAlgError: continue
    return np.array([]), np.array([]), np.array([])

def pick(om, ga, w, lo, hi):
    """связанная мода — САМАЯ ДОЛГОЖИВУЩАЯ в окне (min |γ|), а не первая по амплитуде (§682: при слабой связи выбор по амплитуде ненадёжен)."""
    ok = (np.abs(om) > lo) & (np.abs(om) < hi) & (np.abs(ga) < 0.3)
    if not ok.any(): return float('nan'), float('nan')
    idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(ga[idx]))]
    return abs(om[j]), abs(ga[j])

om0, ga0, w0 = run(np.zeros(n))
w_free, g_free = pick(om0, ga0, w0, 0.7 * m, 2.0 * m)
print('   free: моды %s' % ' '.join('%+.3f/%+.2f/%.2g' % z for z in zip(om0[:5], ga0[:5], w0[:5])), flush=True)
print('   ω_free = %.4f (γ=%.3f)   %.0f с' % (w_free, g_free, time.time() - T0), flush=True)
B = -2 * m * U / rho_use
om1, ga1, w1 = run(B)
w_coup, g_coup = pick(om1, ga1, w1, 0.6 * w_free, 0.999 * w_free)
print('   +поле: моды %s' % ' '.join('%+.3f/%+.2f/%.2g' % z for z in zip(om1[:5], ga1[:5], w1[:5])), flush=True)
print('   ω_coupled = %.4f (γ=%.3f) → **B = ω_free − ω_coupled = %.4f**   %.0f с' % (w_coup, g_coup, w_free - w_coup, time.time() - T0), flush=True)
if mode == 'coulomb':
    ss = (r > 2) & (r < 3) & (t > 4)                      # единый диапазон §45: U·r у r∈[2,3]
    A_eff = float(-np.mean((U * r)[ss]))
    Bs = w_free - w_coup
    print('   сверка: A_eff=−⟨U·r⟩[2,3]=%.4f; Шрёдингер −mA²/2=%+.4f; B/A²=%.4f (ожидание m/2=%.4f, отношение %.3f); γ_уровня=%.3f'
          % (A_eff, -m * A_eff ** 2 / 2, Bs / max(A_eff ** 2, 1e-12), m / 2, (Bs / max(A_eff ** 2, 1e-12)) / (m / 2), g_coup), flush=True)
print('атом на пропагаторе 3+1 (§45 механизм): готово', flush=True)
