"""Атом на пропагаторе 3+1 — БЕЗ СРЕЗА/НИТЕЙ/СИМВОЛА/ПОЛОСЫ (G1, §682–684).
Весь механизм — в ЕДИНОМ приборе `instruments/atomprop.py` (пропагатор с конусной частью на связях, векторная обратная связь
B=−2mU/ρ, чтение уровня гармонической инверсией, B=ω_free−ω_coupled). Здесь только условия опыта: мир, поле из порядка, масса, связь.
Механизм проверен §45 (two_body_wc, B_пары/B_μ=0.980); воспроизведён точно (B=0.1776). τ̂ — из счёта (чистый порядок).
Запуск: python atom_prop31.py [RHO=1] [ALPHA=0.6] [MM=0.5] [HC=12] [RC=5] [TAUMODE=count|exact] [MODE=coulomb|const|free]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world import regions as Wd
from goldlab.world.order import causal
from goldlab.instruments.field import field_links, nucleus, links
from goldlab.instruments import atomprop as AP

T0 = time.time(); g_ = lambda k, d: float(os.environ.get(k, d))
rho = g_('RHO', 1.0); alpha = g_('ALPHA', 0.6); m = g_('MM', 0.5)
HC = g_('HC', 12.0); RC = g_('RC', 5.0); r_n = g_('RN', 1.0)
mode = os.environ.get('MODE', 'coulomb'); tmode = os.environ.get('TAUMODE', 'count')
W = Wd.gold31(rho, 'cylinder', H=HC, Rc=RC, Rs=50.0)
X = W.X[np.argsort(W.X[:, 0], kind='stable')]; n = len(X)
t = X[:, 0] - X[:, 0].min(); r = np.linalg.norm(X[:, 1:], axis=1)
C = causal(X)
# НОРМИРОВОЧНАЯ плотность — ИЗМЕРЕННАЯ в под-объёме (кристалл при r_for_density(1,4) имеет ρ≈4.775, не 1.0;
# номинальная ρ смещает c=√ρ/(2π√6), B=−2mU/ρ и τ̂; внутреннее отношение §45 B_пары/B_μ это скрывает)
s_d = (t > 2) & (t < 4) & (r < 3.0); rho_norm = s_d.sum() / (math.pi * 9.0 * 2.0)
rho_use = g_('RHONORM', rho)                     # конвенция §45 — НОМИНАЛЬНАЯ ρ (в ней механизм проверен B_пары/B_μ=0.98);
# измеренная плотность кристалла ≈4.775 (не 1.0) — RHONORM для исследования; с ней поле слабеет и уровень исчезает (§684)
lc = links(X, rho_use); gch, nuc = nucleus(X, r_n)
U = field_links(X, rho_use, gch, alpha, links_csr=lc)
if mode == 'const': U = np.full(n, 0.3)
if mode == 'free': U = np.zeros(n)
print('мир цилиндр ρ_ном=%g H=%g Rc=%g: %d событий, ядро %d; ρ_измеренная=%.3f (нормировка %.3f); U·r[2,3]=%.3f (α=%.2f); интервал %s   %.0f с'
      % (rho, HC, RC, n, nuc.sum(), rho_norm, rho_use, float(np.mean((U * r)[(r > 2) & (r < 3) & (t > 4)])) if mode == 'coulomb' else 0.0,
         alpha, 'СЧЁТОМ τ̂ (чистый порядок)' if tmode == 'count' else 'точный TAU (сверка)', time.time() - T0), flush=True)
res = AP.binding(X, C, m, rho_use, U, alpha, mode=tmode, Rmax=min(5.0, RC), dtb=g_('DTB', 0.5))
print('   ω_free=%.4f (γ=%.3f), ω_coupled=%.4f (γ=%.3f) → **B=%.4f**   %.0f с'
      % (res['w_free'], res['g_free'], res['w_coup'], res['g_coup'], res['B'], time.time() - T0), flush=True)
if mode == 'coulomb':
    A = res['A_eff']; Bs = res['B']
    print('   A_eff=%.4f; Шрёдингер −mA²/2=%+.4f; B/A²=%.4f (m/2=%.4f, отношение %.3f)'
          % (A, -m * A ** 2 / 2, Bs / A ** 2, m / 2, (Bs / A ** 2) / (m / 2)), flush=True)
    from goldlab.physics.reference import grid_levels, grid_xyz
    # эталон Солпитера с ТЕМ ЖЕ полем из порядка (радиальный профиль U(r), без сингулярности голого −A/r при r=0)
    rb = np.linspace(0.2, RC, 80); Ub = np.full(len(rb), np.nan)
    for i, q in enumerate(rb):
        s = np.abs(r - q) < 0.25
        if s.sum() > 3: Ub[i] = np.median(U[s])
    okb = np.isfinite(Ub); Ur = lambda qq: np.interp(qq, rb[okb], Ub[okb])
    Lb = 2 * RC + 6; Gx = grid_xyz(Lb=Lb, Ng=48); rg = np.linalg.norm(Gx, axis=-1)
    Ug = Ur(rg) + np.where(rg > RC - 0.5, 5.0, 0.0)
    eg, _ = grid_levels(lambda P2: np.sqrt(P2 + m * m), Ug, Lb=Lb, Ng=48, k=3)
    print('   эталон Солпитер √(p²+m²)+U_порядка (стенка Rc): 1s E−m=%+.4f, 2s %+.4f; B/|1s|=%.3f   %.0f с'
          % (eg[0] - m, eg[1] - m, Bs / abs(eg[0] - m), time.time() - T0), flush=True)
print('атом на пропагаторе 3+1 (единый прибор atomprop): готово', flush=True)
