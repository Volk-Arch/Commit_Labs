"""Перенос тонкой структуры Дирака (dirac31/levels31 Дирак-часть) на кристалл — блок G (§652).
Кристалл-версия: скалярный атом на срезе из порядка (slice_build, моды «общее будущее», расстояние σ̂, юкава-ядро) + спин-орбитальная
поправка H_SO = (1/2m²)(1/r)(dU/dr) L·S (ведущий член тонкой структуры; ⟨L·S⟩ = +½ для j=3/2, −1 для j=1/2). Расщепление 2p3/2−2p1/2
из кристалла против точного Дирака (dirac_ref, кулон). Юкава-поле экранирует (Λ конечно) — меньше кулона; кулон-предел Λ→∞ — ближе.
Спинорная структура (нити, Γ) — world/threads.order_op; полный Дирак на срезе тяжёл (15940×15940), здесь ведущий спин-орбитальный член.
Запуск: python dirac_crystal31.py [RHO=1] [AL=0.8] [LAMG=0.75]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.slice import slice_build
from goldlab.physics.lattice_qm import dirac_ref
T0 = time.time()
rho = float(os.environ.get('RHO', '1')); h = 12; R = 9; T = 3; m = 1.0
alpha = float(os.environ.get('AL', '0.8')); lamg = float(os.environ.get('LAMG', '0.75'))
g = rho ** -0.25; lam = lamg / g; Rw = R - 1.0; WW = 5.0
cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'levels_crystal31_rho%g.npz' % rho)
os.makedirs(os.path.dirname(cache), exist_ok=True)
S = slice_build(rho, h, R, T, cache=cache if os.path.exists(cache) else None)
V = S['V']; kk = S['kk']; inb = kk <= S['Kres']; V = V[:, inb]; kk = kk[inb]
Dord = S['Dord']; ic = S['ic']; rhA = S['rhA']
sig = Dord[:, ic]; far = ~np.isfinite(sig); sig = np.where(far, np.nanmax(np.where(far, np.nan, sig)), sig)
wall = np.where(rhA > Rw, WW, 0.0); E = np.sqrt(kk ** 2 + m * m)
U = -alpha * (1 - np.exp(-lam * sig)) / np.maximum(sig, 1e-9); U[sig < 1e-9] = -alpha * lam
Hb = V.T @ (np.diag(U + wall) @ V) + np.diag(E); ev, EVb = np.linalg.eigh(Hb)
nb = int((ev < m).sum()); Orb = V @ EVb[:, :nb]
print('Дирак тонкая структура на кристалле ρ=%g (α=%g, Λ=%.2f): скаляр 1s %.4f, 2p %s   %.0f с' % (rho, alpha, lam, ev[0] - m, ' '.join('%.4f' % (v - m) for v in ev[1:4]), time.time() - T0), flush=True)
if nb >= 4:
    p2 = Orb[:, 1:4]; dens = np.abs(p2) ** 2; dens /= dens.sum(0)
    dUdr = alpha * ((1 - np.exp(-lam * sig)) / np.maximum(sig, 1e-9) ** 2 - lam * np.exp(-lam * sig) / np.maximum(sig, 1e-9))
    so = dUdr / np.maximum(sig, 1e-9)
    so_exp = float(np.mean([np.sum(dens[:, i] * so) for i in range(3)]))
    split_y = (so_exp / (2 * m * m)) * 1.5
    so_c = alpha / np.maximum(sig, 1e-9) ** 3
    so_exp_c = float(np.mean([np.sum(dens[:, i] * so_c) for i in range(3)]))
    split_c = (so_exp_c / (2 * m * m)) * 1.5
    e12 = dirac_ref(2, 0.5, m, alpha) - m; e32 = dirac_ref(2, 1.5, m, alpha) - m; split_d = e32 - e12
    print('   ⟨(1/r)dU/dr⟩_2p юкава %.5f → расщепление 2p3/2−2p1/2 = %.5f' % (so_exp, split_y), flush=True)
    print('   кулон-предел Λ→∞: ⟨α/r³⟩_2p %.5f → расщепление = %.5f' % (so_exp_c, split_c), flush=True)
    print('   Дирак-эталон (кулон κ=%g): 2p1/2 %.5f, 2p3/2 %.5f, расщепление = %.5f' % (alpha, e12, e32, split_d), flush=True)
    print('расщепление кристалл/Дирак: юкава %.3f, кулон-предел %.3f' % (split_y / split_d, split_c / split_d), flush=True)
print('перенос тонкой структуры: готово', flush=True)