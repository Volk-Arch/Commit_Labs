"""Непрерывный эталон «гелия» тем же смыслом, что на кристалле: КГ-электрон m = 1/τ² в поле ядра −Zα/√(r² + a²) (Zα = 0.6, a = 0.5), отталкивание
α_e = 0.3 (Z = 2). Первый порядок J = ⟨U_облака⟩, Хартри (самосогласование), энергия пары 2ε − J_H; отношение (сдвиг Хартри)/J.
Плотность заряда КГ ∝ (E − V)|ψ|² (и вариант |ψ|²). Радиальное уравнение u'' = (m² − (E − V)²)u, уровень — пристрелкой."""
import numpy as np, math, os
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.optimize import brentq
TAU = (1 + 5 ** 0.5) / 2; m = 1 / TAU ** 2; Za = float(os.environ.get('ZA', '0.6')); a = 0.5; ae = float(os.environ.get('AEC', '0.3'))
rg = np.linspace(1e-4, 80, 16001)
from scipy.linalg import eigh_tridiagonal
h = rg[1] - rg[0]
def solve(V, E0):
    """КГ: −u'' + (m² + 2EV − V²)u = E²u; E внутри потенциала — итерацией до самосогласования (конечные разности, трёхдиагональная)."""
    E = E0
    for _ in range(60):
        d = 2 / h ** 2 + m * m + 2 * E * V - V * V; e = -np.ones(len(rg) - 1) / h ** 2
        w, v = eigh_tridiagonal(d, e, select='i', select_range=(0, 0)); En = math.sqrt(max(w[0], 0))
        if abs(En - E) < 1e-12: E = En; break
        E = En
    return E, v[:, 0]
def cloud_U(dens):   # dens(r) ∝ 4πr²ρ, нормировка ∫ = 1; U(r) = α_e[Q(<r)/r + ∫_r ρ/r']
    d = dens / np.trapezoid(dens, rg); Q = cumulative_trapezoid(d, rg, initial=0); out = cumulative_trapezoid((d / rg)[::-1], rg[::-1], initial=0)[::-1] * -1
    return ae * (Q / rg + out)
Vn = -Za / np.sqrt(rg ** 2 + a * a)
E0, u0 = solve(Vn, 0.31)
for kind in ('КГ (E − V)|ψ|²', '|ψ|²'):
    dens = u0 ** 2 * ((E0 - Vn) if kind[0] == 'К' else 1.0); UH = cloud_U(dens); J1 = np.trapezoid(dens * UH, rg) / np.trapezoid(dens, rg)
    UHx = UH.copy(); E = E0
    for it in range(40):
        E, u = solve(Vn + UHx, E)
        dn = u ** 2 * ((E - Vn - UHx) if kind[0] == 'К' else 1.0); UHn = cloud_U(dn)
        if np.max(np.abs(UHn - UHx)) < 1e-7: UHx = UHn; break
        UHx = 0.5 * UHx + 0.5 * UHn
    JH = np.trapezoid(dn * UHx, rg) / np.trapezoid(dn, rg); Ep = 2 * E - JH
    print('%s: E0 = %.5f, J1 = %.5f; Хартри ε = %.5f, J_H = %.5f, пара 2ε − J_H = %.5f, сдвиг %.5f, сдвиг/J1 = %.4f' % (kind, E0, J1, E, JH, Ep, Ep - 2 * E0, (Ep - 2 * E0) / J1), flush=True)
