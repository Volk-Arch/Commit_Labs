"""Λ из счёта границы прошлого, а не из дрожи (журнал track31-doc §497, §499). Унимодулярно ΔV·ΔΛ ≳ 4πℓ_P² (как в alpha-doc); незнание 4-объёма прошлого в событиях ΔN берём
не пуассоновым √(νN), а детерминированным счётом границы — числом молекул горизонта (тот же счёт, что дал единицу, §468: n = 0.1219 на ā²) через сферу наибольшей площади на прошлом
световом конусе наблюдателя (единственная невырожденная «кромка» прошлого конуса — сфера, от которой по Буссо идёт светолист прошлого). Тогда
    Λ = 4πℓ_P² / (ā⁴·ΔN),  ΔN = n·A_max/ā²   ⇒   Λ·A_max = 4π / ((ā/ℓ_P)²·n)  — число кристалла без свободы.
  1. Мир ΛCDM (Planck 2018) — Λ·A_max у данных и у кристалла; α = Λ√V/(8π) (формула frozen-doc) и κ = ΔN/√N.
  2. Самосогласованно: физическая плотность вещества и излучения закреплена (ω_m = 0.1430, как в frozen-doc — по реликту), Λ решаем из Λ = 4π/((ā/ℓ_P)² n A_max(Λ)).
  3. Для сравнения — плоские оценки, которые к данным прямо не относятся: сфера радиуса T у основания конуса и кромка ромба (радиус T/2)."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from goldlab.instruments.unit import unit, N_MOL

C, MPC, LP, GYR = 2.998e8, 3.0857e22, 1.616e-35, 3.156e16
A_L = unit()['a']; N = N_MOL; K = 4 * math.pi / (A_L ** 2 * N)
Z = np.concatenate([np.linspace(0, 10, 20001)[:-1], np.logspace(1, 8, 20000)])

def cosmo(H0, Om, Or):
    """(A_max, z при A_max, √V прошлого конуса, возраст) — ΛCDM, плоский."""
    OL = 1 - Om - Or; Hs = H0 * 1e3 / MPC; E = np.sqrt(Om * (1 + Z) ** 3 + Or * (1 + Z) ** 4 + OL)
    chi = cumulative_trapezoid(1 / E, Z, initial=0) * C / Hs; DA = chi / (1 + Z); i = int(np.argmax(DA))
    V = np.trapezoid((4 * math.pi / 3) * chi ** 3 / (1 + Z) ** 3 / ((1 + Z) * E * Hs) * C, Z)
    t0 = np.trapezoid(1 / ((1 + Z) * E), Z) / Hs
    return 4 * math.pi * DA[i] ** 2, Z[i], math.sqrt(V), t0, 3 * OL * (Hs / C) ** 2

print('Единица ā = %.3f ℓ_P, молекул n = %.4f на ā² ⇒ Λ·A_max = 4π/((ā/ℓ_P)² n) = %.3f' % (A_L, N, K))
H0, Om = 67.4, 0.315; Or = 4.18e-5 / (H0 / 100) ** 2
A, zm, sV, t0, L = cosmo(H0, Om, Or)
print('\n1. ΛCDM (H0 %.1f, Ω_m %.3f): сфера наибольшей площади на прошлом конусе — z = %.3f, D_A = %.3f Гпк' % (H0, Om, zm, math.sqrt(A / 4 / math.pi) / MPC / 1e3))
print('   данные: Λℓ_P² = %.3e, Λ·A_max = %.3f;  кристалл: Λ·A_max = %.3f ⇒ Λ/Λ_данные = %.3f' % (L * LP ** 2, L * A, K, K / (L * A)))
print('   по формуле frozen-doc Λ = 8πα/√V: α данных (ξ = 1) = %.4f, α кристалла = %.4f (окно данных 0.02–0.04);  κ = ΔN/√N = n·A/√V = %.3f' % (L * sV / (8 * math.pi), K / A * sV / (8 * math.pi), N * A / sV))
wm, h = Om * (H0 / 100) ** 2, H0 / 100
def resid(lnL):
    Lm = math.exp(lnL); H100 = 100e3 / MPC; Hs2 = H100 ** 2 * (wm + Or * h * h) + Lm * C * C / 3; Hh = math.sqrt(Hs2) / H100
    A_, *_ = cosmo(100 * Hh, wm / Hh ** 2, Or * h * h / Hh ** 2); return math.log(K / A_) - lnL
lnL = brentq(resid, math.log(L) - 3, math.log(L) + 3); Ls = math.exp(lnL); H100 = 100e3 / MPC
Hh = math.sqrt(H100 ** 2 * (wm + Or * h * h) + Ls * C * C / 3) / H100; A2, zm2, sV2, t2, _ = cosmo(100 * Hh, wm / Hh ** 2, Or * h * h / Hh ** 2)
print('\n2. Самосогласованно (ω_m = %.4f закреплено): Λ/Λ_данные = %.3f, H0 = %.1f, Ω_Λ = %.3f, возраст %.2f млрд лет' % (wm, Ls / L, 100 * Hh, 1 - wm / Hh ** 2 - Or * h * h / Hh ** 2, t2 / GYR))
T = C * t0
for name, area, vol in (('сфера радиуса T у основания конуса', 4 * math.pi * T ** 2, math.pi / 3 * T ** 4), ('кромка ромба (радиус T/2)', math.pi * T ** 2, math.pi / 24 * T ** 4)):
    print('3. плоско, %-34s: κ = %.3f, α = %.4f, Λ·T² = %.3f (данные Λ·T² = %.3f)' % (name, N * area / math.sqrt(vol), 0.5 / A_L ** 2 / (N * area / math.sqrt(vol)), K * T * T / area, L * T * T))
