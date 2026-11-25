"""Тёмный сектор D — космологические отношения.
Масса сорта ВЫВЕДЕНА (instruments.masses.dark_mass: основание пары 2·MG·τ⁻²⁰, §477+§330, §616);
число частиц — начальные данные, не выводится. Связь m_D = M_R/λ_L — та же ступень, что правое нейтрино.
"""
import math
import numpy as np
from goldlab.instruments.masses import dark_mass
from goldlab.instruments.unit import X_UNIT
from goldlab.physics.sm_running import MP

OMEGA_C_OVER_B = 5.36                         # наблюдаемое Ω_c/Ω_b
BARYON_MASS = 0.938                           # ГэВ, масштаб бариона
N_D_OVER_N_B = OMEGA_C_OVER_B * BARYON_MASS / dark_mass()
N_B_CM3 = 2.506e-7                            # барионов на см³ сегодня, наблюдение
N_D_CM3 = N_D_OVER_N_B * N_B_CM3
MEAN_SPACING_KM = (1.0 / N_D_CM3) ** (1.0 / 3.0) / 1e5


def coulomb_atom():
    """Точный гравитационный атом D: μ = M_D/2, U = −α_G/r, α_G = (M_D/M_P)².
    Возвращает E₁, боровский радиус и предел диссоциации двух независимых атомов."""
    M = dark_mass(); alpha = (M / MP) ** 2; mu = M / 2
    a0 = 1 / (mu * alpha); E1 = mu * alpha ** 2 / 2
    return dict(alpha=alpha, mu=mu, a0=a0, a0_planck=a0 * MP,
                a0_steps=a0 * MP / X_UNIT, binding=E1,
                fraction=E1 / (2 * M), dissociation=-2 * E1, residual=0.0)


def radial_orbitals(n=400):
    """Точные радиальные орбитали 1s и 2s атома D; x — r/a₀, y — |R_nl|²·a₀³."""
    A = coulomb_atom(); x = np.linspace(0.0, 25.0, n); a = A['a0']
    R10 = 2 * a ** -1.5 * np.exp(-x)
    R20 = (2 - x) * np.exp(-x / 2) / (2 * math.sqrt(2) * a ** 1.5)
    return x, R10 ** 2 * a ** 3, R20 ** 2 * a ** 3
