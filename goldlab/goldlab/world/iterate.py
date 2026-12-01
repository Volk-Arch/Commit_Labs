"""ИТЕРАТОР И ОКНО — выведено из правила мира без входа (журнал track31-doc §408–413).

Умножение на τ переводит решётку Z[τ]ⁿ в себя: мир растягивается в τ, тень сжимается в τ (τ′ = −1/τ). Порядок «раньше» сохраняет только общий шаг по всем осям сразу
(растяжение одной плоскости его ломает). Вес шага для оператора переноса — 1/|det| = τ⁻ⁿ на событие, точно.
Толстые оси: окно только в тени — система замкнута. Тонкие: окно и в мире, и в тени — система открыта, метки «вытекают»; переживших k шагов назад — поколение k.
Тонкий мир — самодуальный куб |y|, |y′| ≤ r по каждой оси и шар тени |y′|² < r² (r — радиус окна 10D при плотности ρ)."""
import math
import numpy as np
from goldlab.world.core import TAU, RHO_STAR, numbers, r_for_density

def r_window(rho, d=10):
    """радиус шара окна тени, дающий ρ событий на единицу d-объёма — единая формула core.r_for_density (по умолчанию полный мир d=10)."""
    return r_for_density(rho, d)

def thin_enumerate(rax, rb=None, k=6, sort=True):
    """общее перечисление тонких меток: алфавит c,c′ = Z[τ] в кубе |·| ≤ rax, индексы I в шаре тени |y′|² < rb² (rb=rax по умолчанию).
    sort=True — алфавит сортируется по c (канонический порядок thin_families для типов/семейств); sort=False — порядок np.indices (thin_labels).
    Единое правило окна тонкого мира; thin_labels / thin_families / thin_set / thin_set_r делегируют сюда (прежние локальные копии удалены)."""
    rb = rax if rb is None else rb
    c, cp = numbers(-rax, rax, -rax, rax)
    if sort: o = np.argsort(c); c, cp = c[o], cp[o]
    m = len(c); I = np.indices((m,) * k).reshape(k, -1).T; I = I[(cp[I] ** 2).sum(1) < rb * rb]
    return c, cp, I

def thin_labels(rho=RHO_STAR, k=6):
    """тонкие метки: (мир Yw, тень Yp) — все y ∈ Z[τ]^k с |y_a| ≤ r, |y′_a| ≤ r и |y′|² < r² (по умолчанию точная ρ* = τ⁻³)."""
    r = r_window(rho); c, cp, I = thin_enumerate(r, r, k, sort=False)
    return c[I], cp[I], r

def depth_backward(S2, r, kmax=8):
    """глубина назад: сколько шагов ×τ тень переживает в окне (|тень|² < r²·τ^{−2k}). S2 — квадрат нормы тени. Единая ветка для depth/store.depth/mir.depth."""
    a = np.zeros(len(S2), int)
    for k in range(1, kmax + 1): a += S2 < r * r * TAU ** (-2 * k)
    return a

def depth(Yw, Yp, r, kmax=8):
    """глубина назад a (тень в шаре r/τᵃ) и вперёд b (мир в кубе r/τᵇ) — сколько шагов итератора метка переживает в каждую сторону."""
    a = depth_backward((Yp ** 2).sum(1), r, kmax); ym = np.abs(Yw).max(1)
    b = np.zeros(len(Yw), int)
    for k in range(1, kmax + 1): b += ym <= r * TAU ** (-k) + 1e-9
    return a, b

def generations(Yw, Yp, r):
    """числа меток, переживших k = 0, 1, 2, … шагов назад (поколения — пока больше одной метки)."""
    a, _ = depth(Yw, Yp, r); out = []
    for k in range(10):
        n = int((a >= k).sum()); out.append(n)
        if n <= 1: break
    return out

def stretch(Yw, Yp, k=1):
    """k шагов итератора: мир × τᵏ, тень × τ′ᵏ."""
    return Yw * TAU ** k, Yp * (-1 / TAU) ** k

def step_weight(n_axes=10):
    """вес одного шага итератора на событие в операторе переноса: 1/|det| = τ^(−n)."""
    return TAU ** (-n_axes)

def n_generations(r):
    """число поколений по радиусу окна (§427): 2n + 1 при τⁿ ≤ r < τⁿ⁺¹ — окно двустороннее, растяжение окна в τ добавляет по уровню с каждой стороны."""
    return 2 * int(math.floor(math.log(r) / math.log(TAU) + 1e-12)) + 1
