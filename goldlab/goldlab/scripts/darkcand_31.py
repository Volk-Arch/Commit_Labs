"""КАНДИДАТ В ТЁМНУЮ МАТЕРИЮ «ЕСТЬ ФАЗА, НЕТ ЗАРЯДА» (журнал track31-doc §554, §560): состояния события, синглетные по СМ, но не по полной группе тени.
(1) Перечень в спиноре тени 16 (instruments.spinor10; в его записи бит 1 — пусто): цвет — три плоскости (0 или 3 заполненных), слабые — две (0 или 2), гиперзаряд Y = −n_c/3 + n_w/2.
(2) Связь с лептоном дираковской формой ψᵀCΓ_aψ (10, F = 4): если есть — распад N → L H разрешён.
(3) Массы ν^c на лестнице (П6: M_R(k) = 2·M_зерна·τ⁻²⁰·λ_L·τ⁻²⁰ᵏ, дираковская = верх) и ширина Γ = y_D²·M/(8π).
Запуск: python darkcand_31.py."""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from goldlab.instruments import spinor10 as S

def singlets():
    out = []
    for i in S.S16:
        n = [1 - x for x in S.bits[i]]; c, w = sum(n[:3]), sum(n[3:])
        if c in (0, 3) and w in (0, 2) and abs(-c / 3 + w / 2) < 1e-12: out.append(i)
    return out

def yukawa(i0):
    """наибольший элемент дираковской формы между состоянием i0 и дублетом L (цвета пусты, одна слабая плоскость заполнена)."""
    L = [k for k in S.S16 if sum(1 - x for x in S.bits[k][:3]) == 3 and sum(1 - x for x in S.bits[k][3:]) == 1]
    return max(abs((S.C @ S.G[a])[i0, k]) for a in range(10) for k in L)

def lifetimes():
    from goldlab.instruments import masses as Mm
    from goldlab.instruments.unit import LAMBDA_L
    MR = 2 * Mm.MG * Mm.tau ** -20 * LAMBDA_L; Mk = MR * Mm.tau ** (-20 * np.arange(3)); u = Mm.model()[0]; y = math.sqrt(2) * u / Mm.v   # v=V_EW — единый источник (A9)
    G = y ** 2 * Mk / (8 * math.pi); return Mk, y, 6.582e-25 / G

if __name__ == '__main__':
    s = singlets(); print('синглеты СМ в 16:', [S.bits[i] for i in s], '— ν^c (пустые биты)')
    print('дираковская связь ν^c — L:', yukawa(s[0]))
    Mk, y, t = lifetimes()
    for k, g in enumerate(('третье', 'второе', 'первое')): print('N(%s): M = %.3g ГэВ, y_D = %.2g, время жизни %.2g с' % (g, Mk[k], y[k], t[k]))
