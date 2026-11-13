"""МАССЫ С КРИСТАЛЛА — одна цепочка от правила мира до масс частиц (вместо сценариев fam3_31, masses11_31, rules_31, unit_species_31, pairing_31, world_whole_31;
журнал track31-doc §337–§356, §391–§414, §458–§478).
  1. Тонкие метки и поколения — instruments.thin_families (из world.iterate, world.threads): 5917 → 245 → 13 → 1.
  2. Места поворота C(k) — встречи с поперечными нитями, глубокими в плоскости движения: C(k) = Σ_{метки подмира k} P₁(r_k², R² − |y′|²).
  3. Единица — молекулы горизонта n = 0.1219 ± 0.0014 на ā² (§468), каждая метка — свой вид (§400): ā₄/ℓ_P, зерно M_P/(ā₄·3.38).
  4. Показатель поворота n = 20·(1 + a) + 10·F + (4 − 2a)·f (§478): две копии на ступень поколения, одна на плоскость различия (F из алгебры — instruments.spinor10),
     заполнение; у первого поколения (a = 2, F = 4) n = 100.
  5. Выборы канона (названы, §355): П4 — зеркало верха m_u(k) = τ^(24−20k)·m_d,10(2−k); П5 — три обода (часть 15, клебш −1/2 у низа, +3/2 у лептона);
     П6 — нейтрино-качели, дираковская = верх, M_R(k) = 2·M_зерна·τ⁻²⁰·τ⁻²⁰ᵏ; П7′ — массы читаются на ступень ниже зерна.
  7. Лептонный сектор (§382, §484): вдоль цепочки тонкая метка постоянна (§395), поэтому внутреннее состояние частицы меняют только поворот T и цвет SU(3) — орбиты 2 + 6 (§386);
     зерно, которое наводит своя орбита (чтение 2 §361, adcolor_31): бесцветные 8.445·10¹⁷, цветные 6.844·10¹⁷ ГэВ ⇒ заряженные лептоны и M_R × λ_L = 1.234.
  6. Сверка — бегущие юкавы СМ (physics.reference, опыт).
Для симулятора: spectrum() — двенадцать масс; gaps_for(сорта) — щели на сетке с теми же отношениями (тяжёлому — разрешимая щель)."""
import math, os
import numpy as np
from scipy.optimize import minimize_scalar
from goldlab.world.core import numbers
from goldlab.world.iterate import r_window
from goldlab.instruments.thin_families import tau, lt, R2, Nt, t2, Nk, rk, Li, cmat, Ftex
from goldlab.instruments.spinor10 import F_of_form
from goldlab.physics.reference import lg, T, err, Y, vMZ, mMZ

# ---------- 2. места поворота ----------
P1 = lambda a, r2: (lambda u: 2 * u - u * u)(np.clip(a / r2, 0, 1))                  # доля 4-шара радиуса² r2 с плоскостью в круге радиуса² a
P4 = lambda a, r2: np.clip(a / r2, 0, 1) ** 2                                        # то же для 4-шара радиуса² a
def Cof(R2x=R2, fun=P1): return np.array([(Nt * (t2 < rk(k, R2x)) * fun(rk(k, R2x), R2x - t2)).sum() for k in range(3)])
C = Cof()                                                                           # третье, второе, первое поколение
Fd, Fl = Ftex(-.5), Ftex(1.5)                                                       # три обода: низ (клебш −1/2), лептон (+3/2)

# ---------- 3. единица и зерно ----------
N_MOL, DN_MOL = 0.1219, 0.0014                                                      # молекулы горизонта на ā² (§468: 2800 миров)
def unit(rho=0.24, w=None, n4=N_MOL, dn4=DN_MOL):
    """ā₄/ℓ_P из молекул горизонта: (ā₄/ℓ_P)² = 4n·Σ√ρ_y/√(Σρ_y) по меткам y (§400)."""
    r = r_window(rho); w = 2 * r if w is None else w; c, cp = numbers(-w / 2, w / 2, -r, r); m = len(c)
    I = np.indices((m,) * 6).reshape(6, -1).T; Y2 = (cp[I] ** 2).sum(1); Rr = r * r - Y2[Y2 < r * r]; ry = (math.pi ** 2 / 2) * Rr ** 2 / 25
    S = np.sqrt(ry).sum() / np.sqrt(ry.sum()); x = math.sqrt(4 * n4 * S)
    return dict(r=r, alph=m, labels=len(Rr), neff=S * S, a=x, da=x * 0.5 * dn4 / n4, a4=ry.sum() ** -0.25)
def grain(rho=0.24): return 1.22e19 / (unit(rho)['a'] * 3.38)                       # ГэВ
MG = float(os.environ['MG']) if 'MG' in os.environ else grain(); lgMG = math.log10(MG); v = 246.22
LREAD = lgMG - 20 * math.log10(tau)                                                 # П7′: ступень ниже зерна

# ---------- 4. показатель поворота ----------
def ladder(F, f, a):
    """n = 20(1 + a) + 10F + (4 − 2a)f: a = 0, 1, 2 — третье, второе, первое поколение; F — плоскости различия; f — заполненные слоты пары (§478)."""
    return 20 * (1 + a) + 10 * F + (4 - 2 * a) * f
F_DIRAC = F_of_form(1)                                                              # [4]
N_FIRST = ladder(F_DIRAC[0], 6, 2)                                                  # 100

# ---------- 5. автомат канона ----------
RIMS = {'нет': (0, 0, 0), 'внешний': (-1, 0, 0), 'два': (0, 1, -1), 'три': (-1, 1, -1)}
names = 'u c t d s b e μ τ'.split()
def Yx(lm): return Y(lm) if lm <= 16 else np.exp(np.log(T[-1]) + (lm - 16) / 4 * np.log(T[-1] / T[-2]))
def model(up='зеркало', rims='три'):
    """массы на зерне (ГэВ), поколения (третье, второе, первое): верх, низ, лептон и низ части 10."""
    m1 = MG * tau ** -N_FIRST; d10 = m1 * C / C[2]
    if rims == 'нет': fd = fl = np.ones(3)
    else: fd, fl = Ftex(-.5, RIMS[rims]), Ftex(1.5, RIMS[rims])
    k = np.arange(3); u = tau ** (24 - 20 * k) * d10[2 - k] if up == 'зеркало' else tau ** 4 * d10
    return u, d10 * fd, d10 * fl, d10
def compare(lm, u, d, e):
    """модель/опыт по девяти массам при масштабе 10^lm: (отношения, среднее, разброс, худшее)."""
    pred = np.concatenate([u[::-1], d[::-1], e[::-1]]); expm = Yx(lm) * v / np.sqrt(2); r = pred / expm; l = np.log(r)
    return r, np.exp(l.mean()), np.exp(l.std()), np.exp(np.abs(l).max())
LAMBDA_L = 8.445 / 6.844                                                            # зерно бесцветной орбиты / цветной (adcolor_31, §361, §484)
def neutrinos(u, lread=LREAD, lam=1.0):
    """качели: m₃, m₂, m₁ (эВ), Δm²₃₁, Δm²₂₁; lam — множитель лептонного сектора у M_R."""
    MR = 2 * MG * tau ** -20 * lam; Mk = MR * tau ** (-20 * np.arange(3)); lMR = np.log10(MR)
    mD = u * (Yx(lMR)[[2, 1, 0]] / Yx(lread)[[2, 1, 0]]); m = mD ** 2 / Mk * 1e9 * 0.752; m3, m2, m1 = m
    return m3, m2, m1, m3 ** 2 - m1 ** 2, m2 ** 2 - m1 ** 2
def spectrum(lread=LREAD, lepton_orbit=True):
    """двенадцать масс канона (ГэВ при масштабе чтения 10^lread; нейтрино — эВ) и сверка с опытом. lepton_orbit — зерно своей орбиты у лептонного сектора (× λ_L у e, μ, τ и M_R)."""
    lam = LAMBDA_L if lepton_orbit else 1.0
    u, d, e, _ = model(); e = e * lam; r, mean, spr, worst = compare(lread, u, d, e); m3, m2, m1, D31, D21 = neutrinos(u, lread, lam)
    out = {nm: float(x) for nm, x in zip(names, np.concatenate([u[::-1], d[::-1], e[::-1]]))}
    out.update({'ν1': m1, 'ν2': m2, 'ν3': m3})
    return dict(masses=out, ratio={nm: float(x) for nm, x in zip(names, r)}, mean=mean, spread=spr, worst=worst, dm31=D31, dm21=D21, grain=MG, lread=lread)

# ---------- для симулятора ----------
def gaps_for(species, top=0.3):
    """щели на сетке с отношениями масс канона: самому тяжёлому из species — щель top, остальным — пропорционально (что меньше ~10⁻³·top, сетка не разрешит)."""
    m = spectrum()['masses']; mx = max(m[s] for s in species); return {s: top * m[s] / mx for s in species}

# ---------- сверка подгонкой (старые записи §338–§341: шкала κ и масштаб M_C подбираются) ----------
def six(lm, a, b, lad, flep=1.0):
    y = Y(lm); l = np.log(y[3:] / np.concatenate([(lad * a)[::-1], flep * (lad * b)[::-1]])); w = 1 / err[3:] ** 2; k0 = (w * l).sum() / w.sum(); r = l - k0
    return np.exp(k0), np.exp(r), (r * r * w).sum(), np.sqrt((r * r).mean())
def bestMC(a, b, lad): return minimize_scalar(lambda lm: six(lm, a, b, lad)[2], bounds=(2.5, 16), method='bounded').x
def nine(lm, up, flep=1.0, a=None, b=None, lad=None):
    a, b, lad = (Fd if a is None else a), (Fl if b is None else b), (C if lad is None else lad)
    l = np.log(Y(lm) / np.concatenate([up[::-1], (lad * a)[::-1], flep * (lad * b)[::-1]])); w = 1 / err ** 2; k0 = (w * l).sum() / w.sum(); r = l - k0
    return np.exp(k0), np.exp(r), (r * r * w).sum(), np.sqrt((r * r).mean())
k3 = np.array([2, 1, 0]); UP = (2 / 3) * 10.0 ** k3 * C
