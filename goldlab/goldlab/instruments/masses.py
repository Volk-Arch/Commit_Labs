"""МАССЫ С КРИСТАЛЛА — одна цепочка от правила мира до масс частиц (вместо сценариев fam3_31, masses11_31, rules_31, unit_species_31, pairing_31, world_whole_31;
журнал track31-doc §337–§356, §391–§414, §458–§478).
  1. Тонкие метки и поколения — instruments.thin_families (из world.iterate, world.threads): 5917 → 245 → 13 → 1.
  2. Места поворота C(k) — встречи с поперечными нитями, глубокими в плоскости движения: C(k) = Σ_{метки подмира k} P₁(r_k², R² − |y′|²).
  3. Единица — instruments.unit: ā₄/ℓ_P = π√2 — счёт поворотов (§553); зерно k₂/a_c = 2/(√π·a_c) — слои времени (§592); молекулы горизонта не входят.
  4. Показатель поворота n = 20·(1 + a) + 10·F + (4 − 2a)·f (§478): две копии на ступень поколения, одна на плоскость различия (F из алгебры — instruments.spinor10),
     заполнение; у первого поколения (a = 2, F = 4) n = 100.
  5. Выборы канона (названы, §355): П4 — зеркало верха m_u(k) = τ^(24−20k)·m_d,10(2−k); П5 — три обода (часть 15, клебш −1/2 у низа, +3/2 у лептона);
     П6 — нейтрино-качели, дираковская = верх, M_R(k) = 2·M_зерна·τ⁻²⁰·τ⁻²⁰ᵏ; П7′ — массы читаются на ступень ниже зерна.
  6. Лептонный сектор (§382, §484, §550): вдоль цепочки тонкая метка постоянна (§395), поворот массы переворачивает три цветовых бита — лептон в паре {000, 111},
     кварк в паре {100, 011}; мест у пары лептона в 2/τ раз больше ⇒ заряженные лептоны и M_R × λ_L = τ³ − 3 = 2/τ (instruments.unit.lambda_L).
  7. Сверка — бегущие юкавы СМ (physics.sm_running, опыт). Геометрию связей с бегом сравниваем на самосогласованном шаге КК, ρ* = 0.24 не двигаем.
Для симулятора: spectrum() — двенадцать масс (заряженные в ГэВ, нейтрино в эВ); gaps_for(сорта) — щели на сетке с теми же отношениями (тяжёлому — разрешимая щель)."""
import math, os
import numpy as np
from scipy.optimize import minimize_scalar
from goldlab.instruments.thin_families import tau, lt, R2, Nt, t2, Nk, rk, Li, cmat, Ftex
from goldlab.instruments.spinor10 import F_of_form
from goldlab.physics.sm_running import lg, T, err, Y, Yx, vMZ, mMZ, V_EW

# ---------- 2. места поворота ----------
P1 = lambda a, r2: (lambda u: 2 * u - u * u)(np.clip(a / r2, 0, 1))                  # доля 4-шара радиуса² r2 с плоскостью в круге радиуса² a
P4 = lambda a, r2: np.clip(a / r2, 0, 1) ** 2                                        # то же для 4-шара радиуса² a
def Cof(R2x=R2, fun=P1): return np.array([(Nt * (t2 < rk(k, R2x)) * fun(rk(k, R2x), R2x - t2)).sum() for k in range(3)])
C = Cof()                                                                           # третье, второе, первое поколение
Fd, Fl = Ftex(-.5), Ftex(1.5)                                                       # три обода: низ (клебш −1/2), лептон (+3/2)

# ---------- 3. единица и зерно (instruments.unit) ----------
from goldlab.instruments.unit import unit, grain, LAMBDA_L
MG = float(os.environ['MG']) if 'MG' in os.environ else grain(); lgMG = math.log10(MG); v = V_EW   # EW vev — единый источник sm_running.V_EW (A9, не дубль)
LREAD = lgMG - 20 * math.log10(tau)                                                 # П7′: ступень ниже зерна

# ---------- 4. показатель поворота ----------
def ladder(F, f, a):
    """n = 20(1 + a) + 10F + (4 − 2a)f: a = 0, 1, 2 — третье, второе, первое поколение; F — плоскости различия; f — заполненные слоты пары (§478)."""
    return 20 * (1 + a) + 10 * F + (4 - 2 * a) * f
F_DIRAC = F_of_form(1)                                                              # [4]
N_FIRST = ladder(F_DIRAC[0], 6, 2)                                                  # 100

# ---------- 5. автомат канона ----------
names = 'u c t d s b e μ τ'.split()
def model():
    """массы на зерне (ГэВ), поколения (третье, второе, первое): верх, низ, лептон и низ части 10.
    Верх — направление итератора (§434): читается с другого конца лестницы, u = τ^(24−20k)·d10[2−k] (не выбор зеркала).
    Обода — знаки (−1)^(k+1) из шага итератора iΓ₇ (§420, Ftex по умолчанию), не выбор; прежние варианты RIMS — журнал §606."""
    m1 = MG * tau ** -N_FIRST; d10 = m1 * C / C[2]
    fd, fl = Ftex(-.5), Ftex(1.5)
    k = np.arange(3); u = tau ** (24 - 20 * k) * d10[2 - k]
    return u, d10 * fd, d10 * fl, d10
def compare(lm, u, d, e):
    """модель/опыт по девяти массам при масштабе 10^lm: (отношения, среднее, разброс, худшее)."""
    pred = np.concatenate([u[::-1], d[::-1], e[::-1]]); expm = Yx(lm) * v / np.sqrt(2); r = pred / expm; l = np.log(r)
    return r, np.exp(l.mean()), np.exp(l.std()), np.exp(np.abs(l).max())
def neutrinos(u, lread=LREAD, lam=1.0):
    """качели: m₃, m₂, m₁ (эВ), Δm²₃₁, Δm²₂₁; lam — множитель лептонного сектора у M_R.
    0.752 — бег оператора Вайнберга κ(M_Z)/κ(M_R) (одна петля СМ, λ из m_h = 125.25), §324; стандартный RG-множитель, не подгонка."""
    MR = 2 * MG * tau ** -20 * lam; Mk = MR * tau ** (-20 * np.arange(3)); lMR = np.log10(MR)
    mD = u * (Yx(lMR)[[2, 1, 0]] / Yx(lread)[[2, 1, 0]]); m = mD ** 2 / Mk * 1e9 * 0.752; m3, m2, m1 = m   # 0.752 = бег Вайнберга §324
    return m3, m2, m1, m3 ** 2 - m1 ** 2, m2 ** 2 - m1 ** 2
def spectrum(lread=LREAD, lepton_orbit=True):
    """двенадцать масс канона (ГэВ при масштабе чтения 10^lread; нейтрино — эВ) и сверка с опытом. lepton_orbit — зерно своей орбиты у лептонного сектора (× λ_L у e, μ, τ и M_R)."""
    lam = LAMBDA_L if lepton_orbit else 1.0
    u, d, e, _ = model(); e = e * lam; r, mean, spr, worst = compare(lread, u, d, e); m3, m2, m1, D31, D21 = neutrinos(u, lread, lam)
    out = {nm: float(x) for nm, x in zip(names, np.concatenate([u[::-1], d[::-1], e[::-1]]))}
    out.update({'ν1': m1, 'ν2': m2, 'ν3': m3})
    return dict(masses=out, ratio={nm: float(x) for nm, x in zip(names, r)}, mean=mean, spread=spr, worst=worst, dm31=D31, dm21=D21, grain=MG, lread=lread)

# ---------- для симулятора ----------
def dark_mass():
    """Масса тёмного скаляра D (ГэВ) — вывод, не вход (§616). Нет плоскостей ⇒ F = 0, нет слотов ⇒ f = 0,
    нет тонкой метки ⇒ ступеней поколения нет ⇒ a = 0; остаётся основание лестницы n = 20 — ДВЕ КОПИИ спаривания.
    Копия — глубокое событие |s| < r/τ (доля τ⁻¹⁰, всегда пуста, §477): условие на тень СОБЫТИЯ, а не на индекс
    частицы, поэтому отсутствие индекса снимает 10F и заполнение, но не основание пары. D вещественный (сам себе
    античастица), член ½m²φ² — поля одинаковые, два назначения ролей ⇒ множитель 2 (§330, как у ν^cν^c).
    Итого m_D = 2·MG·τ⁻²⁰ = M_R/λ_L — та же ступень, что майорановская масса правого нейтрино.
    Прежнее «нет условия глубины ⇒ поворот всюду ⇒ MG» снято: MG вне диапазона лестницы (n ≥ 20) в τ²⁰ раз.
    Не бежит, спектр монохромный (один уровень a = 0)."""
    return 2 * MG * tau ** -20


def gaps_for(species, top=0.3):
    """Щели на сетке с отношениями масс канона. D допустим только в отдельной сцене:
    на смешанной сетке M_D/m_t ≈ 1.01·10¹² делает массы СМ неразрешимыми."""
    if 'D' in species and set(species) != {'D'}:
        raise ValueError('сорт D считается только на отдельной сетке: M_D/m_t ≈ 1.01·10¹², массы СМ не разрешатся')
    m = dict(spectrum()['masses'], D=dark_mass()); mx = max(m[s] for s in species)
    return {s: top * m[s] / mx for s in species}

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

def use_in_world():
    """Заполнить world.particle массами кристалла; если они уже заданы, не подменять их молча.
    spectrum() смешивает единицы (заряженные — ГэВ, ν — эВ), здесь все переведены в ГэВ.
    Ключи ν1, ν2, ν3 — собственные состояния массы; D — отдельный сорт без битов, масса MG."""
    from goldlab.world import particle
    if not particle.MASSES:
        m = spectrum()['masses']
        particle.set_masses({**{k: float(v) * (1e-9 if k.startswith('ν') else 1.0) for k, v in m.items()}, 'D': dark_mass()}, source='кристалл')
    print('массы мира: %s; внутренние единицы — ГэВ' % (particle.MASSES_SOURCE or 'заданные внешне'), flush=True)
    return particle.MASSES
