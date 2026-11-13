"""§351: лестница вакуума точно — тем же счётом мест, что C(k) у низа (§338, §341). Зеркало верха (§349) держится на «ступень вакуума — ровно τ²⁰ на поколение, чистая степень».
Пара ν^cν^c: все пять плоскостей пусты у обоих состояний (§318: Z = 10, D = 20). Счёт как §341 (цвет — подмир целиком, метка общая, мера по меткам): у метки y толстые события — 4-шар
радиуса² ρ = R² − |y′|²; в нём (u₁, u₂) = (|x₁|², |x₂|²) по двум слабым плоскостям распределены равномерно на треугольнике u₁ + u₂ < ρ. Условия у состояния:
  одна слабая плоскость в круге r: P₁ = 2u − u² (u = r/ρ) — низ (§338); обе — бикруг P₂ = площадь{u₁ < r, u₂ < r, u₁ + u₂ < ρ}/(ρ²/2).
Варианты для пары (два состояния на одной метке): P₂·P₂ (обе встречи с условием на обеих слабых), P₂ (одна), P₁·P₁; плюс счёт меток без толстого условия. Ступени — в шагах τ.
(2) Множитель лептонов (§338, §342: 1.23–1.25 при M_PS, один на три поколения): текстура Шура даёт τ/b = 1.19 (без множителя); сравнение с τ/b бега Стандартной модели по масштабам —
это известное несхождение b и τ в СМ (бег b от сильного взаимодействия)?"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.masses import Nt, t2, rk, R2, tau
lt = lambda x: np.log(x) / np.log(tau)
def P1(r, rho): u = np.minimum(r / rho, 1.0); return 2 * u - u * u
def P2(r, rho):
    r = np.minimum(r, rho); a = np.where(2 * r <= rho, r * r, r * r - (2 * r - rho) ** 2 / 2); return a / (rho * rho / 2)
def C(fun, R2x=R2, K=4):
    return np.array([(Nt * (t2 < rk(k, R2x)) * fun(rk(k, R2x), R2x - t2)).sum() for k in range(K)])
cases = {'низ: P₁ (§338, C(k))': lambda r, rho: P1(r, rho), 'метки без толстого условия': lambda r, rho: np.ones_like(rho),
         'вакуум: P₂·P₂ (оба состояния, обе слабые)': lambda r, rho: P2(r, rho) ** 2, 'вакуум: P₂ (одно состояние)': lambda r, rho: P2(r, rho), 'P₁·P₁': lambda r, rho: P1(r, rho) ** 2}
print('глубины k = 0…3; числа мест и ступени в шагах τ (log_τ C(k)/C(k+1))')
for nm, fn in cases.items():
    c = C(fn); st = [lt(c[k] / c[k + 1]) for k in range(3)]
    print('  %-44s C = %s | ступени %s' % (nm, ', '.join('%.4g' % x for x in c), ', '.join('%.3f' % x for x in st)), flush=True)
for R2x in (3.0, 3.07, 3.146):
    c = C(cases['вакуум: P₂·P₂ (оба состояния, обе слабые)'], R2x); print('  вакуум P₂·P₂ при R² = %.3f: ступени %s' % (R2x, ', '.join('%.3f' % lt(c[k] / c[k + 1]) for k in range(3))))
p2 = cases['вакуум: P₂·P₂ (оба состояния, обе слабые)']; c = C(p2, 3.07)
print('ступень вакуума в точном счёте (R² = 3.07): %s против τ²⁰ закона зеркала; сплошной предел с общей меткой — не больше 6 + 2·4 = 14; ровно 20 — только если цвет у каждого состояния свой (6 + 4) × 2 и окно не насыщается'
      % ', '.join('%.2f' % lt(c[k] / c[k + 1]) for k in range(3)))
print('лестница вакуума: готово')
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'running_31.py'), encoding='utf-8').read(); g = {}; exec(src[:src.index('ref16 =')], g); m = g['masses']
Ft = 1.19
for lm in (8.42, 10, 12, 13.57, 16):
    x = m(10 ** lm); tb = x['τ'] / x['b']; print('(2) lg μ = %5.2f: τ/b в СМ %.3f ⇒ множитель лептонов = (τ/b)/1.19 = %.3f' % (lm, tb, tb / Ft))
print('множитель лептонов: готово')
