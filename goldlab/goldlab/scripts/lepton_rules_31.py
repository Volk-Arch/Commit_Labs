"""§356: перебор правил лептона в автомате масс (`instruments.masses`, §355). Сдвиг один на три поколения и на пару вакуума (§354, §355): лептоны и пара ν^cν^c — в 1.24 раза тяжелее, чем дают правила кварков.
Каждое правило — целиком, ничего не подбирается; смотрим девять масс и нейтрино сразу. Структурные правила (меняют счёт) и «простые числа» (для честности печатаются отдельно).
(а) лептон считает места иначе: бикруг (обе слабые плоскости), 4-шар, без толстого условия (только метки); (б) пара вакуума и лептон — уровень на полступени выше (τ^½);
(в) 2/τ (замечено расчётной сессией); (г) √(3/2) (клебш лептона, §342); (д) зерно лептона = зерно из α отдельно от G (вилка §205: 4.8 и 6.5·10¹⁷)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments import masses as R
from goldlab.instruments.masses import Nt, t2, rk, R2, P1, P4
from goldlab.instruments.thin_families import tau, Ftex
lgR = R.lgMG - 20 * np.log10(tau)
def P2(r, rho):
    rho = np.maximum(rho, 1e-12); r = np.minimum(r, rho); a = np.where(2 * r <= rho, r * r, r * r - (2 * r - rho) ** 2 / 2); return a / (rho * rho / 2)
def Cfun(fun): return np.array([(Nt * (t2 < rk(k)) * fun(rk(k), R2 - t2)).sum() for k in range(3)])
u, d, e, d10 = R.model()
base = R.compare(lgR, u, d, e)
def run(nm, e_new, pair=1.0):
    r, mean, spr, worst = R.compare(lgR, u, d, e_new); rl = r[6:]
    MR0 = 2 * R.MG * tau ** -20 * pair; mD = u * (R.Yx(np.log10(MR0))[[2, 1, 0]] / R.Yx(lgR)[[2, 1, 0]]); m3 = mD[0] ** 2 / MR0 * 1e9 * 0.752
    print('  %-58s e μ τ: %s | девять: разброс ×%.3f, худшее ×%.3f | m₃ %.4f эВ (опыт 0.0501)' % (nm, ' '.join('%.3f' % x for x in rl), spr, worst, m3), flush=True)
print('масштаб чтения 10^%.2f (П7′); кварки как в §355' % lgR)
run('канон (лептон считает как низ)', e)
Fl = Ftex(1.5)
for nm, fun in (('(а) лептон — бикруг P₂', P2), ('(а) лептон — 4-шар', P4), ('(а) лептон — только метки', lambda r, rho: np.ones_like(rho))):
    c = Cfun(fun); run(nm, R.MG * tau ** -100 * c / c[2] * Fl)
for nm, f in (('(б) лептон и пара на полступени выше: τ^½ = %.3f' % tau ** .5, tau ** .5), ('(в) 2/τ = %.3f' % (2 / tau), 2 / tau), ('(г) √(3/2) = %.3f' % 1.5 ** .5, 1.5 ** .5)):
    run(nm, e * f, f)
run('(д) зерно лептона 8.0·10¹⁷ (нужное, §354) — справка', e * 8.0 / 6.5, 8.0 / 6.5)
print('правила лептона: готово')
