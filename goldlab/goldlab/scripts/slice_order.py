"""Срез целиком из порядка (лёгкие кварки, шаг 3; dirac-doc §65). Без координат кристалла:
  1) срез — максимальная антицепь порядка: события берутся по «времени-счёту» t̂ (из числа событий в прошлом и будущем, §57), каждое — если несравнимо со всеми взятыми;
     дальше добираются все несравнимые со срезом (максимальность);
  2) порядок вдоль среза — по координате x̂ из порядка (§57); проверка — «между»: b между соседями a и c ⟺ общее прошлое a и c лежит в прошлом b;
  3) длина — размах x̂ (из порядка), шаг ā = размах/(n − 1); координата события — его номер × ā (счёт);
  4) свободный кварк — вакуум порядка (функция интервала, §57) на счётной цепочке: направление моря — Фурье по счёту от ядра вакуума порядка, модуль —
     массовая поверхность √(k² + m²) (прибор дисперсии §59): h₀ = n̂(k)E(k) (gap_chain.h0_fourier). При m = 0 это ровно синк-производная — её не задаём, она выходит.
Сверка: тот же расчёт с синк-производной и на «линейке» слоя."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, functools, numpy as np
from goldlab.instruments.slice11 import *
from goldlab.physics import gap11 as G
if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '4')); L = float(os.environ.get('LL', '22')); sc = float(os.environ.get('SC', '0.29')); T0 = time.time()
    xc, xt, I = build(rho, L, sc, float(os.environ.get('ETA', '0')))
    print('порядок ρ = %g, L = %g: событий %d; срез (антицепь) %d событий; нарушений «между» %d, перестановок %d; разброс настоящего t на срезе %.2f; '
          'ранг ↔ настоящий x: монотонно %.3f; длина из порядка %.2f (настоящая %.2f); шаг счётом %.3f   %.0f с'
          % (rho, L, I['events'], I['n'], I['bad'], I['swaps'], I['tspread'], I['mono'], I['sig'], I['xspan'], I['abar'] * sc, time.time() - T0), flush=True)
    for hv, lab in [(v, {'four': 'вакуум порядка: знак ядра (Фурье по счёту) × массовая поверхность', 'slac': 'синк-производная (ручной вход §64)', '1': 'знак ядра × соседи по счёту'}[v]) for v in os.environ.get('HVS', 'four,slac').split(',')]:
        os.environ['H0V'] = hv; os.environ['VX'] = 'count'
        o = G.run_order(xc, 0.0, rpa_ok=False, coord='count'); line = '%s: конденсат m = 0 %+.4f' % (lab, o['cond'])
        for mg in [float(v) for v in os.environ.get('MS', '0.5').split(',')]:
            o = G.run_order(xc, mg, rpa_ok=False, td=True, T=float(os.environ.get('TT', '80')), coord='count'); line += '; мезон m/g = %.2f: %.4f' % (mg, o['td'][0][0])
        print(line + '   %.0f с' % (time.time() - T0), flush=True)
