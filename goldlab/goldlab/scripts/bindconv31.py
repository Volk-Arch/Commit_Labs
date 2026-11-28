"""СХОДИМОСТЬ СВЯЗИ РЕЗОЛЬВЕНТЫ ПО ОБЛАСТИ (G9, §855): конечно-областная поправка G_N шара Неймана.
Конвенция порога нулевой моды согласована §775 (resolvent.binding = 4π·coupling·gC_mean(Kres,R) − (E−m), вывод из
функции Грина, не подгонка). Этот скрипт характеризует ОСТАТОК конечной области: связь resolvent.binding для
протяжённого состояния (μ=0.5, α=0.8, случай §775, Бор-радиус a₀=1/(μα)=2.5) по R=6/9/12. Мир строим ОДИН раз
на R (dist=False, full=False — нужны только моды полосы). R=6 сжат шаром (<r>=2.37), связь самосходится к R=9-12
(<r>→3.1, естественно ~3.75). Зазор к маршу (~13%, марш B_μ=0.2175 §775) СОХРАНЯЕТСЯ после R-сходимости →
он НЕ конечно-областной, а дрейф чтения марша (§771 → G1) + экран count-поля Λ/физический масштаб (→ A4).
Универсального константного conversion нет (§775). Запуск: python bindconv31.py (MM=0.5 ALPHA=0.8)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
from goldlab.world.slice import slice_build
from goldlab.instruments import resolvent

mu = float(_os.environ.get('MM', '0.5')); al = float(_os.environ.get('ALPHA', '0.8'))
res = {}
for R in (6.0, 9.0, 12.0):
    t = time.time()
    W = slice_build(1.0, R + 3.0, R, 3.0, cache=None, dist=False, full=False)
    B, e, r = resolvent.binding(W, mu, al)
    res[R] = (B, float(r[0]))
    print('R=%.0f nA=%d Kres=%.2f rho_s=%.3f build=%.1fs  B=%.5f  <r>=%.2f' % (
        R, W['nA'], W['Kres'], W['rho_s'], time.time() - t, B, r[0]), flush=True)
dB = abs(res[12.0][0] - res[9.0][0])
print('BindConv B R9=%.5f R12=%.5f dB=%.5f; r R9=%.2f R12=%.2f' % (
    res[9.0][0], res[12.0][0], dB, res[9.0][1], res[12.0][1]), flush=True)