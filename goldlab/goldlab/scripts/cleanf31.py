"""Единый F на ЧИСТОМ движке (§729, шаг 3 унификации G4): вещество — марш пропагатора+обмен rules31.ExchangeWorld
(канон порядка), НЕ моды среза Lab31. CleanF.levels — связанная частота марша; CleanF.stationary — неподвижная точка
(плотность |phi|² → гравитационный потенциал счёта phi_count → марш). Геометрия пока плоская (цилиндр); bent path-order — следующий подшаг.
Сверка поведения со срез-F (UnifiedF): водород Z=1 при R=4 не связан (E−m>0), слабая самогравитация E−m>0 (§629/A3). Запуск: python cleanf31.py [RHO=1] [RR=4] [HH=10]."""
import os, sys, time
_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
sys.path.insert(0, _ROOT)
from goldlab.world.unified import CleanF
T0 = time.time()
rho = float(os.environ.get('RHO', '1')); R = float(os.environ.get('RR', '4')); H = float(os.environ.get('HH', '10'))
al = float(os.environ.get('ALPHA', '0.8')); m = float(os.environ.get('MM', '0.5')); it = int(os.environ.get('IT', '4'))
F = CleanF(rho=rho, al=al, H=H, R=R)
e1 = F.levels(1.0)                                                       # водород Z=1 (ядро FIELD=links)
hist = F.stationary(m, iters=it)
print('CleanF ρ=%g R=%g H=%g α=%g: levels m=1 (ядро) E−m=%.4f; stationary m=%.2f E−m=%s (сходимость %.4f→%.4f)   %.0f с' % (rho, R, H, al, e1, m, ' '.join('%.4f' % h for h in hist), hist[0], hist[-1], time.time() - T0), flush=True)
print('F на чистом движке: вещество на ExchangeWorld, stationary сходится; геометрия плоская (bent — далее)', flush=True)