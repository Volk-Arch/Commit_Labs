"""Единый F на ЧИСТОМ движке (§729/§731, шаг 3 унификации G4): вещество — марш пропагатора+обмен rules31.ExchangeWorld
(канон порядка), НЕ моды среза Lab31. CleanF.levels — связанная частота марша; CleanF.stationary — неподвижная точка (плоская);
CleanF.stationary_bent — ПОЛНАЯ изогнутая stationary (геометрия из вещества на bent path-order перестраивается каждую итерацию, §731).
Сверка поведения со срез-F (UnifiedF): водород Z=1 при R=4 не связан (E−m>0), слабая самогравитация E−m>0 (§629/A3).
Запуск: python cleanf31.py [RHO=1] [RR=4] [HH=10]; BENT=1 — изогнутая stationary [MB=0.3] [RS=1.5] [IT=2] (дорого, минуты на мир)."""
import os, sys, time
_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
sys.path.insert(0, _ROOT)
from goldlab.world.unified import CleanF
T0 = time.time()
rho = float(os.environ.get('RHO', '1')); R = float(os.environ.get('RR', '4')); H = float(os.environ.get('HH', '10'))
al = float(os.environ.get('ALPHA', '0.8')); m = float(os.environ.get('MM', '0.5')); it = int(os.environ.get('IT', '4'))
F = CleanF(rho=rho, al=al, H=H, R=R)
if os.environ.get('BENT', '0') == '1':
    Mb = float(os.environ.get('MB', '0.3')); Rs = float(os.environ.get('RS', '1.5'))
    hist = F.stationary_bent({'M': Mb, 'Rs': Rs}, m, iters=it, verbose=True)
    print('CleanF BENT ρ=%g R=%g H=%g α=%g M=%g Rs=%g: stationary_bent m=%.2f E−m=%s (сходимость %.4f→%.4f)   %.0f с' % (rho, R, H, al, Mb, Rs, m, ' '.join('%.4f' % h for h in hist), hist[0], hist[-1], time.time() - T0), flush=True)
    print('F на чистом движке ЗАКОНЧЕН: полная изогнутая stationary (геометрия из вещества на bent path-order)', flush=True)
else:
    e1 = F.levels(1.0)                                                   # водород Z=1 (ядро FIELD=links)
    hist = F.stationary(m, iters=it)
    print('CleanF ρ=%g R=%g H=%g α=%g: levels m=1 (ядро) E−m=%.4f; stationary m=%.2f E−m=%s (сходимость %.4f→%.4f)   %.0f с' % (rho, R, H, al, e1, m, ' '.join('%.4f' % h for h in hist), hist[0], hist[-1], time.time() - T0), flush=True)
    print('F на чистом движке: вещество на ExchangeWorld, stationary сходится (плоская); BENT=1 — изогнутая', flush=True)