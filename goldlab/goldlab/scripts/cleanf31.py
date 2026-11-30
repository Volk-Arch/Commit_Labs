"""Единый F на ЧИСТОМ движке (§729, шаг 3 унификации G4): вещество — марш пропагатора+обмен rules31.ExchangeWorld
(канон порядка), НЕ моды среза Lab31. CleanF.levels — связанная частота марша (читатель); внешний mean-field цикл stationary
убран (§758: темп/геометрия читается со счёта операторно — grow_world_crystal, не внешний цикл). Цикл перестройки
stationary_bent убран тем же правилом (§896): плотность→срез→вещество — тот же забракованный §626 mean-field, а форма
среза задана законом (Шварцшильд), не выведена из ядра; гравитация кристалла — темп N=1+Φ из счёта (§467/§634).
Водород Z=1 при R=4 не связан (E−m>0, конечный размер).
Запуск: python cleanf31.py [RHO=1] [RR=4] [HH=10]."""
import os, sys, time
_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
sys.path.insert(0, _ROOT)
from goldlab.world.unified import CleanF
T0 = time.time()
rho = float(os.environ.get('RHO', '1')); R = float(os.environ.get('RR', '4')); H = float(os.environ.get('HH', '10'))
al = float(os.environ.get('ALPHA', '0.8'))
F = CleanF(rho=rho, al=al, H=H, R=R)
e1 = F.levels(1.0)                                                   # водород Z=1 — читатель марша (ядро FIELD=links)
print('CleanF ρ=%g R=%g H=%g α=%g: levels m=1 (ядро) E−m=%.4f (читатель марша; темп/геометрия читается со счёта — grow_world_crystal)   %.0f с' % (rho, R, H, al, e1, time.time() - T0), flush=True)
print('F на чистом движке: вещество на ExchangeWorld, levels — читатель; внешний mean-field цикл stationary убран (§758), цикл перестройки stationary_bent убран (§896) — темп операторно со счёта', flush=True)
