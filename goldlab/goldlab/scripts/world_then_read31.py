"""МИР ИДЁТ БЕЗ ЧТЕНИЯ, ЧТЕНИЕ ПО ТРЕБОВАНИЮ (§777/§778/G22): принцип «квантовая корреляция — эмерджентное чтение счёта,
не драйвер мира» проверен делом на ТРЁХ режимах одного ядра:
  классический живой мир (play.Sim): N шагов step() без snapshot/приборов, затем чтение состояния в выбранный момент;
  квантовый марш (ExchangeWorld.single raw): амплитуда phi считается без чтения, затем связь читается отдельно (chan+read);
  резольвента (resolvent.modes/binding): моды строятся из порядка, связь читается СТАЦИОНАРНО без прогона времени — самое дешёвое чтение.
Эволюция мира — стоимость; чтение — дешёвый отдельный акт в выбранный момент. Не приближение, а онтология (счёт первичен, амплитуда=√счёта).
Запуск: python world_then_read31.py [STEPS=1000] [NN=30] [RR=5] [HH=12]."""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
import numpy as np
from goldlab.lab import play as PL
from goldlab.world import regions as Wd, rules31 as R

STEPS = int(os.environ.get('STEPS', '1000')); NN = int(os.environ.get('NN', '30'))
RR = float(os.environ.get('RR', '5')); HH = float(os.environ.get('HH', '12')); T0 = time.time()

# 1) КЛАССИЧЕСКИЙ живой мир: идёт сам без чтения, чтение в выбранный момент
sim = PL.Sim(PL.dust(n=NN, R=6.0, sort='n'), T=40.0, frames=160, rho=4.0)
t0 = time.time()
for _ in range(STEPS): sim.step()                       # только эволюция, приборы НЕ вызываются
t_cl_run = time.time() - t0
t0 = time.time(); snap = sim.snapshot(); bodies = sim.bodies_out(); events = sim.events; t_cl_read = time.time() - t0
print('КЛАССИКА: %d шагов без чтения = %.3f с (t=%.1f); чтение в момент = %.4f с; тел=%d событий=%d' % (STEPS, t_cl_run, sim.t, t_cl_read, len(snap), len(events)), flush=True)

# 2) КВАНТОВЫЙ марш: амплитуда мира считается без чтения, связь читается по требованию
X = Wd.gold31(1.0, 'cylinder', H=HH, Rc=RR, Rs=50.0).X
ew = R.ExchangeWorld(X, 1.0, 0.8, field=True)
t0 = time.time(); phi0 = ew.single(0.5, False, raw=True); phi1 = ew.single(0.5, True, raw=True); t_q_run = time.time() - t0
t0 = time.time()
Y0, dtb = ew.chan(phi0, ew.r, ew.t); w0 = ew.read(Y0, dtb, 0.5, 'своб', 0.7, 2.0, verbose=False)
Y1, dtb = ew.chan(phi1, ew.r, ew.t); w1 = ew.read(Y1, dtb, w0, 'связ', 0.6, 0.999, verbose=False)
t_q_read = time.time() - t0
print('КВАНТ: марш мира без чтения = %.3f с; чтение связи по требованию = %.4f с; B_μ=%.4f' % (t_q_run, t_q_read, w0 - w1), flush=True)

# 3) РЕЗОЛЬВЕНТА: стационарное чтение связи прямо из порядка, БЕЗ прогона времени — самое дешёвое чтение по требованию (§777/G22)
from goldlab.instruments import resolvent as Rs
Xd = Wd.gold31(1.0, 'diamond', H=2 * (HH / 2)).X
t0 = time.time(); W, _ = Rs.modes(1.0, HH / 2, RR, 3.0, X=Xd); t_r_build = time.time() - t0
t0 = time.time(); B, e, r = Rs.binding(W, 0.5, 0.8); t_r_read = time.time() - t0
print('РЕЗОЛЬВЕНТА: моды из порядка = %.3f с; стационарное чтение связи БЕЗ прогона времени = %.4f с; B=%.4f (конвенция порога §775)' % (t_r_build, t_r_read, B), flush=True)
print('ИТОГ: эволюция=стоимость (кл %.2fс / кв %.2fс), чтение=дёшево (кл %.4fс / кв %.4fс / рез %.4fс); корреляция — чтение по требованию, не драйвер (§777)   %.0f с' % (t_cl_run, t_q_run, t_cl_read, t_q_read, t_r_read, time.time() - T0), flush=True)
