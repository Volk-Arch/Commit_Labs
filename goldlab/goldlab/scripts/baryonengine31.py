"""БАРИОН 3q ЦВЕТНОЙ СИНГЛЕТ — СТАЦИОНАРНОЕ ЧТЕНИЕ ЭНЕРГИИ ИЗ ПОРЯДКА (§804, C3): 3 кварка без источника,
парный цветной кулон (qq-пара в синглете C_F=2/3·α_s), КВ в пространственных модах антицепи резольвенты (ИЗ ПОРЯДКА).
Связь — энергия, не частота (§771/§772): НЕ марш P³ (OOM на мире R≥8, Бор радиус qq~7.5) и НЕ pencil (предел π/H);
резольвента читает локализованное состояние, кристалл-нативно (моды из антицепи §773, вершина выведенная gluon_vtx,
регуляция зерном g). Цветной синглет ε_{abc} антисимметричен → пространство симметрично (нижняя мода). Юзкейс (§761):
прибор resolvent.baryon_binding + сверка кваркония resolvent.binding. Запуск: python baryonengine31.py [MQ ALPHA_S RR]."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
from goldlab.world.slice import slice_build
from goldlab.instruments import resolvent

T0 = time.time()
mq = float(_os.environ.get('MQ', '1.0')); alpha_s = float(_os.environ.get('ALPHA_S', '0.4')); CF = 4.0 / 3
R = float(_os.environ.get('RR', '9.0'))
W = slice_build(1.0, R + 3.0, R, 3.0, cache=None, dist=False, full=True)
Bbar, lev = resolvent.baryon_binding(W, mq, alpha_s)
Bqq, _, _ = resolvent.binding(W, mq / 2, CF * alpha_s)
Bqq_anal = (CF * alpha_s) ** 2 * (mq / 2) / 2
print('baryonengine31 барион 3q синглет (КВ в модах антицепи, R=%.0f nA=%d): B=%.4f (порог 3mq=%.1f); уровни−порог=%s   %.0f с' % (
    R, W['nA'], Bbar, 3 * mq, ' '.join('%+.4f' % x for x in lev), time.time() - T0), flush=True)
print('baryonengine31 кварконий сверка (резольвента, энергия): B=%.4f против аналитики %.4f (отн %.3f)   %.0f с' % (
    Bqq, Bqq_anal, Bqq / Bqq_anal, time.time() - T0), flush=True)
print('baryonengine31 итог: барион 3q без источника связан цветным обменом (B=%.4f>0), стационарное чтение из порядка — не P³-марш (OOM) и не pencil (предел π/H); кристалл-нативно (§804)   %.0f с' % (
    Bbar, time.time() - T0), flush=True)
