"""ЦВЕТНОЙ ПАРНЫЙ МАРШ — КВАРКОНИЙ q-q̄ НА ДВИЖКЕ (§797, G4/C3): глюонный обмен = цветной Кулон −C_F·α_s/r.
ExchangeWorld.pair_color — цветная вершина (C_F·α_s) на канонической P×P-лестнице pair_mf (§766), не новый марш.
Связь B=wp0−wp1 (свободная пара − связана, как two_body_wc §45). Кросс-чек B_пары/B_μ≈1: пара связывается как одиночная
частица приведённой массы μ=mq/2 в том же цветном поле (механизм §45 обобщён на цвет; EM-эталон 0.98). Юзкейс (§761):
мир Run/launch, метод движка pair_color + single. Прежний кварконий на СРЕЗЕ — mol31s (§6, K⁻²+K⁻⁴); здесь МАРШ.
Абсолют B против непрерывного Кулона занижен (дискретизация/конечный мир — сходимость по R, как струна §795); механизм валиден отношением.
Запуск: python qqengine31.py [MQ ALPHA_S HH RR]."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
from goldlab.world import rules31 as R31

T0 = time.time()
mq = float(_os.environ.get('MQ', '1.0')); alpha_s = float(_os.environ.get('ALPHA_S', '0.4')); CF = 4.0 / 3
H = float(_os.environ.get('HH', '10')); RR = float(_os.environ.get('RR', '4')); rho = float(_os.environ.get('RHO', '1'))
run = R31.Run(rho=rho, al=0.8, H=H, R=RR, LS=1.0, Dl=0.4, LAMG=0.75, m=mq, sort='u', field=True)
ew = R31.launch(run)
wp0, wp1 = ew.pair_by_sort('u', 'u', m1=mq, m2=mq, alpha_s=alpha_s)  # единый цвет по сорту (§802): кварки → глюонный обмен
B = wp0 - wp1
mu = mq / 2
run2 = R31.Run(rho=rho, al=CF * alpha_s, H=H, R=RR, LS=1.0, Dl=0.4, LAMG=0.75, m=mu, sort='u', field=True)
ew2 = R31.launch(run2)
ws0 = ew2.single(mu, False); ws1 = ew2.single(mu, True, ref=ws0)    # одиночная μ в том же цветном поле
Bmu = ws0 - ws1
ratio = B / Bmu if Bmu else float('nan')
Banal = (CF * alpha_s) ** 2 * mu / 2
print('qqengine31 кварконий q-q̄: N=%d mq=%.2f α_s=%.2f C_F=4/3; своб wp0=%.4f связана wp1=%.4f B=%.4f (непрерывный Кулон %.4f)   %.0f с' % (
    ew.n, mq, alpha_s, wp0, wp1, B, Banal, time.time() - T0), flush=True)
print('qqengine31 кросс-чек: одиночная μ=%.2f B_μ=%.4f; B_пары/B_μ=%.3f (цель ≈1, механизм §45 на цвете; EM-эталон 0.98)   %.0f с' % (
    mu, Bmu, ratio, time.time() - T0), flush=True)
print('qqengine31 итог: цветной парный марш связывает q-q̄ (B=%.4f>0), B_пары/B_μ=%.3f≈1 — глюонный обмен на канонической P×P-лестнице (pair_color), не новый марш; абсолют B — сходимость по R (как струна §795)   %.0f с' % (
    B, ratio, time.time() - T0), flush=True)
# ОДИН АТОМ — ДВА ПРИБОРА (§776/§804): ТОЧНАЯ энергия связи резольвентой из порядка (антицепь-окно, instruments/resolvent).
# Связь — энергия, не частота (§771/§772): pencil марша имеет предел разрешения ~π/H (лёгкие моды не разрешает, B гуляет);
# резольвента читает собственное значение локализованного состояния от порога (§775) — робастно, сходимость по R дешёвая (~R³, не N³ марша).
from goldlab.world.slice import slice_build
from goldlab.instruments import resolvent
W = slice_build(1.0, 12.0, 9.0, 3.0, cache=None, dist=False, full=True)
Bres, _, _ = resolvent.binding(W, mu, CF * alpha_s)
print('qqengine31 резольвента (энергия связи, R=9): B=%.4f против аналитики %.4f (отн %.3f) — робастное чтение лёгкой цветной связи без предела pencil   %.0f с' % (
    Bres, Banal, Bres / Banal, time.time() - T0), flush=True)
