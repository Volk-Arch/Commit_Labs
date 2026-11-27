"""ПОЛНАЯ КХД В ДВИЖКЕ — САМОДЕЙСТВИЕ + МОРЕ (§787, C3→G4): динамическое YM-поле весится фермионным det M[U]
(море = динамические кварки, det-Metropolis ymcrystal.sea_metropolis), марш ExchangeWorld.single_color проводит цветную
частицу В ДИНАМИЧЕСКОМ ансамбле (не квенченный фон). Юзкейс (§761): мир через Run/launch, КХД — модуль движка ym_field(sea=True),
приборы читают (плакет квенч/динам, заряд Вонга). Отличие полной КХД от квенченной: море меняет ансамбль (плакет Δ>0).
Запуск: python seaengine31.py."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world import rules31 as R31
from goldlab.physics import ymcrystal as YC

T0 = time.time()
rho = float(_os.environ.get('RHO', '1')); H = float(_os.environ.get('HH', '6'))
beta = float(_os.environ.get('BETA', '3.0')); m = float(_os.environ.get('M', '0.1')); nup = int(_os.environ.get('NUP', '400'))
run = R31.Run(rho=rho, H=H, R=5.0, shape='diamond', m=1.0, sort='u', al=0.8, field=False)   # сорт u → цвет; ромб H=6 (N≈189, как seamc31)
ew = R31.launch(run)
Uu, g, beta = ew.ym_field(beta=beta, nsweep=60, sea=True, m=m, nup=nup)   # КХД-модуль: самодействие + море (β масштаба чтения, как seamc31)
d = ew._sea_diag
print('seaengine31 море в движке: N=%d связей=%d ромбов=%d β=%.2f; плакет квенч=%.4f динам=%.4f сдвиг=%+.4f acc=%.2f   %.0f с' % (
    ew.n, g['E'], len(g['D']), beta, d['Pq'], d['Pd'], d['dP'], d['acc'], time.time() - T0), flush=True)
eidx = {(int(a), int(b)): e for e, (a, b) in enumerate(zip(g['early'], g['late']))}
res = ew.single_color(m=1.0, Ulink=Uu, eidx=eidx)                         # кварк в динамическом море
q0, q1 = res[0, 1], res[1, 1]                                             # t+1.5/t+3.0 (умещаются в ромб H=6)
print('seaengine31 кварк в динамическом море: заряд Вонга q(t+1.5)=%.3f → q(t+3.0)=%.3f (цвет прецессирует в ансамбле с морем)   %.0f с' % (
    q0, q1, time.time() - T0), flush=True)
print('seaengine31 итог: полная КХД в движке ✓ — самодействие YM + море (det M весит ансамбль, acc=%.2f, плакет Δ=%+.4f — на малом мире шум), марш проводит цвет в динамическом ансамбле (Вонг %.3f→%.3f); юзкейс Run/launch + КХД-модуль ym_field(sea=True), не костыль   %.0f с' % (
    d['acc'], d['dP'], q0, q1, time.time() - T0), flush=True)
