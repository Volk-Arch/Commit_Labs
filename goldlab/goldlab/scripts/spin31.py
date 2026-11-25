"""СПИН НА ЕДИНОМ ДВИЖКЕ (§735, доработка G4): канонический член Паули σ·∇U (World/atom31f §36, восстановлен §685)
в ExchangeWorld.single(pauli=...). НЕ новый пропагатор Дирака (тот переизобретение, урок §653) — существующий механизм:
2-компонентный спинор, B[x]=−2mV/ρ·eye + pauli·i·U'(r)·(σ·r̂), matrix-free O(N). Спин-орбита сдвигает уровень.
Регрессия pauli=0 = B_μ (скаляр); спин-сдвиг 1s >0 (дарвиновский, второй порядок — линейная SO для l=0 нулевая), как atom31f.measure.
Запуск: RR=5 HH=12 MM=0.5 FIELD=count python spin31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time, numpy as np
from goldlab.world import regions as Wd
from goldlab.world import rules31 as R31

rho = float(_os.environ.get('RHO', '1.0')); al = float(_os.environ.get('ALPHA', '0.8'))
H = float(_os.environ.get('HH', '12.0')); R = float(_os.environ.get('RR', '5.0'))
m = float(_os.environ.get('MM', '0.5'))
run = R31.Run(rho=rho, al=al, H=H, R=R, m=m, sort='e', field=True)   # конфиг запуска (§761): сорт e → спин из сорта, поле-галочка включена
EW = R31.launch(run)   # единый движок из конфига, count-модуль (§761)
t0 = time.time()
pauli = R31.spin_of(run.sort)               # спин ИЗ СОРТА (§761), не ручка
w0 = EW.single(m, False)                    # свободная
w1 = EW.single(m, True, ref=w0)             # связь без спина (регрессия = скалярный B_μ)
w2 = EW.single(m, True, ref=w0, pauli=pauli)  # связь + член Паули σ·∇U (спин из сорта)
print('N=%d R=%.1f H=%.1f m=%.3f поле=счётное (канон, модуль)' % (EW.n, R, H, m), flush=True)
print('spin31 B_μ=%.4f (ω=%.4f); спин-сдвиг=%+.4f (ω_спин=%.4f)  %.1f с' % (w0 - w1, w1, w2 - w1, w2, time.time() - t0), flush=True)
