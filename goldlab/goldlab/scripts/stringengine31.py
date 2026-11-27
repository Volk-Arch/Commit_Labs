"""СТРУНА НА КРИСТАЛЛЕ — КОНФАЙНМЕНТ ИЗ ЗАСЕЛЁННЫХ ИСТОЧНИКОВ (§790–795, C3): статический потенциал V(R) кварк-антикварк
из коррелятора двух времениподобных линий Вильсона (причинные цепи вверх от статических источников) на пространственном разносе R.
Перенос метода ym31 (§18: W(R,T), V=−ln W(T+1)/W(T), A+σR−e/R) на кристалл + §778 build-then-read (построить NCONF конфигураций
→ усреднить чтение, jackknife-ошибка σ). ЮЗКЕЙС (§761): мир Run/launch (цилиндр — постоянное сечение для источников), метод движка
ExchangeWorld.static_potential (КХД-модуль ym_field + прибор ymcrystal.static_potential, numba-баня §795). Конфайнящий режим β≈0.2
(⟨P⟩≈0.67); β=0.5 — слабая связь, струна мала (§793). Запуск: python stringengine31.py [HH RR BETA NCONF NSWEEP NHIT]."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
from goldlab.world import rules31 as R31

T0 = time.time()
H = float(_os.environ.get('HH', '7')); RR = float(_os.environ.get('RR', '3')); beta = float(_os.environ.get('BETA', '0.2'))
nhit = int(_os.environ.get('NHIT', '0'))   # multihit «в лоб» (все связи) вымывает сигнал (§791): нужен multilevel §25
nconf = int(_os.environ.get('NCONF', '4')); nsweep = int(_os.environ.get('NSWEEP', '15'))
run = R31.Run(rho=1.0, H=H, R=RR, shape='cylinder', m=1.0, sort='u', al=0.8, field=False)   # цилиндр: постоянное сечение
ew = R31.launch(run)
res = ew.static_potential(beta=beta, nsweep=nsweep, nconf=nconf, nhit=nhit)                  # метод движка (§795): build-then-read + jackknife
Rmid, V, Verr, N = res['R'], res['V'], res['Verr'], res['N']
sig, sig_err, elus, rise = res['sigma'], res['sigma_err'], res['e'], res['rise']
print('stringengine31 статический потенциал на кристалле: N=%d цилиндр H=%.0f R=%.0f β=%.2f ⟨P⟩=%.4f конф=%d multihit=%d; заселённых источников=%d   %.0f с' % (
    ew.n, H, RR, beta, res['plaquette'], nconf, nhit, res['nsrc'], time.time() - T0), flush=True)
print('stringengine31 V(R): ' + ' '.join('R=%.1f: %.3f±%.3f (n=%d)' % (r, v, e, k) for r, v, e, k in zip(Rmid, V, Verr, N)), flush=True)
print('stringengine31 итог: V(R) растёт с R (тренд конфайнмента ΔV=%.3f), σ_eff=%.4f ±%.4f кристалл.ед.⁻² (Корнелл A+σR−e/R, e=%.3f; конф=%d jackknife); метод ym31 перенесён на кристалл с заселёнными источниками (цилиндр, времениподобные линии Вильсона), не по пустому кристаллу   %.0f с' % (
    rise, sig, sig_err, elus, nconf, time.time() - T0), flush=True)
