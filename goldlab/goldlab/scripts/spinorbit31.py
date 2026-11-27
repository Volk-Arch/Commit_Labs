"""СТАЦИОНАРНЫЙ СПИН-ОРБИТА РЕЗОЛЬВЕНТОЙ (§819/G13): спин-сдвиг 2-го порядка Паули БЕЗ частотного предела pencil (§771).
ΔE = Σ_j ⟨0|U'(r)·r̂_j·G'(E₀)·U'(r)·r̂_j|0⟩ по собственным модам резольвенты (приведённая резольвента G' без состояния 0,
знаменатель E₀−E_n); угловой фактор r̂_x·r̂_y = cos θ («кирпич спина» §38). Второй прибор к маршу spin31 (не дубль: марш=динамика,
резольвента=стационарное чтение, принцип «один атом — два прибора» §776).
ОПТИМИЗАЦИЯ (§819): count-поле ядра осциллирует (§768) → U' шумный → сдвиг гуляет. ГЛАДКОЕ аналитическое поле
U=−α/√(r²+a²) (smooth=True) изолирует спин-механизм и даёт ЧИСТУЮ сходимость (~−0.050 несэкранированно, E₀−m<0 = связан).
count-поле (U=None, экранированное ~90% Λ §768) даёт физическое кристаллическое ~−0.006 как марш single(pauli) (знак — конвенция:
ΔE<0 = уровень ниже = сильнее связан = марш |ω| выше).
2p j-РАСЩЕПЛЕНИЕ (§820): resolvent.p_split — ведущий спин-орбитальный член (3/4m²)⟨U'/r⟩_2p, p-триплет вырожден на иррегулярном
порядке (симметрия), знак j=3/2 выше j=½ робастен; абсолют сходится ~1/R³ к Дираку mα⁴/32 и требует R≫5a₀ (на R≤12 пережат коробкой).
Запуск: RHO=4 RR=5 MM=0.5 ALPHA=0.8 python spinorbit31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
from goldlab.instruments import resolvent as Rs

rho = float(_os.environ.get('RHO', '4.0')); al = float(_os.environ.get('ALPHA', '0.8'))
R = float(_os.environ.get('RR', '5.0')); m = float(_os.environ.get('MM', '0.5'))
T0 = time.time()
W, _ = Rs.modes(rho, R, R, 3.0)
dE_s, e0_s = Rs.spin_orbit(W, m, al, smooth=True)          # гладкое поле: спин-механизм изолирован от осцилляций count (§768)
dE_c, e0_c = Rs.spin_orbit(W, m, al)                        # count-поле: экранированное физическое кристаллическое
W2, _ = Rs.modes(rho, R + 2, R + 2, 3.0)
dE_s2, e0_s2 = Rs.spin_orbit(W2, m, al, smooth=True)        # больший мир → сходимость smooth
sp2, e2p, r2p = Rs.p_split(W2, m, al, smooth=True)          # 2p j-расщепление (§820): ведущий SO, знак/структура робастны
print('N=%d R=%.1f ρ=%.1f m=%.3f α=%.2f' % (W['nA'], R, rho, m, al), flush=True)
print('spinorbit31 smooth=%.5f (E0-m=%.4f) smooth_R+2=%.5f (E0-m=%.4f) count=%.5f p_split=%.5f (E2p-m=%.4f <r>=%.2f)  %.1f с' % (dE_s, e0_s, dE_s2, e0_s2, dE_c, sp2, e2p, r2p, time.time() - T0), flush=True)
