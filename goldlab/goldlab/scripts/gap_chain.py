"""Лёгкие кварки, шаг 2: уравнение щели (одетый вакуум) на СРЕЗЕ — слое событий золотого кристалла (три расстояния в отношении τ).
КАНОН (19–20 окт., dirac-doc §64): кварк меряет расстояние вдоль среза СЧЁТОМ событий (x_j = j·ā); на счётной цепочке точная производная — синк
(h0_count), масса локальная; закон поля цвета — по настоящим x, без нулевой моды (vlin). «По линейке» (h0_order/h0_order2 на настоящих x) знак моря
на квазикристалле путает низкие и зернистые импульсы — свободный кварк получает ложную щель, растущую при измельчении (второе дно §53.1 в новом виде).
Ранние варианты (стаггер-фермион h0, равномерная/фибоначчиева цепочка chain) оставлены для истории: у стаггера нет точной киральности (пион 0.28g).
Море — знак одночастичного гамильтониана: Π = sign(h), заполненные — Π = −1. Взаимодействие — мгновенный линейный закон цвета (большое N, только обмен —
это и есть уравнение щели Барса — Грина в координатах): h = h₀ + Σ, Σ_jk = (σ/2)|x_j − x_k|·Π_jk, σ = πγ. Итерация до самосогласования.
Конденсат на цвет ⟨ψ̄ψ⟩/N = (1/L)Σ_j (−1)^j ⟨n_j⟩ (середина цепочки). Мезоны — малые колебания моря во времени (зависящий от времени Хартри — Фок = RPA):
i dΠ/dt = [h[Π], Π], толчок псевдоскаляром, частоты отклика = массы мезонов. Эталон — bars_green.py (γ = 1, g = √2: пион 0 при m = 0, конденсат −1/√6).
Цепочки: UNI — равномерная (контроль), GOLD — слой золотого кристалла (фибоначчиева цепочка: два расстояния в отношении τ)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from goldlab.physics.gap11 import *
from goldlab.physics import gap11 as _G
if __name__ == '__main__':
    os.environ.setdefault('H0V', 'slac'); os.environ.setdefault('VX', 'ruler'); T0 = time.time()
    xs = layer(4.0, float(os.environ.get('LL', '22')), float(os.environ.get('SC', '0.29'))); d = np.diff(xs)
    print('срез кристалла ρ = 4: %d событий, длина %.2f, расстояния %s (среднее %.3f); единицы γ = 1, g = √2' % (len(xs), xs[-1] - xs[0], np.unique(np.round(d, 4)).tolist(), d.mean()), flush=True)
    o = run_order(xs, 0.0, rpa_ok=False, coord='count'); print('m = 0, кварк по счёту: конденсат/N = %+.4f (Житницкий −1/√6 = −0.4082), невязка щели %.0e   %.0f с' % (o['cond'], o['res'], time.time() - T0), flush=True)
    for mg in [float(v) for v in os.environ.get('MS', '0.5').split(',')]:
        o = run_order(xs, mg, rpa_ok=False, td=True, T=float(os.environ.get('TT', '80')), coord='count')
        print('m/g = %.2f, кварк по счёту: мезон (низшая частота отклика)/g = %.4f; конденсат − свободный = %+.4f   %.0f с' % (mg, o['td'][0][0], o['cond'] - o['condf'], time.time() - T0), flush=True)
    if os.environ.get('RULER', '1') == '1':
        os.environ['H0V'] = '2'; o = run_order(xs, 0.5, rpa_ok=False, td=True, T=float(os.environ.get('TT', '80')), coord='ruler'); os.environ['H0V'] = 'slac'
        print('m/g = 0.50, кварк ПО ЛИНЕЙКЕ (знак ядра на настоящих x): мезон/g = %.4f   %.0f с' % (o['td'][0][0], time.time() - T0), flush=True)
    if os.environ.get('GOLD', '1') == '1':
        x2 = layer(4.0, 14, 0.46); o = run_order(x2, 0.0, rpa_ok=True, coord='count')
        print('m = 0, RPA на срезе %d событий: низшие ω/g = %s (голдстоун — первая)   %.0f с' % (len(x2), ' '.join('%.4f' % v for v in o['rpa']), time.time() - T0), flush=True)
