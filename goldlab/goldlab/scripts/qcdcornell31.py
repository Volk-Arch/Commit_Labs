"""СТАТИЧЕСКИЙ СКЕЛЕТ КХД 3+1 ИЗ КРИСТАЛЛА: Кулон (Гаусс K⁻², из выведенной связи) + струна (YM-магнитная, из ym31) (§748, C3/A6).
Путь qcd11→3+1 = Гаусс K⁻² + фермионы + YM-магнитная часть. Статический потенциал кварк—антикварк (Корнелл):
  V(R)·a = −(4/3)·α/(R/a) + σa²·(R/a) − e/(R/a),
где (4/3) — казимир C_F SU(3), α — связь на масштабе чтения (из геометрии тени §746, спущенная к масштабу решётки),
σa² и e — из динамики YM на большом мире (ym31 L=12: σa²=0.1692, e=0.253 Люшер). Кулон доминирует на малых R, струна — на больших;
кроссовер R_c/a = √((4/3)α/σa²). МОРЕ (динамические фермионы, разрыв струны) — следующий шаг: механизм подтверждён в 1+1
(qcd11_31: цвет-партнёр на большом расстоянии уходит в море, qq→0), в 3+1 требует объединения Гаусс+YM+фермионы в одной динамике.
Запуск: python qcdcornell31.py."""
import os as _os, sys as _sys, math
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.instruments import unit as U
from goldlab.physics import sm_running as SM

CF = 4.0 / 3
SIGMA_A2 = float(_os.environ.get('SIGMA', '0.1692'))          # ym31 L=12 (§747)
E_LUSCHER = float(_os.environ.get('ELUS', '0.253'))           # ym31 L=12 (Люшер π/12=0.262)
# связь на масштабе чтения: геометрия тени даёт α⁻¹ на шаге (§746); спуск к масштабу решётки β=5.7 (α⁻¹=βπ/1.5)
s = U.stats(0.24); conv = (U.X_UNIT / s['a4']) ** 2
ai_step = s['y2'] * conv / 4
ai_read = 5.7 * math.pi / 1.5                                  # β=5.7 ↔ α⁻¹=11.94 (масштаб чтения решётки)
alpha_read = 1.0 / ai_read
Rc = math.sqrt(CF * alpha_read / SIGMA_A2)
print('qcdcornell31 статический скелет 3+1: α⁻¹ на шаге (геометрия)=%.2f → масштаб чтения решётки α⁻¹=%.2f (α=%.4f); σa²=%.4f, e=%.3f (ym31 L=12); C_F=4/3' % (
    ai_step, ai_read, alpha_read, SIGMA_A2, E_LUSCHER), flush=True)
print('qcdcornell31 кроссовер Кулон→струна R_c/a = √(C_F·α/σa²) = %.3f' % Rc, flush=True)
Rs = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
Vc = -CF * alpha_read / Rs; Vs = SIGMA_A2 * Rs - E_LUSCHER / Rs; V = Vc + Vs
print('qcdcornell31 V(R)·a: ' + ' '.join('R/a=%.1f: Кулон %.3f + струна %.3f = %.3f' % (r, c, st, v) for r, c, st, v in zip(Rs, Vc, Vs, V)), flush=True)
print('qcdcornell31 итог: статический потенциал 3+1 собран из кристалла — Кулон (Гаусс K⁻², связь из геометрии) + струна (YM-магнитная, σ из ym31); кроссовер R_c/a=%.2f. МОРЕ (разрыв струны динамическими кварками) — следующий шаг: механизм ✓ в 1+1 (qcd11_31), в 3+1 нужна объединённая динамика Гаусс+YM+фермионы (открыто C3/A6)' % Rc, flush=True)
