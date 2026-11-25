"""G1 проверка ЧИСТОГО фазового механизма БЕЗ вставки-при-E на ЕДИНОМ движке (§711/§713, порт cleanatom31 с World.run_phase на ExchangeWorld.single, §738).
ExchangeWorld.single — фаза e^{−iŪΔT} на шагах (внутренность Бессель + связи), вставки E нет; связывает атом и проходит Уорд ≈1 (критерий без подгонок).
Поле здесь ГЛАДКОЕ — стенд-проверка калибровочной ковариантности фазового механизма (сверка §42), НЕ «поле-сущность»: рамка «поле-счёт» ОТВЕРГНУТА (§691/§702).
Настоящий чистый атом — связанное состояние пропагатора через ОБМЕН светом (Фоккер, twobody31 §45, 0.98). ρ-ковариантность разобрана (§688/§700, count_field §690).
Прибор bin_shells + pencil, чтение |ω| ОБЕ ветви. Компактный электрон M=0.618, цилиндр. Уорд δU→δU.
Запуск: MM=0.618 AL=0.6 HH=20 RR=7.5 python cleanatom31.py."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world import rules31 as R
from goldlab.instruments import atom31f as Af
from goldlab.instruments import hinv as Hv
T0 = time.time()
M = float(_os.environ.get('MM', '0.618')); al = float(_os.environ.get('AL', '0.6')); rho = float(_os.environ.get('RHO', '1'))
H = float(_os.environ.get('HH', '20')); RR = float(_os.environ.get('RR', '7.5'))
Af.AL = al; Af.A = 0.5
run = R.Run(rho=rho, al=al, H=H, R=RR, m=M, field=False)   # конфиг (§761): поле-галочка ВЫКЛ — здесь гладкое U-override (стенд ковариантности), счётное поле ядра не нужно
EW = R.launch(run)                  # единый движок из конфига, фазовый механизм (§761)
r = EW.r; t = EW.t; Us = -al / np.sqrt(r * r + 0.25)
def lev(phi):
    if not np.all(np.isfinite(phi)): return np.nan
    Y, dtb = EW.chan(phi, r, t); om, ga, w = Hv.pencil(Y, dtb, 10)
    m = (np.abs(om) > 0.05) & (np.abs(om) < 1.2 * M) & (np.abs(ga) < 0.15)   # окно шире M: Уорд-сдвиг +0.05 не выходит за верх
    return abs(om[np.nonzero(m)[0][np.argmin(np.abs(ga[m]))]]) if m.any() else np.nan
Ec = Af.cont_level_hinv(M, RR, H)
Es = lev(EW.single(M, True, U=Us, raw=True))                     # фаза на шагах, без вставки E
print('ρ=%g N=%d M=%.3f H=%g R=%g; непр=%.4f; smooth E=%.4f отн=%.4f   %.0f с' % (rho, EW.n, M, H, RR, Ec, Es, Es / Ec, time.time() - T0), flush=True)
for dU in (0.05, -0.05):
    e1 = lev(EW.single(M, True, U=Us + dU, raw=True))
    print('  Ward smooth δU=%+.2f: E=%.4f dE/dδU=%.3f   %.0f с' % (dU, e1, (e1 - Es) / dU, time.time() - T0), flush=True)
print('чистый фазовый механизм без E на едином движке (§711/§713/§738): готово', flush=True)
