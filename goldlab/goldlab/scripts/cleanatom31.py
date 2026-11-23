"""G1 проверка ЧИСТОГО фазового механизма БЕЗ вставки-при-E (§711/§713, постоянный скрипт). `rules31.run_phase` — фаза e^{−iŪΔT}
на шагах канона (внутренность Бессель из счёта + связи), вставки E нет; связывает атом и проходит Уорд ≈1 (критерий без подгонок).
Поле здесь ГЛАДКОЕ — стенд-проверка калибровочной ковариантности фазового механизма (сверка §42), НЕ «поле-сущность»: рамка
«поле из порядка/поле-счёт» ОТВЕРГНУТА (§691/§702, поля в ядре нет). Настоящий чистый атом — связанное состояние пропагатора через
ОБМЕН светом (Фоккер, опыт twobody31 §45, 0.98), без поля-сущности. ρ-ковариантность уже разобрана: кинетика ✓ (§688/§700),
поле-счёт count_field31 ρ-ковариантно ✓ (§690), field_links ∝1/√ρ — костыль (§689). Прибор shell_channels, чтение |ω| ОБЕ ветви
(связанная мода частицы на ω<0; прежний nan — прибор искал только ω>0). Компактный электрон M=0.618, цилиндр. Уорд δU→δU."""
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
X = Af.make_world(rho, H, RR); W = R.World(X, rho, M, H, RR)
r = np.linalg.norm(W.X[:, 1:], axis=1); t = W.X[:, 0]; Us = -al / np.sqrt(r * r + 0.25); f = W.at.src()
def lev(phi):
    if not np.all(np.isfinite(phi)): return np.nan
    Y, dtb = Af.shell_channels(W.at, phi); om, ga, w = Hv.pencil(Y, dtb, 10)
    m = (np.abs(om) > 0.05) & (np.abs(om) < M) & (np.abs(ga) < 0.15)
    return abs(om[np.nonzero(m)[0][np.argmin(np.abs(ga[m]))]]) if m.any() else np.nan
Ec = Af.cont_level_hinv(M, RR, H)
Es = lev(R.run_phase(W, Us, t, f=f))
print('ρ=%g N=%d M=%.3f H=%g R=%g; непр=%.4f; smooth E=%.4f отн=%.4f   %.0f с' % (rho, len(W.X), M, H, RR, Ec, Es, Es / Ec, time.time() - T0), flush=True)
for dU in (0.05, -0.05):
    e1 = lev(R.run_phase(W, Us + dU, t, f=f))
    print('  Ward smooth δU=%+.2f: E=%.4f dE/dδU=%.3f   %.0f с' % (dU, e1, (e1 - Es) / dU, time.time() - T0), flush=True)
print('чистый фазовый механизм без E (§711/§713): готово', flush=True)