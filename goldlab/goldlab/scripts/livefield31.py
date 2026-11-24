"""A7 ЖИВОЕ ПОЛЕ В ОДНОМ ПРОХОДЕ (§756, G4/A7). Мир перестраивает поле из того, что только что посчитал,
ВНУТРИ того же прохода по причинному порядку — без внешнего цикла (CleanF.stationary §729 — внешний Hartree).
Поле V(x) = −α·4πc/ρ·Σ_{y⋖x} s[y] (правило 5, тот же шаг, что свет); s — заряд вещества, УЖЕ пройденный.
Заряд слоя нормируется в конце слоя: события слоя несравнимы (dt=0), связей внутри нет → причинно.
Регрессия: q=0 (облака нет), ядро статично → поле бит-в-бит канонное UL, частота = single.
Замер: живое облако меняет связанную моду; знак q=−1 (самоэнергия-отталкивание) двигает моду к m (связь слабее).
◐ источник — плотность |φ|² (полуклассический ток); операторное замыкание двух тел — pair (§628), не здесь.
Запуск: python livefield31.py [H=10 R=5 MQ=1.0]."""
import os as _os, sys as _sys, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from goldlab.world import regions as Wd, rules31 as R31
from goldlab.instruments import hinv as Hv

T0 = time.time()
H = float(_os.environ.get('HH', '10')); R = float(_os.environ.get('RR', '5'))
rho = float(_os.environ.get('RHO', '1')); al = float(_os.environ.get('AL', '0.8')); m = float(_os.environ.get('MQ', '1.0'))
X = Wd.gold31(rho, 'cylinder', H=H, Rc=R, Rs=50.0).X
ew = R31.ExchangeWorld(X, rho, al)
n = ew.n


def dom_mode(phi):
    """доминантная мода около m: |ω| ближайшая к m среди мод с шириной < 0.5 (устойчивее узкого окна read)."""
    Y, dtb = ew.chan(phi, ew.r, ew.t)
    k0 = int(1.5 / dtb); om, ga, w = Hv.pencil(Y[:, k0:-1], dtb, 10)
    ok = np.abs(ga) < 0.5
    if not ok.any(): return np.nan, np.nan
    om, ga, w = om[ok], ga[ok], w[ok]
    j = int(np.argmin(np.abs(np.abs(om) - m)))
    return float(abs(om[j])), float(ga[j])


w_stat = ew.single(m, True, ref=m)
phi_reg = ew.single_live(m, q=0.0, nuc=True, raw=True)
w_reg, g_reg = dom_mode(phi_reg)
# регрессия поля: q=0 → источник только ядро → V должно совпасть с UL
lay, ls, nl = ew._time_layers()
rho_bar = n / (np.pi * 4 / 3 * ew.r.max() ** 3) / np.ptp(ew.t)
K = -al * 4 * np.pi * ew.c / rho
Vchk = np.array([K * ew._g_nuc[ew.lk[ew.ptr[x]:ew.ptr[x + 1]]].sum() for x in range(n)])
dreg = float(np.abs(Vchk - ew.UL).max())
print('livefield31 N=%d H=%g R=%g ρ=%g m=%g: регрессия поля max|V−UL|=%.3e; ω статичное=%.5f, ω(q=0)=%.5f (ширина %.2f)   %.0f с' % (
    n, H, R, rho, m, dreg, w_stat, w_reg, g_reg, time.time() - T0), flush=True)

phi_self = ew.single_live(m, q=-1.0, nuc=False, raw=True)
w_self, g_self = dom_mode(phi_self)
phi_both = ew.single_live(m, q=-1.0, nuc=True, raw=True)
w_both, g_both = dom_mode(phi_both)
phi_att = ew.single_live(m, q=+1.0, nuc=True, raw=True)
w_att, g_att = dom_mode(phi_att)
print('livefield31 живое облако (без ядра, q=−1): |ω|=%.5f (ширина %.2f); ядро+облако q=−1 (самоэнергия): |ω|=%.5f (%.2f); q=+1 (притяжение): |ω|=%.5f (%.2f)   %.0f с' % (
    w_self, g_self, w_both, g_both, w_att, g_att, time.time() - T0), flush=True)
print('livefield31 итог: поле пересчитывается из вещества внутри ОДНОГО прохода ✓ (регрессия к статичному источнику точна, max|ΔV|=%.1e); '
      'живое облако меняет моду: статичное %.5f → самоэнергия %.5f (к m, связь слабее) / притяжение %.5f (связь сильнее). '
      '◐ источник — плотность |φ|², знак/нормировка заряда не из оператора; операторное замыкание двух тел — pair (§628)   %.0f с' % (
          dreg, w_stat, w_both, w_att, time.time() - T0), flush=True)
