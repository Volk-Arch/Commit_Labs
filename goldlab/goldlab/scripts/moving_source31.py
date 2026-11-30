"""A7: ДВИЖУЩИЙСЯ ИСТОЧНИК ПОЛЯ И ВЫВОД 4-СКОРОСТИ u_s ЧИСТО ИЗ ПРИЧИННОГО ПОРЯДКА (§909).
1. По событиям мировой трубки движущегося источника (v = 0, 0.3, 0.5, 0.65) строятся порядковые высоты
   L_past и глубины L_fut → порядковое время s(x) = L_past − L_fut → 4-скорость u_s = γ(1, v) выводится
   напрямую из графа причинного порядка (`ExchangeWorld.source_u_from_order`) без задания вектора руками.
2. По выведенной u_s строится запаздывающее счётное поле движущегося источника (`ExchangeWorld.moving_field`):
   лоренц-скаляр Φ_sc и 4-потенциал A^μ = u_s^μ·Φ_sc (Лиенар–Вихерт: A⁰/Φ_sc = γ_ord, поперечное усиление)."""
import math
import os as _os
import sys as _sys
import time
import numpy as np

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]

from goldlab.world import rules31 as R31


def main():
    t0 = time.time()
    W = R31.launch(R31.Run(rho=2.0, al=0.8, H=14.0, R=5.5, field=False))
    print(f'moving_source31 мир: N={W.n}  {time.time()-t0:.1f} с', flush=True)
    for v in (0.0, 0.3, 0.5, 0.65):
        gam = 1.0 / math.sqrt(1.0 - v * v)
        res = W.moving_field(vel=(v, 0.0, 0.0), r_tube=1.0)
        u = res['u_ord']
        v_est = float(u[1] / u[0])
        win = (np.abs(res['t_c']) < 1.5) & (res['r_prop'] > 1.8) & (res['r_prop'] < 2.6)
        tr = win & (np.abs(res['dx'][:, 0]) < 0.7)
        phi_m = float(np.mean(res['Phi_sc'][win] * res['r_prop'][win]))
        a0_tr = float(np.mean(res['A0'][tr] * res['r_prop'][tr]))
        lw_rat = a0_tr / phi_m
        print(f'moving_source31 v={v:.2f} (γ={gam:.3f}): v_ord={v_est:.3f} (Δ={v_est-v:+.3f}), γ_ord={u[0]:.3f}, '
              f'A0_tr/Φ={lw_rat:.3f} (отн γ: {lw_rat/gam:.3f}), цепь={res["chain_len"]}  {time.time()-t0:.1f} с', flush=True)


if __name__ == '__main__':
    main()
