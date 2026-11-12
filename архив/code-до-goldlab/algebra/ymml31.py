"""Трек 3+1, блок 11: петли кварк — антикварк и барионные петли многоуровневым чтением (журнал `track31-doc` §25; `instruments31.ym_multilevel`).
Мир — тот же SU(3) на решётке счёта, что `ym31` (действие Вильсона, тепловая ванна). Чтение: слои толщины 2, границы фиксированы, внутри — n_inner проходов;
тензоры временных линий усредняются в слое и перемножаются (Люшер — Вайс) — шум бариона на больших T падает экспоненциально.
Сохраняет W[конфигурация, R, T] и W3[…] с T = 2n (шаг 2) в SAVE=…npz каждые 5 конфигураций; читать — `ylaw31.py`."""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import ym_cold, ym_heatbath, ym_reunit, ym_plaquette, ym_multilevel, YM_PLAQ

if __name__ == '__main__':
    T0 = time.time(); L = int(os.environ.get('L', '12')); beta = float(os.environ.get('BETA', '5.7')); nth = int(os.environ.get('NTH', '150'))
    nconf = int(os.environ.get('NCONF', '100')); nsk = int(os.environ.get('NSKIP', '5')); ninn = int(os.environ.get('NINNER', '40')); nhit = int(os.environ.get('NHIT', '4'))
    Rs = [int(v) for v in os.environ.get('RS', '1,2,3,4,5').split(',')]; rng = np.random.default_rng(int(os.environ.get('SEED', '1'))); U = ym_cold(L)
    for k in range(nth):
        U = ym_heatbath(U, beta, rng)
        if k % 20 == 19: U = ym_reunit(U)
    print('SU(3) %d⁴, β = %g: термализация %d; плакет %.4f (эталон %.4f); многоуровневое чтение: слои по 2, внутри %d проходов (+ multihit %d), R = %s   %.0f с'
          % (L, beta, nth, ym_plaquette(U), YM_PLAQ.get(beta, float('nan')), ninn, nhit, Rs, time.time() - T0), flush=True)
    Ws, W3s, Ps = [], [], []
    for c in range(nconf):
        for k in range(nsk): U = ym_heatbath(U, beta, rng)
        U = ym_reunit(U); Ps.append(ym_plaquette(U))
        W3, Wq = ym_multilevel(U, beta, rng, Rs, n_inner=ninn, nhit=nhit)
        w = np.full((max(Rs) + 1, L), np.nan); w3 = np.full((max(Rs) + 1, L), np.nan)
        w[:, 2::2][:, :W3.shape[1] - 1] = Wq[:, 1:]; w3[:, 2::2][:, :W3.shape[1] - 1] = W3[:, 1:]
        Ws.append(w); W3s.append(w3)
        if c % 5 == 4:
            print('   конфигураций %d   %.0f с' % (c + 1, time.time() - T0), flush=True)
            if os.environ.get('SAVE'): np.savez(os.environ['SAVE'], W=np.array(Ws), W3=np.array(W3s), P=np.array(Ps), L=L, beta=beta, MH=-ninn, NHIT=nhit, TSTEP=2)
