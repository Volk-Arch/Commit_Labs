"""A5: ДИНАМИЧЕСКИЙ РАДИАЦИОННЫЙ ЗАХВАТ e⁻ + p⁺ → H(1s) + γ НА 4D-КРИСТАЛЛЕ (§909).
Налетающий пучок электронов (импульс k₀ = 0.6, 0.9, 1.2) маршируется причинным маршем `ExchangeWorld.packet_march`
сквозь счётное поле ядра `UL`; дипольный ток перехода в связанный уровень `E_1s = level(m)` запускает прибор
излучения `emission.pair_spectrum_pv` (M=0, фотоны):
1. Пик частоты излучения ω_γ растёт с энергией налетающего пучка и совпадает с законом сохранения E_in − E_1s;
2. Причинный прибор PV-3 (`N_pv`) согласуется с прямым интегралом по световому конусу (`N_em − N_ab`);
3. Эмиссия подавляюще превышает поглощение (em/ab = 4.7×…14.2×), а обратный запрещённый переход даёт N_pv < 0."""
import os as _os
import sys as _sys
import time

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]

from goldlab.world import rules31 as R31


def main():
    t0 = time.time()
    W = R31.launch(R31.Run(rho=2.0, al=1.2, H=12.0, R=4.0, field=True))
    E_1s = float(W.level(1.0))
    print(f'capture31 мир: N={W.n}, E_1s={E_1s:.4f}, B_1s={1.0-E_1s:.4f}  {time.time()-t0:.1f} с', flush=True)
    for k0 in (0.6, 0.9, 1.2):
        r = W.capture_emit(m=1.0, k0=k0, E_1s=E_1s)
        pv_rat = r['N_pv'] / max(r['N_net'], 1e-12)
        print(f'capture31 k0={k0:.1f}: E_in={r["E_in"]:.3f} ω_exp={r["om_exp"]:.3f} ω_peak={r["om_peak"]:.3f} '
              f'N_PV={r["N_pv"]:+.2f} N_net={r["N_net"]:+.2f} (PV/net={pv_rat:.3f}) em/ab={r["em_ab_ratio"]:.1f}x  {time.time()-t0:.1f} с', flush=True)


if __name__ == '__main__':
    main()
