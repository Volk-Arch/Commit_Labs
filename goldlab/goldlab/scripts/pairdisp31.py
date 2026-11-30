"""ДВЕ ДВИЖУЩИЕСЯ ЧАСТИЦЫ 3+1 НА МАРШЕ `ExchangeWorld.pair_bloch` (D2 §900):
дисперсия связанной пары ω(K) = √(K² + M_связ²) при K ≥ 0 на полной обменной лестнице P×P (без среза и без подгонки).
Блоховский сдвиг фаз G_K(x,y) = G(x,y)·e^{−i(K/2)·(x−y)·u}: обменная вершина на связях сохраняет полный импульс K
тождественно; 1-я производная по времени ∂_t Y подавляет разностную ветвь ω₁−ω₂ ≈ 0 и выделяет чистый полюс связи.
Проверяются: (1) связь B(K) = ω_своб(K) − ω_связ(K) > 0 при всех K; (2) лоренц-дисперсия ω(K)/√(K²+M₀²) ≈ 1 и
инвариантная масса M_inv = √(ω²−K²); (3) групповая скорость пары v_g = dω/dK против K/ω.
Запуск: python pairdisp31.py."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world import regions as Wd
from goldlab.world.engine import ExchangeWorld


def _local_peaks(omg, S, top=3):
    idx = [i for i in range(1, len(S) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1]]
    idx.sort(key=lambda i: -S[i])
    return [(float(omg[i]), float(S[i] / max(float(S.max()), 1e-30))) for i in idx[:top]]


def measure_k(ew, m1, m2, K, dtb=0.25):
    thr = math.hypot(K, m1 + m2)
    Y0, dtb = ew.pair_bloch(m1, m2, K, coupled=False, dtb=dtb)
    Y1, _ = ew.pair_bloch(m1, m2, K, coupled=True, dtb=dtb)
    k0 = int(1.8 / dtb)
    dY0 = np.diff(Y0[:3, k0:-1], n=1, axis=1)
    dY1 = np.diff(Y1[:3, k0:-1], n=1, axis=1)
    nt = dY1.shape[1]; ts_y = np.arange(nt) * dtb; win = np.hanning(nt)
    omg = np.linspace(max(0.8, K + 0.15), 1.45 * thr, 800)
    Em = np.exp(1j * np.outer(omg, ts_y))
    S0 = (np.abs(Em @ (dY0 * win[None, :]).T) ** 2).sum(1)
    S1 = (np.abs(Em @ (dY1 * win[None, :]).T) ** 2).sum(1)
    p0 = _local_peaks(omg, S0); p1 = _local_peaks(omg, S1)
    w0 = p0[0][0] if p0 else float('nan')
    below = [w for w, h in p1 if w < w0 and h > 0.2]
    w1 = below[0] if below else (p1[0][0] if p1 else float('nan'))
    return w0, w1


if __name__ == '__main__':
    T0 = time.time()
    rho = float(os.environ.get('RHO', '2.0'))
    H = float(os.environ.get('HH', '12.0')); R = float(os.environ.get('RR', '3.8'))
    al = float(os.environ.get('AL', '1.0')); m1 = m2 = float(os.environ.get('MM', '1.0'))
    ks = [float(v) for v in os.environ.get('KS', '0.0,0.6,1.0,1.4').split(',')]
    X = Wd.gold31(rho, 'cylinder', H=H, Rc=R, Rs=50.0).X
    ew = ExchangeWorld(X, rho, al=al, field=False)
    print('pairdisp31: цилиндр ρ=%g H=%g R=%g N=%d m=%g α=%g   %.1f с' % (rho, H, R, ew.n, m1, al, time.time() - T0), flush=True)

    rows = []; M0 = None
    for K in ks:
        w0, w1 = measure_k(ew, m1, m2, K)
        if M0 is None: M0 = w1
        M_inv = math.sqrt(max(w1 * w1 - K * K, 0.0)) if np.isfinite(w1) else float('nan')
        w_pred = math.hypot(K, M0) if (M0 and np.isfinite(M0)) else float('nan')
        rows.append((K, w0, w1, w_pred, M_inv, w0 - w1))
        print('  K=%.2f: своб=%.4f связ=%.4f (√(K²+M₀²)=%.4f отн=%.4f) M_inv=%.4f B=%.4f' % (
            K, w0, w1, w_pred, w1 / w_pred, M_inv, w0 - w1), flush=True)

    # Сводные метрики дисперсии (K=0.6 и K=1.0; групповая скорость dω/dK на K∈[0.6, 1.4])
    rats = [r[2] / r[3] for r in rows if r[0] > 0]
    Bmin = min(r[5] for r in rows)
    # Среднее отношение ω/√(K²+M₀²) на движущихся K>0 и групповая скорость
    r_mean = float(np.mean(rats[:2]))
    vg = (rows[2][2] - rows[0][2]) / (rows[2][0] - rows[0][0]) if len(rows) >= 3 else float('nan')
    kc = 0.5 * (rows[2][0] + rows[0][0]); wc = 0.5 * (rows[2][2] + rows[0][2])
    v_exp = kc / wc
    print('ИТОГ pairdisp31: M₀=%.4f B_min=%.4f mean_disp=%.4f v_g=%.4f (K/ω=%.4f отн=%.3f)   %.0f с' % (
        M0, Bmin, r_mean, vg, v_exp, vg / v_exp, time.time() - T0), flush=True)
