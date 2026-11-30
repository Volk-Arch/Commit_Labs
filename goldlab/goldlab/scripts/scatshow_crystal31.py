"""Трек 3+1, кристалл-показ (G23): рассеяние пакета на центре Юкавы на причинном кристалле (`ExchangeWorld.packet_march`).
Перенос решёточного `scatshow31` на единый движок: 4D-кристалл ядра `regions.gold31(shape='box')`,
марш по слоям времени `packet_march` (свободный + с векторной вставкой B = −(2ωV − V²)/ρ, как канон `level()`).
Меряется: дрейф центра пакета ⟨z⟩(t) против v·t (инерция C8), рост и сферическое расширение рассеянной волны ψ − ψ_своб,
сечение рассеяния против борновского эталона КГ для того же потенциала. Для студии — 3D-кадры |ψ|² и рассеянной волны.
Запуск: python scatshow_crystal31.py; VOLSAVE=<npz>."""
import os, sys, math, time
import numpy as np
from scipy.integrate import quad
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world import regions as Wd
from goldlab.world.engine import ExchangeWorld
from goldlab.instruments.packet import frames_from_crystal


def born_kg_yukawa(m, k0, g_pot, mu_pot, a_core):
    """Борновское полное сечение Клейна–Гордона для сглаженного Юкавы V(r)=g·e^{−μr}/√(r²+a²): f_B(q)=−(2ω/4π)Ṽ(q)."""
    om = math.hypot(k0, m)
    def vtilde(q):
        if q < 1e-6:
            return quad(lambda r: 4 * math.pi * r * r * g_pot * math.exp(-mu_pot * r) / math.hypot(r, a_core), 0, 40)[0]
        return quad(lambda r: 4 * math.pi * r * math.sin(q * r) / q * g_pot * math.exp(-mu_pot * r) / math.hypot(r, a_core), 0, 40, limit=200)[0]
    th = np.linspace(0, math.pi, 181); q = 2 * k0 * np.sin(th / 2)
    f = np.array([-2 * om / (4 * math.pi) * vtilde(qv) for qv in q])
    return float(2 * math.pi * np.trapezoid(f * f * np.sin(th), th))


if __name__ == '__main__':
    T0 = time.time()
    rho = float(os.environ.get('RHO', '1.0'))
    m = float(os.environ.get('MM', '1.0')); k0 = float(os.environ.get('K0', '1.0'))
    g_pot = float(os.environ.get('GPOT', '0.4')); mu_pot = float(os.environ.get('MU', '0.5')); a_core = 0.35
    om = math.hypot(k0, m); v = k0 / om
    box = [(0.0, 22.0), (-7.0, 7.0), (-7.0, 7.0), (-8.0, 12.0)]
    X = Wd.gold31(rho, 'box', box=box).X
    ew = ExchangeWorld(X, rho, 0.8, field=False)
    t = ew.t; xyz = ew.X[:, 1:]

    sig_perp = 2.5; sig_par = 2.5; z0 = -5.5; strip = 3.5
    z_exp = z0 + v * t
    env = np.exp(-(xyz[:, 0] ** 2 + xyz[:, 1] ** 2) / (4 * sig_perp ** 2) - (xyz[:, 2] - z_exp) ** 2 / (4 * sig_par ** 2))
    src = np.where(t < strip, env * np.exp(1j * (k0 * xyz[:, 2] - om * t)), 0.0)

    rad = np.linalg.norm(xyz, axis=1)
    V = g_pot * np.exp(-mu_pot * rad) / np.sqrt(rad ** 2 + a_core ** 2)
    B = -(2 * om * V - V * V) / rho

    pf = ew.packet_march(m, src, B=None)
    ps_full = ew.packet_march(m, src, B=B)
    ps = ps_full - pf

    # Проверка скорости пакета и рассеянной волны по временным окнам
    t_early, t_late = 7.5, 16.5
    def window_stats(tc, hw=0.8):
        msk = np.abs(t - tc) <= hw
        wf = np.abs(pf[msk]) ** 2; ws = np.abs(ps[msk]) ** 2
        Pf = float(wf.sum()); Ps = float(ws.sum())
        zf = float((wf * xyz[msk, 2]).sum() / max(Pf, 1e-30))
        rs = float(np.sqrt((ws * (xyz[msk] ** 2).sum(1)).sum() / max(Ps, 1e-30)))
        inner = (xyz[msk, 0] ** 2 + xyz[msk, 1] ** 2) < 2.0 ** 2
        flu = (float(wf[inner].sum()) / (math.pi * 4.0)) / max(Pf, 1e-30)
        return zf, Ps / max(Pf, 1e-30), (Ps / max(Pf, 1e-30)) / max(flu, 1e-30), rs

    ze, frac_e, sig_e, rs_e = window_stats(t_early)
    zl, frac_l, sig_l, rs_l = window_stats(t_late)
    v_meas = (zl - ze) / (t_late - t_early)
    sig_ref = born_kg_yukawa(m, k0, g_pot, mu_pot, a_core)
    print('рассеяние на кристалле 3+1 (N=%d, ρ=%g, m=%g, k₀=%g): v_пакета=%.3f (ожид %.3f, %.3f); '
          'рассеянная доля %.4f→%.4f, ⟨r_s⟩=%.2f→%.2f; сечение %.2f против Борна КГ %.2f (%.3f)   %.0f с' % (
              ew.n, rho, m, k0, v_meas, v, v_meas / v, frac_e, frac_l, rs_e, rs_l, sig_l, sig_ref, sig_l / sig_ref, time.time() - T0), flush=True)

    if os.environ.get('VOLSAVE'):
        nf = int(os.environ.get('NF', '9'))
        ts = np.linspace(4.5, 19.5, nf)
        bounds = [(-7.0, 7.0), (-7.0, 7.0), (-8.0, 12.0)]
        shape = (28, 28, 36)
        fr = frames_from_crystal(ew.X, ps_full, ts, 0.9, bounds, shape)
        fr_s = frames_from_crystal(ew.X, ps, [t_late], 1.0, bounds, shape)
        all_fr = np.concatenate([fr, fr_s], axis=0)
        all_ts = np.r_[ts, -1.0]
        np.savez_compressed(os.environ['VOLSAVE'], frames=all_fr, times=all_ts, shape=np.array(shape), bounds=np.array(bounds))
