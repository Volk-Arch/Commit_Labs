"""Трек 3+1, кристалл-показ (G23): двухщелевой опыт на причинном кристалле (`ExchangeWorld.packet_march`).
Перенос решёточного `twoslit31` на единый движок: 4D-кристалл `regions.gold31(shape='box', ρ=2)`,
два последовательных прохода того же причинного пропагатора `packet_march` (принцип Гюйгенса на событиях щелей):
(1) свободный пакет летит на стенку z=0; (2) события кристалла внутри открытых щелей переизлучают в область z>0.
Контроли: одна щель (полос нет) и закрытая стенка (утечка строго 0).
Экран: демодуляция по частоте пакета ω=√(k₀²+m²) + контроль сырого |ψ|²; эталон — дифракция Кирхгофа.
Запуск: python twoslit_crystal31.py; VOLSAVE=<npz>."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world import regions as Wd
from goldlab.world.engine import ExchangeWorld
from goldlab.instruments.packet import frames_from_crystal, kirchhoff_ref, fringe_visibility


if __name__ == '__main__':
    T0 = time.time()
    rho = float(os.environ.get('RHO', '2.0'))
    m = float(os.environ.get('MM', '0.5')); k0 = float(os.environ.get('K0', '1.2'))
    om = math.hypot(k0, m); v = k0 / om; lam = 2 * math.pi / k0
    d_slit = float(os.environ.get('DSLIT', '5.0')); w_slit = float(os.environ.get('WSLIT', '1.6')); z_wall = 0.0; z_screen = 10.0; D_dist = z_screen - z_wall
    dx_fringe = lam * D_dist / d_slit

    box = [(0.0, 22.0), (-10.0, 10.0), (-2.0, 2.0), (-5.0, 13.0)]
    X = Wd.gold31(rho, 'box', box=box).X
    ew = ExchangeWorld(X, rho, 0.8, field=False)
    t = ew.t; xyz = ew.X[:, 1:]

    sig_x = 6.0; sig_z = 2.5; z0 = -3.5; strip = 6.0
    z_exp = z0 + v * t
    env = np.exp(-xyz[:, 0] ** 2 / (4 * sig_x ** 2) - (xyz[:, 2] - z_exp) ** 2 / (4 * sig_z ** 2))
    early = (t < strip) & (xyz[:, 2] < z_wall - 0.5)
    src0 = np.where(early, env * np.exp(1j * (k0 * xyz[:, 2] - om * t)), 0.0)

    in_wall = (xyz[:, 2] >= z_wall - 0.8) & (xyz[:, 2] <= z_wall + 0.8)
    phi_inc = ew.packet_march(m, src0, dst_mask=(xyz[:, 2] <= z_wall + 0.8))
    in_L = in_wall & (np.abs(xyz[:, 0] + d_slit / 2) <= w_slit / 2)
    in_R = in_wall & (np.abs(xyz[:, 0] - d_slit / 2) <= w_slit / 2)
    after = xyz[:, 2] > z_wall + 0.8

    def run_open(op):
        ap = np.zeros(ew.n, bool)
        if op[0]: ap |= in_L
        if op[1]: ap |= in_R
        out = phi_inc.copy()
        out[after] = ew.packet_march(m, np.where(ap, phi_inc, 0.0), dst_mask=after)[after]
        return out

    p2 = run_open((1, 1)); p1 = run_open((1, 0)); p0 = run_open((0, 0))

    scr = (np.abs(xyz[:, 2] - z_screen) < 1.0) & (t > 10.0)
    xg = np.linspace(-9.0, 9.0, 73)
    xs_ = xyz[scr, 0]; ts_ = t[scr]; zs_ = xyz[scr, 2]
    K = np.exp(-0.5 * ((xg[:, None] - xs_[None, :]) / 0.6) ** 2)
    Ksum = np.maximum(K.sum(1), 1e-12)

    def prof_demod(p):
        val = p[scr] * np.exp(1j * (om * ts_ - k0 * (zs_ - z_screen)))
        return np.abs((K @ val) / Ksum) ** 2

    def prof_raw(p):
        return (K @ (np.abs(p[scr]) ** 2)) / Ksum

    I2 = prof_demod(p2); I1 = prof_demod(p1); I0 = prof_demod(p0)
    I2_raw = prof_raw(p2)
    ref2 = kirchhoff_ref(xg, np.array([0.0]), D_dist, d_slit, w_slit, 3.0, k0, sig_z, (1, 1))
    ref1 = kirchhoff_ref(xg, np.array([0.0]), D_dist, d_slit, w_slit, 3.0, k0, sig_z, (1, 0))
    c2 = float(np.corrcoef(I2, ref2)[0, 1]); c1 = float(np.corrcoef(I1, ref1)[0, 1])
    c2_raw = float(np.corrcoef(I2_raw, ref2)[0, 1])
    mx = I2[np.abs(xg) < 1.5].max()
    mn = I2[(np.abs(xg) > 1.5) & (np.abs(xg) < 0.7 * dx_fringe + 1.0)].min()
    vis = float((mx - mn) / (mx + mn))
    leak = float(I0.max() / max(I2.max(), 1e-30))
    print('две щели на кристалле 3+1 (N=%d, ρ=%g, k₀=%g, λ=%.2f, d=%g, D=%g, шаг полос %.2f): '
          'корреляция Кирхгофа две щели %.4f (сырой %.4f), одна щель %.4f; видность %.3f; утечка %.1e   %.0f с' % (
              ew.n, rho, k0, lam, d_slit, D_dist, dx_fringe, c2, c2_raw, c1, vis, leak, time.time() - T0), flush=True)

    if os.environ.get('VOLSAVE'):
        nf = int(os.environ.get('NF', '9'))
        ts = np.linspace(3.0, 19.0, nf)
        bounds = [(-10.0, 10.0), (-2.0, 2.0), (-5.0, 13.0)]
        shape = (40, 10, 36)
        fr = frames_from_crystal(ew.X, p2, ts, 0.9, bounds, shape)
        # Стенка со щелями на регулярной сетке (для 3D показа)
        gx = np.linspace(-10.0, 10.0, shape[0]); gz = np.linspace(-5.0, 13.0, shape[2])
        wall = np.zeros(shape, bool)
        izw = np.abs(gz - z_wall) <= 0.6
        open_x = (np.abs(gx + d_slit / 2) <= w_slit / 2) | (np.abs(gx - d_slit / 2) <= w_slit / 2)
        wall[:, :, izw] = ~open_x[:, None, None]
        np.savez_compressed(os.environ['VOLSAVE'], frames=fr, times=ts, wall=wall, x=xg, Ix2=I2, ref2=ref2, Ix1=I1, ref1=ref1)
