"""Трек 3+1, кристалл-показ (G23): двухщелевой опыт с наблюдателем и стирателем на причинном кристалле (`ExchangeWorld.packet_march`).
Перенос решёточного `observer31` на единый движок: 2-компонентный спинор на том же 4D-кристалле `twoslit_crystal31`;
в левой щели поле поворачивает спин вокруг оси x на угол θ (метка пути), правая щель спин не трогает.
Без чтения метки картина I₀ = tr F гаснет по Энглерту V² + D² ≤ 1; при чтении метки вдоль y (стиратель)
в обеих половинах полосы и антиполосы возвращаются, а их сумма точно равна I₀.
Запуск: python observer_crystal31.py; VOLSAVE=<npz>."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world import regions as Wd
from goldlab.world.engine import ExchangeWorld
from goldlab.instruments.packet import frames_from_crystal, interference_visibility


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

    # Линейность пропагатора: 2 независимые волны от левой (pL) и правой (pR) щелей!
    # Спинор после щелей при повороте в левой на угол θ: ψ(x) = pL(x)|θ⟩ + pR(x)|↑⟩ — тождественно 2-комп. packet_march!
    pL_full = ew.packet_march(m, np.where(in_L, phi_inc, 0.0), dst_mask=after)
    pR_full = ew.packet_march(m, np.where(in_R, phi_inc, 0.0), dst_mask=after)

    scr = (np.abs(xyz[:, 2] - z_screen) < 1.0) & (t > 10.0)
    xg = np.linspace(-9.0, 9.0, 73)
    xs_ = xyz[scr, 0]; ts_ = t[scr]; zs_ = xyz[scr, 2]
    K = np.exp(-0.5 * ((xg[:, None] - xs_[None, :]) / 0.6) ** 2)
    Ksum = np.maximum(K.sum(1), 1e-12)
    phase_demod = np.exp(1j * (om * ts_ - k0 * (zs_ - z_screen)))

    # Демодулированные комплексные амплитуды A_L(x) и A_R(x) на экране
    AL = (K @ (pL_full[scr] * phase_demod)) / Ksum
    AR = (K @ (pR_full[scr] * phase_demod)) / Ksum

    up = np.array([1.0, 0.0], complex)
    ep = np.array([1.0, 1j]) / math.sqrt(2); em = np.array([1.0, -1j]) / math.sqrt(2)
    I_env = np.abs(AL) ** 2 + np.abs(AR) ** 2
    ths = [float(v_) for v_ in os.environ.get('THS', '0,0.5,1,1.4').split(',')]
    save = {}
    for th in ths:
        ang = th * math.pi
        sL = np.array([math.cos(ang / 2), -1j * math.sin(ang / 2)], complex)
        psi_s = AL[:, None] * sL[None, :] + AR[:, None] * up[None, :]
        F = np.einsum('xa,xb->xab', psi_s, psi_s.conj())
        psiL = AL[:, None] * sL[None, :]
        FL = np.einsum('xa,xb->ab', psiL, psiL.conj())
        rhoL = FL / np.trace(FL).real
        Dd = float(0.5 * np.abs(np.linalg.eigvalsh(rhoL - np.outer(up, up.conj()))).sum())

        I0 = np.einsum('xaa->x', F).real
        Ip = np.einsum('a,xab,b->x', ep.conj(), F, ep).real
        Im = np.einsum('a,xab,b->x', em.conj(), F, em).real
        V0 = interference_visibility(I0, I_env, xg, dx_fringe)
        Vp = interference_visibility(Ip, 0.5 * I_env, xg, dx_fringe)
        Vm = interference_visibility(Im, 0.5 * I_env, xg, dx_fringe)
        serr = float(np.abs(Ip + Im - I0).max() / max(I0.max(), 1e-30))
        print('θ = %.2fπ: метка левой щели ⟨↑|ρ_L|↑⟩ = %.3f; различимость D = %.3f; видность V = %.3f; '
              'V² + D² = %.3f (≤ 1); стиратель: V₊ = %.3f, V₋ = %.3f; сумма = %.1e   %.0f с' % (
                  th, rhoL[0, 0].real, Dd, V0, V0 ** 2 + Dd ** 2, Vp, Vm, serr, time.time() - T0), flush=True)
        save['th%g' % th] = np.stack([I0, Ip, Im])

    if os.environ.get('VOLSAVE'):
        nf = int(os.environ.get('NF', '9'))
        ts = np.linspace(3.0, 19.0, nf)
        bounds = [(-10.0, 10.0), (-2.0, 2.0), (-5.0, 13.0)]
        shape = (40, 10, 36)
        # 3D кадры при θ = π: |ψ|² = |ψ_inc|² до стенки, |pL|² + |pR|² за стенкой (ортогональные спины!)
        p_pi = np.zeros((ew.n, 2), np.complex64)
        p_pi[~after, 0] = phi_inc[~after]
        p_pi[after, 0] = pR_full[after]
        p_pi[after, 1] = -1j * pL_full[after]
        fr = frames_from_crystal(ew.X, p_pi, ts, 0.9, bounds, shape)
        gx = np.linspace(-10.0, 10.0, shape[0]); gz = np.linspace(-5.0, 13.0, shape[2])
        wall = np.zeros(shape, bool); izw = np.abs(gz - z_wall) <= 0.6
        open_x = (np.abs(gx + d_slit / 2) <= w_slit / 2) | (np.abs(gx - d_slit / 2) <= w_slit / 2)
        wall[:, :, izw] = ~open_x[:, None, None]
        np.savez_compressed(os.environ['VOLSAVE'], x=xg, ths=np.array(ths), dx=dx_fringe, frames=fr, times=ts, wall=wall, **save)
