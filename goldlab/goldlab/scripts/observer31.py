"""Трек 3+1, двухщелевой опыт с наблюдателем и стирателем на решётке счёта (журнал `track31-doc` §27; `instruments31.two_slit(marker=θ)`).
У частицы — спин; в левой щели поле поворачивает его вокруг x на угол θ (метка пути), правая щель метку не трогает. Метку никто не читает — картина = tr F;
полосы гаснут настолько, насколько метки путей различимы: V² + D² ≤ 1 (Энглерт), D — различимость меток (след. расстояние ρ_L и ρ_R = |↑⟩⟨↑|, ρ_L — из опыта
«только левая щель»). Стиратель: метку читают вдоль y (базис (|↑⟩ ± i|↓⟩)/√2) — в каждой половине полосы возвращаются (полосы и антиполосы), их сумма — картина
без полос. «Облако без полос» — это незнание метки, а не потеря волны."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.physics.lattice_qm import two_slit
def vis(x, I, dx):
    """видность полос: фурье-гармоника с периодом полос в окне |x| ≤ шаг (вес cos²) — 2|Σ I w e^{2πix/dx}| / Σ I w; полосы и антиполосы дают одно и то же."""
    w = np.where(np.abs(x) <= dx, np.cos(np.pi * x / (2 * dx)) ** 2, 0); return 2 * abs((I * w * np.exp(2j * np.pi * x / dx)).sum()) / (I * w).sum()

if __name__ == '__main__':
    T0 = time.time(); g = lambda k, d: float(os.environ.get(k, d))
    Nx, Ny, Nz = int(g('NX', 96)), int(g('NY', 32)), int(g('NZ', 96)); m, k0, d, w, hgt, wt = 1.0, 1.5, 12.0, 3.0, 12.0, 10
    zw, zs, sp, sz, z0 = -10, 30, 12, 8, -32; D = zs - (zw + wt); dx = 2 * math.pi / k0 * D / d
    ths = [float(v) for v in os.environ.get('THS', '0,0.5,1,1.4').split(',')]; up = np.array([1, 0], complex); ep = np.array([1, 1j]) / math.sqrt(2); em = np.array([1, -1j]) / math.sqrt(2)
    save = {}
    for th in ths:
        rL = two_slit(Nx, Ny, Nz, m, k0, d, w, hgt, zw, zs, sp, sz, z0, open_=(1, 0), wall_t=wt, marker=th * math.pi)
        FL = rL['F'].sum((0, 1)); rhoL = FL / np.trace(FL).real; ev = np.linalg.eigvalsh(rhoL - np.outer(up, up.conj())); Dd = 0.5 * np.abs(ev).sum()
        r = two_slit(Nx, Ny, Nz, m, k0, d, w, hgt, zw, zs, sp, sz, z0, open_=(1, 1), wall_t=wt, marker=th * math.pi, nframes=12 if th == 1.0 else 0)
        band = np.abs(r['y']) <= 2; F = r['F'][:, band].mean(1); x = r['x'].astype(float)
        I0 = np.einsum('xaa->x', F).real; Ip = np.einsum('a,xab,b->x', ep.conj(), F, ep).real; Im = np.einsum('a,xab,b->x', em.conj(), F, em).real
        V0, Vp, Vm = vis(x, I0, dx), vis(x, Ip, dx), vis(x, Im, dx)
        print('θ = %.2fπ: метка левой щели ⟨↑|ρ_L|↑⟩ = %.3f; различимость D = %.3f; видность без чтения метки V = %.3f; V² + D² = %.3f (≤ 1); стиратель (метка вдоль y): V₊ = %.3f, V₋ = %.3f; '
              'сумма половин = картина: %.1e   %.0f с' % (th, rhoL[0, 0].real, Dd, V0, V0 ** 2 + Dd ** 2, Vp, Vm, np.abs(Ip + Im - I0).max() / I0.max(), time.time() - T0), flush=True)
        save['th%g' % th] = np.stack([I0, Ip, Im]); save['F%g' % th] = r['F']
        if r['frames']: save['frames'] = np.array([f for _, f in r['frames']], dtype=np.float32); save['times'] = np.array([t for t, _ in r['frames']]); save['wall'] = r['wall']
    if os.environ.get('VOLSAVE'): np.savez_compressed(os.environ['VOLSAVE'], x=x, ths=np.array(ths), dx=dx, geo=np.array([Nx, Ny, Nz, d, w, hgt, zw, wt, zs, z0]), **save)
