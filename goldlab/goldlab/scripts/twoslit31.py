"""Трек 3+1, показ и проверка: двухщелевой опыт на решётке счёта (журнал `track31-doc` §26; `instruments31.two_slit`).
Пакет (импульс k₀ вдоль z) на решётке счёta идёт на стенку с двумя щелями; кинетика — точный импульс решётки, шаг — расщепление; экран — поток j_z через плоскость,
накопленный за всё время. Контроль — одна щель (полос нет). Эталон — дифракция Кирхгофа от тех же щелей (сумма e^{ikr}/r по точкам щелей, с наклоном),
усреднённая по распределению импульсов пакета вдоль пучка; читаем тем же способом (полоса |y| ≤ 3 на экране)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.physics.lattice_qm import two_slit
def kirchhoff(x, ys, zD, d, w, hgt, k0, s_par, open_=(1, 1), nk=9):
    """I(x) на экране (средн. по y из ys): Σ по точкам щелей e^{ikr}/r·(1 + cos θ)/2; спектр пакета вдоль z — гаусс ширины 1/(2σ_∥)."""
    ks = k0 + np.linspace(-2, 2, nk) / (2 * s_par); wk = np.exp(-0.5 * ((ks - k0) * 2 * s_par) ** 2); wk /= wk.sum()
    ax = np.arange(-w / 2, w / 2 + 1e-9, 0.5); ay = np.arange(-hgt / 2, hgt / 2 + 1e-9, 0.5); out = np.zeros(len(x))
    cen = [c for c, o in zip((-d / 2, d / 2), open_) if o]
    for k, wt in zip(ks, wk):
        for yy in ys:
            A = np.zeros(len(x), complex)
            for c in cen:
                px = (c + ax)[:, None, None]; py = ay[None, :, None]; r = np.sqrt((x[None, None, :] - px) ** 2 + (yy - py) ** 2 + zD ** 2)
                A += (np.exp(1j * k * r) / r * (1 + zD / r) / 2).sum((0, 1))
            out += wt * np.abs(A) ** 2
    return out

def peaks(x, I, lo=0.2):
    i = [j for j in range(1, len(I) - 1) if I[j] > I[j - 1] and I[j] >= I[j + 1] and I[j] > lo * I.max()]
    return np.array([x[j] + 0.5 * (I[j - 1] - I[j + 1]) / (I[j - 1] - 2 * I[j] + I[j + 1]) for j in i])        # парабола по трём точкам

if __name__ == '__main__':
    T0 = time.time(); g = lambda k, d: float(os.environ.get(k, d))
    Nx, Ny, Nz = int(g('NX', 160)), int(g('NY', 48)), int(g('NZ', 160)); m, k0, d, w, hgt = g('M', 1), g('K0', 1.5), g('D', 12), g('W', 3), g('HGT', 16)
    zw, zs, sp, sz, z0 = g('ZW', -20), g('ZS', 50), g('SPERP', 16), g('SPAR', 10), g('Z0', -55); nf = int(g('NF', 0)); wt = int(g('WT', 10)); out = {}
    for lab, op in (('две щели', (1, 1)), ('одна щель (левая)', (1, 0)), ('стенка без щелей (утечка)', (0, 0))):
        r = two_slit(Nx, Ny, Nz, m, k0, d, w, hgt, zw, zs, sp, sz, z0, nframes=nf if op == (1, 1) else 0, open_=op, wall_t=wt)
        x = r['x'].astype(float); band = np.abs(r['y']) <= 3; Ix = r['I'][:, band].mean(1); D = zs - (zw + wt)
        if op == (0, 0):
            out[lab] = (r, Ix, None); print('%s (толщина стенки %d): прошло %.2e — точный импульс решётки нелокален, тонкая стенка «пропускает» (при толщине 2 — 8·10⁻³)   %.0f с' % (lab, wt, r['through'], time.time() - T0), flush=True); continue
        ref = kirchhoff(x, r['y'][band].astype(float), D, d, w, hgt, k0, sz, op)
        c = np.corrcoef(Ix, ref)[0, 1]; pk = peaks(x, Ix); pr = peaks(x, ref)
        out[lab] = (r, Ix, ref)
        print('%s: решётка %d×%d×%d, k₀ = %g (λ = %.3f), щели d = %g, w = %g, h = %g, стенка %d; до экрана %g; шагов %d; прошло через экран %.4f   %.0f с'
              % (lab, Nx, Ny, Nz, k0, 2 * math.pi / k0, d, w, hgt, wt, D, r['steps'], r['through'], time.time() - T0), flush=True)
        print('   картина (полоса |y| ≤ 3) против Кирхгофа: корреляция %.4f; максимумы решётка: %s; Кирхгоф: %s' % (c, ' '.join('%.1f' % v for v in pk), ' '.join('%.1f' % v for v in pr)), flush=True)
        if op == (1, 1):
            cen = np.abs(pk) < 0.6 * Nx / 2; dk = np.diff(np.sort(pk[cen])).mean() if cen.sum() > 2 else float('nan'); dr = np.diff(np.sort(pr[np.abs(pr) < 0.6 * Nx / 2])).mean()
            mx = Ix[np.abs(x) < 3].max(); mn = Ix[(np.abs(x) > 3) & (np.abs(x) < 0.5 * dr + 3)].min(); vis = (mx - mn) / (mx + mn)
            print('   шаг полос: решётка %.2f, Кирхгоф %.2f (λD/d = %.2f); видность центральной полосы %.3f   %.0f с' % (dk, dr, 2 * math.pi / k0 * D / d, vis, time.time() - T0), flush=True)
    if os.environ.get('VOLSAVE'):
        r, Ix, ref = out['две щели']; r1, Ix1, ref1 = out['одна щель (левая)']
        np.savez_compressed(os.environ['VOLSAVE'], frames=np.array([f for _, f in r['frames']], dtype=np.float32), times=np.array([t for t, _ in r['frames']]),
                            wall=r['wall'], I2=r['I'], I1=r1['I'], x=r['x'], y=r['y'], Ix2=Ix, ref2=ref, Ix1=Ix1, ref1=ref1)
