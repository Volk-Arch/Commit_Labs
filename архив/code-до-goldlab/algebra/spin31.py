"""Трек 3+1, блок 4: спин — Дирак на узлах счёта (журнал `track31-doc` §9). Как кварки 1+1: импульс по оси — синк-производная (SLAC) на ровной цепочке узлов,
H = α·p + βm + U; море Дирака = знак спектра (без пар: положительные частоты свободного H). Оси узлов — своя кубическая симметрия кристалла (24 поворота куба,
`канон/04`), спин — её подъём в SU(2). Поле — Пуассон на тех же узлах (−Δ)⁻¹ (граница Дирихле). Эталон — тот же «без пар» Дирак на 3D-сетке (2-спинор
положительной частоты, Фурье), то же поле (полоса Кулона − 1/R), та же полоса |p| ≤ π/ā и стенка. Проверка — тонкая структура: 2p½ (2) против 2p3/2 (4)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import sici
import slice4 as S4, count3d as C3

SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.array([[1, 0], [0, -1]], complex)

def count_sites(B):
    """координата счёта (count3d): шкалирование расстояний из порядка → оптимальное сопоставление узлам Z³·ā."""
    nA = int(B['nA']); ic = int(B['ic']); rho_s = float(B['rho_s']); D = B['Dord']
    D = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, np.nan))); J = np.eye(nA) - 1.0 / nA; Bm = -0.5 * J @ (D ** 2) @ J
    w, U = np.linalg.eigh(Bm); xh = U[:, ::-1][:, :3] * np.sqrt(np.maximum(w[::-1][:3], 0)); xh -= xh[ic]
    a = rho_s ** (-1 / 3); M = int(math.ceil(float(B['R']) / a)) + 3; gr = np.arange(-M, M + 1)
    S = np.stack(np.meshgrid(gr, gr, gr, indexing='ij'), -1).reshape(-1, 3); S = S[np.argsort(np.linalg.norm(S, axis=1), kind='stable')][:nA]
    ri, cj = linear_sum_assignment(((xh[:, None, :] - a * S[None, :, :]) ** 2).sum(-1)); site = np.empty((nA, 3), int); site[ri] = S[cj]; site -= site[ic]
    return site, a

def lattice_ops(site, a):
    n = len(site); dn = site[:, None, :] - site[None, :, :]; L = np.zeros((n, n)); P = []
    for ax in range(3):
        o1, o2 = [q for q in range(3) if q != ax]; same = (dn[..., o1] == 0) & (dn[..., o2] == 0); dj = dn[..., ax]
        L += np.where(same, C3.d2_slac(dj, a), 0.0)
        D1 = np.where(same & (dj != 0), (-1.0) ** dj / (np.where(dj == 0, 1, dj) * a), 0.0); P.append(-1j * D1)        # p = −i∂, символ k во всей зоне
    return L, P

def levels_groups(e, tol=2e-4):
    out = []; i = 0
    while i < len(e):
        j = i
        while j + 1 < len(e) and e[j + 1] - e[i] < tol: j += 1
        out.append((float(np.mean(e[i:j + 1])), j - i + 1)); i = j + 1
    return out

def dirac_np_grid(m, U, Kb, Lb=26.0, Ng=64, k=14, scalar=False):
    """эталон: 2-спинор положительной частоты в импульсах; H = E_p + A†·U·A, A = N(1; σ·p/(E + m)), полоса |p| ≤ K."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    p = 2 * np.pi * np.fft.fftfreq(Ng, Lb / Ng); PX, PY, PZ = np.meshgrid(p, p, p, indexing='ij'); P2 = PX ** 2 + PY ** 2 + PZ ** 2
    E = np.sqrt(P2 + m * m); inb = P2 <= Kb ** 2; Nn = np.sqrt((E + m) / (2 * E)); f = Nn / (E + m)
    def mv(v):
        v = v.reshape(2, Ng, Ng, Ng) * inb; a1, a2 = v
        c = [Nn * a1, Nn * a2, f * (PZ * a1 + (PX - 1j * PY) * a2), f * ((PX + 1j * PY) * a1 - PZ * a2)]
        u = [np.fft.fftn(U * np.fft.ifftn(q, norm='ortho'), norm='ortho') for q in c]
        o1 = Nn * u[0] + f * (PZ * u[2] + (PX - 1j * PY) * u[3]); o2 = Nn * u[1] + f * ((PX + 1j * PY) * u[2] - PZ * u[3])   # A† (σ·p эрмитова)
        out = np.stack([np.where(inb, E * a1 + o1, 50.0 * v[0]), np.where(inb, E * a2 + o2, 50.0 * v[1])]); return out.ravel()
    if scalar:
        mv1 = lambda v: (np.where(inb, E, 50.0) * np.fft.fftn(v.reshape(Ng, Ng, Ng), norm='ortho') if False else None)
        def mvs(v):
            vf = np.fft.fftn(v.reshape(Ng, Ng, Ng), norm='ortho'); vk = vf * inb
            t1 = np.fft.ifftn(np.where(inb, E * vf, 50.0 * vf), norm='ortho'); t2 = np.fft.ifftn(np.fft.fftn(U * np.fft.ifftn(vk, norm='ortho'), norm='ortho') * inb, norm='ortho')
            return (t1 + t2).ravel()
        e = eigsh(LinearOperator((Ng ** 3, Ng ** 3), matvec=mvs, dtype=complex), k=k // 2, which='SA', return_eigenvectors=False); return np.sort(e.real)
    e = eigsh(LinearOperator((2 * Ng ** 3, 2 * Ng ** 3), matvec=mv, dtype=complex), k=k, which='SA', return_eigenvectors=False); return np.sort(e.real)

if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '1')); h = float(os.environ.get('HH', '12')); R = float(os.environ.get('RR', '7')); T = float(os.environ.get('TS', '3')); T0 = time.time()
    B = S4.build(rho, h, R, T, os.environ.get('CACHE', '')); site, a = count_sites(B); n = len(site); ic = int(B['ic']); rho_s = float(B['rho_s'])
    L, P = lattice_ops(site, a); k2, V = np.linalg.eigh(L); G = (V / np.maximum(k2, 1e-9)) @ V.T; Kb = math.pi / a; R_D = a * (3 * n / (4 * math.pi)) ** (1 / 3)
    # полная кубическая решётка, содержащая узлы счёта: импульсы — Фурье (коммутируют точно); вне шара событий — стенка
    M = int(np.abs(site).max()) + 2; Ng = 2 * M + 1; Lb = Ng * a; idx = site + M
    print('узлы счёта: %d узлов, ā = %.3f, полоса π/ā = %.2f, радиус %.2f; полная решётка %d³ (импульсы — Фурье, коммутируют точно); обрезанные синк-импульсы не коммутировали: %.1e   %.0f с'
          % (n, a, Kb, R_D, Ng, np.linalg.norm(P[0] @ P[1] - P[1] @ P[0]) / np.linalg.norm(P[0] @ P[1]), time.time() - T0), flush=True)
    Gx = S4.S3.grid_xyz(); rg = np.linalg.norm(Gx, axis=-1); bandK = lambda r_: 2 / math.pi * sici(Kb * np.maximum(r_, 1e-9))[0] / np.maximum(r_, 1e-9)
    for st in os.environ.get('ATOMS', '1.0,0.8;1.0,0.5').split(';'):
        m, al = map(float, st.split(','))
        U = -4 * math.pi * al * rho_s * G[:, ic]
        Ub = np.full((Ng, Ng, Ng), 50.0); Ub[idx[:, 0], idx[:, 1], idx[:, 2]] = U; Ub = np.fft.ifftshift(Ub)            # центр — узел ядра
        ev = dirac_np_grid(m, Ub, Kb, Lb=Lb, Ng=Ng, k=16); es = dirac_np_grid(m, Ub, Kb, Lb=Lb, Ng=Ng, k=12, scalar=True)
        Ug = -al * (bandK(rg) - 1 / R_D) + np.where(rg > R_D, 50.0, 0.0); er = dirac_np_grid(m, Ug, Kb, k=16); ers = dirac_np_grid(m, Ug, Kb, k=12, scalar=True)
        gs = levels_groups(ev - m); gr_ = levels_groups(er - m)
        print('Дирак на узлах счёта, m = %g, α = %g: E − m (кратность): %s' % (m, al, '  '.join('%.4f(%d)' % q for q in gs[:5])), flush=True)
        print('   эталон «без пар» Дирак на сетке:  %s' % '  '.join('%.4f(%d)' % q for q in gr_[:5]), flush=True)
        print('   скаляр (тот же прибор): узлы %s; сетка %s   %.0f с' % (' '.join('%.4f' % (v - m) for v in es[:5]), ' '.join('%.4f' % (v - m) for v in ers[:5]), time.time() - T0), flush=True)
