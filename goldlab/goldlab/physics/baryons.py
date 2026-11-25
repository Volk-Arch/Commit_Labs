"""Малая КВ для uud: два одинаковых u и один d в цветовом синглете.
Приближение: нерелятивистская решётка, конечный базис орбиталей, эффективные нить и кулон цвета;
это не полная КХД и не глюонные степени свободы. Детерминанты строятся по спин-орбиталям, u-u антисимметризуются.
"""
import itertools
import json
import os
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh


def _basis(N, K, box, m0, omega):
    x = np.fft.fftfreq(N, 1.0 / N) * box / N
    X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)
    dx = box / N; r2 = (X ** 2).sum(-1)
    k = 2 * np.pi * np.fft.fftfreq(N, dx)
    K2 = np.stack(np.meshgrid(k, k, k, indexing='ij'), -1)
    k2 = (K2 ** 2).sum(-1)
    trap = 0.5 * m0 * omega ** 2 * r2
    def hv(v): return (np.fft.ifftn(k2 / (2 * m0) * np.fft.fftn(v.reshape((N, N, N)))).real + trap * v.reshape((N, N, N))).ravel()
    w, U = eigsh(LinearOperator((N ** 3,) * 2, matvec=hv, dtype=float), k=K, which='SA', tol=1e-10)
    order = np.argsort(w); w, U = w[order], U[:, order]
    orbitals = [U[:, i].reshape((N, N, N)) / np.sqrt(dx ** 3) for i in range(K)]
    return X, dx, k2, orbitals, w


def _kinetic(k2, orbitals, dx, mass):
    K = len(orbitals); H = np.zeros((K, K))
    for i, a in enumerate(orbitals):
        Ta = np.fft.ifftn(k2 / (2 * mass) * np.fft.fftn(a))
        for j, b in enumerate(orbitals): H[i, j] = float((b * Ta).sum().real * dx ** 3)
    return 0.5 * (H + H.T)


def _eri(orbitals, X, dx, sigma, alpha_s, colour=2 / 3):
    n = np.prod(X.shape[:3]); Y = X.reshape(n, 3); K = len(orbitals)
    D = Y[:, None, :] - Y[None, :, :]; r = np.sqrt((D ** 2).sum(-1))
    V = colour * (sigma * r - alpha_s / np.sqrt(r * r + (dx / 2) ** 2))
    A = np.stack([(a * b).ravel() for a in orbitals for b in orbitals])
    M = (A @ V @ A.T) * dx ** 6
    return M.reshape(K, K, K, K)


def _fci_uud(hu, hd, eri, nroots=3):
    """Полная КВ в базисе: два u-спинорбита и один d. hu/hd — полные одночастичные матрицы."""
    K = len(hu); M = 2 * K
    dets = [(u, (d,)) for u in itertools.combinations(range(M), 2) for d in range(M)]
    index = {d: i for i, d in enumerate(dets)}; H = np.zeros((len(dets), len(dets)))
    def g(p, q, r, s):
        if p % 2 != r % 2 or q % 2 != s % 2: return 0.0
        return eri[p // 2, r // 2, q // 2, s // 2]
    for col, (du, dd) in enumerate(dets):
        # одночастичные матрицы, включая недиагональные члены
        for occ, h, other in ((du, hu, dd), (dd, hd, du)):
            for r in occ:
                lst = list(occ); ir = lst.index(r); sg = (-1) ** ir; lst.pop(ir)
                for p in range(r % 2, M, 2):
                    if p in lst: continue
                    new = tuple(sorted(lst + [p])); sg2 = sg * (-1) ** new.index(p)
                    det = (new, other) if occ is du else (other, new)
                    j = index.get(det)
                    if j is not None: H[j, col] += sg2 * h[p // 2, r // 2]
        # u-u: прямой и обменный вклады, 1/2 от двойного счёта
        for r, s in itertools.permutations(du, 2):
            lst = list(du); sg = 1
            ir = lst.index(r); sg *= (-1) ** ir; lst.pop(ir)
            is_ = lst.index(s); sg *= (-1) ** is_; lst.pop(is_)
            for p in range(M):
                if p in lst: continue
                for q in range(M):
                    if q == p or q in lst: continue
                    val = g(p, q, r, s)
                    if val == 0.0: continue
                    l2 = sorted(lst + [q]); sg2 = sg * (-1) ** l2.index(q)
                    l3 = tuple(sorted(l2 + [p])); sg3 = sg2 * (-1) ** l3.index(p)
                    j = index.get((l3, dd))
                    if j is not None: H[j, col] += 0.5 * sg3 * val
        # u-d: различные фермионы, только прямой вклад
        for r in du:
            for s in dd:
                for p in range(M):
                    if p % 2 != r % 2: continue
                    for q in range(M):
                        if q % 2 != s % 2: continue
                        val = eri[p // 2, r // 2, q // 2, s // 2]
                        if val == 0.0: continue
                        lu = list(du); ld = list(dd)
                        iu = lu.index(r); id_ = ld.index(s); lu.pop(iu); ld.pop(id_)
                        if p in lu or q in ld: continue
                        lu.append(p); ld.append(q)
                        su = (-1) ** (iu + lu.index(p)); sd = (-1) ** (id_ + ld.index(q))
                        j = index.get((tuple(sorted(lu)), tuple(sorted(ld))))
                        if j is not None: H[j, col] += su * sd * val
    H = 0.5 * (H + H.T)
    w, v = np.linalg.eigh(H)
    return w[:nroots], v[:, :nroots], dets


def _baryon_path(flavour, N, K):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'engine', 'objects', f'{flavour}_N{N}_K{K}.npz')


def baryon(flavour='uud', N=12, K=4, box=8.0, omega=0.4, sigma=0.1936, alpha_s=0.5, nroots=3, cache=False):
    """uud или udd: полная масса, RMS радиус, плотность и при желании кэш КВ.
    sigma — ГэВ², box — ГэВ⁻¹, массы — одетые gaps_for(['u','d']), не опытная масса бариона.
    """
    if flavour not in ('uud', 'udd'): raise ValueError(flavour)
    fn = _baryon_path(flavour, N, K)
    if cache and os.path.exists(fn):
        with np.load(fn) as z:
            out = json.loads(str(z['meta']))
            if all(out[k] == v for k, v in dict(box=box, omega=omega, sigma=sigma, alpha_s=alpha_s).items()):
                out['cloud'] = dict(pts=z['cloud_pts'].tolist(), dens=z['cloud_dens'].tolist()); out['cache'] = os.path.basename(fn)
                return out
    from goldlab.instruments import masses as Mm
    gaps = Mm.gaps_for(['u', 'd'])
    repeated, single = ('u', 'd') if flavour == 'uud' else ('d', 'u')
    mu, md = float(gaps[repeated]), float(gaps[single]); m0 = (2 * mu + md) / 3
    X, dx, k2, orbitals, trap_levels = _basis(N, K, box, m0, omega)
    hu, hd = _kinetic(k2, orbitals, dx, mu), _kinetic(k2, orbitals, dx, md)
    eri = _eri(orbitals, X, dx, sigma, alpha_s)
    E, C, dets = _fci_uud(hu, hd, eri, nroots=nroots)
    r2op = np.array([[float((a * ((X ** 2).sum(-1)) * b).sum() * dx ** 3) for b in orbitals] for a in orbitals])
    ou = np.zeros(K); od = np.zeros(K); c0 = C[:, 0] ** 2
    for weight, (du, dd) in zip(c0, dets):
        for p in du: ou[p // 2] += weight
        for p in dd: od[p // 2] += weight
    r2u = float(ou @ r2op @ ou); r2d = float(od @ r2op @ od)
    rms = np.sqrt((2 * r2u + r2d) / 3)
    density = sum(ou[i] * np.abs(orbitals[i]) ** 2 for i in range(K)) + sum(od[i] * np.abs(orbitals[i]) ** 2 for i in range(K))
    rng = np.random.default_rng(3105); take = rng.choice(density.size, min(120, density.size), replace=False, p=density.ravel() / density.sum())
    dd = density.ravel()[take]; dd = dd / max(float(dd.max()), 1e-30)
    cloud = dict(pts=np.round(X.reshape(-1, 3)[take], 4).tolist(), dens=np.round(dd, 5).tolist())
    free = 2 * mu + md + 2 * np.linalg.eigvalsh(hu)[0] + np.linalg.eigvalsh(hd)[0]
    interaction = float(E[0] - (2 * np.linalg.eigvalsh(hu)[0] + np.linalg.eigvalsh(hd)[0]))
    out = dict(kind=flavour, N=N, K=K, box=box, omega=omega, sigma=sigma, alpha_s=alpha_s,
               mu=mu, md=md, rest=2 * mu + md, free=float(free), interaction=interaction,
               internal=float(E[0]), mass=float(free + interaction), levels=(2 * mu + md + E).tolist(),
               rms_gev=float(rms), rms_fm=float(rms * 0.1973269804), determinants=len(dets), trap_levels=trap_levels.tolist(), cloud=cloud,
               notes=[f'Нерелятивистская малая КВ: два {repeated} + один {single}, одинаковые кварки антисимметризованы, цветовой синглет как парный коэффициент 2/3.',
                      'Массы — одетые gaps_for; σ = 0.1936 ГэВ² (√σ = 440 МэВ), α_s = 0.5 — названные входы. Не полная КХД и не глюонная КВ.'])
    if cache:
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        np.savez_compressed(fn, E=E, C=C, du=np.array([d[0] for d in dets], dtype=np.int16), dd=np.array([d[1] for d in dets], dtype=np.int16),
                            cloud_pts=np.array(cloud['pts']), cloud_dens=np.array(cloud['dens']), meta=json.dumps(out, ensure_ascii=False))
        out['cache'] = os.path.basename(fn)
    return out


def proton(**kwargs):
    return baryon('uud', **kwargs)


def neutron(**kwargs):
    return baryon('udd', **kwargs)
