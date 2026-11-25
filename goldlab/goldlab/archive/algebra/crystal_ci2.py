"""Трек 1+1: вершина-фаза для «гелия», «лития» и H₂ одной машиной. Одночастичное — с кристалла (поле ядер из порядка, электрон — уголок Дирака),
орбитали — чистым прибором: пинки чистой чётности (по два чётных и нечётных), все уровни каждой чётности из спектра, МНК по всем уровням сразу, Грам — Шмидт
внутри чётности; взаимодействие — мгновенный закон V = −F|x₁ − x₂| (в 1+1 точный), F — наклон поля самого кристалла; полная КВ (fci.py).
Электроны: «бесспиновые» фермионы 1+1 (как в каноне: «литий» 4.246) и со спином ½ как внутренней меткой (для синглета H₂ — метку берём из 3+1)."""
import os, sys, math, time, numpy as np
os.environ.setdefault('LL', '24'); os.environ.setdefault('AT', '0.5'); os.environ['RS'] = '0'
sys.path.insert(0, '/home/claude/code/algebra')
exec(open('/home/claude/code/algebra/h2_order.py').read().split("# атом H той же машиной")[0])
exec(open('/home/claude/code/algebra/h2_ci.py').read().split("EH = orbitals")[0].replace("e2 = float(os.environ.get('E2', '0.2'))", "e2 = 0.2"))
from fci import fci, eri_from, orthonormalize
T0 = time.time()
kicks = [('g', lambda s_: np.exp(-s_ * s_ / 2)), ('g', lambda s_: (1 - s_ * s_ / 3) * np.exp(-s_ * s_ / 8)),
         ('u', lambda s_: s_ * np.exp(-s_ * s_ / 8)), ('u', lambda s_: (s_ - s_ ** 3 / 9) * np.exp(-s_ * s_ / 10))]
def xweights(xs):
    mid = 0.5 * (xs[1:] + xs[:-1]); lo = np.r_[xs[0] - (mid[0] - xs[0]), mid]; hi = np.r_[mid, xs[-1] + (xs[-1] - mid[-1])]; return hi - lo
def lsq_cov(phi, levels, t0, t1, xmax=10.0):
    """МНК по x кристалла, как crystal_orbitals, плюс ковариация оценок (шум прибора): C = s²·(AᴴA)⁻¹ по блоку e^{+iEt}."""
    win = (t > t0) & (t < t1); xc = np.unique(np.round(x[win & (np.abs(x) < xmax)], 6)); nl = len(levels)
    amp = np.zeros((nl, len(xc)), complex); cov = np.zeros((len(xc), nl, nl), complex)
    for k, xv in enumerate(xc):
        s_ = win & (np.abs(x - xv) < 1e-6); tt = t[s_]
        if len(tt) < 2 * nl + 4: continue
        A = np.c_[np.exp(1j * np.outer(tt, levels)), np.exp(-1j * np.outer(tt, levels)), np.ones_like(tt), tt]
        c, *_ = np.linalg.lstsq(A, phi[s_], rcond=None); r = phi[s_] - A @ c; s2 = (np.abs(r) ** 2).sum() / max(len(tt) - A.shape[1], 1)
        Ci = np.linalg.pinv(A.conj().T @ A) * s2; amp[:, k] = c[:nl]; cov[k] = Ci[:nl, :nl]
    return xc, amp, cov
def crystal_basis(Uf, nper=2):
    K, _ = Fe.dirac_component_K(w, Uf, m); om = np.linspace(0.8, 3.2, 4801); resp = []; lev = {'g': [], 'u': []}
    for par, g_ in kicks:
        f_ = np.where(src, g_(x), 0); p_ = K.T @ f_; resp.append(p_)
        S = Ob.spectrum(t[sel], g_(x[sel]) * p_[sel], om); S /= S.max()
        for e_, h_ in sorted(Ob.peaks(om, S, 0.25), key=lambda z: -z[1]):
            if all(abs(e_ - q) > 0.15 for q in lev[par]): lev[par].append(e_)
    for par in lev: lev[par] = sorted(lev[par])
    allv = sorted(lev['g'] + lev['u']); xc, amp, cov = lsq_cov(sum(resp), allv, ts + 1.5, L - 4)
    keep = np.isin(np.round(-xc, 6), np.round(xc, 6)); xs = xc[keep]; idx = {round(v, 6): i for i, v in enumerate(xs)}; mir = np.array([idx[round(-v, 6)] for v in xs]); wx = xweights(xs)
    sel_ = [(e_, 'g') for e_ in lev['g'][:nper]] + [(e_, 'u') for e_ in lev['u'][:nper]]; sel_.sort()
    E = np.array([e_ for e_, _ in sel_]); ii = [allv.index(e_) for e_, _ in sel_]; eta = np.array([1 if par == 'g' else -1 for _, par in sel_])
    a = amp[ii][:, keep]; C = cov[keep][:, ii][:, :, ii]                       # a[i, x], C[x, i, j]
    # переходные плотности с вычтенным смещением шума: ρ_ij(x) = a_i*a_j(x) − C_ji(x) + η_iη_j (a_i*a_j(−x) − C_ji(−x))
    nb = len(E); rho_ = np.zeros((nb, nb, len(xs)), complex)
    for i in range(nb):
        for j in range(nb):
            t1 = np.conj(a[i]) * a[j] - C[:, j, i]; rho_[i, j] = (t1 + eta[i] * eta[j] * t1[mir]) * wx
    S = rho_.sum(2); ov = np.max(np.abs(S - np.diag(np.diag(S))) / np.sqrt(np.outer(np.diag(S).real, np.diag(S).real)))
    # Лёвдин по исправленным перекрытиям: ψ′ = S^{−½}ψ; h′ = S^{−½}·(½(S·E + E·S))·S^{−½} (собственные состояния: S → 1)
    w_, V_ = np.linalg.eigh(0.5 * (S + S.conj().T)); Mh = V_ @ np.diag(w_ ** -0.5) @ V_.conj().T
    rho2 = np.einsum('ik,jl,klx->ijx', np.conj(Mh), Mh, rho_)
    Hs = 0.5 * (S * E[None, :] + E[:, None] * S); h = (Mh.conj() @ Hs @ Mh.T).real
    return h, rho2, xs, wx, ov, lev, E
def energies(E, rho2, xs, wx, F, N):
    Vm = -F * np.abs(xs[:, None] - xs[None, :]); eri = np.einsum('ijx,xy,kly->ijkl', rho2, Vm, rho2).real
    spinful = fci(E, eri, N, nroots=1)[0][0]; spinless = fci(E, eri, N, Sz2=N, nroots=1)[0][0]      # Sz максимальный ≡ бесспиновые фермионы
    return spinful, spinless
def cont(Vc, N, nb=10):
    Ec, uc, vc = orbitals(Vc, nb); P = [(uc[:, k], vc[:, k]) for k in range(len(Ec))]; eri = eri_from(P, np.ones(N_), -be * np.abs(xg[:, None] - xg[None, :]))
    return fci(Ec, eri, N, nroots=1)[0][0], fci(Ec, eri, N, Sz2=N, nroots=1)[0][0], Ec
NP = int(os.environ.get('NPER', '3'))
# атомы: H (Z = 1, N = 1), «гелий» (Z = 2, N = 2), «литий» (Z = 3, N = 3)
atoms = {}
for Z, N in ((1, 1), (2, 2), (3, 3)):
    Uf, Uev, F = field([0.0], Z * 0.2); h, P, xs, wx, ov, lev, E = crystal_basis(Uf, NP); Fq = F / Z
    if N == 1: sf, sl = E[0], E[0]
    else: sf, sl = energies(h, P, xs, wx, Fq, N)
    csf, csl, Ec = cont(Z * Fn * np.abs(xg), N) if N > 1 else (orbitals(Fn * np.abs(xg), 2)[0][0],) * 2 + (None,)
    atoms[Z] = (sf, csf)
    print('Z = %d, N = %d: уровни кристалла %s (непр. %s); перекрытия (с вычтенным шумом) ≤ %.3f | со спином: кристалл %.4f, непр. %.4f | бесспиновые: кристалл %.4f, непр. %.4f   %.0f с' % (
        Z, N, np.round(E, 4).tolist(), (np.round(Ec[:len(E)], 4).tolist() if Ec is not None else '—'), ov, sf, csf, sl, csl, time.time() - T0), flush=True)
EH, EHc = atoms[1]
for R in [float(v) for v in os.environ.get('RF', '1,2,3,4,6,8').split(',')]:
    Uf, Uev, F = field([-R / 2, R / 2], 0.2); h, P, xs, wx, ov, lev, E = crystal_basis(Uf, NP)
    sf, sl = energies(h, P, xs, wx, F, 2); Vc = Fn * (np.abs(xg - R / 2) + np.abs(xg + R / 2)); csf, csl, _ = cont(Vc, 2)
    print('H₂ R = %.1f: уровни %s, перекрытия (с вычтенным шумом) ≤ %.3f | E − 2E_H: синглет кристалл %+.4f (непр. %+.4f); триплет/бесспиновые кристалл %+.4f (непр. %+.4f)   %.0f с' % (
        R, np.round(E, 3).tolist(), ov, sf - F * R - 2 * EH, csf - Fn * R - 2 * EHc, sl - F * R - 2 * EH, csl - Fn * R - 2 * EHc, time.time() - T0), flush=True)
