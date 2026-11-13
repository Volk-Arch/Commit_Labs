"""СРЕЗ — приборы чтения и сверки (решётка счёта, эталоны шара). Сам срез — часть мира: world/slice.py (§514); его функции здесь реэкспортируются для старых сценариев."""
import os, sys, math, numpy as np
import scipy.fft as sf
from scipy.special import jv, j1, sici
from scipy.optimize import brentq
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh, minres, cg
from scipy.linalg import eigh_tridiagonal
from scipy.special import spherical_jn, spherical_yn, eval_legendre, gamma
from numpy.polynomial.legendre import leggauss


W = int(os.environ.get('WORKERS', '2')); CF = 4 / 3

I_C = 2.4427       # [решётка] (1/2π²)∫_зона d³q/q²: (−Δ)⁻¹ решётки в нуле, G(0) = I/ā

from goldlab.world.slice import *            # срез — часть мира (world/slice.py)
from goldlab.world.slice import _Wd

def count_sites(B):
    """[порядок] координата счёта (count3d): шкалирование расстояний из порядка → оптимальное сопоставление узлам Z³·ā."""
    nA = int(B['nA']); ic = int(B['ic']); rho_s = float(B['rho_s']); D = B['Dord']
    D = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, np.nan))); J = np.eye(nA) - 1.0 / nA; Bm = -0.5 * J @ (D ** 2) @ J
    w, U = np.linalg.eigh(Bm); xh = U[:, ::-1][:, :3] * np.sqrt(np.maximum(w[::-1][:3], 0)); xh -= xh[ic]
    a = rho_s ** (-1 / 3); M = int(math.ceil(float(B['R']) / a)) + 3; gr = np.arange(-M, M + 1)
    S = np.stack(np.meshgrid(gr, gr, gr, indexing='ij'), -1).reshape(-1, 3); S = S[np.argsort(np.linalg.norm(S, axis=1), kind='stable')][:nA]
    ri, cj = linear_sum_assignment(((xh[:, None, :] - a * S[None, :, :]) ** 2).sum(-1)); site = np.empty((nA, 3), int); site[ri] = S[cj]; site -= site[ic]
    return site, a

def lattice_check(z):
    """[порядок + прибор сверки] качество решётки счёта: спектр шкалирования, сдвиг до узлов, соседство; настоящие места — только для сверки."""
    nA = int(z['nA']); ic = int(z['ic']); rho_s = float(z['rho_s']); D = z['Dord'].copy(); R = float(z['R'])
    D = np.where(np.isfinite(D), D, np.nanmax(np.where(np.isfinite(D), D, np.nan))); J = np.eye(nA) - 1.0 / nA; Bm = -0.5 * J @ (D ** 2) @ J
    w, U = np.linalg.eigh(Bm); w = w[::-1]; U = U[:, ::-1]; xh = U[:, :3] * np.sqrt(np.maximum(w[:3], 0)); xh -= xh[ic]
    a = rho_s ** (-1 / 3); M = int(math.ceil(R / a)) + 3; gr = np.arange(-M, M + 1)
    S = np.stack(np.meshgrid(gr, gr, gr, indexing='ij'), -1).reshape(-1, 3); S = S[np.argsort(np.linalg.norm(S, axis=1), kind='stable')][:nA]
    ri, cj = linear_sum_assignment(((xh[:, None, :] - a * S[None, :, :]) ** 2).sum(-1)); site = np.empty((nA, 3), int); site[ri] = S[cj]; site -= site[ic]
    disp = np.linalg.norm(xh - a * site, axis=1) / a
    Dn = D + np.diag(np.full(nA, np.inf)); near = np.argsort(Dn, axis=1)[:, :6]
    lat = (np.abs(site[:, None, :] - site[None, :, :]).sum(-1) == 1)
    inner = np.linalg.norm(site, axis=1) * a < R - 1.5                                         # вдали от края (у края соседей меньше)
    fid = np.mean([lat[i, near[i]].sum() / max(lat[i].sum(), 1) for i in np.nonzero(inner)[0]])
    X = z['XA'][:, 1:] - z['xc'][1:]; Y = a * site.astype(float)                               # прибор: настоящие места (только здесь)
    Uu, Sg, Vt = np.linalg.svd(Y.T @ X); Rot = Uu @ Vt; dev = np.linalg.norm(Y @ Rot - X, axis=1) / a
    sc = Sg.sum() / (Y ** 2).sum(); dev2 = np.linalg.norm(sc * Y @ Rot - X, axis=1) / a                       # с масштабом: гладкая часть (шкала) отделена
    nb = np.argwhere(np.triu(lat)); rel = np.linalg.norm((X[nb[:, 0]] - X[nb[:, 1]]), axis=1) / a                # соседи по решётке: настоящее расстояние, в ā
    return dict(sc=sc, dev2=(np.sqrt((dev2 ** 2).mean()), np.sqrt((dev2[inner] ** 2).mean())), nbd=(rel.mean(), rel.std()),n=nA, R=R, rho=rho_s, a=a, w=w[:5] / w[0], disp=(disp.mean(), disp.max()), fid=fid, dev=(np.sqrt((dev ** 2).mean()), np.sqrt((dev[inner] ** 2).mean()), dev.max()))

def ball_mean(f, R):
    """[эталон] шар Неймана — только сверка."""
    r = np.linspace(1e-6, R, 20001); return np.trapezoid(f(r) * r * r, r) / np.trapezoid(r * r, r)

def gC_ref(K, R):
    """[эталон] шар Неймана — только сверка."""
    f = lambda r: sici(K * r)[0] / (2 * math.pi ** 2 * np.maximum(r, 1e-9)) + r * r / (8 * math.pi * R ** 3)
    m0 = ball_mean(f, R); return lambda r: np.where(r > 1e-9, f(np.maximum(r, 1e-9)), K / (2 * math.pi ** 2) + 0.0) - m0

def g2_ref(R):
    """[эталон] шар Неймана — только сверка."""
    f = lambda r: -r / (8 * math.pi) - r ** 4 / (160 * math.pi * R ** 3) + 3 * r * r / (40 * math.pi * R)
    m0 = ball_mean(f, R); return lambda r: f(r) - m0

def _Wd():
    from goldlab.world import regions as Wd
    return Wd
