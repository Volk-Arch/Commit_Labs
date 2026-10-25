"""К7и-6б: какое направление поля g (нечётного при повороте на 90° в своей плоскости) выбирает энергия моря −½Σ|λ| на шести осях — ось (1,0,0), ребро (1,1,0) или
диагональ (1,1,1) (журнал `track31-doc` §139). Точная диагонализация по секторам: поле ломает поворот R_j до R_j², сектора с k_j и k_j + 4 сливаются; при поле вдоль оси —
32 сектора по ~1480, вдоль ребра — 16 по ~2960, вдоль диагонали — 8 по ~5920. Массы тройки — 24 низших |λ| в этих секторах."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.optimize as so
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sec6_31.py')).read().split('# нуль тройки')[0]
exec(_src)
blkQ = {}
def Qblock(k1, k2, j):
    key_ = (k1, k2, j)
    if key_ not in blkQ: blkQ[key_] = (Bs[k1].conj().T @ (Qx[j] @ Bs[k2])).toarray()
    return blkQ[key_]
Mt = float(os.environ.get('MT', '0'))
if Mt == 0:
    trip = [kk for kk in blk if sum(x in (3, 5) for x in kk) == 1]
    def fmin(M):
        out = []
        for kk in trip:
            h0, g7, vp = blk[kk]; Hs = h0 - M * g7 - eb * vp; out.append(np.abs(la.eigvalsh((Hs + Hs.conj().T)/2)).min())
        return min(out)
    Mt = so.minimize_scalar(fmin, bounds=(11.70, 11.74), method='bounded', options={'xatol': 1e-9}).x
print('M = %.6f' % Mt, flush=True)
def energy(g):
    act = [j for j in range(3) if g[j] != 0]; groups = {}
    for kk in blk:
        rep = tuple((kk[j] % 4) if j in act else kk[j] for j in range(3)); groups.setdefault(rep, []).append(kk)
    Etot = 0.0; low = []
    for rep, mem in groups.items():
        dims = [Bs[kk].shape[1] for kk in mem]; off = np.concatenate([[0], np.cumsum(dims)]); D = off[-1]; Hm = np.zeros((D, D), complex)
        for a, ka in enumerate(mem):
            h0, g7, vp = blk[ka]; Hm[off[a]:off[a+1], off[a]:off[a+1]] = h0 - Mt * g7 - eb * vp
            for b, kb in enumerate(mem):
                for j in act:
                    if kb == tuple((ka[q] + 4) % 8 if q == j else ka[q] for q in range(3)):
                        Hm[off[a]:off[a+1], off[b]:off[b+1]] -= g[j] * Qblock(ka, kb, j)
        e = la.eigvalsh((Hm + Hm.conj().T) / 2); Etot += -0.5 * np.abs(e).sum(); low.append(np.abs(e))
    low = np.sort(np.concatenate(low))[:24]
    return Etot, low
E0, l0 = energy((0.0, 0.0, 0.0)); print('без поля: E₀ = %.8f; тройка |λ| ≤ %.1e   %.0f с' % (E0, l0.max(), time.time() - T0), flush=True)
res = {}
for rho in [float(x) for x in os.environ.get('RHOS', '0.004,0.008').split(',')]:
    for nm, u in (('ось (1,0,0)', (1, 0, 0)), ('ребро (1,1,0)', (1, 1, 0)), ('диагональ (1,1,1)', (1, 1, 1))):
        u = np.array(u, float); u = rho * u / np.linalg.norm(u); E, low = energy(tuple(u)); res[(rho, nm)] = E - E0
        gr = [];
        for x in low:
            if gr and abs(x - gr[-1][0]) < 0.03 * max(x, 1e-12): gr[-1][1] += 1
            else: gr.append([x, 1])
        print('ρ = %.3f, %s: ΔE = %.6e; массы тройки |λ| × кратность: %s   %.0f с' % (rho, nm, E - E0, ', '.join('%.3e×%d' % (a, b) for a, b in gr), time.time() - T0), flush=True)
rho = max(r_ for r_, _ in res); best = min(((v, nm) for (r_, nm), v in res.items() if r_ == rho))
print('К7и-6б-итог. ρ = %.3f: ΔE ось %.4e, ребро %.4e, диагональ %.4e — выгоднее: %s   %.0f с' % (rho, res[(rho, 'ось (1,0,0)')], res[(rho, 'ребро (1,1,0)')], res[(rho, 'диагональ (1,1,1)')], best[1], time.time() - T0))
