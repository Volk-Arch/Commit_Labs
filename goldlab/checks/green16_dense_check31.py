"""Проверка green16_31: тот же iΔ = i(K − Kᵀ) (K — причинная матрица порядка 1 + 6, m = 0) плотно по событиям на коротком окне T и сравнение спектра
со спектром по секторам из work/green16_T{T}_m0.pkl (объединение по 64 секторам). Запуск из goldlab после `T=1 SAVE=1 python checks/green16_31.py`:
PYTHONUTF8=1 T=1 python checks/green16_dense_check31.py"""
import os, sys, time, pickle, numpy as np, scipy.linalg as la
_S = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'goldlab', 'scripts')); sys.path.insert(0, _S)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2; R = r_of_rho(0.24); R2 = R * R; T = float(os.environ.get('T', '1'))
tv = sorted({(round(a + b * TAU, 9), round(a + b * TAU_, 9)) for a in range(-80, 140) for b in range(0, 60) if -1e-9 <= a + b * TAU <= T + 1e-9 and (a + b * TAU_) ** 2 / TAU < R2 - 1e-12})
C = np.array([t[0] for t in tv]); CP = np.array([t[1] for t in tv]); nt = len(C); WIN = R2 - CP ** 2 / TAU
_, cA, cAp, I0, w0 = thin_set_r(R); Y = cA[I0]; Q = (cAp[I0] ** 2).sum(1); n = len(Y)
pres = Q[None, :] < WIN[:, None] - 1e-12; labs = [np.nonzero(pres[t])[0] for t in range(nt)]; off = np.cumsum([0] + [len(l) for l in labs]); N = int(off[-1])
print('T = %g: времён %d, событий %d' % (T, nt, N), flush=True)
K = np.zeros((N, N), np.float32)
for t0 in range(nt):
    for t1 in range(t0 + 1, nt):
        dc = C[t1] - C[t0]; D2 = ((Y[labs[t0]][:, None, :] - Y[labs[t1]][None, :, :]) ** 2).sum(2)
        K[off[t0]:off[t0 + 1], off[t1]:off[t1 + 1]] = (D2 < TAU * dc * dc - 1e-9)
iD = 1j * (K - K.T).astype(np.complex128); lam = la.eigvalsh(iD); lam = np.sort(lam)
print('плотно: собственных значений %d, положительных %d, макс %.4f, Σλ² = %.6e   %.0f с' % (N, int((lam > 1e-9).sum()), lam.max(), float((lam ** 2).sum()), time.time() - T0), flush=True)
pk = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'green16_T%g_m0.pkl' % T)
with open(pk, 'rb') as f: d = pickle.load(f)
ls = np.sort(np.concatenate([d['lam'][kk] for kk in d['keys']]))
print('по секторам: %d значений, положительных %d, макс %.4f, Σλ² = %.6e' % (len(ls), int((ls > 1e-9).sum()), ls.max(), float((ls ** 2).sum())), flush=True)
print('расхождение спектров: макс |λ_плотно − λ_секторы| = %.3e (при макс |λ| = %.3f); 10 старших плотно: %s; по секторам: %s' % (
    np.abs(lam - ls).max() if len(lam) == len(ls) else float('nan'), lam.max(), ' '.join('%.3f' % x for x in lam[-10:]), ' '.join('%.3f' % x for x in ls[-10:])), flush=True)
