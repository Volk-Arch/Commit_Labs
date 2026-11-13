"""§494 (в): спектральная функция плоской волны на срезе 3+1: есть ли частица с E(k) = √(m² + v²k²), изотропно и узко (тогда избыток состояний у щели — перенормировка скорости, а не беспорядок)."""
import sys, math, numpy as np, scipy.sparse as sp
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.world.mir31 import op_seq, op_global, op_resc
from goldlab.world import core
from goldlab.world.threads import gammas
def kpm(H, v, R, M=800, E=np.linspace(0, 1.6, 801)):
    t0 = v; t1 = H @ v / R; mu = [np.vdot(v, t0).real, np.vdot(v, t1).real]
    for n in range(2, M): t0, t1 = t1, 2 * (H @ t1) / R - t0; mu.append(np.vdot(v, t1).real)
    mu = np.array(mu); n = np.arange(M); g = ((M - n + 1) * np.cos(np.pi * n / (M + 1)) + np.sin(np.pi * n / (M + 1)) / np.tan(np.pi / (M + 1))) / (M + 1)
    x = E / R; T = np.cos(np.outer(np.arccos(np.clip(x, -1, 1)), n)); rho = (g * mu * np.r_[1, 2 * np.ones(M - 1)]) @ T.T / (np.pi * np.sqrt(1 - x * x)); return E, rho
if __name__ == '__main__':
    C = float(sys.argv[1]); m = 0.3; r = core.r_for_density(1.0, 4); X = core.crystal([(-1e-9, 1e-9)] + [(-C, C)] * 3, r)[:, 1:]
    al = [np.unique(np.round(X[:, a], 9)) for a in range(3)]; Xc = np.array(np.meshgrid(*al, indexing='ij')).reshape(3, -1).T
    G = gammas(4)
    for nm, f, XX in (('свой счёт', op_seq, X), ('общий счёт', op_global, X), ('решётка (куб)', op_global, Xc)):
        H, Ds = f(XX, m); H = H.astype(complex); R = 1.05 * float(abs(sp.linalg.eigsh(H, k=1, which='LM', return_eigenvectors=False)[0]))
        aw = np.mean([(XX[-1, a] - XX[0, a]) for a in range(3)]) / np.mean([len(np.unique(np.round(XX[:, a], 9))) - 1 for a in range(3)])   # шаг алфавита в мировых
        line = []
        for kd in ([1, 0, 0], [0, 1, 0], [1, 1, 1]):
            kd = np.array(kd, float) / np.linalg.norm(kd)
            for kk in (0.2, 0.4):
                k = kd * kk / aw; ph = np.exp(1j * XX @ k); env = np.exp(-((XX / (0.6 * C)) ** 2).sum(1))
                Hk = sum(G[a] * (kk * kd[a]) for a in range(3)) + m * G[3]; w, U = np.linalg.eigh(Hk); s = U[:, np.argmax(w)]
                v = np.kron(ph * env, s); v /= np.linalg.norm(v); E, rho = kpm(H, v, R)
                i = np.argmax(rho); half = E[rho > rho[i] / 2]; line.append('%s k=%.2f: E %.3f (свободно %.3f), ширина %.3f' % (''.join(str(int(round(x * 3 ** .5))) if kd.sum() > 1.5 else str(int(x)) for x in kd), kk, E[i], math.hypot(m, kk), half.max() - half.min()))
        print(nm + ': ' + ' | '.join(line), flush=True)
