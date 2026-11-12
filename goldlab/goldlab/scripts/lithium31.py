"""Пункт 5: литий в движке 3+1 — три электрона на решётке счёта, самосогласованное поле (неограниченный Хартри — Фок) теми же правилами (журнал `track31-doc` §68).
Ядро Z = 3 — точечный заряд на узле (обосновано разделением масштабов, §63); электроны: кинетика — точный импульс решётки, поле и отталкивание — G той же решётки, обмен —
только между одинаковыми спинами (Паули). Конфигурация 1s²2s: спин «вверх» — 1s↑, 2s↑; «вниз» — 1s↓. Li⁺ (1s²) — тем же прибором.
Тот же прибор: энергия отрыва IE = E(Li⁺) − E(Li) (ошибка ядра 1s² сокращается) — против Хартри — Фока в непрерывном 0.19633 Ha и опыта 0.19814 Ha;
полные энергии — против пределов Х — Ф: Li −7.43275 (неогранич.), Li⁺ −7.23642; точные −7.47806 и −7.27991. Водородоподобный Li²⁺ на той же решётке — мера шага (точно −4.5)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.physics import engine31 as E
from scipy.sparse.linalg import eigsh, LinearOperator

if __name__ == '__main__':
    T0 = time.time(); N = int(os.environ.get('NL', '96')); m = 1.0; kap = float(os.environ.get('KAP', '0.2')); a0 = 1 / (m * kap); Ha = m * kap ** 2; Z = 3.0
    W = E.World(N, m, kap); Vn = W.V_nucleus(Z=Z); Gq = np.fft.fftn(W.G).real; conv = lambda r: np.fft.ifftn(np.fft.fftn(r) * Gq).real; sh = W.sh; n3 = N ** 3
    def solve(Vloc, Kocc, k, v0=None):
        def mv(v):
            x = v.reshape(sh); out = np.fft.ifftn(W.T * np.fft.fftn(x)).real + Vloc * x
            for o in Kocc: out -= kap * o * conv(o * x)
            return out.ravel()
        w, U = eigsh(LinearOperator((n3, n3), matvec=mv, dtype=float), k=k, which='SA', tol=1e-7, v0=v0)
        o = np.argsort(w); return w[o], [U[:, i].reshape(sh) for i in o]
    w0, s0 = solve(Vn, [], 1)
    print('Li²⁺ (один электрон) на той же решётке: %.5f Ha (точно −4.5: %+.2f %%); N = %d, a₀ = %.0fā, окно %.1f a₀   %.0f с' % (w0[0] / Ha, 100 * (w0[0] / Ha / -4.5 - 1), N, a0, N / a0, time.time() - T0), flush=True)
    def energy(up, dn):
        tot = 0.0; occ = up + dn
        for o in occ: tot += float((o * (np.fft.ifftn(W.T * np.fft.fftn(o)).real + Vn * o)).sum())
        rho = sum(o * o for o in occ); tot += 0.5 * kap * float((rho * conv(rho)).sum())
        for grp in (up, dn):
            for i in range(len(grp)):
                for j in range(len(grp)): tot -= 0.5 * kap * float((grp[i] * grp[j] * conv(grp[i] * grp[j])).sum())
        return tot
    # Li⁺: 1s² (ограниченный Х — Ф: орбиталь в поле ядра и второго электрона)
    c = s0[0]; Eold = 0
    for it in range(30):
        Vloc = Vn + kap * conv(c * c); w, [c] = solve(Vloc, [], 1, v0=c.ravel()); Ep = energy([c], [c])
        if abs(Ep - Eold) < 1e-7 * abs(Ep): break
        Eold = Ep
    print('Li⁺ (1s², самосогласованно): E = %.5f Ha (Х — Ф −7.23642: %+.2f %%; точно −7.27991)   итераций %d   %.0f с' % (Ep / Ha, 100 * (Ep / Ha / -7.23642 - 1), it + 1, time.time() - T0), flush=True)
    # Li: неограниченный Х — Ф
    _, st = solve(Vn * (1.0 / 3.0), [], 1)                                                  # затравка для 2s: водородоподобная при Z = 1
    up = [c.copy(), st[0] - (st[0] * c).sum() * c]; up[1] /= np.linalg.norm(up[1]); dn = [c.copy()]; Eold = 0
    for it in range(40):
        rho = sum(o * o for o in up + dn); J = kap * conv(rho); Vloc = Vn + J
        _, up_new = solve(Vloc, up, 2, v0=(up[0] + up[1]).ravel()); _, dn_new = solve(Vloc, dn, 1, v0=dn[0].ravel())
        # смешивание для устойчивости
        up = [u / np.linalg.norm(u) for u in up_new]; dn = [dn_new[0] / np.linalg.norm(dn_new[0])]
        El = energy(up, dn)
        print('   итерация %d: E(Li) = %.6f Ha   %.0f с' % (it + 1, El / Ha, time.time() - T0), flush=True)
        if abs(El - Eold) < 2e-7 * abs(El): break
        Eold = El
    IE = (Ep - El) / Ha
    print('Li (1s²2s, неогранич. Х — Ф): E = %.5f Ha (Х — Ф −7.43275: %+.2f %%; точно −7.47806); энергия отрыва тем же прибором IE = E(Li⁺) − E(Li) = %.5f Ha '
          '(Х — Ф непрерывный 0.19633: %+.1f %%; опыт 0.19814)   %.0f с' % (El / Ha, 100 * (El / Ha / -7.43275 - 1), IE, 100 * (IE / 0.19633 - 1), time.time() - T0), flush=True)
