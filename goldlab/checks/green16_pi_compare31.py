"""Сверка Π из green16_31 (FORM=plain PI=1) с Π из ovsj16_31 основной сессии на одном окне T: сопоставление орбит меток по координатам, поэлементное сравнение.
Запуск из goldlab: PYTHONUTF8=1 T=1 python checks/green16_pi_compare31.py"""
import os, sys, numpy as np, scipy.linalg as la
T = float(os.environ.get('T', '1')); W = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work')
a = np.load(os.path.join(W, 'ovsj16_K6_T%g.npz' % T), allow_pickle=True); b = np.load(os.path.join(W, 'green16_pi_plain_T%g_m0.npz' % T), allow_pickle=True)
Pa, lorb, nev_a, Yl = a['Pi'], a['lorb'], a['nev_o'], a['Ylab']; Pb, orb_b, nev_b = b['Pi'], b['orb_id'], b['nev_o']
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'goldlab', 'scripts'))); from k10_31 import thin_set_r, r_of_rho
R = r_of_rho(0.24); _, cA, cAp, I0, w0 = thin_set_r(R); Y = cA[I0]
key = {tuple(np.round(y, 9)): i for i, y in enumerate(Y)}; mine_of_theirs = np.array([key[tuple(np.round(y, 9))] for y in Yl])
# орбита «их» o_a ↔ орбита «моя» o_b через любую метку орбиты
map_ab = {}
for la_, lb_ in enumerate(mine_of_theirs): map_ab.setdefault(int(lorb[la_]), set()).add(int(orb_b[lb_]))
assert all(len(v) == 1 for v in map_ab.values()), 'орбиты не совпадают'
ab = np.array([list(map_ab[o])[0] for o in range(len(nev_a))])
Pb_r = Pb[np.ix_(ab, ab)]; nev_b_r = nev_b[ab]
print('орбит: их %d, моих %d; события на орбиту совпадают: %s' % (len(nev_a), len(nev_b), np.allclose(nev_a, nev_b_r)))
print('Π: макс |их − моя| = %.3e при макс |их| = %.3e; диагонали (первые 6): их %s; моя %s' % (np.abs(Pa - Pb_r).max(), np.abs(Pa).max(), ' '.join('%.3f' % x for x in np.diag(Pa)[:6]), ' '.join('%.3f' % x for x in np.diag(Pb_r)[:6])))
ratio = np.diag(Pb_r) / np.maximum(np.diag(Pa), 1e-12); print('отношение диагоналей моя/их: мин %.3f, медиана %.3f, макс %.3f' % (ratio.min(), np.median(ratio), ratio.max()))
for nm, P_, nv in (('их', Pa, nev_a), ('моя', Pb_r, nev_b_r)):
    Dh = 1 / np.sqrt(nv); lam, V = la.eigh(Dh[:, None] * P_ * Dh[None, :]); print('%s: старшие λ: %s' % (nm, ' '.join('%.4f' % x for x in np.sort(lam)[::-1][:6])))
