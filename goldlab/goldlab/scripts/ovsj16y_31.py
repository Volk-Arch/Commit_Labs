"""Юкава семейства оператора из порядка (§192, `ovd1d.npz`) от мод ряби вакуума во времени (`ovsj16_31`, файл ovsj16_K6_T*.npz) — журнал `track31-doc` §200."""
import os, sys, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set
r, c, cp, I, w = thin_set(0.24); Y = c[I]; n = len(Y)
d = np.load(os.path.join(_D, '..', '..', 'work', 'ovd1d.npz')); AU = d['AU']; ZR = d['ZR']
for T in os.environ.get('TS', '4.3').split(','):
    z = np.load(os.path.join(_D, '..', '..', 'work', 'ovsj16_K6_T%s.npz' % T)); Pi = z['Pi']; lorb = z['lorb']; nev_o = z['nev_o']; Ylab = z['Ylab']
    key = {tuple(np.round(v, 6)): i for i, v in enumerate(Ylab)}; mp = np.array([key[tuple(np.round(v, 6))] for v in Y])
    Dh = 1 / np.sqrt(nev_o); lam, V = la.eigh(Dh[:, None] * Pi * Dh[None, :]); o = np.argsort(-lam)
    rows = []
    for r_ in range(6):
        f = Dh * V[:, o[r_]]; phi = f[lorb][mp]; phi = phi / np.linalg.norm(phi) * np.sqrt(n)
        rows.append('%.3f→%.4f' % (lam[o[r_]], la.svdvals(np.einsum('l,lya,lyb->ab', phi, AU, ZR)).max()))
    print('T = %s: моды (λ → юкава семейства): %s' % (T, '  '.join(rows)), flush=True)
