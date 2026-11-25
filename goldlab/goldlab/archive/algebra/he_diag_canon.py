import sys, os, math, time, numpy as np
exec(open('he_hartree_canon.py').read().split("mJ = (t > 6)")[0])
E0, phi0 = fixed(Un, 0.31); w0, g0 = cloud(phi0, E0, Un); U1 = UH_of(g0)
np.savez('/home/claude/code/algebra/canon_rho%g.npz'%rho, X=X, Un=Un, phi0=phi0, E0=E0, U1=U1, g0=g0, w0=w0)
late = t > 8
print('слой r | события/ед.вр. | U_n·r (ядро; Zα=0.6) | |h|² (амплитуда) | доля облака | U1 (поле облака) | U1·r')
tot = sum(w0[late & (k_ == j)].sum() for j in range(len(sh)-1))
for j in range(len(sh) - 1):
    s_ = late & (k_ == j)
    if not s_.any(): continue
    rc = r[s_].mean(); print('%.2f | %.0f | %.3f | %.4g | %.3f | %.4f | %.3f' % (rc, s_.sum()/np.ptp(t[late]), (Un[s_]*r[s_]).mean(), (np.abs(phi0[s_])**2).mean(), w0[s_].sum()/tot, U1[s_].mean(), (U1[s_]*r[s_]).mean()))
# Кулон того же облака (сферически): плотность по слоям → U(r) = α_e[Q(<r)/r + Σ_{r'>r} q/r']
q = np.array([w0[late & (k_ == j)].sum() for j in range(len(sh)-1)]); q /= q.sum(); rcs = 0.5*(sh[1:]+sh[:-1])
Uc = np.array([ae*(q[rcs<=rr].sum()/rr + (q[rcs>rr]/rcs[rcs>rr]).sum()) for rr in rcs])
print('Кулон облака по слоям (α_e=%.2f): %s' % (ae, ' '.join('%.4f'%v for v in Uc)))
print('⟨U1⟩ облака = %.4f; ⟨Кулон⟩ облака = %.4f' % ((q*np.array([U1[late&(k_==j)].mean() if (late&(k_==j)).any() else 0 for j in range(len(sh)-1)])).sum(), (q*Uc).sum()))
