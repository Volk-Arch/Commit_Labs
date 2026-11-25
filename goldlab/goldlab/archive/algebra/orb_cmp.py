import os, sys, numpy as np
src=open('crystal_ci4.py').read().split("# атомы: H (Z = 1")[0]; exec(src)
R=6.0; Uf, Uev, F = field([-R/2, R/2], 0.2); E, P, xs, wx, ov, lev = crystal_basis(Uf, 3)
Ec, uc, vc = orbitals(Fn*(np.abs(xg-R/2)+np.abs(xg+R/2)), 4)
bins=np.arange(0,10.5,1.0)
for k in range(min(4,len(E))):
    d=(np.abs(P[k][0])**2+np.abs(P[k][1])**2)*wx; d/=d.sum(); dc=np.abs(uc[:,k])**2+np.abs(vc[:,k])**2; dc/=dc.sum()
    hk=np.histogram(np.abs(xs),bins,weights=d)[0]; hc=np.histogram(np.abs(xg),bins,weights=dc)[0]
    print('орбиталь %d: E кристалл %.4f, непр. %.4f; ⟨|x|⟩ %.3f / %.3f; по |x|: %s' % (k, E[k], Ec[k], (d*np.abs(xs)).sum(), (dc*np.abs(xg)).sum(), ' '.join('%.2f/%.2f'%(a,b) for a,b in zip(hk,hc))))
EHc = orbitals(Fn*np.abs(xg), 1)[0][0]; EHk = 1.1781
Pc = [(uc[:, k], vc[:, k]) for k in range(4)]
def ci_val(Ev, PP, xx, ww, Fq):
    eri = eri_from(PP, ww, -Fq * np.abs(xx[:, None] - xx[None, :])); return fci(np.array(Ev), eri, 2, nroots=1)[0][0], fci(np.array(Ev), eri, 2, Sz2=2, nroots=1)[0][0]
for nm, Ev, PP, xx, ww, Fq, EH_ in (('кристалл: орбитали+уровни', E[:4], P[:4], xs, wx, F, EHk), ('непр.: орбитали+уровни', Ec[:4], Pc, xg, np.ones(N_), Fn, EHc),
                                     ('орбитали кристалла + уровни непр.', Ec[:4], P[:4], xs, wx, Fn, EHc), ('орбитали непр. + уровни кристалла', E[:4], Pc, xg, np.ones(N_), F, EHk)):
    s_, t_ = ci_val(Ev, PP, xx, ww, Fq); print('%-36s синглет %+.4f, триплет %+.4f' % (nm, s_ - Fq * R - 2 * EH_, t_ - Fq * R - 2 * EH_))
print('совпадение орбиталей кристалла с непрерывными (с фазой), по каждой компоненте и по модулю:')
for k in range(4):
    ur = np.interp(xs, xg, uc[:, k].real) + 1j * np.interp(xs, xg, uc[:, k].imag); vr = np.interp(xs, xg, vc[:, k].real) + 1j * np.interp(xs, xg, vc[:, k].imag)
    a, b = P[k]
    for nm, aa, bb in (('R=u', a, b), ('R=v', b, a)):
        ov_ = abs(np.vdot(np.r_[ur, vr] * np.r_[wx, wx] ** 0.5, np.r_[aa, bb] * np.r_[wx, wx] ** 0.5)) / (np.linalg.norm(np.r_[ur, vr] * np.r_[wx, wx] ** 0.5) * np.linalg.norm(np.r_[aa, bb] * np.r_[wx, wx] ** 0.5))
        om_ = abs(np.vdot(np.abs(ur) * wx ** 0.5, np.abs(aa) * wx ** 0.5)) / (np.linalg.norm(np.abs(ur) * wx ** 0.5) * np.linalg.norm(np.abs(aa) * wx ** 0.5))
        print('  орбиталь %d, %s: с фазой %.3f, по модулю %.3f' % (k, nm, ov_, om_))
Pi = []
for k in range(4):
    ur = np.interp(xs, xg, uc[:, k].real) + 1j * np.interp(xs, xg, uc[:, k].imag); vr = np.interp(xs, xg, vc[:, k].real) + 1j * np.interp(xs, xg, vc[:, k].imag)
    nn = np.sqrt(((abs(ur) ** 2 + abs(vr) ** 2) * wx).sum()); Pi.append((ur / nn, vr / nn))
s_, t_ = ci_val(Ec[:4], Pi, xs, wx, Fn); print('непрерывные орбитали на сетке x кристалла: синглет %+.4f, триплет %+.4f' % (s_ - Fn * R - 2 * EHc, t_ - Fn * R - 2 * EHc))
print('x кристалла: от %.2f до %.2f, точек %d' % (xs.min(), xs.max(), len(xs)))
Pk = [(b, a) for a, b in P[:4]]     # компонента кристалла ≈ v (вторая): переставить слоты к (u, v)
s_, t_ = ci_val(Ec[:4], Pk, xs, wx, Fn); print('все кристалла (слоты как у непр.): %+.4f / %+.4f' % (s_ - Fn * R - 2 * EHc, t_ - Fn * R - 2 * EHc))
for k in range(4):
    Pm = [Pi[j] if j == k else Pk[j] for j in range(4)]; s_, t_ = ci_val(Ec[:4], Pm, xs, wx, Fn)
    print('  заменить орбиталь %d на непрерывную: синглет %+.4f, триплет %+.4f' % (k, s_ - Fn * R - 2 * EHc, t_ - Fn * R - 2 * EHc))
    Pm = [Pk[j] if j == k else Pi[j] for j in range(4)]; s_, t_ = ci_val(Ec[:4], Pm, xs, wx, Fn)
    print('  только орбиталь %d кристалла, остальные непрерывные: синглет %+.4f, триплет %+.4f' % (k, s_ - Fn * R - 2 * EHc, t_ - Fn * R - 2 * EHc))
