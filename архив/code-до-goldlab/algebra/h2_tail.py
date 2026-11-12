"""Добить предел H₂ ограниченным заходом (по советам: разложить сдвиг триплета, проверить чётность, LCAO-предел). R = 6 (и 4)."""
import os, sys, numpy as np
os.environ.setdefault('NIT', '3'); os.environ.setdefault('TD', '12')
src = open('crystal_ci4.py').read().split("# атомы: H (Z = 1")[0]; exec(src)
Hd = lambda V: np.block([[-1j * Dm + np.diag(V), m * np.eye(N_)], [m * np.eye(N_), 1j * Dm + np.diag(V)]])
EHk = 1.1781; EHc = orbitals(Fn * np.abs(xg), 1)[0][0]
for R in [float(v) for v in os.environ.get('RT', '6,4').split(',')]:
    Uf, Uev, F = field([-R / 2, R / 2], 0.2); E, P, xs, wx, ov, lev = crystal_basis(Uf, 3)
    Vc = Fn * (np.abs(xg - R / 2) + np.abs(xg + R / 2)); Ec, uc, vc = orbitals(Vc, 4); Hm = Hd(Vc)
    # кристальные спиноры на сетку непрерывной задачи; компонента уголка ≈ v (вторая) → (u, v) = (η a(−x), a(x))
    Pg = []
    for k in range(4):
        a, b = P[k]; uu = np.interp(xg, xs, b.real, left=0, right=0) + 1j * np.interp(xg, xs, b.imag, left=0, right=0)
        vv = np.interp(xg, xs, a.real, left=0, right=0) + 1j * np.interp(xg, xs, a.imag, left=0, right=0); psi = np.r_[uu, vv]; psi /= np.linalg.norm(psi); Pg.append(psi)
    print('R = %.0f' % R)
    for k in range(4):
        psi = Pg[k]; eh = np.real(np.vdot(psi, Hm @ psi)); var = np.real(np.vdot(Hm @ psi, Hm @ psi)) - eh ** 2
        # чётность Дирака: P ψ(x) = (v(−x), u(−x)); доля антисимметричной (по отношению к η) части
        mir = (N_ - np.arange(N_)) % N_; Pps = np.r_[psi[N_:][mir], psi[:N_][mir]]; eta = np.sign(np.real(np.vdot(psi, Pps)))
        asym = np.linalg.norm(psi - eta * Pps) / 2
        print('  орбиталь %d: уровень кристалла %.4f, непр. %.4f; ⟨ψ_кр|h_непр|ψ_кр⟩ = %.4f (разброс энергии %.4f); чётность η=%+d, примесь другой чётности %.3f' % (k, E[k], Ec[k], eh, np.sqrt(max(var, 0)), eta, asym))
    # двухчастичные интегралы: кристалл и непрерывные, на одной сетке
    W = np.ones(N_); Vm = -Fn * np.abs(xg[:, None] - xg[None, :])
    def ints(PP):
        rho = lambda i, j: (np.conj(PP[i][:N_]) * PP[j][:N_] + np.conj(PP[i][N_:]) * PP[j][N_:])
        I = lambda i, j, k, l: np.real(rho(i, j) @ Vm @ rho(k, l))
        return I(0, 0, 0, 0), I(1, 1, 1, 1), I(0, 0, 1, 1), I(0, 1, 1, 0)
    Pc = [np.r_[uc[:, k], vc[:, k]] / np.linalg.norm(np.r_[uc[:, k], vc[:, k]]) for k in range(4)]
    ik, ic = ints(Pg), ints(Pc)
    print('  J_gg, J_uu, J_gu, K_gu: кристалл %s; непр. %s' % (np.round(ik, 4).tolist(), np.round(ic, 4).tolist()))
    oneb_k = E[0] + E[1] - 2 * EHk; oneb_c = Ec[0] + Ec[1] - 2 * EHc
    print('  триплет (2 орб.) = одночастичная (εg+εu−2εH) + двухчастичная (J_gu − K_gu + V_яд): кристалл %+.4f + %+.4f; непр. %+.4f + %+.4f' % (
        oneb_k, ik[2] - ik[3] - Fn * R, oneb_c, ic[2] - ic[3] - Fn * R))
