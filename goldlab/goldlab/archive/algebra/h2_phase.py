"""Трек 1+1, Б5: вершина «как фаза» для H₂. В 1+1 у электромагнитного поля нет своих степеней свободы (нет поперечных фотонов), поэтому кулоновское
взаимодействие двух зарядов точно мгновенное: V = −(e²/2)|x₁ − x₂| (это закон поля из порядка, ½ за событие источника в прошлом конусе). Фаза на шагах пары
с одновременным V — в стационарной форме это просто энергия V в гамильтониане пары. Значит: одночастичное — целиком с кристалла (уровни и орбитали электрона
в поле двух ядер из порядка, фаза по световому уголку — калибровочно точна), а взаимодействие — тот же закон V на орбиталях кристалла (минимальная КВ:
σg², σu² и σg∧σu). Заряд — из наклона поля самого кристалла (F_изм), одна и та же единица для e–я, e–e и я–я. Сверка — непрерывная КВ (минимальная и полная)."""
import os, sys, math, numpy as np
os.environ.setdefault('LL', '24'); os.environ.setdefault('AT', '0.5'); os.environ['RS'] = '0'
src = open('/home/claude/code/algebra/h2_order.py').read().split("# атом H той же машиной")[0]; exec(src)
exec(open('/home/claude/code/algebra/h2_ci.py').read().split("EH = orbitals")[0].replace("e2 = float(os.environ.get('E2', '0.2'))", "e2 = 0.2"))
def xweights(xs):
    xs = np.asarray(xs); mid = 0.5 * (xs[1:] + xs[:-1]); lo = np.r_[xs[0] - (mid[0] - xs[0]), mid]; hi = np.r_[mid, xs[-1] + (xs[-1] - mid[-1])]; return hi - lo
def mini_ci(Eg, Eu, xs, wx, pg, pu, Fq):
    """pg, pu — спиноры (ψ_R, ψ_L) на точках xs; V = −Fq|x − x′|. Возвращает синглет (низший из σg², σu²) и триплет σg∧σu."""
    dens = lambda a, b: (np.conj(a[0]) * b[0] + np.conj(a[1]) * b[1]) * wx
    ng, nu = dens(pg, pg).real.sum(), dens(pu, pu).real.sum(); pg = [c / math.sqrt(ng) for c in pg]; pu = [c / math.sqrt(nu) for c in pu]
    Vm = -Fq * np.abs(xs[:, None] - xs[None, :]); I = lambda a, b, c, d: (dens(a, b) @ Vm @ dens(c, d)).real
    Jgg, Juu, Jgu, Kgu = I(pg, pg, pg, pg), I(pu, pu, pu, pu), I(pg, pg, pu, pu), I(pg, pu, pu, pg)
    H = np.array([[2 * Eg + Jgg, Kgu], [Kgu, 2 * Eu + Juu]]); S = np.linalg.eigvalsh(H)[0]; T = Eg + Eu + Jgu - Kgu
    return S, T, abs(dens(pg, pu).sum()), (Jgg, Kgu)

def ci_orbs(E, P, xs, wx, Fq):
    """КВ двух тел тем же кодом, что h2_ci.ci, но по заданным орбиталям P = [(ψ_R, ψ_L)] на точках xs с весами wx и V = −Fq|x − x′|."""
    nb = len(E); P = [(a_ / math.sqrt(((abs(a_) ** 2 + abs(b_) ** 2) * wx).sum()), b_ / math.sqrt(((abs(a_) ** 2 + abs(b_) ** 2) * wx).sum())) for a_, b_ in P]
    T = np.array([(np.conj(P[i][0]) * P[j][0] + np.conj(P[i][1]) * P[j][1]) * wx for i in range(nb) for j in range(nb)])
    Vm = -Fq * np.abs(xs[:, None] - xs[None, :]); M2 = (T @ Vm @ T.T).reshape(nb, nb, nb, nb).transpose(0, 2, 1, 3).reshape(nb * nb, nb * nb); out = {}
    for sgn in (1, -1):
        pairs = [(i, j) for i in range(nb) for j in range(i + (1 if sgn < 0 else 0), nb)]; B = np.zeros((len(pairs), nb, nb))
        for q, (i, j) in enumerate(pairs):
            B[q, i, j] += 1; B[q, j, i] += sgn; B[q] /= np.linalg.norm(B[q])
        B = B.reshape(len(pairs), nb * nb); out[sgn] = np.linalg.eigvalsh(np.diag([E[i] + E[j] for i, j in pairs]) + np.real(B @ M2 @ B.T))[0]
    return out
# атом H той же машиной
UfH, UevH, FH = field([0.0], 0.2); _, _, _, (EH, _) = one_body(UfH)
EHc = orbitals(Fn * np.abs(xg))[0][0]
print('мир 1+1 L=%g; атом H: кристалл %.4f (наклон поля %.4f), непрерывный %.4f' % (L, EH, FH, EHc), flush=True)
gs2 = lambda s_: (1 - s_ * s_ / 3) * np.exp(-s_ * s_ / 8); gu2 = lambda s_: (s_ - s_ ** 3 / 9) * np.exp(-s_ * s_ / 10)
fc, fd = np.where(src, gs2(x), 0), np.where(src, gu2(x), 0)
def levels_of(K, f, g_, n_):
    p_ = K.T @ f; om = np.linspace(0.8, 2.4, 3201); S = Ob.spectrum(t[sel], g_(x[sel]) * p_[sel], om); pk = sorted(Ob.peaks(om, S / S.max(), 0.04)); return p_, [e for e, h in pk][:n_]
NO = int(os.environ.get('NO', '4'))
for R in [float(v) for v in os.environ.get('RF', '1,2,3,4,6,8').split(',')]:
    Uf, Uev, F = field([-R / 2, R / 2], 0.2); K, pa, pb, (Eg, Eu) = one_body(Uf)
    pc, levc = levels_of(K, fc, gs2, 3); pd, levd = levels_of(K, fd, gu2, 3)
    e2v = [round(e, 4) for e in levc if e > Eu + 0.05][:1]; ev_ = [round(Eg, 4)] + e2v; od_ = [round(Eu, 4)] + [round(e, 4) for e in levd if e > (e2v[0] if e2v else Eu) + 0.02][:1]   # чередование σg < σu < σg′ < σu′
    levs = (ev_ + od_)[:NO] if NO < 4 else ev_ + od_
    xc, amp = Fe.crystal_orbitals(w, pa + pb + pc + pd, levs, ts + 1.5, L - 4)
    keep = np.isin(np.round(-xc, 6), np.round(xc, 6)); xs = xc[keep]; idx = {round(v, 6): i for i, v in enumerate(xs)}; mir = np.array([idx[round(-v, 6)] for v in xs]); wx = xweights(xs)
    P = [(amp[k][keep], (1 if levs[k] in ev_ else -1) * amp[k][keep][mir]) for k in range(len(levs))]
    # Грам — Шмидт внутри чётности: возбуждённая орбиталь ортогонализуется к основной той же чётности (основные не трогаем)
    ip = lambda A_, B_: ((np.conj(A_[0]) * B_[0] + np.conj(A_[1]) * B_[1]) * wx).sum()
    nz_ = lambda A_: (A_[0] / math.sqrt(abs(ip(A_, A_))), A_[1] / math.sqrt(abs(ip(A_, A_))))
    P = [nz_(A_) for A_ in P]
    for g0, g1 in ((0, 1), (2, 3)):
        if g1 < len(P):
            c_ = ip(P[g0], P[g1]); P[g1] = nz_((P[g1][0] - c_ * P[g0][0], P[g1][1] - c_ * P[g0][1]))
    cx = ci_orbs(levs, P, xs, wx, F); c2 = ci_orbs([levs[0], levs[2]], [P[0], P[2]], xs, wx, F)
    Vc = Fn * (np.abs(xg - R / 2) + np.abs(xg + R / 2)); Ec, uc, vc = orbitals(Vc, 24)
    # те же «2 чётные + 2 нечётные» из непрерывных (по чётности ψ_L(x) = ±ψ_R(−x))
    mirc = (N_ - np.arange(N_)) % N_; par = [np.sign(np.real(np.vdot(uc[mirc, k], vc[:, k]))) for k in range(8)]
    sel_c = [k for k in range(8) if par[k] > 0][:2] + [k for k in range(8) if par[k] < 0][:2]
    c4 = ci_orbs([Ec[k] for k in sel_c], [(uc[:, k], vc[:, k]) for k in sel_c], xg, np.full(N_, hh), Fn)
    _, full = ci(Vc)
    print('R = %.1f: орбитали кристалла %s (наклон %.4f) | E − 2E_H: кристалл-КВ(4) синглет %+.4f, триплет %+.4f; кристалл-КВ(2) %+.4f / %+.4f || непр. та же КВ (4 орб.) %+.4f / %+.4f; полная КВ (24 орб.) %+.4f / %+.4f' % (
        R, levs, F, cx[1] - F * R - 2 * EH, cx[-1] - F * R - 2 * EH, c2[1] - F * R - 2 * EH, c2[-1] - F * R - 2 * EH, c4[1] - Fn * R - 2 * EHc, c4[-1] - Fn * R - 2 * EHc, full[1] - Fn * R - 2 * EHc, full[-1] - Fn * R - 2 * EHc), flush=True)
