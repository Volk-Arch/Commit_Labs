"""СЦЕНА «МИР РОЖДАЕТ ПАРЫ» (§515, вершиной без моря): срез t = 0 кристалла 3+1, оператор на нитях (world.threads) с поворотом κ;
ноги вершины — состояния отрицательной частоты, которые поле может перевернуть (|E| < ewin), заполненного моря нет; при сильном поле (ewin ≤ 0.3) — все отрицательные частоты.
Условие опыта — импульс внешнего поля E·x. Кадры: где частицы и античастицы. Единый построитель среза — core.crystal; excitations с legs — отсюда (бывшая копия в lab/world.py удалена)."""
import math, time
import numpy as np

KAP = 0.25                                                                     # масштаб атома: a₀ = 4 шага (условность счёта, core.HAND)

A0 = 1 / KAP; T_AU = 1 / KAP ** 2

def crystal_pairs(A=4.0, rho=1.0, kap=0.3, E=0.12, T=40.0, ramp=8.0, frames=24, ngrid=16, alpha=0.0, light=False, progress=None, vertex=True):
    """срез t = 0 кристалла 3+1 (куб ±A); оператор на нитях с поворотом κ на каждом событии (масса κ); импульс поля E вдоль x
    (потенциал E·x: включается за ramp, держится, выключается за ramp — после него частицы считаются без поля, поляризация уходит, пары остаются);
    шаг времени — точная эволюция e^{−iHdt} (поле — ступеньками по 1/20). Кадры: где частицы и где античастицы.
    vertex (§515): ноги вершины — отрицательные частоты, которые поле может перевернуть (|E| < ewin = π − E·(T−ramp) − 0.25); заполненного моря нет.
    При сильном поле (ewin ≤ 0.3) vertex=False — ноги все отрицательные частоты (дальние тоже переворачиваются).
    alpha > 0 — частицы видят друг друга: поле их заряда, α·Σ_j δρ_j/|x_i − x_j| (дальняя форма поля среза, канон 03), пересчитывается на каждом шаге.
    Заряд события размазан по его ячейке (радиус a из плотности, (3/4πρ)^⅓): поле α/√(r² + a²) — положительно определено (у голого 1/r на точках есть моды «одноимённые
    притягиваются» — от них среднее поле разваливалось при α ~ 1, §289).
    Шаг — самосогласованный (потенциал — среднее начала и конца шага, 3 итерации), h ≤ 0.5/α: энергия сохраняется (явный шаг при α ≳ 1 раскачивался, §289).
    light — свет (§290): кулон мгновенный (калибровка Кулона), поперечное поле A — фазы на нитях: перескок i → j по нити оси a множится на e^{i∫A} (интеграл
    вдоль нити — калибровочно честно); A живёт волновым уравнением того же оператора нитей Ä = −L A + 4πα j (L = Σ D_aᵀD_a, только поперечные моды; как §16),
    ток j = −∂E/∂A из состояния; запаздывание, магнетизм и излучение — отсюда. Энергия (вещество + кулон + свет) сохраняется."""
    import base64
    from goldlab.world.core import crystal, r_for_density
    from goldlab.world.threads import order_op, sea
    X = crystal([(-1e-6, 1e-6)] + [(-A, A)] * 3, r_for_density(rho, 4)); n = len(X); d = 4
    H0 = order_op(X, [1, 2, 3], kap * np.ones(n)).toarray(); xs = np.repeat(X[:, 1], d)
    e00, V00, Psi0 = sea(H0); DK = E * (T - ramp); ewin = math.pi - DK - 0.25
    vertex = vertex and ewin > 0.3                                                    # без моря: ноги вершины — отрицательные частоты, которые поле может перевернуть (§515)
    if vertex: Psi0 = V00[:, (e00 < 0) & (e00 > -ewin)]
    LEGS = Psi0 if vertex else None; Psi = Psi0.copy(); dt = T / (frames - 1); sub = max(1, int(np.ceil(dt / min(0.5, 0.5 / max(alpha, 1e-9))))); h = dt / sub; cache = {}
    def f(t): return round(20 * min(1.0, t / ramp, max(T - t, 0.0) / ramp)) / 20
    Gc = None
    if alpha > 0:
        Dx = np.linalg.norm(X[:, None, 1:] - X[None, :, 1:], axis=2); a_ = (3 / (4 * np.pi * rho)) ** (1 / 3); Gc = alpha / np.sqrt(Dx ** 2 + a_ ** 2)   # заряд размазан по ячейке
        rho0 = (np.abs(Psi0) ** 2).sum(1).reshape(-1, d).sum(1)
        e0, V0 = np.linalg.eigh(H0); U0 = V0 @ (np.exp(-1j * e0 * h)[:, None] * V0.conj().T)
    if light and alpha > 0:
        from goldlab.world.threads import threads, gammas
        Gm = gammas(4); Dm, CM = [], []
        for a in (1, 2, 3):
            D = np.zeros((n, n)); Cm = np.zeros((n, n))
            for g in threads(X, a):
                i_, j_ = np.meshgrid(np.arange(len(g)), np.arange(len(g)), indexing='ij'); ok = i_ != j_
                D[g[i_[ok]], g[j_[ok]]] = (-1.0) ** (i_[ok] - j_[ok]) / (i_[ok] - j_[ok]); xg = X[g, a]
                for p_ in range(1, len(g)):                                       # C(p) = ∫ A вдоль нити до события p (трапеции)
                    Cm[g[p_]] = Cm[g[p_ - 1]]; ds = xg[p_] - xg[p_ - 1]; Cm[g[p_], g[p_ - 1]] += ds / 2; Cm[g[p_], g[p_]] += ds / 2
            Dm.append(D); CM.append(Cm)
        Lw = sum(D.T @ D for D in Dm); Gr = np.vstack(Dm); PT = np.eye(3 * n) - Gr @ np.linalg.pinv(Lw) @ Gr.T
        wt, vt = np.linalg.eigh(PT); Bt = vt[:, wt > 0.5]; wl, Uc = np.linalg.eigh(Bt.T @ np.kron(np.eye(3), Lw) @ Bt); Ub = Bt @ Uc; om = np.sqrt(np.clip(wl, 1e-12, None))
        def H_of(Af, Vd):
            Hh = np.kron(np.diag(kap * np.ones(n)), Gm[3]).astype(complex)
            for k_ in range(3):
                C = CM[k_] @ Af[k_]; Hh += np.kron(1j * Dm[k_] * np.exp(1j * (C[None, :] - C[:, None])), Gm[k_])
            return Hh + np.diag(np.repeat(Vd, d))
        def current(Af, Ps):
            W = Ps @ Ps.conj().T; J = []
            for k_ in range(3):
                C = CM[k_] @ Af[k_]; Hk = np.kron(1j * Dm[k_] * np.exp(1j * (C[None, :] - C[:, None])), Gm[k_])
                Q = np.real((1j * Hk * W.T).reshape(n, d, n, d).sum((1, 3))); J.append(-(CM[k_].T @ (Q.sum(0) - Q.sum(1))))
            return np.array(J).reshape(-1)
        am = np.zeros(len(om)); vm = np.zeros(len(om)); cw, sw = np.cos(om * h), np.sin(om * h)
        def adv(src): a0 = am - src / om ** 2; return a0 * cw + vm / om * sw + src / om ** 2, -a0 * om * sw + vm * cw
    def drho(Ps): return (np.abs(Ps) ** 2).sum(1).reshape(-1, d).sum(1) - rho0
    def vself(Ps):
        if Gc is None: return 0.0
        return np.repeat(Gc @ drho(Ps), d)
    def eig(s_):
        if s_ not in cache: cache[s_] = np.linalg.eigh(H0 + E * s_ * np.diag(xs))
        return cache[s_]
    idx = np.clip(np.floor((X[:, 1:] + A) / (2 * A) * ngrid).astype(int), 0, ngrid - 1)
    def grid(v):
        g = np.zeros((ngrid,) * 3); np.add.at(g, (idx[:, 0], idx[:, 1], idx[:, 2]), v); return g
    rec = dict(t=[], part=[], hole=[], vol=[], vol_p=[], vol_h=[], np=[], nh=[], fld=[], dip=[], lgt=[], etot=[]); t = 0.0
    for k in range(frames):
        e, V = eig(f(t)); x = excitations(Psi, e, V, d, legs=LEGS)
        rec['t'].append(t); rec['np'].append(x['n_particles']); rec['nh'].append(x['n_holes']); rec['fld'].append(E * f(t)); rec['dip'].append(float(((np.abs(Psi) ** 2).sum(1) - (np.abs(Psi0) ** 2).sum(1)) @ xs)); rec['lgt'].append(float(((vm ** 2).sum() + (om ** 2 * am ** 2).sum()) / (8 * np.pi * alpha)) if light and alpha > 0 else 0.0)
        if light and alpha > 0:                                                   # полная энергия: вещество (с фазами) + кулон + свет — проверка
            r_ = drho(Psi); rec['etot'].append(float(np.real(np.trace(Psi.conj().T @ H_of((Ub @ am).reshape(3, n), E * f(t) * X[:, 1]) @ Psi)) + 0.5 * r_ @ Gc @ r_) + rec['lgt'][-1])
        gp, gh = grid(x['particles']), grid(x['holes']); rec['part'].append(gp.sum(2)); rec['hole'].append(gh.sum(2)); rec['vol'].append(gp + gh); rec['vol_p'].append(gp); rec['vol_h'].append(gh)
        if progress and progress((k + 1) / frames) is False: break
        for _ in range(sub):                                                      # шаг времени
            if Gc is None:
                e2, V2 = eig(f(t + h / 2)); Psi = V2 @ (np.exp(-1j * e2 * h)[:, None] * (V2.conj().T @ Psi))
            elif light:                                                           # свет: H зависит от A — шаг точной экспонентой, всё самосогласованно (4 итерации)
                Vx = E * f(t + h / 2) * xs; A0 = (Ub @ am).reshape(3, n); j0 = current(A0, Psi); am2, vm2 = adv(4 * np.pi * alpha * (Ub.T @ j0)); Pn = Psi
                for _ in range(4):
                    Am_ = (Ub @ (0.5 * (am + am2))).reshape(3, n); e2, V2 = np.linalg.eigh(H_of(Am_, Vx[::d] + 0.5 * (vself(Psi)[::d] + vself(Pn)[::d])))
                    Pn = V2 @ (np.exp(-1j * e2 * h)[:, None] * (V2.conj().T @ Psi)); am2, vm2 = adv(4 * np.pi * alpha * (Ub.T @ (0.5 * (j0 + current((Ub @ am2).reshape(3, n), Pn)))))
                Psi = Pn; am, vm = am2, vm2
            else:                                                                 # поле и заряд диагональны ⇒ расщепление e^{−iVh/2} e^{−iH₀h} e^{−iVh/2},
                Vext = E * f(t + h / 2) * xs; Va = Vext + vself(Psi)                  # потенциал — среднее начала и конца шага (самосогласованно, энергия сохраняется, §289)
                def step(V): ph = np.exp(-0.5j * h * V)[:, None]; return ph * (U0 @ (ph * Psi))
                Pn = step(Va)
                for _ in range(3): Pn = step(0.5 * (Va + Vext + vself(Pn)))
                Psi = Pn
            t += h
    F = np.array([np.c_[p, q] for p, q in zip(rec['part'], rec['hole'])])           # слева частицы, справа античастицы (вид сверху)
    U8 = np.round(255 * np.sqrt(F / max(float(F.max()), 1e-30))).astype(np.uint8)
    Vv = np.array(rec['vol']); Vv = np.round(255 * np.sqrt(Vv / max(float(Vv.max()), 1e-30))).astype(np.uint8)
    return dict(name='рождение пар в кристалле', N=ngrid, a0=None, t=rec['t'], frames=base64.b64encode(U8.tobytes()).decode(), shape=list(U8.shape),
                vol=base64.b64encode(Vv.tobytes()).decode(), vshape=list(Vv.shape), nuclei=[[] for _ in rec['t']], tm=rec['t'],
                series={'частиц над морем': rec['np'], 'античастиц (дырок)': rec['nh'], 'поле': rec['fld'], 'разнесённость зарядов': rec['dip'], 'энергия света': rec['lgt'], 'полная энергия': rec['etot']}, objects=[], grids=dict(part=rec['vol_p'], hole=rec['vol_h'], step=2 * A / ngrid),
                about=['Срез t = 0 кристалла 3+1, куб ±%g (%d событий); оператор на нитях, масса κ = %g; импульс поля E = %g вдоль x.' % (A, n, kap, E) + (' Пары — вершиной: ноги — %d состояний отрицательной частоты, которые поле может перевернуть (|E| < %.2f); заполненного моря нет.' % (LEGS.shape[1], ewin) if vertex else ' Ноги вершины — все отрицательные частоты (поле сильное: сдвиг импульса %.1f за импульс, дальние ноги тоже переворачиваются).' % DK),
                       'Кадр: слева — частицы, справа — античастицы (вид сверху); объём — где они есть. После выключения поля остаются только настоящие пары.'])

def excitations(Psi, e, V, d, Psi0=None, legs=None):
    """кто есть где. Psi — занятые состояния (столбцы) сейчас; (e, V) — спектр H сейчас; d — компонент спинора на событии.
    Частица — занятое состояние с E > 0, античастица — пустое с E < 0. Заряд по событиям: δρ = ρ − ρ_вакуума (Psi0 — занятые вакуума).
    legs (§515, без моря): античастица там, откуда нога ушла из отрицательных частот — holes = |legs|² − занятость отрицательных, n_holes = число ног − занятость.
    Возвращает плотности частиц и дырок по событиям, их числа и δρ (если дан Psi0)."""
    A = V.conj().T @ Psi; occ = (np.abs(A) ** 2).sum(1); up = e > 0                     # заселённость каждого состояния H
    Vp = V[:, up] * np.sqrt(occ[up]); Vm = V[:, ~up] * np.sqrt(np.clip(1 - occ[~up], 0, 1))
    part = (np.abs(Vp) ** 2).sum(1).reshape(-1, d).sum(1); hole = (np.abs(Vm) ** 2).sum(1).reshape(-1, d).sum(1)
    out = dict(particles=part, holes=hole, n_particles=float(occ[up].sum()), n_holes=float((1 - occ[~up]).sum()))
    if legs is not None:                                                                  # без моря: ноги вершины (§515)
        neg = (np.abs(V[:, ~up] * np.sqrt(occ[~up])) ** 2).sum(1).reshape(-1, d).sum(1)
        out['holes'] = np.clip((np.abs(legs) ** 2).sum(1).reshape(-1, d).sum(1) - neg, 0, None); out['n_holes'] = float(legs.shape[1] - occ[~up].sum())
    if Psi0 is not None: out['charge'] = ((np.abs(Psi) ** 2).sum(1) - (np.abs(Psi0) ** 2).sum(1)).reshape(-1, d).sum(1)
    return out
