"""Ц3–Ц4: «матрица = состояние среды» — голономия стрелки тени по петлям графа и фазон как среда (журнал `track31-doc` §54).
Ц3. У каждого события есть стрелка — направление его тени n = s/|s| ∈ S³ (единичный кватернион). Переносим её по связям тремя естественными способами и обходим петли
    (две случайные цепочки связей между A ≺ B: вверх по одной, вниз по другой):
      П1 — левый сдвиг кватернионом n_B n_A⁻¹ (S³ — группа: естественный перенос);
      П2 — кратчайший поворот R⁴, переводящий n_A в n_B;
      П3 — кватернион тени самой связи q(d*) (d — разность событий).
    Петля Вильсона W = ⟨tr H⟩/4 против размера петли (собственное время τ_AB): закон периметра — −ln W ∝ τ (число связей), закон площади (струна) — ∝ τ².
Ц4. Среда = фазон (сдвиг окна): (а) сдвиг на тень вектора решётки b* даёт тот же кристалл, сдвинутый на b — голономия замкнутого пути фазона — вектор решётки (абелева, квантована);
    (б) повороты тени: при круглом окне невидимы; некруглое окно (куб) делает их видимыми, но тогда буст перестаёт быть симметрией — поворот окна есть буст, а не внутренняя свобода."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world.core import numbers, TAU, TAU_, ST, SI

S5 = 5 ** .5

def gen31(H, r, Rbig=None, shift=(0, 0, 0, 0), window=None):
    """события 3+1 в ромбе высоты H с координатами Z[τ] (a, b по каждой оси), тенью и физикой; окно — шар радиуса r вокруг shift (или window(S) поверх шара Rbig)."""
    hh = H / 2; R = Rbig or r; axes = []
    for k in range(4):
        if k == 0: c, cp = numbers(-hh / ST, hh / ST, (shift[0] - R) / SI, (shift[0] + R) / SI); x, s = c * ST, cp * SI
        else: c, cp = numbers(-hh, hh, shift[k] - R, shift[k] + R); x, s = c, cp
        b = np.round((c - cp) / S5).astype(int); a = np.round(c - b * TAU).astype(int); axes.append((x, s, a, b))
    X = np.zeros((1, 0)); S = np.zeros((1, 0)); A = np.zeros((1, 0), int); Bc = np.zeros((1, 0), int)
    for x, s, a, b in axes:
        n0, n1 = len(X), len(x)
        X = np.hstack([np.repeat(X, n1, 0), np.tile(x, n0)[:, None]]); S = np.hstack([np.repeat(S, n1, 0), np.tile(s, n0)[:, None]])
        A = np.hstack([np.repeat(A, n1, 0), np.tile(a, n0)[:, None]]); Bc = np.hstack([np.repeat(Bc, n1, 0), np.tile(b, n0)[:, None]])
        keep = ((S - np.array(shift[:S.shape[1]])) ** 2).sum(1) <= R * R; X, S, A, Bc = X[keep], S[keep], A[keep], Bc[keep]
    keep = np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= hh
    if window is not None: keep &= window(S - np.array(shift))
    o = np.argsort(X[keep, 0], kind='stable'); return X[keep][o], S[keep][o], A[keep][o], Bc[keep][o]

def Lq(q):                                            # левое умножение на кватернион q = (w, x, y, z) как матрица 4×4
    w, x, y, z = q; return np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]])

def rot_min(a, b):                                    # кратчайший поворот R⁴, переводящий единичный a в единичный b
    c = float(a @ b)
    if 1 + c < 1e-9:                                  # противоположные: поворот на π в плоскости (a, e), e ⟂ a
        e = np.eye(4)[np.argmin(np.abs(a))]; e = e - (e @ a) * a; e /= np.linalg.norm(e); return np.eye(4) - 2 * np.outer(a, a) - 2 * np.outer(e, e)
    v = a + b; return np.eye(4) - np.outer(v, v) / (1 + c) + 2 * np.outer(b, a)

def part_C3(rho=2.0, H=10.0, npair=60, nloop=12, seed=5):
    T0 = time.time(); r = (25 * rho / (math.pi ** 2 / 2)) ** 0.25; X, S, A, Bc = gen31(H, r); n = len(X)
    d = X[None, :, :] - X[:, None, :]; C = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12); del d
    Cf = C.astype(np.float32); Lk = C & ((Cf @ Cf) < 0.5); del Cf
    nrm = np.linalg.norm(S, axis=1); Nd = S / np.maximum(nrm, 1e-12)[:, None]
    print('Ц3. мир ядра 3+1, ρ = %g, ромб H = %g: событий %d, связей %d (%.1f на событие); стрелка тени n = s/|s| ∈ S³   %.0f с'
          % (rho, H, n, Lk.sum(), Lk.sum() / n, time.time() - T0), flush=True)
    rs = np.random.default_rng(seed)
    def chain(a, b):                                  # цепочка из коротких связей (случайно из трёх самых коротких): длинная, «прямая»
        cur = a; path = [a]
        while not Lk[cur, b]:
            nxt = np.nonzero(Lk[cur] & C[:, b])[0]
            if len(nxt) == 0: return None
            dd = X[nxt] - X[cur]; tt = dd[:, 0] ** 2 - (dd[:, 1:] ** 2).sum(1); cand = nxt[np.argsort(tt)[:3]]
            cur = int(rs.choice(cand)); path.append(cur)
        path.append(b); return path
    def link_U(kind, i, j):                           # перенос по связи i → j (i ≺ j)
        if kind == 1: return Lq(Nd[j]) @ Lq(Nd[i]).T
        if kind == 2: return rot_min(Nd[i], Nd[j])
        ds = S[j] - S[i]; return Lq(ds / np.linalg.norm(ds))
    I, J = np.nonzero(Lk); ok = (nrm[I] > 1e-9) & (nrm[J] > 1e-9); cl = (Nd[I[ok]] * Nd[J[ok]]).sum(1)
    ri = rs.integers(0, n, 20000); rj = rs.integers(0, n, 20000); okr = (nrm[ri] > 1e-9) & (nrm[rj] > 1e-9); cr = (Nd[ri[okr]] * Nd[rj[okr]]).sum(1)
    dl = X[J] - X[I]; tl = dl[:, 0] ** 2 - (dl[:, 1:] ** 2).sum(1); sh = ok & (tl <= np.quantile(tl, 0.1)); cs = (Nd[I[sh]] * Nd[J[sh]]).sum(1)
    print('   скоррелированы ли стрелки соседей: ⟨n_A·n_B⟩ по связям %.3f ± %.3f, по 10%% самых коротких связей %.3f, по случайным парам %.3f (1 — одинаковы, 0 — независимы)'
          % (cl.mean(), cl.std(), cs.mean(), cr.mean()), flush=True)
    cen = np.linalg.norm(X[:, 1:], axis=1) < 1.5; lo = np.nonzero(cen & (X[:, 0] < -H / 2 + 2.0))[0]; hi = np.nonzero(cen & (X[:, 0] > -H / 2 + 2.2))[0]
    rows = []; Hs = {1: [], 2: [], 3: []}; T1err = 0.0
    for _ in range(npair * 6):
        if len(rows) >= npair: break
        a = int(rs.choice(lo)); b = int(rs.choice(hi))
        if not C[a, b] or nrm[a] < 1e-9 or nrm[b] < 1e-9: continue
        dt = X[b] - X[a]; tau = math.sqrt(dt[0] ** 2 - (dt[1:] ** 2).sum())
        Ws = {1: [], 2: [], 3: []}; P = []
        for _ in range(nloop):
            c1, c2 = chain(a, b), chain(a, b)
            if c1 is None or c2 is None or c1 == c2 or min(nrm[c1 + c2]) < 1e-9: continue
            for k in (1, 2, 3):
                Hm = np.eye(4)
                for i, j in zip(c1[:-1], c1[1:]): Hm = link_U(k, i, j) @ Hm
                for i, j in zip(c2[::-1][:-1], c2[::-1][1:]): Hm = link_U(k, j, i).T @ Hm     # вниз — обратный перенос
                Ws[k].append(np.trace(Hm) / 4); Hs[k].append(Hm)
                if k == 1: T1err = max(T1err, float(np.abs(Hm - np.eye(4)).max()))
            P.append(len(c1) + len(c2) - 2)
        if len(P) < 3: continue
        rows.append((tau, np.mean(P), np.mean(Ws[1]), np.mean(Ws[2]), np.mean(Ws[3])))
    R = np.array(rows); R = R[np.argsort(R[:, 0])]
    print('   петель: %d пар событий × до %d петель; П1 (левый сдвиг): отклонение голономии от единицы ≤ %.1e — перенос плоский (S³ — группа)   %.0f с'
          % (len(R), nloop, T1err, time.time() - T0), flush=True)
    edges = np.quantile(R[:, 0], [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    print('   τ_AB      связей в петле   W(П2)    W(П3)', flush=True)
    bins = []
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        m = (R[:, 0] >= lo_) & (R[:, 0] <= hi_ + 1e-12)
        if m.sum() == 0: continue
        bins.append((R[m, 0].mean(), R[m, 1].mean(), R[m, 3].mean(), R[m, 4].mean()))
        print('   %5.2f     %6.1f          %+.4f  %+.4f' % bins[-1], flush=True)
    B = np.array(bins)
    for k, nm in ((2, 'П2 кратчайший поворот'), (3, 'П3 кватернион связи')):
        w = B[:, k]; ok = w > 0.02
        if ok.sum() >= 3:
            sl_t = np.polyfit(np.log(B[ok, 0]), np.log(-np.log(w[ok])), 1)[0]; sl_p = np.polyfit(np.log(B[ok, 1]), np.log(-np.log(w[ok])), 1)[0]
            per = np.mean(-np.log(w[ok]) / B[ok, 1])
            print('   %s: −ln W ∝ τ^%.2f, ∝ (число связей)^%.2f; на одну связь −ln W/связь = %.3f (закон периметра — показатель по числу связей ≈ 1; площади — по τ ≈ 2)'
                  % (nm, sl_t, sl_p, per), flush=True)
        else: print('   %s: W мало уже на малых петлях (%s) — голономия случайная с первых связей' % (nm, ' '.join('%.3f' % x for x in w)), flush=True)
    for k in (2, 3):
        Hk = Hs[k][:60]; cm = np.mean([np.abs(a @ b - b @ a).max() for a in Hk for b in Hk])
        # разложение SO(4) на левую и правую SU(2): след левой и правой части через самодуальные/антисамодуальные следы
        print('   П%d: средняя некоммутативность голономий max|[H₁, H₂]| = %.3f (0 — абелева)' % (k, cm), flush=True)
    return R

def part_C4(rho=2.0, H=7.0):
    T0 = time.time(); r = (25 * rho / (math.pi ** 2 / 2)) ** 0.25
    # (а) фазон: сдвиг окна на тень вектора решётки b* = тот же кристалл, сдвинутый на b
    b = np.array([[1, 1], [0, 1], [1, 0], [0, 0]])                                      # b = (1 + τ, τ, 1, 0) в Z[τ]⁴
    bx = np.array([(b[k, 0] + b[k, 1] * TAU) * (ST if k == 0 else 1) for k in range(4)]); bs = np.array([(b[k, 0] + b[k, 1] * TAU_) * (SI if k == 0 else 1) for k in range(4)])
    s0 = np.array([0.13, -0.07, 0.21, 0.05])
    X1, S1, _, _ = gen31(H + 8, r, shift=tuple(s0)); X2, S2, _, _ = gen31(H + 8, r, shift=tuple(s0 + bs))
    inner = lambda X: X[np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= H / 2]
    A1 = {tuple(np.round(x, 6)) for x in inner(X1 + bx)}; A2 = {tuple(np.round(x, 6)) for x in inner(X2)}
    print('Ц4 (а). фазон: окно сдвинуто на тень вектора решётки b* (b = (1+τ, τ, 1, 0)): кристалл = прежний, сдвинутый на b — совпало событий %d из %d / %d'
          % (len(A1 & A2), len(A1), len(A2)), flush=True)
    # сдвиги коммутируют, замкнутый путь фазона возвращает кристалл в себя с точностью до вектора решётки: голономия — вектор Z[τ]⁴ (абелева, квантована)
    sa = np.array([0.31, 0.0, 0.0, 0.0]); sb = np.array([0.0, 0.27, 0.0, 0.0])
    Xab, _, _, _ = gen31(H, r, shift=tuple(s0 + sa + sb)); nflip = len({tuple(np.round(x, 6)) for x in gen31(H, r, shift=tuple(s0))[0]} ^ {tuple(np.round(x, 6)) for x in Xab})
    print('   сдвиг окна на (0.31, 0.27, 0, 0) переставляет %d событий (локальные перескоки — свобода среды); порядок сдвигов не важен (сдвиги складываются) — группа абелева' % nflip, flush=True)
    # (б) повороты тени: буст Λ (t' = τt + x, x' = τt + τx) — симметрия кристалла с круглым окном; с кубическим — нет
    def boost(A_, B_):                                                                   # действие буста на коэффициенты Z[τ] по осям t, x: умножение на τ: (a, b) → (b, a + b)
        mt = lambda a, b: (b, a + b)
        at, bt = A_[:, 0], B_[:, 0]; ax, bx_ = A_[:, 1], B_[:, 1]
        tt = mt(at, bt); tx = mt(ax, bx_)
        nt = (tt[0] + ax, tt[1] + bx_); nx = (tt[0] + tx[0], tt[1] + tx[1])
        A2 = A_.copy(); B2 = B_.copy(); A2[:, 0], B2[:, 0] = nt; A2[:, 1], B2[:, 1] = nx; return A2, B2
    def shadow_of(A_, B_): return np.stack([(A_[:, k] + B_[:, k] * TAU_) * (SI if k == 0 else 1) for k in range(4)], 1)
    for nm, win, Rb in (('шар', None, r), ('куб', lambda Sh: np.abs(Sh).max(1) <= r * 0.62, r * 1.3)):
        X, S, A_, B_ = gen31(H, r, Rbig=Rb, window=win)
        A2, B2 = boost(A_, B_); Sb = shadow_of(A2, B2)
        inw = (np.linalg.norm(Sb, axis=1) <= r) if win is None else win(Sb)
        print('Ц4 (б). окно — %s: событий %d; после буста тень осталась в окне у %.4f событий (1 — буст симметрия кристалла)' % (nm, len(X), inw.mean()), flush=True)
    print('   вывод: поворот тени — это буст (двойник Лоренца); круглое окно делает его невидимым (точный Лоренц), некруглое — ломает Лоренц, а не даёт внутреннюю свободу   %.0f с'
          % (time.time() - T0), flush=True)

if __name__ == '__main__':
    part = os.environ.get('PART', '34')
    if '3' in part: part_C3(rho=float(os.environ.get('RHO', '2')), H=float(os.environ.get('HW', '10')))
    if '4' in part: part_C4()
