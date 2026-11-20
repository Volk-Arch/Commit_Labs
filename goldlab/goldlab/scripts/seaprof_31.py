"""§347: какой профиль части 15 выбирает море — не три обода, а весь профиль по типам меток (вопрос §344: обода пока не выбираются одним правилом).
Запись. При фазе 0° (§330) энергия моря BdG (§344) — точно энергия двух дираковских морей с потенциалами ±A:
ΔE = ½[S(H + A) + S(H − A)] − S(H), A = a − c·p(метка)·J, c = a·β, S — сумма отрицательных уровней (из U H* U† = −H и U J U† = −J).
Часть 10 — сдвиг уровня Ферми на ∓a: пока a меньше щели H над нулевыми модами, она двигает только восемь нулей, ΔE₁₀ = −4a. Часть 15 — потенциал, связанный с B−L (J), на метках.
Второй порядок по части 15: ΔE = −4a + c²·Σ q_XY·p_X·p_Y, q_XY = −Σ_{e_n<a<e_m} Re[(J_X)_nm (J_Y)_mn]/(e_m − e_n), J_X = P_X ⊗ J; q от a не зависит; связь пары J_XY (§344) = 2c²·q_XY.
Что выбирает море — обобщённая задача q·v = λ·N·v: λ — энергия на единицу веса Σ N p² (при равной локальной связи на всех метках низшая форма — первая неустойчивость).
Разбиения меток: 193 орбиты поворотов плоскостей (без требования симметрии), 38 классов полной симметрии задачи (повороты и перестановки плоскостей, общее отражение),
19 типов меток (в текстуру масс входит только среднее профиля по типу: семейства на типе постоянны, §337). То же — для собственных морей миров 245 и 13.
Запуск: python seaprof_31.py   [~3 мин; EXACT=all — точная сверка второго порядка на всех 19 типах при весе 1, ещё ~10 мин]"""
import os, sys, time, itertools, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.thin_families import tau, n, d, y2, G6, rk, thin_H, sectors, lab, types, t2, Nt, nt, I, cw, Yw, amp, G, schur
from goldlab.instruments.masses import Y
A = float(os.environ.get('A', '0.3'))
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for a in S: M = M @ G6[a]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G6): return M
U = Umat(1); J = sum(1j * G6[2 * j] @ G6[2 * j + 1] / 2 for j in range(3)); UJ = U @ J
tn = lambda t: '(' + ', '.join({0.618034: 'τ⁻¹', 1.0: '1', 1.618034: 'τ'}[x] for x in types[t] if x > 0) + ')' if t else '(0)'
def nthreads(ls):
    """число нитей (длины ≥ 2) через метку: по скольким осям у метки есть соседи в мире ls"""
    key = set(map(tuple, I[ls])); return {int(l): sum(any(tuple(list(I[l][:a]) + [s] + list(I[l][a + 1:])) in key for s in range(len(cw)) if s != I[l][a]) for a in range(6)) for l in ls}
def modes(q, N):
    """формы (q, N): λ по возрастанию, профили в столбцах, Σ N p² = 1"""
    Ns = np.sqrt(np.asarray(N, float)); lam, V = la.eigh(q / Ns[:, None] / Ns[None, :]); return lam, V / Ns[:, None]
def gain(X, e):
    """q = −Π(a) по списку матриц J_X в собственном базисе"""
    occ = e < A; emp = e > A; K = np.sqrt(1.0 / (e[emp][None, :] - e[occ][:, None])); Yv = np.array([(x[occ][:, emp] * K).ravel() for x in X]); return -np.real(Yv.conj() @ Yv.T)
# 1. запись и собственные моря малых миров (плотно)
for k in (1, 2):
    ls = np.where(y2 < rk(k))[0]; m = len(ls); H = thin_H(ls).toarray(); e, Psi = la.eigh(H); tt = sorted(set(lab[ls])); nth = nthreads(ls)
    if k == 1:
        UU = np.kron(np.eye(m), U); pr = (np.abs(y2[ls] - 3 * tau ** -2) < 1e-6) * 1.0 - (np.abs(y2[ls] - tau ** -2) < 1e-6)
        D = A * UU + A * np.kron(np.diag(pr), UJ); Hb = np.block([[H, D], [D.conj().T, -H.conj()]]); Eb = -0.25 * np.abs(la.eigvalsh((Hb + Hb.conj().T) / 2)).sum() + 0.5 * np.abs(e).sum()
        Ap = A * np.eye(m * d) - A * np.kron(np.diag(pr), J); Es = -0.25 * (np.abs(la.eigvalsh(H + Ap)).sum() + np.abs(la.eigvalsh(H - Ap)).sum()) + 0.5 * np.abs(e).sum()
        print('запись, мир 245, обода (+, −): max |U H* U† + H| = %.1e, |U J U† + J| = %.1e; BdG %.9f, два моря H ± A %.9f (расхождение %.1e)'
              % (np.abs(UU @ H.conj() @ UU.conj().T + H).max(), np.abs(U @ J @ U.conj().T + J).max(), Eb, Es, abs(Eb - Es)), flush=True)
    q = gain([Psi.conj().T @ np.kron(np.diag((lab[ls] == t) * 1.0), J) @ Psi for t in tt], e); N = np.array([(lab[ls] == t).sum() for t in tt]); lam, P = modes(q, N); nz = np.abs(e) > 1e-9
    print('собственное море мира %d: нулей %d, щель над нулями %.6f; выигрыш на метку q_XX/N по типам (нитей через метку): %s'
          % (m, (~nz).sum(), np.abs(e[nz]).min(), '; '.join('%s %.4f (%d)' % (tn(t), q[i, i] / N[i], nth[int(ls[lab[ls] == t][0])]) for i, t in enumerate(tt))))
    for i in range(2):
        w = N * P[:, i] ** 2; j = int(np.argmax(w)); print('   форма %d: λ = %.4f, вес %.3f на типе %s (|y′|² = %.3f; последняя оболочка мира — %.3f)' % (i, lam[i], w[j], tn(tt[j]), t2[tt[j]], t2[tt[-1]]), flush=True)
# 2. всё море: секторы поворотов, орбиты, классы симметрии
ls = np.arange(n); H = thin_H(ls); sec = sectors(ls, H); IJ = sp.kron(sp.identity(n), sp.csr_matrix(J)).tocsr(); keyY = {tuple(np.round(v, 9)): i for i, v in enumerate(Yw)}
lmap = lambda f: np.array([keyY[tuple(np.round(f(v), 9))] for v in Yw])
def rot(j):
    def f(v): z = v.copy(); z[2 * j], z[2 * j + 1] = -v[2 * j + 1], v[2 * j]; return z
    return f
def swap(j, k):
    def f(v): z = v.copy(); z[[2 * j, 2 * j + 1, 2 * k, 2 * k + 1]] = v[[2 * k, 2 * k + 1, 2 * j, 2 * j + 1]]; return z
    return f
def refl(v): z = v.copy(); z[[1, 3, 5]] *= -1; return z
def classes(maps, m):
    """классы эквивалентности на 0…m−1 под отображениями maps"""
    par = np.arange(m)
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for mp in maps:
        for i in range(m):
            r1, r2 = find(i), find(int(mp[i]))
            if r1 != r2: par[r1] = r2
    root = np.array([find(i) for i in range(m)]); return np.unique(root, return_inverse=True)[1]
orb = classes([lmap(rot(j)) for j in range(3)], n); Ko = orb.max() + 1; No = np.bincount(orb); otype = np.array([lab[np.where(orb == o)[0][0]] for o in range(Ko)])
omap = lambda mp: (lambda om: (om.__setitem__(orb, orb[mp]), om)[1])(np.zeros(Ko, int)); gmaps = [omap(lmap(f)) for f in (swap(0, 1), swap(1, 2), refl)]
gcl = classes(gmaps, Ko); Kg = gcl.max() + 1; Tg = np.zeros((Ko, Kg)); Tg[np.arange(Ko), gcl] = 1; Tt = np.zeros((Ko, nt)); Tt[np.arange(Ko), otype] = 1; Ng = Tg.T @ No; gtype = np.array([otype[np.where(gcl == g)[0][0]] for g in range(Kg)])
S = []; EV = []; qo = np.zeros((Ko, Ko))
for kk, B in sec.items():
    B = B.tocsc(); h = (B.conj().T @ (H @ B)).toarray(); h = (h + h.conj().T) / 2; Js = (B.conj().T @ (IJ @ B)).toarray(); lb = np.array([B.indices[B.indptr[j]] // d for j in range(B.shape[1])]); ct = lab[lb]; co = orb[lb]
    assert np.abs(Js[co[:, None] != co[None, :]]).max() < 1e-12; S.append((h, Js, ct)); e, Psi = la.eigh(h); EV.append(e); Gm = Js @ Psi; occ = e < A; emp = e > A
    K = np.sqrt(1.0 / (e[emp][None, :] - e[occ][:, None])); Yv = np.zeros((Ko, occ.sum() * emp.sum()), np.complex64)
    for o in np.unique(co): r = co == o; Yv[o] = ((Psi[r][:, occ].conj().T @ Gm[r][:, emp]) * K).ravel()
    qo -= np.real(Yv.conj() @ Yv.T)
del Yv; eall = np.sort(np.concatenate(EV)); E0 = -0.5 * np.abs(eall).sum(); nz = np.abs(eall) > 1e-9; q = Tt.T @ qo @ Tt; qg = Tg.T @ qo @ Tg; c2 = A * A
print('всё море: уровней %d, нулей %d, щель над нулями %.6f (уровней с 0 < |e| < a: %d) ⇒ часть 10 двигает только нули: ΔE₁₀ = −4a = %.4f; орбит поворотов %d, классов полной симметрии %d, типов %d   %.0f с'
      % (len(eall), (~nz).sum(), np.abs(eall[nz]).min(), (nz & (np.abs(eall) < A)).sum(), -4 * A, Ko, Kg, nt, time.time() - T0), flush=True)
print('симметрии q (max |q − g q gᵀ|): перестановки плоскостей %.0e, %.0e; общее отражение %.0e' % tuple(np.abs(qo - qo[np.ix_(om, om)]).max() for om in gmaps))
def exact(p):
    """точная энергия при фазе 0°: p — профиль по типам меток"""
    E = 0.0
    for h, Js, ct in S:
        Ap = A * np.eye(len(ct)) - A * (p[ct][:, None] * Js); E += -0.25 * (np.abs(la.eigvalsh(h + Ap)).sum() + np.abs(la.eigvalsh(h - Ap)).sum())
    return E - E0
def prof(**kw): p = np.zeros(nt); [p.__setitem__(int(k[1:]), v) for k, v in kw.items()]; return p
tT, tO, tA, tB = 17, 18, 4, 1                                                            # типы на ободах: (τ⁻¹, τ) и (1, 1, 1) — обод 3.000; (τ⁻¹, τ⁻¹, τ⁻¹) — 1.146; (τ⁻¹) — 0.382
assert abs(t2[tT] - 3) < 1e-6 and abs(t2[tO] - 3) < 1e-6 and max(types[tT]) > 1.5 and abs(t2[tA] - 3 * tau ** -2) < 1e-6 and abs(t2[tB] - tau ** -2) < 1e-6
ex = exact(prof(t4=1, t1=-1)); print('сверка с §344: точная энергия двух ободов (0, +, −) двумя морями %.6f (там −5.319396 по Намбу)   %.0f с' % (ex, time.time() - T0), flush=True)
ex = (exact(prof(t17=1)) + 4 * A) / (c2 * Nt[tT]); print('второй порядок против точного, один тип (τ⁻¹, τ) при весе 1: q_XX/N = %.4f, точно %.4f   %.0f с' % (q[tT, tT] / Nt[tT], ex, time.time() - T0), flush=True)
if os.environ.get('EXACT', '') == 'all':                                                 # все типы при весе 1: расхождение 0.1–0.2 %, у (τ⁻¹, τ) — 1.6 %
    for t in range(nt): p = np.zeros(nt); p[t] = 1.0; print('   тип %2d %-32s точно %.4f | второй порядок %.4f   %.0f с' % (t, tn(t), (exact(p) + 4 * A) / (c2 * Nt[t]), q[t, t] / Nt[t], time.time() - T0), flush=True)
print('связи пар типов на ободах J = 2c²·q (точные из §344 в скобках): a = 0.3: (τ⁻¹, τ)–0.382 %+.4f (+0.0950), (τ⁻¹, τ)–(1, 1, 1) %+.4f (+0.0474), (τ⁻¹, τ)–1.146 %+.4f (+0.0046), (1, 1, 1)–0.382 %+.4f (+0.0018), 1.146–0.382 %+.5f (+0.00034)'
      % tuple(2 * c2 * q[i, j] for i, j in ((tT, tB), (tT, tO), (tT, tA), (tO, tB), (tA, tB))))
print('                                                              a = 0.1: (τ⁻¹, τ)–0.382 %+.5f (+0.01084), (τ⁻¹, τ)–(1, 1, 1) %+.5f (+0.00562), (τ⁻¹, τ)–1.146 %+.5f (+0.00136), (1, 1, 1)–0.382 %+.5f (+0.00020), 1.146–0.382 %+.6f (+0.00003)'
      % tuple(2 * 0.01 * q[i, j] for i, j in ((tT, tB), (tT, tO), (tT, tA), (tO, tB), (tA, tB))))
# 3. выигрыш на метку по типам и нити
nth = nthreads(ls); print('выигрыш на метку q_XX/N по типам (в единицах c²):')
for t in range(nt): print('   тип %2d %-32s |y′|² = %.3f, меток %4d, нитей через метку %d: %.4f' % (t, tn(t), t2[t], Nt[t], nth[int(np.where(lab == t)[0][0])], q[t, t] / Nt[t]))
print('   равномерный профиль (p = 1 на всех метках): %.4f' % (q.sum() / n))
# 4. формы
lam, P = modes(q, Nt); w = Nt * P[:, 0] ** 2; p0 = P[:, 0] / P[tT, 0]
print('формы по 19 типам: λ = %s … %.4f' % (' '.join('%.4f' % x for x in lam[:6]), lam[-1]))
print('   главная форма: λ = %.4f, вес на типе (τ⁻¹, τ) %.3f; профиль в долях значения на (τ⁻¹, τ): на ободах — (1, 1, 1) %+.4f, 1.146 %+.4f, 0.382 %+.4f; наибольшие примеси — %s'
      % (lam[0], w[tT], p0[tO], p0[tA], p0[tB], ', '.join('%s %+.3f' % (tn(t), p0[t]) for t in np.argsort(-np.abs(p0))[1:5])))
iu = np.triu_indices(nt, 1); rn = q / np.sqrt(np.outer(np.diag(q), np.diag(q)))
print('   связи между типами слабые: наибольшая |q_XY|/√(q_XX·q_YY) = %.3f; противоположный знак выгоден %d парам типов из %d' % (np.abs(rn[iu]).max(), (q[iu] > 0).sum(), len(iu[0])))
lg_, Pg = modes(qg, Ng); print('формы по 38 классам полной симметрии: λ = %s … %.4f' % (' '.join('%.4f' % x for x in lg_[:6]), lg_[-1]))
for i in range(2):
    wg = Ng * Pg[:, i] ** 2; cl = np.where(gtype == tT)[0]; pm = Pg[:, i] / Pg[np.argmax(np.abs(Pg[:, i])), i]; pbar = (Ng[cl] * pm[cl]).sum() / Nt[tT]
    print('   форма %d: λ = %.4f, вес на типе (τ⁻¹, τ) %.3f; классы типа: %s; среднее по типу %+.3f' % (i, lg_[i], wg[cl].sum(), ', '.join('%+.3f на %d метках' % (pm[g], Ng[g]) for g in cl), pbar))
lo, Po = modes(qo, No); m24 = (otype == tT) & (No == 4); om = gmaps[2]                    # 24 метки типа (τ⁻¹, τ), где τ и τ⁻¹ стоят в одной плоскости
print('формы по 193 орбитам (симметрия не требуется): λ = %s; три низшие: вес на 24 метках (τ⁻¹, τ) с τ и τ⁻¹ в одной плоскости — %s; при общем отражении профиль переходит в себя с множителем %s ⇒ среднее по типу — нуль'
      % (' '.join('%.4f' % x for x in lo[:6]), ', '.join('%.3f' % (No * Po[:, i] ** 2)[m24].sum() for i in range(3)), ', '.join('%+.3f' % (No * Po[om, i] * Po[:, i]).sum() for i in range(3))))
# 5. профили на ободах: энергия на единицу веса
R = lambda p: p @ q @ p / (p @ (Nt * p))
print('энергия на единицу веса для профилей на ободах (низшая форма %.4f, равномерный профиль %.4f):' % (lam[0], q.sum() / n))
for nm_, p in (('два обода (0, +, −)', prof(t4=1, t1=-1)), ('чередование (−, +, −)', prof(t17=-1, t18=-1, t4=1, t1=-1)), ('минимум §344 по типам (−, +, +, +)', prof(t17=-1, t18=1, t4=1, t1=1)),
               ('только обод 3.000', prof(t17=1, t18=1)), ('только обод 1.146', prof(t4=1)), ('только обод 0.382', prof(t1=1))):
    print('   %-36s %.4f' % (nm_ + ':', R(p)))
# 6. текстура главной формы (в текстуру входит среднее по типу)
Fp = lambda kap, p: schur(G + kap * np.einsum('t,it,jt->ij', p * Nt, amp, amp)); y = Y(13.57); dat = np.array([y[8] / y[5], y[7] / y[4], y[6] / y[3]]); pa = prof(t17=-1, t18=-1, t4=1, t1=-1)
print('текстура лептон/низ (третье, второе, первое; опыт при 10^13.57: %s): чередование §337 — %s; главная форма моря со значением −1 на (τ⁻¹, τ) — %s; со значением +1 — %s'
      % (' '.join('%.3f' % x for x in dat), ' '.join('%.3f' % x for x in Fp(1.5, pa) / Fp(-.5, pa)), ' '.join('%.3f' % x for x in Fp(1.5, -p0) / Fp(-.5, -p0)), ' '.join('%.3f' % x for x in Fp(1.5, p0) / Fp(-.5, p0))))
wsh = amp ** 2 * Nt; tm = int(np.argmax(wsh[0]))                                          # для сравнения: где живут сами семейства (вес N·a² по типам, §337)
print('вес семейств по типам: семейство 13 — на своём ободе %.3f; семейство 245 — на своём ободе %.3f; семейство 5917 — на ободе 3.000 %.3f (из них на (τ⁻¹, τ) %.3f), наибольший вес %.3f — на типе %s, |y′|² = %.3f'
      % (wsh[2, tB], wsh[1, tA], wsh[0, tT] + wsh[0, tO], wsh[0, tT], wsh[0, tm], tn(tm), t2[tm]))
print('профиль моря: готово   %.0f с' % (time.time() - T0))
