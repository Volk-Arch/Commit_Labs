"""§337: семейства трёх миров (5917, 245, 13 меток) и текстура лептон/низ — точно, без диагонального приближения.
Семейство мира — восемь нулей оператора §192 (нити по осям в метках мира, синк-производная по номеру, H = Σ_a Γ_a ⊗ iD_a). Проверяется, что каждый нуль — скаляр a_k(метка) × унитарная
рамка (все 8 сингулярных чисел блока нулей на метке равны, плотность постоянна на типе метки) ⇒ вся текстура — таблица «семейство × тип метки» (19 типов), матрица любого профиля
p(тип): c_ij = Σ_тип N_тип·p·a_i·a_j. Часть 10 — ровная (c = G, матрица Грама семейств); часть 15 = клебш × (обода): последние оболочки трёх миров, знак чередуется по уровню —
3.000 (−), 1.146 (+), 0.382 (−), вес 1 (§291, §316); клебш лептон +3/2, кварк −1/2. Семейства не ортогональны ⇒ массы при сильной иерархии — отношения главных миноров c и G
(ортогонализация от тяжёлого, дополнения Шура): F₃ = c₀₀/G₀₀, F₂ = (det c₂/c₀₀)/(det G₂/G₀₀), F₁ = (det c/det c₂)/(det G/det G₂).
Импортируется сценариями `masses11_31`, `meet2_31`, `rim3sea_31`. Первый запуск ~90 с (нули мира 5917 по 64 секторам поворотов), затем кэш work/fam3_31.npz."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
WORK = os.environ.get('GOLDLAB_WORK', os.path.join(_D, '..', '..', 'work')); os.makedirs(WORK, exist_ok=True)
tau = (1 + 5 ** .5) / 2; lt = np.log(tau); R0 = r_of_rho(0.24); R2 = R0 * R0
_, cw, cp, I, _ = thin_set_r(R0, k=6, rax=R0); Yw = cw[I]; Yp = cp[I]; ypl = np.stack([(Yp[:, 2 * j:2 * j + 2] ** 2).sum(1) for j in range(3)], 1); y2 = ypl.sum(1); n = len(I); d = 8
typ = [tuple(sorted(np.round(np.abs(v), 6))) for v in Yp]; types = sorted(set(typ), key=lambda t: (round(sum(x * x for x in t), 6), t)); tix = {t: i for i, t in enumerate(types)}
lab = np.array([tix[t] for t in typ]); nt = len(types); Nt = np.bincount(lab, minlength=nt); t2 = np.array([sum(x * x for x in t) for t in types])
rk = lambda k, R2x=R2: R2x * tau ** (-2 * k); Nk = np.array([Nt[t2 < rk(k)].sum() for k in range(4)])
G6 = [np.array(g, complex) for g in gammas(6)[0]]

def thin_H(ls):
    """оператор §192 на метках ls: H = Σ_a Γ_a ⊗ iD_a — нити по осям в метках мира, синк-производная по номеру"""
    m = len(ls); pos = {int(l): i for i, l in enumerate(ls)}; key = {tuple(I[l]): int(l) for l in ls}; rows, cols, vals = [], [], []
    for a in range(6):
        seen = set()
        for l in ls:
            l = int(l)
            if l in seen: continue
            v = I[l]; ch = [key[t] for t in (tuple(list(v[:a]) + [s] + list(v[a + 1:])) for s in range(len(cw))) if t in key]; ch = sorted(ch, key=lambda q: cw[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for z, q in enumerate(ch):
                    if x == z: continue
                    blk = 1j * (-1) ** (x - z) / (x - z) * G6[a]; nz = np.nonzero(np.abs(blk) > 1e-14)
                    rows.append(pos[p] * d + nz[0]); cols.append(pos[q] * d + nz[1]); vals.append(blk[nz])
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m * d, m * d)); return ((H + H.conj().T) / 2).tocsr()

def sectors(ls, H):
    """базис секторов поворотов на 90° в трёх плоскостях (метки мира × спинор): {(k₁, k₂, k₃): разреженная матрица базиса сектора}"""
    m = len(ls); pos = {int(l): i for i, l in enumerate(ls)}; keyY = {tuple(np.round(v, 9)): i for i, v in enumerate(Yw)}
    def rot(j): Zc = Yw.copy(); Zc[:, 2 * j], Zc[:, 2 * j + 1] = -Yw[:, 2 * j + 1], Yw[:, 2 * j]; return np.array([keyY[tuple(np.round(v, 9))] for v in Zc])
    maps = [np.array([pos[int(r[int(l)])] for l in ls]) for r in (rot(0), rot(1), rot(2))]; SS = []; rng = np.random.default_rng(3); x = rng.normal(size=m * d) + 1j * rng.normal(size=m * d); Hx = H @ x
    for j in range(3):                                                                    # спинорная часть поворота: знак, при котором поворот коммутирует с H
        best = None
        for sg in (1, -1):
            S = (np.eye(d) + sg * G6[2 * j] @ G6[2 * j + 1]) / np.sqrt(2); Rm = sp.kron(sp.csr_matrix((np.ones(m), (maps[j], np.arange(m))), shape=(m, m)), sp.csr_matrix(S)).tocsr()
            cm = np.linalg.norm(Rm @ Hx - H @ (Rm @ x)) / np.linalg.norm(Hx)
            if best is None or cm < best[0]: best = (cm, S)
        assert best[0] < 1e-8; SS.append(best[1])
    seen = np.zeros(m, bool); cf = np.random.default_rng(11).normal(size=3) + 1j * np.random.default_rng(12).normal(size=3); colv = {}
    for i in range(m):
        if seen[i]: continue
        orb = {i}; fr = [i]
        while fr:
            q = fr.pop()
            for mp in maps:
                if int(mp[q]) not in orb: orb.add(int(mp[q])); fr.append(int(mp[q]))
        orb = sorted(orb); seen[orb] = True; po = {e_: q for q, e_ in enumerate(orb)}; Rl = []
        for j in range(3):
            Pm = np.zeros((len(orb), len(orb))); Pm[[po[int(maps[j][e_])] for e_ in orb], range(len(orb))] = 1.0; Rl.append(np.kron(Pm, SS[j]))
        ev, U = la.eig(sum(cf[j] * Rl[j] for j in range(3))); grp = {}
        for q in range(U.shape[1]):
            u = U[:, q]; kk = tuple(int(np.round(np.angle(u.conj() @ Rl[j] @ u / (u.conj() @ u)) / (np.pi / 4))) % 8 for j in range(3)); grp.setdefault(kk, []).append(u)
        idx = (np.array(orb)[:, None] * d + np.arange(d)[None, :]).ravel()
        for kk, us in grp.items():
            Qo, Ro = np.linalg.qr(np.array(us).T)
            for q in range(int((np.abs(np.diag(Ro)) > 1e-9).sum())): colv.setdefault(kk, []).append((idx, Qo[:, q]))
    return {kk: sp.csr_matrix((np.concatenate([x_[1] for x_ in lst]), (np.concatenate([x_[0] for x_ in lst]), np.concatenate([np.full(len(x_[0]), ci) for ci, x_ in enumerate(lst)]))), shape=(m * d, len(lst)))
            for kk, lst in colv.items()}

def _density(ls):
    """плотность нулей (сумма по 8 нулям и спинору, /8) на метках мира ls; малый мир — плотная матрица, большой — по секторам поворотов"""
    m = len(ls); H = thin_H(ls)
    if m * d <= 4000:
        e, U = la.eigh(H.toarray()); blocks = [U[:, np.abs(e) < 1e-8]]
    else:
        blocks = []
        for kk, B in sectors(ls, H).items():
            Hs = (B.conj().T @ (H @ B)).toarray(); e, U = la.eigh((Hs + Hs.conj().T) / 2); z = np.abs(e) < 1e-8
            if z.any(): blocks.append(np.asarray(B @ U[:, z]))
    Z = np.concatenate(blocks, 1).reshape(m, d, -1); assert Z.shape[2] == 8, 'нулей %d' % Z.shape[2]
    sv = np.array([la.svdvals(Z[i]) for i in range(min(m, 60))]); assert np.abs(sv - sv[:, :1]).max() < 1e-8          # нуль = скаляр × унитарная рамка
    return (np.abs(Z) ** 2).sum((1, 2)) / 8

def families():
    fn = os.path.join(WORK, 'fam3_31.npz')
    if os.path.exists(fn): return np.load(fn)['amp']
    amp = np.zeros((3, nt))
    for k in range(3):
        ls = np.where(y2 < rk(k))[0]; dens = _density(ls)
        for t in range(nt):
            m_ = lab[ls] == t
            if m_.any(): assert dens[m_].max() - dens[m_].min() < 1e-10; amp[k, t] = np.sqrt(dens[m_][0])
    np.savez(fn, amp=amp); return amp

amp = families(); wsh = amp ** 2 * Nt; G = np.einsum('it,jt,t->ij', amp, amp, Nt)
rim = lambda val: sum(np.outer(amp[:, t], amp[:, t]) * Nt[t] for t in range(nt) if abs(t2[t] - val) < 1e-6)
RC, RA, RB = rim(3.0), rim(3 * tau ** -2), rim(tau ** -2)                                # обода миров 5917, 245, 13
Lc = la.cholesky(G, lower=True); Li = la.inv(Lc)                                         # e = L⁻¹f: ортогонализация от тяжёлого (e₀ = f₀)
def cmat(kap, signs=(-1.0, 1.0, -1.0)): return G + kap * (signs[0] * RC + signs[1] * RA + signs[2] * RB)
def schur(c): return np.abs(np.array([c[0, 0] / G[0, 0], (la.det(c[:2, :2]) / c[0, 0]) / (la.det(G[:2, :2]) / G[0, 0]), (la.det(c) / la.det(c[:2, :2])) / (la.det(G) / la.det(G[:2, :2]))]))
def Ftex(kap, signs=(-1.0, 1.0, -1.0), mode='schur'):
    """множители текстуры (третье, второе, первое поколение): 'schur' — дополнения Шура, 'naive' — диагональ в базисе семейств (как §316), 'gs' — диагональ после ортогонализации"""
    c = cmat(kap, signs); return schur(c) if mode == 'schur' else np.abs(np.diag(c)) if mode == 'naive' else np.abs(np.diag(Li @ c @ Li.T))

if __name__ == '__main__':
    T0 = time.time(); thr = []
    for k in range(4):
        Is = I[y2 < rk(k)]; thr.append(sum(sum(1 for mm in __import__('collections').Counter(map(tuple, np.delete(Is, a, 1))).values() if mm >= 2) for a in range(6)))
    print('тонкий мир: R² = %.4f, меток %d, типов меток %d; подмиры глубины 0…3: %s меток; нитей %s' % (R2, n, nt, ' → '.join(str(x) for x in Nk), ' → '.join(str(x) for x in thr)))
    print('перекрытия семейств G: 5917–245 %.4f, 245–13 %.4f, 5917–13 %.4f' % (G[0, 1], G[1, 2], G[0, 2]))
    a1 = amp[1][Nt * (amp[1] > 0) > 0]; print('мир 13: амплитуды центр : обод = 1 : %.4f, вес обода %.8f (48/49 = %.8f); мир 245: амплитуды по оболочкам × 73 = %s'
                                              % (amp[2, 1] / amp[2, 0], RB[2, 2], 48 / 49, ' : '.join('%.3f' % (73 * x / a1[0]) for x in a1)))
    print('веса на ободах: семейство 5917 — 3.000: %.5f, 1.146: %.5f, 0.382: %.5f; семейство 245 — 1.146: %.5f, 0.382: %.5f; семейство 13 — 0.382: %.5f' % (RC[0, 0], RA[0, 0], RB[0, 0], RA[1, 1], RB[1, 1], RB[2, 2]))
    for nm, sg, mode in (('диагональ, два обода (§316)', (0, 1, -1), 'naive'), ('Шур, два обода', (0, 1, -1), 'schur'), ('Шур, три обода', (-1, 1, -1), 'schur')):
        Fd, Fl = Ftex(-.5, sg, mode), Ftex(1.5, sg, mode)
        print('%-28s F низ %s | F лептон %s | лептон/низ %s | (F_μ/F_e)/(F_s/F_d) = %.2f (опыт 10.61 ± 0.2)' % (nm + ':', ' '.join('%.4f' % x for x in Fd), ' '.join('%.4f' % x for x in Fl), ' '.join('%.4f' % x for x in Fl / Fd), (Fl[1] / Fl[2]) / (Fd[1] / Fd[2])))
    ce = Li @ cmat(-.5) @ Li.T
    print('смешивание: у верха текстура в базисе «от тяжёлого» единична; у низа |c₀₁/c₀₀| = %.3f, |c₁₂/c₁₁| = %.3f, |c₀₂/c₀₀| = %.3f — потолок углов (опыт 0.045, 0.227, 0.004): Кабиббо нет'
          % (abs(ce[0, 1] / ce[0, 0]), abs(ce[1, 2] / ce[1, 1]), abs(ce[0, 2] / ce[0, 0])))
    print('семейства и текстура: готово   %.0f с' % (time.time() - T0))
