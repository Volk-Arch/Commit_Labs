"""Н1: минимальная новая структура для цвета — сорта событий (журнал `track31-doc` §55).
 А. [вдогонку к Г1] Остаточные подгруппы A₄: какая часть A₄ уцелеет в динамике порядка — каждая из трёх Z₂ (сдвиг класса на νu, ν ∈ {1, τ, τ²}) и Z₃ (класс ×τ):
    χ² на степень свободы частот связей (1 — симметрия, ≫ 1 — нарушена). Для поколений важна именно остаточная симметрия (TM2 требует Z₃ и Z₂).
 Б. Естественные сорта событий из самого кристалла: ℓ(x) = τ²t + x + y + z по модулю 2 — лоренц-инвариантная метка со значениями {0} ∪ {1, τ, τ²} (1 + 3, Z₃ — растяжение).
    Доли сортов; матрица связей «сорт → сорт»; одинаково ли порядок обращается с тремя сортами тройки; восстанавливается ли равноправие на больших расстояниях
    (ИК-восстановление, как вкусы у стаггер-фермионов) — доли ℓ(d) по интервалам разной длины.
 В. Логика добавки: если у события N внутренних состояний без общей для всех событий нумерации, то перенос между событиями — матрица U(N) на связи, а инвариантная
    энергия — плакетка (принцип калибровки); проверка: случайная смена базиса в каждом событии не меняет петли Вильсона."""
import os, sys, math, itertools, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import worlds as Wd
from scipy.stats import chi2 as CH
TAU = (1 + 5 ** .5) / 2
EXP = {1: 0, 2: 1, 3: 2}; LOG = {0: 1, 1: 2, 2: 3}
def fmul(a, b): return 0 if a == 0 or b == 0 else LOG[(EXP[a] + EXP[b]) % 3]
NAME = {0: '0', 1: '1', 2: 'τ', 3: 'τ²'}

def world(rho=4.0, H=9.0):
    w = Wd.gold31(rho, 'diamond', H=H); X = w.X.copy(); X[:, 0] /= math.sqrt(TAU)
    co = np.zeros(X.shape + (2,), int)
    for bb in range(-80, 81):
        aa = np.round(X - bb * TAU); ok = np.abs(aa + bb * TAU - X) < 1e-7; co[ok, 0] = aa[ok]; co[ok, 1] = bb
    code = (co[..., 0] % 2) + 2 * (co[..., 1] % 2)
    Xs = w.X; d = Xs[None, :, :] - Xs[:, None, :]; tau2 = d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1); C = (d[..., 0] > 0) & (tau2 > 1e-12); del d
    Cf = C.astype(np.float32); link = C & ((Cf @ Cf) < 0.5); del Cf
    return Xs, code, C, link, tau2

def partA(code, C, link):
    u = (1, 3, 3, 3); D = code[None, :, :] ^ code[:, None, :]; Dk = D[..., 0] * 64 + D[..., 1] * 16 + D[..., 2] * 4 + D[..., 3]
    allv = list(itertools.product(range(4), repeat=4)); key = lambda v: v[0] * 64 + v[1] * 16 + v[2] * 4 + v[3]
    print('А. остаточные подгруппы A₄ в динамике порядка (χ²/степень свободы: ~1 — уцелела, ≫ 1 — нарушена):', flush=True)
    for nm, M in (('связи', link), ('все отношения', C)):
        h = np.bincount(Dk[M], minlength=256).astype(float); out = []
        for nu in (1, 2, 3):
            sh = tuple(fmul(nu, k) for k in u); seen = set(); x2 = 0.0; dof = 0
            for v in allv:
                a = key(v); b = key(tuple(p ^ q for p, q in zip(v, sh)))
                if a in seen or a == b: continue
                seen |= {a, b}; n1, n2 = h[a], h[b]
                if n1 + n2 < 30: continue
                e = (n1 + n2) / 2; x2 += (n1 - e) ** 2 / e + (n2 - e) ** 2 / e; dof += 1
            out.append('Z₂ (сдвиг на %su) %.0f' % ('' if nu == 1 else NAME[nu], x2 / max(dof, 1)))
        seen = set(); x2 = 0.0; dof = 0
        for v in allv:
            orb = [key(v), key(tuple(fmul(2, k) for k in v)), key(tuple(fmul(3, k) for k in v))]
            if orb[0] in seen or len(set(orb)) == 1: continue
            seen |= set(orb); c = h[orb]
            if c.sum() < 45: continue
            e = c.mean(); x2 += ((c - e) ** 2 / e).sum(); dof += 2
        out.append('Z₃ (×τ) %.0f' % (x2 / max(dof, 1)))
        print('   %s: %s' % (nm, '; '.join(out)), flush=True)

def partB(Xs, code, C, link, tau2):
    ell = lambda c: np.vectorize(lambda a, b, cc, dd: fmul(3, a) ^ b ^ cc ^ dd)(c[:, 0], c[:, 1], c[:, 2], c[:, 3])
    s = ell(code); n = len(s); fr = np.bincount(s, minlength=4) / n
    print('Б. сорта событий ℓ = τ²t + x + y + z (mod 2): доли сортов 0 / 1 / τ / τ² = %s (у начала координат ℓ = %s)'
          % (' / '.join('%.4f' % f for f in fr), NAME[int(s[np.argmin(np.linalg.norm(Xs, axis=1))])]), flush=True)
    for nm, M in (('связи', link), ('все отношения', C)):
        I, J = np.nonzero(M); T = np.zeros((4, 4))
        np.add.at(T, (s[I], s[J]), 1); T /= T.sum()
        print('   %s «сорт → сорт» (доли; строки — откуда, столбцы — куда; 0, 1, τ, τ²):' % nm, flush=True)
        for a in range(4): print('      %-2s  %s' % (NAME[a], '  '.join('%.4f' % x for x in T[a])), flush=True)
        trip = [T[a, a] for a in (1, 2, 3)]; cross = [T[1, 2], T[2, 3], T[3, 1]]; cross2 = [T[2, 1], T[3, 2], T[1, 3]]
        print('      тройка: «в себя» %s (разброс %.2f); «в соседа» %s / %s' % (' '.join('%.4f' % x for x in trip), (max(trip) - min(trip)) / np.mean(trip),
              ' '.join('%.4f' % x for x in cross), ' '.join('%.4f' % x for x in cross2)), flush=True)
    # ИК: доли относительного сорта ℓ(d) = ℓ(j) − ℓ(i) у отношений по длине интервала
    I, J = np.nonzero(C); tau = np.sqrt(tau2[I, J]); rel = s[I] ^ s[J]
    qs = np.quantile(tau, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]); rows = []
    print('   ИК-проверка: доли относительного сорта ℓ(d) у отношений по длине τ (равноправие тройки — три последних равны; полное — все по 0.25):', flush=True)
    for a, b in zip(qs[:-1], qs[1:]):
        m = (tau >= a) & (tau <= b); f = np.bincount(rel[m], minlength=4) / m.sum(); asym = (f[1:].max() - f[1:].min()) / f[1:].mean()
        rows.append(((a + b) / 2, asym, m.sum())); print('      τ ∈ [%.2f, %.2f] (%d): %s; разброс тройки %.3f (шум ~%.3f)' % (a, b, m.sum(), ' / '.join('%.4f' % x for x in f), asym, 3 / math.sqrt(m.sum() / 4)), flush=True)
    R = np.array(rows); ok = R[:, 1] > 0
    sl = np.polyfit(np.log(R[ok, 0]), np.log(R[ok, 1]), 1)[0]
    print('   разброс тройки ∝ τ^%.2f (отрицательный — равноправие восстанавливается на больших расстояниях)' % sl, flush=True)

def partC(N=3, seed=2):
    rs = np.random.default_rng(seed)
    def haar(N):
        Z = (rs.normal(size=(N, N)) + 1j * rs.normal(size=(N, N))) / math.sqrt(2); Q, R = np.linalg.qr(Z); return Q * (np.diag(R) / np.abs(np.diag(R)))
    L = 4; U = {(x, y, mu): haar(N) for x in range(L) for y in range(L) for mu in (0, 1)}
    def plaq(U):
        tot = 0
        for x in range(L):
            for y in range(L):
                P = U[(x, y, 0)] @ U[((x + 1) % L, y, 1)] @ U[(x, (y + 1) % L, 0)].conj().T @ U[(x, y, 1)].conj().T; tot += np.trace(P).real / N
        return tot / L ** 2
    g = {(x, y): haar(N) for x in range(L) for y in range(L)}
    V = {(x, y, mu): g[(x, y)] @ U[(x, y, mu)] @ g[((x + (mu == 0)) % L, (y + (mu == 1)) % L)].conj().T for (x, y, mu) in U}
    hop = lambda U: sum(np.trace(U[k]).real for k in U) / len(U) / N
    print('В. N = %d внутренних состояния без общей нумерации: смена базиса в каждом событии (g ∈ U(N)) — плакетка %.6f → %.6f (не меняется), а «прыжок без связи» tr U %.4f → %.4f '
          '(меняется): инвариантна только энергия петель — принцип калибровки выводит поле на связях; N и β остаются числами мира' % (N, plaq(U), plaq(V), hop(U), hop(V)), flush=True)

if __name__ == '__main__':
    Xs, code, C, link, tau2 = world(); print('мир ядра 3+1, ρ = 4, ромб H = 9: событий %d, связей %d, отношений %d' % (len(Xs), link.sum(), C.sum()), flush=True)
    partA(code, C, link); partB(Xs, code, C, link, tau2); partC()
