"""Обод (журнал `track31-doc` §220): в K = 6 крайнюю оболочку окна |y′|² = 3 делят два типа — 3030 (160 меток) и 4101 (120); их шары по толстой тени одинаковы (a = 0.342), следующая
оболочка внутрь — a = 0.455 (тип 0015). Перекос «обод врозь» φ(4101) = +1, φ(3030) = −1 (остальные 0) при δ < 0.11 не пересекает других оболочек; по отдельным толстым точкам (§218)
ΔE = −(V − V_∩(δ))·X, X = E(всё) − E(без 3030) − E(без 4101) + E(без обоих) — «взаимодействие» двух половин обода в море тонкого оператора порядка (§192: синк по нитям; при удалении меток
счёт вдоль нитей пересчитывается). V − V_∩ ∝ |δ| (4-шары a = 0.342 со сдвигом центров 2δ) ⇒ излом: X > 0 — море само разводит обод (перекос растёт до следующей оболочки — Хиггс из
порядка, но с масштабом обрезки); X < 0 — круглое окно жёстко (V-образный минимум). Энергия моря E = −½Σ|λ| по 64 секторам поворотов."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
TAU = (1 + 5 ** 0.5) / 2; ab = np.abs(Y); y2 = (cp[I] ** 2).sum(1)
def typ(r_): return '%d%d%d%d' % (int((r_ < 1e-6).sum()), int((np.abs(r_ - 1 / TAU) < 1e-6).sum()), int((np.abs(r_ - 1) < 1e-6).sum()), int((np.abs(r_ - TAU) < 1e-6).sum()))
tl = np.array([typ(r_) for r_ in ab]); A = tl == '3030'; Bm = tl == '4101'
print('обод: 3030 — %d меток, 4101 — %d; |y′|² = %s' % (A.sum(), Bm.sum(), sorted(set(np.round(y2[A | Bm], 6)))), flush=True)
colorb = {}
for kk, B in Bs.items():
    lab = np.zeros(B.shape[1], int)
    Bc = B.tocsc()
    for q in range(B.shape[1]): lab[q] = Bc.indices[Bc.indptr[q]] // d          # столбец живёт на одной орбите ⇒ метка любого ненулевого элемента
    colorb[kk] = lab
def E_of(keep):
    key = {tuple(v): i for i, v in enumerate(I) if keep[i]}; Ds = []
    for a in range(6):
        rows, cols, vals = [], [], []; seen = set()
        for i, v in enumerate(I):
            if not keep[i] or i in seen: continue
            ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for z, q in enumerate(ch):
                    if x != z: rows.append(p); cols.append(q); vals.append((-1) ** (x - z) / (x - z))
        Ds.append(sp.csr_matrix((vals, (rows, cols)), shape=(n, n)))
    Hn = sum(sp.kron(1j * Ds[a], sp.csr_matrix(G[a])) for a in range(6)).tocsr(); Hn = (Hn + Hn.conj().T) / 2
    E = 0.0; nz = 0
    for kk, B in Bs.items():
        cs = keep[colorb[kk]]
        if not cs.any(): continue
        Bk = B[:, np.where(cs)[0]]; h = (Bk.conj().T @ (Hn @ Bk)).toarray(); ev = la.eigvalsh((h + h.conj().T) / 2)
        E += -0.5 * np.abs(ev).sum(); nz += int((np.abs(ev) < 1e-8).sum())
    return E, nz, int(keep.sum())
full = np.ones(n, bool); res = {}
KNOWN = dict(kv.split('=') for kv in os.environ.get('KNOWN', '').split(';') if kv)        # KNOWN='всё=-65181.8226;без 3030=-63565.7184' — досчёт после обрыва
for nm, keep in (('всё', full), ('без 3030', full & ~A), ('без 4101', full & ~Bm), ('без обода', full & ~A & ~Bm)):
    if nm in KNOWN: res[nm] = (float(KNOWN[nm]), -1, int(keep.sum())); print('%-10s (известно) E = %s' % (nm, KNOWN[nm]), flush=True); continue
    res[nm] = E_of(keep); print('%-10s меток %5d: E = %.4f, нулей %d   %.0f с' % (nm, res[nm][2], res[nm][0], res[nm][1], time.time() - T0), flush=True)
X = res['всё'][0] - res['без 3030'][0] - res['без 4101'][0] + res['без обода'][0]
e3 = res['всё'][0] - res['без 3030'][0]; e4 = res['всё'][0] - res['без 4101'][0]
print('вклад 3030 при полном наборе %.4f (на метку %.4f); 4101 — %.4f (на метку %.4f)' % (e3, e3 / A.sum(), e4, e4 / Bm.sum()))
print('X = E(всё) − E(без 3030) − E(без 4101) + E(без обода) = %+.4f (на пару меток обода %+.2e) ⇒ %s' % (X, X / (A.sum() * Bm.sum()), 'море РАЗВОДИТ обод (перекос выгоден)' if X > 0 else 'круглое окно жёстко (перекос стоит)'))
print('обод: готово   %.0f с' % (time.time() - T0))
