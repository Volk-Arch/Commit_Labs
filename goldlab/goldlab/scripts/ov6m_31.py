"""К7о-2: что может дать защищённой тройке массу (журнал `track31-doc` §151). У перекрытия D = 1 + Γ₇·sign(H(M)) нули тройки точны и равны индексу сектора (заряды
поворотов на 90°): у каждого вида моды «L» и «R» сидят в секторах с разным зарядом поворота своей плоскости. (1) печать: секторы с ненулевым индексом и их заряды;
(2) поле, ломающее поворот R_j, — «наклон массы стенки» t·y_{2j}·Γ₇ (вектор в плоскости j, заряд ±2) и Q_j = y_{2j}y_{2j+1}·Γ₇ (заряд 4, §139): даёт ли оно массу видам
(низшие сингулярные числа D в слитых секторах); масса вида j от поля в плоскости j — коэффициент «юкавы» плоскости; на фоне «2 + 1» (ρ) сравнение спаренной и одиночной."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
rho = float(os.environ.get('RHO', '0')); Mw2 = float(os.environ.get('MO', '11.8')); eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
Hb = {kk: blk[kk][0] - Mw2 * blk[kk][1] - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])) for kk in blk}
G7b = {kk: blk[kk][1] for kk in blk}
del blkP, blk
import gc; gc.collect()
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
ind = {}
for kk in Hb:
    e = la.eigvalsh((Hb[kk] + Hb[kk].conj().T) / 2); ind[kk] = int(round(0.5 * ((e < 0).sum() - (e > 0).sum()) + 0.5 * np.real(np.trace(G7b[kk]))))
nzs = {kk: v for kk, v in ind.items() if v}
print('ρ = %.2f, M = %.3f: секторы с ненулевым индексом (заряды k₀,k₁,k₂ в единицах π/4 → индекс, вид): %s   %.0f с'
      % (rho, Mw2, ', '.join('%s→%+d(%s)' % (''.join(map(str, kk)), v, spec_j(kk)) for kk, v in sorted(nzs.items())), time.time() - T0), flush=True)
Fv = [(sp.kron(sp.diags(Y[:, 2 * j]), sp.identity(d)) @ G7).tocsr() for j in range(3)]           # наклон: заряд ±2 в плоскости j
def masses(j, t, kind):
    step = 2 if kind == 'v' else 4; Fop = Fv[j] if kind == 'v' else Qx[j]
    done = set(); out = {0: [], 1: [], 2: [], -1: []}
    for k0 in nzs:
        rep = tuple(k0[q] % step if q == j else k0[q] for q in range(3))
        if rep in done: continue
        done.add(rep); mem = [kk for kk in Hb if tuple(kk[q] % step if q == j else kk[q] for q in range(3)) == rep]
        dims = [Bs[kk].shape[1] for kk in mem]; off = np.concatenate([[0], np.cumsum(dims)]); N = off[-1]
        Hm = np.zeros((N, N), complex); Gm = np.zeros((N, N), complex)
        for a, ka in enumerate(mem):
            Hm[off[a]:off[a+1], off[a]:off[a+1]] = Hb[ka]; Gm[off[a]:off[a+1], off[a]:off[a+1]] = G7b[ka]
            for b, kb in enumerate(mem):
                if a != b: Hm[off[a]:off[a+1], off[b]:off[b+1]] -= t * (Bs[ka].conj().T @ (Fop @ Bs[kb])).toarray()
        Hm = (Hm + Hm.conj().T) / 2; e, U = la.eigh(Hm); V = (U * np.sign(e)) @ U.conj().T; del U
        Dv = np.eye(N) + Gm @ V; del V
        sv, Wr = la.svd(Dv)[1:3]; del Dv
        low = np.argsort(sv)[:24]
        for i in low:                                                                    # вид — по весу правого сингулярного вектора в секторах вида
            if sv[i] > 0.5: continue
            w_ = {0: 0.0, 1: 0.0, 2: 0.0, -1: 0.0}
            for a, ka in enumerate(mem): w_[spec_j(ka)] += float((np.abs(Wr[i, off[a]:off[a+1]]) ** 2).sum())
            out[max(w_, key=w_.get)].append(sv[i])
        del Wr; gc.collect()
    return out
for kind, nm in [x for x in (('v', 'наклон y·Γ₇ (заряд ±2)'), ('q', 'Q = y·y·Γ₇ (заряд 4)')) if x[0] in os.environ.get('KINDS', 'vq')]:
    for j in [int(x) for x in os.environ.get('PL', '0,2').split(',')]:
        for t in [float(x) for x in os.environ.get('TS', '0.01,0.02').split(',')]:
            o = masses(j, t, kind)
            print('%s в плоскости %d, t = %.3f: массы (сингулярные числа D) — вид0: %s | вид1: %s | вид2: %s | прочие: %s   %.0f с'
                  % (nm, j, t, *[' '.join('%.1e' % x for x in sorted(o[q])[:8]) or '—' for q in (0, 1, 2, -1)], time.time() - T0), flush=True)
print('К7о-2-итог. готово')
