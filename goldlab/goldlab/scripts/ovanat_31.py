"""К7а: анатомия тонкого окна — что лежит в 6-мерном «золотом кубе» (журнал `track31-doc` §159). Метка — 6 тонких координат из алфавита {0, ±τ⁻¹, ±1, ±τ}; тень значения
(сопряжение Галуа): 0 ↔ 0, ±τ⁻¹ ↔ ∓τ, ±1 ↔ ±1, ±τ ↔ ∓τ⁻¹; метка есть ⟺ Σ(тень)² < r². Тип метки — сколько координат каждого модуля: (n₀, n_{τ⁻¹}, n₁, n_τ). По типам:
число меток, положение в окне q = Q/r², вес окна, локальная масса Вильсона W (мин/макс), плотность нулевых мод перекрытия (одно поколение — M = 5; тройка и «прочие» — M = 12;
ε = 0.01) на метку относительно равномерной; связи между типами (число пар соседей и средняя сила прыжка ‖блок H₀‖). Пишет work/ovanat.json для карты."""
import os, sys, time, json, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
Y = c[I]; n = len(I); Hc = H0.tocsr(); g7 = G7[:d, :d].toarray(); Qn = (cp[I] ** 2).sum(1) / r ** 2; wn = w / w.max()
Wl = np.array([np.real(np.trace(g7 @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)])
A = np.abs(Y); mods = [0.0, 1 / ((1 + 5 ** 0.5) / 2), 1.0, (1 + 5 ** 0.5) / 2]
cnt4 = np.stack([(np.abs(A - m_) < 1e-6).sum(1) for m_ in mods], 1)
types = sorted(set(map(tuple, cnt4)), key=lambda t: (-t[3], t[0], t[1], t[2])); tid = {t: i for i, t in enumerate(types)}
lt = np.array([tid[tuple(x)] for x in cnt4])
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
dens = {}
for nm, M, pick in (('одно', 5.0, lambda j: True), ('тройка', 12.0, lambda j: j >= 0), ('прочие', 12.0, lambda j: j < 0)):
    P = np.zeros(n)
    for kk, (h0, gg, vp) in blk.items():
        if not pick(spec_j(kk)): continue
        Hs = h0 - M * gg - eb * vp; Hs = (Hs + Hs.conj().T) / 2; e, U = la.eigh(Hs)
        _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((U * np.sign(e)) @ U.conj().T)); Z = Wh[sv < 1e-9].conj().T
        if Z.shape[1]: P += (np.abs(Bs[kk] @ Z) ** 2).reshape(n, d, -1).sum((1, 2))
    dens[nm] = P / P.sum() * n if P.sum() > 0 else P
    print('нулей «%s» при M = %.1f найдено, вес %.0f   %.0f с' % (nm, M, P.sum(), time.time() - T0), flush=True)
# связи между типами
rr, cc_ = Hc.nonzero(); li, lj = rr // d, cc_ // d; m_ = li < lj
pairs = {}
blkn = {}
for a, b in set(zip(li[m_], lj[m_])):
    nrm = np.linalg.norm(Hc[a*d:(a+1)*d, b*d:(b+1)*d].toarray()); key = tuple(sorted((lt[a], lt[b])))
    pairs.setdefault(key, []).append(nrm)
print('\nтипов меток: %d; всего меток %d; r² = %.3f' % (len(types), n, r * r))
print('тип (n0, n_τ⁻¹, n1, n_τ) | меток | q (тень) | |y|² (значение) | W мин…макс | плотность нулей: одно / тройка / прочие')
rows = []
for t in types:
    s_ = lt == tid[t]; y2 = (Y[s_] ** 2).sum(1).mean()
    row = dict(t=list(map(int, t)), n=int(s_.sum()), q=float(Qn[s_].mean()), y2=float(y2), w=float(wn[s_].mean()), Wmin=float(Wl[s_].min()), Wmax=float(Wl[s_].max()),
               d1=float(dens['одно'][s_].mean()), d3=float(dens['тройка'][s_].mean()), dx=float(dens['прочие'][s_].mean()))
    rows.append(row)
    print('%-20s | %5d | %.3f | %6.2f | %7.2f … %-7.2f | %6.2f / %6.2f / %6.2f' % (str(t), row['n'], row['q'], row['y2'], row['Wmin'], row['Wmax'], row['d1'], row['d3'], row['dx']), flush=True)
edges = []
print('\nсвязи между типами (число пар соседей; средняя сила прыжка):')
for (a, b), v in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
    edges.append(dict(a=int(a), b=int(b), n=len(v), h=float(np.mean(v))))
for e_ in edges[:40]: print('  %s — %s: %d пар, ‖прыжок‖ %.2f' % (types[e_['a']], types[e_['b']], e_['n'], e_['h']))
json.dump({'types': rows, 'edges': edges, 'r2': float(r * r)}, open(os.path.join(_D, '..', '..', 'work', 'ovanat.json'), 'w'), ensure_ascii=False)
print('К7а-итог. готово   %.0f с' % (time.time() - T0))
