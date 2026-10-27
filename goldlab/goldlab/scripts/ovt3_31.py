"""К7т3: масса защищённой тройки в окне «ровно тройка» — точно, без разложений (журнал `track31-doc` §161). Первый порядок по наклону — ноль (§153). По заряду поворота
(наклон меняет k на ±2, паре L–R нужна разница 2) годятся нечётные порядки; по отражению y_c → −y_c наклон вдоль одной оси нечётен ⇒ гаснет во всех порядках, если нули L и R одной
чётности. Отсюда ожидание: масса ∝ t³ и только при наклоне сразу по обеим осям плоскости (φ ≠ 0°, 90°). Счёт: перекрытие D = 1 + Γ₇·sign H с наклоном t·(cos φ·y_{2j} + sin φ·y_{2j+1})·Γ₇,
слитые секторы k_j ↔ k_j ± 2 (группы по 4), низшие сингулярные числа D по видам (вид — по группе: в каких плоскостях k ∈ {3, 5}). Фон «2 + 1» ρ = 0.2, M = 11.466 (окно «ровно тройка»)."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, gc
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
_v = open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0]
if os.environ.get('B'):                                                                       # поток (фазы Пайерлса) — ломает антиунитарную симметрию «частица ↔ дырка» (§162)
    exec(open(os.path.join(_D, 'flux6_31.py'), encoding='utf-8').read().split('BFL = ')[0]); BFL = [float(x) for x in os.environ['B'].split(',')]
    _v = _v.replace("exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])",
                    "exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0].replace('H0, G7, d = dirac(c, I, w, 1.0)', 'H0, G7, d = dirac_flux(c, I, w, 1.0, BFL)'))")
exec(_v)
rho = float(os.environ.get('RHO', '0.2')); Mo = float(os.environ.get('MO', '11.466')); eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
Hb = {kk: blk[kk][0] - Mo * blk[kk][1] - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])) for kk in blk}; G7b = {kk: blk[kk][1] for kk in blk}
del blkP, blk; gc.collect()
def masses(j, t, phi):
    F = (sp.kron(sp.diags(math.cos(phi) * Y[:, 2*j] + math.sin(phi) * Y[:, 2*j+1]), sp.identity(d)) @ G7).tocsr()
    groups = {}
    for kk in Hb: groups.setdefault(tuple(kk[q] % 2 if q == j else kk[q] for q in range(3)), []).append(kk)
    out = {0: [], 1: [], 2: [], -1: []}
    for rep, mem in groups.items():
        sp_ = [q for q in range(3) if q != j and rep[q] in (3, 5)]
        spc = sp_[0] if len(sp_) == 1 else (j if not sp_ and all(rep[q] not in (3, 5) for q in range(3) if q != j) else -1)
        if len(sp_) > 1: continue
        dims = [Bs[kk].shape[1] for kk in mem]; off = np.concatenate([[0], np.cumsum(dims)]); N = off[-1]
        Hm = np.zeros((N, N), complex); Gm = np.zeros((N, N), complex)
        for a, ka in enumerate(mem):
            Hm[off[a]:off[a+1], off[a]:off[a+1]] = Hb[ka]; Gm[off[a]:off[a+1], off[a]:off[a+1]] = G7b[ka]
            for b, kb in enumerate(mem):
                if (kb[j] - ka[j]) % 8 in (2, 6): Hm[off[a]:off[a+1], off[b]:off[b+1]] -= t * (Bs[ka].conj().T @ (F @ Bs[kb])).toarray()
        Hm = (Hm + Hm.conj().T) / 2; e, U = la.eigh(Hm); Dv = np.eye(N) + Gm @ ((U * np.sign(e)) @ U.conj().T); del U, Hm
        sv = np.sort(la.svdvals(Dv)); del Dv
        out[spc] += list(sv[sv < 0.3][:16])
    return {q: np.sort(v)[:8] for q, v in out.items()}
for j in [int(x) for x in os.environ.get('PL', '0,2').split(',')]:
    for phd in [float(x) for x in os.environ.get('PHIS', '0,30,45').split(',')]:
        for t in [float(x) for x in os.environ.get('TS', '0.05,0.1,0.2,0.4').split(',')]:
            o = masses(j, t, math.radians(phd))
            print(('поток B = %s; ' % os.environ.get('B', '0')) + 'наклон в плоскости %d, φ = %2.0f°, t = %.2f: низшие массы — вид0 %s | вид1 %s | вид2 %s   %.0f с'
                  % (j, phd, t, *[' '.join('%.2e' % x for x in o[q][:4]) or '—' for q in (0, 1, 2)], time.time() - T0), flush=True)
print('К7т3-итог. готово')
