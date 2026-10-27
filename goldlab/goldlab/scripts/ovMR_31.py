"""Майорановская матрица M_R по поколениям из Ω-направления (журнал `track31-doc` §170). Связь «левый ноль (4 SU(4)) × правый ноль (4̄)» внутри тонкого перекрытия возможна только через
поле из 4⊗4 = 6 + 10; бесцветное — только Ω-направление 10 (dz₁∧dz₂∧dz₃, нарушает B − L) и связывает лишь лептоны: L (+ + +) с R (− − −) по знакам весов S_j. Берёт матрицу первого порядка
поля iΓ_aΓ_bΓ_c (8 наборов) из `ov6g_31` (FIELD = g3; work/ov6y_g3_*), строит Ω + Ω† (знаки: +1 для наборов с одной «второй» осью, −1 — с тремя), размечает нули по знакам весов и печатает
блок «лептон × лептон» по поколениям — M_R, его собственные числа и векторы (лёгкие нейтрино по качелям ∝ M_R⁻¹)."""
import os, sys, math, json, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
rho = float(os.environ.get('RHO', '0.2')); Mo = float(os.environ.get('MO', '11.466')); eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
Gm = [np.array(g, complex) for g in G]; Sj = [0.5j * Gm[2*j] @ Gm[2*j+1] for j in range(3)]
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
info = []                                                                                          # в том же порядке, что ov6y: по секторам blk, внутри — по Γ₇ (возрастание)
for kk, (h0, gg, _) in blk.items():
    Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
    e, U = la.eigh(Hs); _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((U * np.sign(e)) @ U.conj().T)); z = Wh[sv < 1e-9].conj().T
    if z.shape[1] == 0: continue
    c7, R = la.eigh(z.conj().T @ gg @ z); z = z @ R; V = (Bs[kk] @ z).reshape(n, d, -1)
    for i in range(z.shape[1]):
        w = [float(np.real(np.einsum('lx,xy,ly->', V[:, :, i].conj(), S, V[:, :, i]))) for S in Sj]
        info.append((kk, spec_j(kk), 'L' if c7[i] > 0 else 'R', tuple(np.sign(w).astype(int)), w))
Mc = np.load(os.path.join(_D, '..', '..', 'work', 'ov6y_g3_r%g_M%g.npy' % (rho, Mo)))
assert Mc.shape[1] == len(info), (Mc.shape, len(info))
pc = [bin(c).count('1') for c in range(8)]; co = np.array([{1: 1, 3: -1}.get(k, 0) for k in pc], float); co2 = np.array([{0: 1, 2: -1}.get(k, 0) for k in pc], float)
for nm, cv in (('Ω + Ω† (Im Ω)', co), ('i(Ω − Ω†) (Re Ω)', co2)):
    M = np.tensordot(cv / np.linalg.norm(cv), Mc, 1)
    Lv = {x[1]: i for i, x in enumerate(info) if x[2] == 'L' and x[3] == (1, 1, 1)}; Rv = {x[1]: i for i, x in enumerate(info) if x[2] == 'R' and x[3] == (-1, -1, -1)}
    fam = sorted(Lv); MR = np.array([[M[Lv[i], Rv[j]] for j in fam] for i in fam])
    print('%s: лептонные нули L (+ + +): %s; R (− − −): %s' % (nm, {f: info[Lv[f]][0] for f in fam}, {f: info[Rv[f]][0] for f in fam}))
    print('  |M_R| по поколениям (плоскости %s):\n%s' % (fam, '\n'.join('    ' + ' '.join('%9.4f' % abs(x) for x in row) for row in MR)))
    s, Uv = la.eigh(0.5 * (MR + MR.conj().T)) if np.allclose(MR, MR.conj().T, atol=1e-8) else (np.linalg.svd(MR, compute_uv=False), None)
    print('  сингулярные числа M_R: %s; лёгкие нейтрино по качелям ∝ 1/σ: отношения %s' % (' '.join('%.4f' % x for x in np.sort(np.linalg.svd(MR, compute_uv=False))),
          ' '.join('%.2f' % x for x in np.sort(1 / np.linalg.svd(MR, compute_uv=False)))))
    # кварковые каналы для контроля цвета: L (+ − −) × R (− + +) и т. п. — те же поколения
    q = [(1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    for qq in q:
        Lq = {x[1]: i for i, x in enumerate(info) if x[2] == 'L' and x[3] == qq}; Rq = {x[1]: i for i, x in enumerate(info) if x[2] == 'R' and x[3] == tuple(-np.array(qq))}
        if len(Lq) == len(fam) and len(Rq) == len(fam):
            MQ = np.array([[abs(M[Lq[i], Rq[j]]) for j in fam] for i in fam]); print('  кварк %s × %s: диагональ %s, макс. недиаг. %.4f' % (qq, tuple(-np.array(qq)), ' '.join('%.4f' % MQ[i, i] for i in range(len(fam))), (MQ - np.diag(np.diag(MQ))).max()))
print('итог. готово')
