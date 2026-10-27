"""Н3: масса от взаимодействия — матрица притяжения поколений на кубе (журнал `track31-doc` §163; мысль пользователя «массу мы получали от взаимодействия; выбор один за раз»).
Хиггс — пара самих лёгких фермионов (конденсат); контактное притяжение на метке куба ⇒ сила канала между поколениями i, j — перекрытие их нулевых мод на метках:
  K1_ij = Σ_ℓ ρ_i(ℓ)ρ_j(ℓ)        (плотности; ρ_i нормирована на 1),
  K2_ij = Σ_ℓ tr P_i(ℓ)P_j(ℓ)      (спинорные проекторы нулей вида на метке),
  KLR_ij = Σ_ℓ tr P_i^L(ℓ)P_j^R(ℓ) (канал массы: «левые» вида i с «правыми» вида j).
«Выбор один за раз»: конденсат садится в канал с наибольшим собственным числом. Если масса рождается экспонентой (размерная трансмутация, B5): ln(Λ/m_k) ∝ 1/λ_k ⇒ отношения
показателей поколений = λ_большее/λ_меньшее — сравнение с мишенью C: лептоны 1.124 / 1.070, верхние 1.157 / 1.138, нижние 1.069 / 1.096 (§149). Точки: «2 + 1» в окне «ровно тройка»
(ρ = 0.2, M = 11.466), «2 + 1» с партнёром (ρ = 0.2, M = 11.7), симметричный фон (ρ = 0, M = 12)."""
import os, sys, math, time, json, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
TGT = {'лептоны': (48.4, 43.1, 40.3), 'верхние': (47.0, 40.6, 35.7), 'нижние': (46.2, 43.2, 39.4)}
res = {}
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0.2:11.466,0.2:11.7,0:12.0').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6); PL = {}; PR = {}
    for kk, (h0, g7, _) in blk.items():
        Hs = h0 - Mo * g7 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, U = la.eigh(Hs); _, sv, Wh = la.svd(np.eye(len(e)) + g7 @ ((U * np.sign(e)) @ U.conj().T)); Z = Wh[sv < 1e-9].conj().T
        if Z.shape[1] == 0: continue
        c7, R = la.eigh(Z.conj().T @ g7 @ Z); Z = Z @ R; j = spec_j(kk); V = (Bs[kk] @ Z).reshape(n, d, -1)
        for side, sel in (('L', c7 > 0), ('R', c7 < 0)):
            if sel.any():
                Pm = np.einsum('lam,lbm->lab', V[:, :, sel], V[:, :, sel].conj())           # проектор нулей на метке (d×d)
                tgt = PL if side == 'L' else PR; tgt[j] = tgt.get(j, 0) + Pm
    fams = sorted(set(PL) | set(PR)); names = ['вид %d' % f if f >= 0 else 'партнёр' for f in fams]
    P = {f: PL.get(f, 0) + PR.get(f, 0) for f in fams}; rho_ = {f: np.real(np.einsum('laa->l', P[f])) for f in fams}
    for f in fams: rho_[f] = rho_[f] / rho_[f].sum()
    nf = len(fams); K1 = np.zeros((nf, nf)); K2 = np.zeros((nf, nf)); KLR = np.zeros((nf, nf)); KV = np.zeros((nf, nf))
    Gs = [np.array(g, complex) for g in G]
    nrm = {f: np.real(np.einsum('laa->', P[f])) for f in fams}
    for a, fa in enumerate(fams):
        for b, fb in enumerate(fams):
            K1[a, b] = (rho_[fa] * rho_[fb]).sum() * n
            K2[a, b] = np.real(np.einsum('lab,lba->', P[fa], P[fb])) / math.sqrt(nrm[fa] * nrm[fb]) * n / d
            nlr = math.sqrt(np.real(np.einsum('laa->', PL[fa])) * np.real(np.einsum('laa->', PR[fb])))
            KLR[a, b] = np.real(np.einsum('lab,lba->', PL[fa], PR[fb])) / nlr * n / d
            KV[a, b] = sum(np.real(np.einsum('lab,bc,lcd,da->', PL[fa], g_, PR[fb], g_)) for g_ in Gs) / nlr * n / d
    print('\nρ = %.2f, M = %.3f: семьи %s' % (rho, Mo, names), flush=True)
    out = {}
    trip = [i for i, f in enumerate(fams) if f >= 0]
    for nm, K in (('K1', K1), ('K2', K2), ('KV', KV)):
        Kt = 0.5 * (K + K.T)[np.ix_(trip, trip)]; lt, vt = la.eigh(Kt); o = np.argsort(-lt); lt, vt = lt[o], vt[:, o]
        # базис плоскостей (0, 1, 2): одиночная — 2 (≈ e), пара — 0, 1 (≈ μ, τ); вектор без компоненты 2 — ν₃; из остальных: ν₂ — с большей компонентой 2? берём угол θ₁₂ по обоим
        i3 = int(np.argmin(np.abs(vt[2, :]))); rest = [i for i in range(3) if i != i3]
        e2 = [abs(vt[2, i]) for i in rest]
        th = [math.degrees(math.asin(min(1, x))) for x in e2]
        print('  %s, блок тройки: λ = %s; ν₃ = %s; θ₁₂ (по двум оставшимся векторам) = %.2f° / %.2f°  (опыт 33.6°, трибимаксимальное 35.26°)'
              % (nm, ' '.join('%.4f' % x for x in lt), ' '.join('%+.3f' % x for x in vt[:, i3]), th[0], th[1]), flush=True)
    for nm, K in (('K1 (плотности)', K1), ('K2 (спинорные проекторы)', K2), ('KLR (канал массы L·R)', KLR), ('KV (канал L·Γ_a·R)', KV)):
        Ks = 0.5 * (K + K.T); lam, vec = la.eigh(Ks); o = np.argsort(-lam); lam = lam[o]; vec = vec[:, o]
        print('  %s:\n%s' % (nm, '\n'.join('     ' + ' '.join('%8.3f' % x for x in row) for row in K)), flush=True)
        print('     собственные числа: %s' % ' '.join('%.4f' % x for x in lam), flush=True)
        for i in range(len(lam)): print('       λ = %.4f: состав %s' % (lam[i], ' '.join('%s %+.3f' % (names[k], vec[k, i]) for k in range(nf))), flush=True)
        tri = [i for i in range(len(lam))]
        if len(lam) >= 3 and lam[2] > 0:
            r1, r2 = lam[0] / lam[1], lam[1] / lam[2]
            print('     показатели ln(Λ/m) ∝ 1/λ: отношения соседних %.3f, %.3f   (мишень: %s)' % (r2, r1, '; '.join('%s %.3f, %.3f' % (k, v[0] / v[1], v[1] / v[2]) for k, v in TGT.items())), flush=True)
        out[nm] = dict(K=K.tolist(), lam=lam.tolist())
    res['%g:%g' % (rho, Mo)] = dict(fams=names, **out)
json.dump(res, open(os.path.join(_D, '..', '..', 'work', 'ovK.json'), 'w'), ensure_ascii=False)
print('Н3-итог. готово   %.0f с' % (time.time() - T0))
