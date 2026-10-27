"""П2 (журнал `track31-doc` §219): даёт ли перекос окна массу семейству — модель 1 + 2 (`tilt_31`). В каждой толстой точке тонкий оператор (K = 2) имеет ровно два нуля, z₊ и z₋ (σ₁ = ±1) —
одномерное «семейство» (правый и левый). Толстые нити (σ₁⊗iD_x) киральность σ₁ сохраняют ⇒ в первом порядке массы нет; масса (смешивание z₊ ↔ z₋) — только через ненулевые тонкие моды:
H_эфф = PHP − PHQ (QHQ)⁻¹ QHP (дополнение Шура при E = 0; P — нули всех точек, Q — остальное). Масса² ≈ ⟨λ_эфф² − λ_PHP²⟩ по нижним уровням (калибровочно-инвариантно — по спектру).
Сравнение: δ = 0 (тонкий набор и так меняется от точки к точке — x′ скачет) против перекоса δ·φ(ℓ). Ансамбль кусков цепочки."""
import os, sys, numpy as np, scipy.linalg as la, time
_D = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(_D, 'tilt_31.py'), encoding='utf-8').read()
src = src[:src.index("print('модель 1 + 2")]; g = {'__file__': os.path.join(_D, 'tilt_31.py'), '__name__': 'tilt'}; exec(compile(src, 'tilt_31.py', 'exec'), g)
build, nl, y2, tid, types, np_ = g['build'], g['nl'], g['y2'], g['tid'], g['types'], np
T0 = time.time(); s1 = np.array([[0, 1], [1, 0]], complex)
def heff(x0, phi, delta):
    os.environ.pop('THINONLY', None); H, N, co, pres = build(x0, phi, delta)
    os.environ['THINONLY'] = '1'; Ht, _, _, _ = build(x0, phi, delta); os.environ.pop('THINONLY')
    num = -np.ones(pres.shape, int); num[pres] = np.arange(N); Pc = []; Qc = []; chi = []
    for xi in range(pres.shape[0]):
        if not pres[xi].any(): continue
        st = np.concatenate([[2 * k, 2 * k + 1] for k in num[xi, pres[xi]]]).astype(int)
        e, U = la.eigh(Ht[np.ix_(st, st)]); z = np.abs(e) < 1e-8
        Z = U[:, z]; S = Z.conj().T @ np.kron(np.eye(len(st) // 2), s1) @ Z; cs, W = la.eigh(S); Z = Z @ W; chi.extend(np.round(cs).astype(int))
        for cols, blk in ((Pc, Z), (Qc, U[:, ~z])):
            for q in range(blk.shape[1]):
                v = np.zeros(2 * N, complex); v[st] = blk[:, q]; cols.append(v)
    P = np.array(Pc).T; Q = np.array(Qc).T
    HPP = P.conj().T @ H @ P; HPQ = P.conj().T @ H @ Q; HQQ = Q.conj().T @ H @ Q
    He = HPP - HPQ @ la.solve(HQQ, HPQ.conj().T); He = (He + He.conj().T) / 2
    a = np.sort(np.abs(la.eigvalsh(He))); b = np.sort(np.abs(la.eigvalsh(HPP))); chi = np.array(chi); pl = chi > 0; mi = chi < 0
    Mx = He[np.ix_(pl, mi)]; loc = np.abs(np.diag(Mx)) if Mx.shape[0] == Mx.shape[1] else np.array([np.nan])   # z₊(x), z₋(x) идут парами по точкам
    return a, b, P.shape[1], np.mean(loc), np.linalg.norm(Mx) / np.sqrt(pl.sum()), np.linalg.norm(He[np.ix_(pl, pl)]) / np.sqrt(pl.sum())
L = float(os.environ.get('L', '40')); NENS = int(os.environ.get('NENS', '4')); rng = np.random.default_rng(1); X0 = rng.uniform(0, 40, NENS)
K = 6
profs = [('δ = 0', np.zeros(nl), 0.0)]
for dl in [float(x) for x in os.environ.get('DS', '0.2,0.4').split(',')]:
    rad = y2 - y2.mean(); rad /= np.sqrt((rad ** 2).mean()); profs.append(('радиальный δ=%g' % dl, rad, dl))
    profs.append(('постоянный δ=%g' % dl, np.ones(nl), dl))
    profs.append(('тип 2000 δ=%g' % dl, ((tid == types.index((2, 0, 0, 0))) - (tid == types.index((2, 0, 0, 0))).mean()) / np.std(1.0 * (tid == types.index((2, 0, 0, 0)))), dl))
for nm, phi, dl in profs:
    rs = [heff(x0, phi, dl) for x0 in X0]; f = lambda i: (np.mean([r_[i] for r_ in rs]), np.std([r_[i] for r_ in rs]) / np.sqrt(len(rs)))
    print('%-20s нулей %d: местная масса |m(x)| = |⟨z₊(x)|H_эфф|z₋(x)⟩| %.4f ± %.4f; смешивание ‖H₊₋‖/√n %.4f ± %.4f; перенос ‖H₊₊‖/√n %.4f   %.0f с'
          % (nm, rs[0][2], *f(3), *f(4), f(5)[0], time.time() - T0), flush=True)
print('масса семейства от перекоса: готово   %.0f с' % (time.time() - T0))
