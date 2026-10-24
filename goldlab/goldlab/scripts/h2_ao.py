"""Хвост H₂ (трек 1+1, Б5): базис АТОМНЫХ орбиталей вместо молекулярных. Диагноз §51.5: у предела диссоциации молекулярные орбитали двух ядер — плохой базис
(в 1+1 между ядрами поле ноль, σg/σu лежат на плоском дне; на двух МО ошибка +0.10, на 24 — +0.001). Правильный базис предела — орбитали атома H у каждого
ядра (Гайтлер — Лондон + поляризация): при R → ∞ нейтральность выполняется точно уже на 1s.
Непрерывная проверка (этот файл): n орбиталей атома у каждого ядра (1s, 2p, 2s …), h двух центров в этом неортогональном базисе — двумя способами:
(а) прямо оператором Дирака; (б) «по-кристаллически»: h|b⟩ = ε_b|b⟩ + V_другого ядра|b⟩ (нужны только уровни и формы атомных орбиталей + закон поля);
Лёвдин, полная КВ. Сверка с полной КВ на 24 молекулярных орбиталях (h2_ci.py)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, numpy as np
from fci import fci, eri_from

def ao_hamiltonian(aos, eps, centers, F, wx, xs, hfull=None):
    """aos — спиноры (R, L) на точках xs (веса wx), eps — их уровни в поле СВОЕГО ядра, centers — ядро каждой; F — наклон поля (V = F|x − x_j|).
    Возвращает ортонормированный базис (спиноры), одночастичную h в нём (диагональную) — через Лёвдин и диагонализацию."""
    nb = len(aos); ip = lambda a, b: ((np.conj(a[0]) * b[0] + np.conj(a[1]) * b[1]) * wx).sum()
    S = np.array([[ip(aos[i], aos[j]) for j in range(nb)] for i in range(nb)])
    if hfull is not None: H = np.array([[ip(aos[i], hfull(aos[j])) for j in range(nb)] for i in range(nb)])
    else:
        H = np.zeros((nb, nb), complex)
        for j in range(nb):
            Vo = sum(F * np.abs(xs - c) for c in set(centers) if c != centers[j])          # поле другого ядра на орбитали j
            for i in range(nb): H[i, j] = eps[j] * S[i, j] + ip(aos[i], (Vo * aos[j][0], Vo * aos[j][1]))
    H = 0.5 * (H + H.conj().T)
    s, U = np.linalg.eigh(S); keep = s > float(os.environ.get('STHR', '1e-6')); X = U[:, keep] / np.sqrt(s[keep])     # канонический Лёвдин (с порогом)
    e, C = np.linalg.eigh(X.conj().T @ H @ X); C = X @ C
    P = [(sum(C[k, q] * aos[k][0] for k in range(nb)), sum(C[k, q] * aos[k][1] for k in range(nb))) for q in range(C.shape[1])]
    return e, P

def h2_energy(e, P, wx, xs, F, R):
    eri = eri_from(P, wx, -F * np.abs(xs[:, None] - xs[None, :]))
    sing = fci(e, eri, 2, nroots=1)[0][0]; trip = fci(e, eri, 2, Sz2=2, nroots=1)[0][0]
    return sing - F * R, trip - F * R

if __name__ == '__main__' and os.environ.get('MODE', 'cont') == 'cont':
    exec(open(_os.path.join(_HERE, 'h2_ci.py'), encoding='utf-8').read().split("EH = orbitals")[0])
    EH = orbitals(Fn * np.abs(xg))[0][0]; NAO = [int(v) for v in os.environ.get('NAO', '1,2,3').split(',')]
    wx = np.full(N_, hh); Ea, ua, va = orbitals(Fn * np.abs(xg), 6)
    print('атом H: уровни %s; 2E_H = %.4f' % (np.round(Ea, 4).tolist(), 2 * EH))
    ref = {1: (-0.018, 0.145), 2: (-0.043, 0.084), 3: (-0.041, 0.044), 4: (-0.028, 0.020), 6: (-0.007, 0.001), 8: (-0.003, -0.002)}
    for R in [float(v) for v in os.environ.get('RF', '1,2,3,4,6,8').split(',')]:
        sh = int(round(R / 2 / hh)); Vc = Fn * (np.abs(xg - R / 2) + np.abs(xg + R / 2))
        Hd = np.block([[-1j * Dm + np.diag(Vc), m * np.eye(N_)], [m * np.eye(N_), 1j * Dm + np.diag(Vc)]])
        hfull = lambda s: ((Hd @ np.r_[s[0], s[1]])[:N_], (Hd @ np.r_[s[0], s[1]])[N_:])
        row = []
        for nao in NAO:
            aos, eps, cen = [], [], []
            for c, s_ in ((-R / 2, -sh), (R / 2, sh)):
                for k in range(nao): aos.append((np.roll(ua[:, k], s_), np.roll(va[:, k], s_))); eps.append(Ea[k]); cen.append(c)
            for mode, hf in (('прямо', hfull), ('ε+V', None)):
                e, P = ao_hamiltonian(aos, eps, cen, Fn, wx, xg, hf); sg, tr = h2_energy(e, P, wx, xg, Fn, R)
                row.append('%d АО/ядро %s: синглет %+.4f триплет %+.4f' % (nao, mode, sg - 2 * EH, tr - 2 * EH))
        print('R = %g (полная КВ на 24 МО: синглет %+.3f, триплет %+.3f) | %s' % (R, ref.get(R, (np.nan,) * 2)[0], ref.get(R, (np.nan,) * 2)[1], ' | '.join(row)), flush=True)

def crystal_run():
    """Кристалл: атом H целиком на кристалле (поле ядра из порядка, электрон — уголок Дирака, резонансный прибор, crystal_ci4), его орбитали и уровни —
    атомный базис; у каждого ядра та же орбиталь атома кристалла (кристалл однороден в среднем). Взаимодействие — закон V с наклоном поля самого кристалла."""
    g = {'__file__': _os.path.join(_HERE, 'crystal_ci4.py'), '__name__': 'ci4'}
    src = open(_os.path.join(_HERE, 'crystal_ci4.py'), encoding='utf-8').read().split("NP = int(os.environ.get('NPER'")[0]; g['ETA_LOG'] = []; exec(src, g)
    Uf, Uev, F = g['field']([0.0], 0.2); E, P, xs, wx, ov, lev = g['crystal_basis'](Uf, int(os.environ.get('NPER', '3')))
    o = np.argsort(E); E = np.array(E)[o]; P = [P[k] for k in o]; EH = E[0]
    hu = 0.05; xu = np.arange(-22, 22 + hu / 2, hu); wu = np.full(len(xu), hu)
    def place(k, c):
        a, b = P[k]; f = lambda z: np.interp(xu - c, xs, z.real, left=0, right=0) + 1j * np.interp(xu - c, xs, z.imag, left=0, right=0)
        A, B = f(a), f(b); nrm = math.sqrt(((np.abs(A) ** 2 + np.abs(B) ** 2) * wu).sum()); return A / nrm, B / nrm
    print('кристалл: атом H, уровни %s (непр. 1.1755, 1.386, 1.5303 …), перекрытия до ортогонализации ≤ %.3f, наклон поля F = %.4f (непр. 0.1)' % (np.round(E, 4).tolist(), ov, F), flush=True)
    for R in [float(v) for v in os.environ.get('RF', '1,2,3,4,6,8').split(',')]:
        row = []
        for nao in [int(v) for v in os.environ.get('NAO', '1,2,3').split(',')]:
            aos, eps, cen = [], [], []
            for c in (-R / 2, R / 2):
                for k in range(nao): aos.append(place(k, c)); eps.append(E[k]); cen.append(c)
            e, Pm = ao_hamiltonian(aos, eps, cen, F, wu, xu); sg, tr = h2_energy(e, Pm, wu, xu, F, R)
            row.append('%d АО/ядро: синглет %+.4f триплет %+.4f' % (nao, sg - 2 * EH, tr - 2 * EH))
        print('КРИСТАЛЛ R = %g | %s' % (R, ' | '.join(row)), flush=True)

if __name__ == '__main__' and os.environ.get('MODE', 'cont') == 'crystal': crystal_run()
