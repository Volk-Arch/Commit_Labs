"""Трек 3+1: щель масс Янга — Миллса — масса глюбола 0⁺⁺ (и 2⁺⁺) на решётке счёта (журнал `track31-doc` §33; машина `ym31`: SU(3), тепловая ванна).
Это единственная задача Клэя, где у проекта есть число (`00-СЕЙЧАС`, «Опционально»): счёт даёт свидетельство щели, а не доказательство.
Чтение: оператор с квантовыми числами 0⁺⁺ — сумма пространственных плакетов по слою (нулевой импульс), на нескольких уровнях сглаживания пространственных связей
(APE — прибор чтения); 2⁺⁺ (представление E куба) — разности плакетов разных плоскостей. Корреляция слоёв C(Δt) = ⟨O(t)O(t + Δt)⟩ − ⟨O⟩²,
обобщённая задача на собственные значения по уровням (t₀ = 0) → эффективная масса am(Δt) = −ln λ(Δt)/λ(Δt − 1). Ошибки — складной нож по блокам.
Эталон — тот же прибор (действие Вильсона, тот же β) из решёточной КХД; безразмерное m/√σ — с σ из петель `ym31` на том же β."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import ym_cold, ym_heatbath, ym_reunit, ym_plaquette, ym_smear, _dag

def slice_plaq(U, t_axis=3):
    """Re tr P_ij / 3, суммированный по пространственным узлам каждого слоя: массив (3 плоскости (01, 02, 12), L слоёв)."""
    out = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        P = U[i] @ np.roll(U[j], -1, axis=i) @ _dag(np.roll(U[i], -1, axis=j)) @ _dag(U[j])
        tr = np.trace(P, axis1=-2, axis2=-1).real / 3; out.append(tr.sum(axis=tuple(a for a in range(4) if a != t_axis)))
    return np.array(out)

def analyse(O, nbin=20, tmax=4):
    """O: (конфигурации, уровни, 3 плоскости, L). Возвращает для 0⁺⁺ и 2⁺⁺: am(Δt) по ГЗСЗ и ошибки (складной нож по блокам)."""
    from scipy.linalg import eigh
    A = O[:, :, 0] + O[:, :, 1] + O[:, :, 2]                                       # 0⁺⁺ (A1⁺⁺)
    E1 = (O[:, :, 0] - O[:, :, 2]) / math.sqrt(2); E2 = (O[:, :, 0] + O[:, :, 2] - 2 * O[:, :, 1]) / math.sqrt(6)   # 2⁺⁺ (E⁺⁺), две компоненты
    def corr(sets, idx):
        C = 0
        for X in sets:
            Xs = X[idx]; Xs = Xs - Xs.mean(0); L = Xs.shape[-1]
            C = C + np.array([np.einsum('nat,nbt->ab', Xs, np.roll(Xs, -d, axis=-1)) / (len(Xs) * L) for d in range(tmax + 1)])
        return C / len(sets)
    def masses(C):
        C = 0.5 * (C + np.transpose(C, (0, 2, 1)))
        try: w, v = eigh(C[1], C[0])
        except Exception: return np.full(tmax, np.nan)
        v = v[:, np.argmax(w)]; c = np.array([v @ C[d] @ v for d in range(tmax + 1)])
        with np.errstate(invalid='ignore', divide='ignore'): return -np.log(c[1:] / c[:-1])
    n = len(O); nb = n // nbin; res = {}
    for name, sets in (('0++', [A]), ('2++', [E1, E2])):
        full = masses(corr(sets, np.arange(nb * nbin)))
        js = np.array([masses(corr(sets, np.r_[0:b * nbin, (b + 1) * nbin:nb * nbin])) for b in range(nb)])
        err = np.sqrt((nb - 1) * np.nanmean((js - np.nanmean(js, 0)) ** 2, 0)); res[name] = (full, err)
        lev = [masses(corr([X[:, k:k + 1] for X in sets], np.arange(nb * nbin))) for k in range(O.shape[1])]
        res[name + ' уровни'] = lev
    return res

if __name__ == '__main__':
    T0 = time.time(); L = int(os.environ.get('L', '10')); beta = float(os.environ.get('BETA', '5.7')); nth = int(os.environ.get('NTH', '200'))
    nconf = int(os.environ.get('NCONF', '1500')); nsk = int(os.environ.get('NSKIP', '2')); lev = [int(v) for v in os.environ.get('SM', '3,6,12,24').split(',')]
    save = os.environ.get('SAVE'); load = os.environ.get('LOAD')
    if load:
        O = np.load(load)['O']; print('загружено %d конфигураций (%s)' % (len(O), load), flush=True)
    else:
        rng = np.random.default_rng(int(os.environ.get('SEED', '7'))); U = ym_cold(L)
        for k in range(nth):
            U = ym_heatbath(U, beta, rng)
            if k % 20 == 19: U = ym_reunit(U)
        print('SU(3) %d⁴, β = %g: термализация %d проходов, плакет %.4f   %.0f с' % (L, beta, nth, ym_plaquette(U), time.time() - T0), flush=True)
        O = []
        for c in range(nconf):
            for k in range(nsk): U = ym_heatbath(U, beta, rng)
            if c % 10 == 9: U = ym_reunit(U)
            Us = U; done = 0; row = []
            for n in lev: Us = ym_smear(Us, n - done, 0.5); done = n; row.append(slice_plaq(Us))
            O.append(np.array(row, dtype=np.float64))
            if (c + 1) % 100 == 0:
                print('   конфигураций %d   %.0f с' % (c + 1, time.time() - T0), flush=True)
                if save: np.savez_compressed(save, O=np.array(O), L=L, beta=beta, lev=np.array(lev))
        O = np.array(O)
        if save: np.savez_compressed(save, O=O, L=L, beta=beta, lev=np.array(lev))
    nbin = int(os.environ.get('NBIN', '20')); r = analyse(O, nbin)
    sq = math.sqrt(float(os.environ.get('SIGMA', '0.164')))
    for name in ('0++', '2++'):
        m, e = r[name]
        print('%s: am(Δt) по ГЗСЗ (уровни сглаживания %s): %s; m/√σ (σa² из петель на том же β): %s' % (name, ','.join(map(str, lev)),
              '  '.join('Δt=%d: %.3f ± %.3f' % (d + 1, a, b) for d, (a, b) in enumerate(zip(m, e))), '  '.join('%.2f ± %.2f' % (a / sq, b / sq) for a, b in zip(m[:2], e[:2]))), flush=True)
        print('   по одному уровню (Δt = 1): %s' % '  '.join('%d: %.3f' % (n, x[0]) for n, x in zip(lev, r[name + ' уровни'])), flush=True)
    print('конфигураций %d, блоков %d   %.0f с' % (len(O), len(O) // nbin, time.time() - T0), flush=True)
