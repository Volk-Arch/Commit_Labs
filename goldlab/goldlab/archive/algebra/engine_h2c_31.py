"""Движок мира, опыт 4б (Е4б): предмет со свободой сжатия — H₂ из атомов, несущих семейство масштабов (журнал `track31-doc` §64).
§62: готовые атомы, деформируясь только своими состояниями, берут 71 % связи H₂ — не хватает сжатия (масштаб a₀ зашит в готовых состояниях). Теперь предмет «атом» несёт
семейство: тот же атом, собранный теми же правилами при заряде ядра ζ = 1, 1.25, 1.6 (1s каждого и 2p при ζ = 1 и 1.6) — линейные комбинации разных ζ и дают сжатие и поляризацию.
Молекула — полное взаимодействие конфигураций двух электронов в этом пространстве (синглет), все интегралы на той же решётке, ядра — через κ/R.
Эталоны: §52 (ГЛ 3.13 эВ), §62 (готовые 3.36 эВ, с H₂⁺ 4.28); Вейнбаум с подбором масштаба 4.00 эВ, Розен (масштаб + поляризация) 4.02 эВ; полный 6D (`twoe31`) 0.1730 Ha; точное 4.75 эВ."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import engine31 as E
HA_EV = 27.211386

def family(N, m, kap, Z, k):
    U, obj = E.load('Hlev', N, m, kap, Z=Z); built = False
    if U is None or U.shape[-1] < k: U, obj = E.build_states(N, m, kap, k=k, Z=Z); built = True
    W = E.World(N, m, kap); Ev = np.array(obj['E'])
    out = {'1s': U[..., 0], 'E1s': Ev[0], 'built': built}
    if k >= 5:
        par = [float((U[..., i] * np.flip(np.roll(U[..., i], -1, axis=(0, 1, 2)), axis=(0, 1, 2))).sum()) for i in range(U.shape[-1])]
        e2 = -0.125 * m * (Z * kap) ** 2; n2 = [i for i in range(1, U.shape[-1]) if abs(Ev[i] - e2) < 0.15 * abs(e2)]
        P2 = [U[..., i] for i in n2 if par[i] < 0]; cand = [np.transpose(v, pm) for v in P2 for pm in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0))]
        Bm = np.array([c.ravel() for c in cand]).T; Uq, Sq, _ = np.linalg.svd(Bm, full_matrices=False); out['2p'] = [Uq[:, j].reshape(W.sh) for j in range(3)]
    return out

if __name__ == '__main__':
    T0 = time.time(); N = 80; m = 1.0; kap = 0.25; a0 = 4.0; Ha = m * kap ** 2
    zs = [float(z) for z in os.environ.get('ZS', '1,1.25,1.6').split(',')]
    z2p = [float(z) for z in os.environ.get('Z2P', '1,%g' % max(zs)).split(',')]
    fam = {z: family(N, m, kap, z, 5 if z in z2p else 1) for z in zs}
    print('предмет «атом со свободой сжатия»: семейство ζ = %s (%s)   %.0f с' % (', '.join('%g' % z for z in zs), ', '.join('ζ = %g %s' % (z, 'собран сейчас' if f['built'] else 'взят готовым') for z, f in fam.items()), time.time() - T0), flush=True)
    E1 = fam[1.0]['E1s']; W = E.World(N, m, kap); Gq = np.fft.fftn(W.G).real; conv = lambda r: np.fft.ifftn(np.fft.fftn(r) * Gq).real
    atomA = [fam[z]['1s'] for z in zs] + [f for z in z2p for f in fam[z]['2p']]
    Rs = [int(x) for x in os.environ.get('RS', '5,6,7,8').split(',')]; res = {}
    for R in Rs:
        V = W.V_nucleus() + W.V_nucleus((R, 0, 0)); Hf = W.H(V); atomB = [np.roll(f, R, axis=0) for f in atomA]
        levels = {'семейство 1s(ζ)': [fam[z]['1s'] for z in zs] + [np.roll(fam[z]['1s'], R, axis=0) for z in zs], 'семейство 1s(ζ) + 2p': atomA + atomB}
        out = {}
        for nm, basis in levels.items():
            X = np.array([b.ravel() for b in basis]); S = X @ X.T; ev, Ue = np.linalg.eigh(S); keep = ev > 1e-7 * ev.max(); C = Ue[:, keep] / np.sqrt(ev[keep])
            phi = C.T @ X; n = phi.shape[0]; Hphi = np.array([Hf(p).real for p in phi]); h = phi @ Hphi.T; h = (h + h.T) / 2
            P = phi.reshape((n,) + W.sh); pairs = [(i, j) for i in range(n) for j in range(i, n)]; pot = {pr: conv(P[pr[0]] * P[pr[1]]) for pr in pairs}
            eri = np.zeros((n, n, n, n))
            for (i, j) in pairs:
                for (k, l) in pairs:
                    v = kap * float((pot[(i, j)] * P[k] * P[l]).sum())
                    for a_, b_ in ((i, j), (j, i)):
                        for c_, d_ in ((k, l), (l, k)): eri[a_, b_, c_, d_] = v
            I_ = np.eye(n); Hci = (np.einsum('ik,jl->ijkl', h, I_) + np.einsum('ik,jl->ijkl', I_, h) + np.einsum('ikjl->ijkl', eri)).reshape(n * n, n * n)
            Ps = (np.eye(n * n) + np.einsum('ik,jl->ijlk', I_, I_).reshape(n * n, n * n)) / 2
            Hs = Ps @ Hci @ Ps; wv, vv = np.linalg.eigh(Hs); sym = np.array([np.linalg.norm(Ps @ vv[:, k]) for k in range(len(wv))]) > 0.99
            out[nm] = (wv[sym][0] + kap / R - 2 * E1) / Ha
        res[R] = out
        print('R = %2dā = %.2f a₀: энергия связи (Ha) — %s   %.0f с' % (R, R / a0, '; '.join('%s %+.5f' % kv for kv in out.items()), time.time() - T0), flush=True)
    for nm in res[Rs[0]]:
        Rr = sorted(res); y = [res[r][nm] for r in Rr]; i = int(np.argmin(y))
        if 0 < i < len(Rr) - 1:
            hh = Rr[i] - Rr[i - 1]; y0, y1, y2 = y[i - 1], y[i], y[i + 1]; den = y0 - 2 * y1 + y2; Rm = Rr[i] + 0.5 * hh * (y0 - y2) / den; Em = y1 - (y0 - y2) ** 2 / (8 * den)
        else: Rm, Em = Rr[i], y[i]
        print('%s: минимум R_e ≈ %.2f a₀, D_e = %.4f Ha = %.2f эВ (к точному 0.1745: %.2f)' % (nm, Rm / a0, -Em, -Em * HA_EV, -Em / 0.1745), flush=True)
    print('эталоны: ГЛ из готовых 3.13 эВ (§52); готовые состояния 3.36 эВ, + H₂⁺ 4.28 эВ (§62); Вейнбаум с масштабом 4.00 эВ, Розен 4.02 эВ; полный 6D 0.1730 Ha; точное 4.75 эВ', flush=True)
