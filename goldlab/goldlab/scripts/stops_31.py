"""М2, шаг 2: масса бегущей ветви от остановок (журнал `track31-doc` §250). Как совмещаются «полюс» (§230: лестница из веса семейства всего мира на слое) и «своё семейство» (§243, §247)?
Частица поколения — бегущая ветвь E ≈ 1.2k на цепочке событий 1 + 6 (§249). Остановки — спаривание (Намбу, канал U, §231) с профилем по тонким меткам f_k(y) = (r_k² − |y′|²)₊,
r_k² = R²τ^{−2k} (слой k = 0, 1, 2, 3 — точка), или все слои сразу. На событии i: Δ_i = a·Φ_iᵀ…: Δ_i = a·Φ_iᴴ (f ⊗ U) Φ_i* (семейство события, 8 × 8).
Масса ветви — из спектральной функции частиц: пик |E| при малых k, подгонка E² = m² + v²k². Сравнение: лестница полюсов 1 : 1.9·10⁻² : 1.3·10⁻⁴ : 6·10⁻⁶ (§230)."""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
os.environ['NLEV'] = '1'; os.environ.setdefault('XMAX', '300')
src = open(os.path.join(_D, 'transport_31.py'), encoding='utf-8').read(); src = src[:src.index("e, V = la.eigh(H, subset_by_value")]
g = {'__file__': os.path.join(_D, 'transport_31.py'), '__name__': 'tr'}; exec(compile(src, 'transport_31.py', 'exec'), g)
H, WS, wid, L, off, xs, NW, R0, TAU, y2, G, d, cp, I, n = (g[k] for k in ('H', 'WS', 'wid', 'L', 'off', 'xs', 'NW', 'R0', 'TAU', 'y2', 'G', 'd', 'cp', 'I', 'n'))
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G): return M
U = Umat(1); N = H.shape[0]
Sw = {(a_, b_): np.einsum('lam,lan->mn', WS[a_][1].conj(), WS[b_][1]) for a_ in range(NW) for b_ in range(NW)}
Sb = np.zeros((N, N), complex)
for i in range(L):
    for j in range(L): Sb[off[i]:off[i + 1], off[j]:off[j + 1]] = Sw[wid[i], wid[j]]
xs_full = np.concatenate([np.full(off[i + 1] - off[i], xs[i]) for i in range(L)]); Lx = xs[-1] - xs[0]
A_ = float(os.environ.get('A', '0.05'))
def run(nm, f):
    D = np.zeros((N, N), complex); Dl = Dw(f)
    for i in range(L): D[off[i]:off[i + 1], off[i]:off[i + 1]] = A_ * Dl[wid[i]]
    Hb = np.block([[H, D], [D.conj().T, -H.conj()]]); Hb = (Hb + Hb.conj().T) / 2
    e, V = la.eigh(Hb, subset_by_value=(-0.25, 0.25), driver='evr'); Vp = V[:N]
    pk = []
    for jk in range(1, 9):
        k = 2 * np.pi * jk / Lx; Wk = np.exp(-1j * k * xs_full)[:, None] * Vp; Aw = np.real(np.sum(Wk.conj() * (Sb @ Wk), 0))
        grp = {}
        for q in range(len(e)): grp[round(abs(e[q]), 4)] = grp.get(round(abs(e[q]), 4), 0.0) + Aw[q]
        pk.append((k, max(grp.items(), key=lambda kv: kv[1])[0]))
    kk = np.array([p[0] for p in pk]); EE = np.array([p[1] for p in pk])
    X = np.vstack([np.ones_like(kk), kk ** 2]).T; c_, *_ = np.linalg.lstsq(X, EE ** 2, rcond=None); m2, v2 = c_
    gap = np.abs(e).min()
    print('%-22s пики |E| при k = 2πj/Lx, j = 1…8: %s; подгонка E² = m² + v²k²: m² = %+.3e (m = %.4g), v = %.3f; наим. |E| БдГ %.3e   %.0f с' %
          (nm, ' '.join('%.4f' % x for x in EE), m2, np.sqrt(max(m2, 0)), np.sqrt(max(v2, 0)), gap, time.time() - T0), flush=True)
    return m2
yy = (cp[I] ** 2).sum(1)
print('событий %d, a = %g' % (L, A_), flush=True)
e0, V0 = la.eigh(H, subset_by_value=(-0.1, 0.1), driver='evr')                               # невозмущённые моды; ветвь при малых k — по весу плоской волны
sel = set()
for jk in (1, 2, 3):
    k = 2 * np.pi * jk / Lx; Wk = np.exp(-1j * k * xs_full)[:, None] * V0; Aw = np.real(np.sum(Wk.conj() * (Sb @ Wk), 0)); sel.update(np.argsort(-Aw)[:16].tolist())
sel = sorted(sel); Vb = V0[:, sel]
print('мод ветви при k = 2πj/Lx, j = 1–3: %d (|E| %.4f … %.4f)' % (len(sel), np.abs(e0[sel]).min(), np.abs(e0[sel]).max()), flush=True)
def Dw(f):                                                                                # Φ_wᴴ (f ⊗ U) Φ_w* для каждого мира (8 × 8)
    out = []
    for w in range(NW):
        P = WS[w][1]; X = np.einsum('ab,lbn->lan', U, P.conj()) * f[:, None, None]; out.append(P.reshape(-1, P.shape[2]).conj().T @ X.reshape(-1, P.shape[2]))
    return out
def pert(f):                                                                              # первый порядок: спаривание внутри ветви ⟨ψ_a|Δ|ψ_b*⟩, наибольшее сингулярное
    Dl = Dw(f); M = sum(Vb[off[i]:off[i + 1]].conj().T @ Dl[wid[i]] @ Vb[off[i]:off[i + 1]].conj() for i in range(L))
    sv = la.svdvals(M); return sv.max(), np.median(sv)
run('без остановок', np.zeros(n))
res = {}; pr = {}
for k in range(4):
    f_ = np.clip(R0 * R0 * TAU ** (-2 * k) - yy, 0, None); pr[k] = pert(f_)
    print('слой %d: первый порядок (спаривание внутри ветви на единицу a): наиб. %.4e, медиана %.4e' % (k, *pr[k]), flush=True)
print('лестница первого порядка (слой 0 = 1): %s   (полюса §230: 1 : 1.9e-2 : 1.3e-4 : 6.1e-6)' % ' : '.join('%.2e' % (pr[k][0] / pr[0][0]) for k in range(4)), flush=True)
for k in range(4):
    res[k] = run('слой %d' % k, np.clip(R0 * R0 * TAU ** (-2 * k) - yy, 0, None))
res['все'] = run('все слои', sum(np.clip(R0 * R0 * TAU ** (-2 * k) - yy, 0, None) for k in range(4)))
m = {k: np.sqrt(max(v, 0)) for k, v in res.items()}
print('лестница масс ветви (слой 0 = 1): %s   (полюса §230: 1 : 1.9e-2 : 1.3e-4 : 6.1e-6)' % ' : '.join('%.2e' % (m[k] / max(m[0], 1e-30)) for k in range(4)))
print('остановки и ветвь: готово   %.0f с' % (time.time() - T0))
