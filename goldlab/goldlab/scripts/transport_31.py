"""М2, шаг 1: что переносится от события к событию (журнал `track31-doc` §246). Модель 1 + 6: толстая прямая (одна толстая ось, тени остальных трёх = 0) × тонкие миры событий.
События на толстой прямой: x = a + bτ, тень x′ = a − b/τ, |x′| < R (цепочка Фибоначчи). У события тонкий мир — метки с |y′|² < R² − x′² (§235: один из 18 миров).
Оператор порядка 1 + 6: H = Σ_тонк Γ_a ⊗ iD_a (внутри события) + Γ₇ ⊗ iD_толст. Толстая нить метки y — события, в мир которых y входит (|y′|² < R² − x′²), по порядку x;
iD_толст — та же синк-производная по номеру на нити, что и в тонких нитях (§192). Нить зависит только от оболочки |y′|² ⇒ перескок между событиями i, j:
  T_ij = Σ_оболочки s ⊂ (мир i ∩ мир j) iD_s(i, j) · O_s(w_i, w_j),  O_s = Σ_{y ∈ s} φ_wᴴ(y) Γ₇ φ_w′(y),
где φ_w — низшие состояния тонкого оператора мира w: NLEV октетов (1 — только семейство; больше — с первыми уровнями башни, т. е. виртуальные переходы через башню).
Без проекций руками: при NLEV → все состояния это точный оператор 1 + 6. Выход: число состояний N(E) у нуля против одного свободного октета на той же цепочке (сколько «лёгких ветвей»
и какова скорость), локализация низших мод (число участвующих событий), из каких миров они собраны."""
import os, sys, time, subprocess, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24); R2 = R0 * R0
NLEV = int(os.environ.get('NLEV', '1')); XMAX = float(os.environ.get('XMAX', '400'))
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1); n = len(I); Y = c[I]
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
G7 = np.eye(d, dtype=complex)
for g_ in G: G7 = G7 @ g_
G7 = G7 / np.sqrt(complex((G7 @ G7)[0, 0])); G7 = (G7 + G7.conj().T) / 2
assert all(np.allclose(G7 @ g_ + g_ @ G7, 0) for g_ in G) and np.allclose(G7 @ G7, np.eye(d))
key0 = {tuple(np.round(Y[l], 6)): l for l in range(n)}
sh = sorted(set(np.round(y2, 9))); edges = sh + [R2]; shell = np.array([sh.index(v) for v in np.round(y2, 9)])
WORK = os.path.join(_D, '..', '..', 'work')
def pick(e, V, nlev):                                                                     # низшие по |E|: nlev октетов, с полным вырожденным набором на границе
    o = np.argsort(np.abs(e)); e, V = e[o], V[:, o]; k = min(8 * nlev, len(e))
    while k < len(e) and abs(abs(e[k]) - abs(e[k - 1])) < 1e-8: k += 1
    return e[:k], V[:, :k]
def world_states(i, nlev):
    fn = os.path.join(WORK, 'transport_w%02d_N%d.npz' % (i, nlev))
    if os.path.exists(fn): z = np.load(fn); return z['e'], z['P']
    lo, hi = edges[i], edges[i + 1]; keep = y2 < (lo + hi) / 2; ls = np.where(keep)[0]; m = len(ls)
    if m * d <= 6000:
        pos = {l: j for j, l in enumerate(ls)}; key = {tuple(I[l]): l for l in ls}; H = np.zeros((m * d, m * d), complex)
        for a in range(6):
            Dm = np.zeros((m, m)); seen = set()
            for l in ls:
                if l in seen: continue
                v = I[l]; ch = [key[t] for t in (tuple(list(v[:a]) + [s] + list(v[a + 1:])) for s in range(len(c))) if t in key]
                ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
                for x, p in enumerate(ch):
                    for zz, q in enumerate(ch):
                        if x != zz: Dm[pos[p], pos[q]] = (-1) ** (x - zz) / (x - zz)
            H += np.kron(1j * Dm, G[a])
        e, V = la.eigh((H + H.conj().T) / 2); e, V = pick(e, V, nlev)
        P = np.zeros((n, d, V.shape[1]), complex); P[ls] = V.reshape(m, d, -1)
    else:
        out = os.path.join(WORK, 'transport_tmp.npz'); rb = float(np.sqrt((lo + hi) / 2))
        code = ("import os,sys,numpy as np,scipy.linalg as la; sys.path.insert(0,%r)\n" % _D +
                "s_=open(os.path.join(%r,'b7p_31.py'),encoding='utf-8').read(); s_=s_[:s_.index('E0, _ = E_of')]\n" % _D +
                "g_={'__file__':os.path.join(%r,'b7p_31.py'),'__name__':'b7p'}; exec(compile(s_,'b7p_31.py','exec'),g_)\n" % _D +
                "E=[];Z=[]\nfor k,h in g_['hb'].items():\n e,U=la.eigh(h); o=np.argsort(np.abs(e))[:%d]\n E.append(e[o]); Z.append(g_['Bs'][k]@U[:,o])\n" % (8 * nlev + 8) +
                "E=np.concatenate(E); Z=np.concatenate(Z,1); np.savez(%r, E=E, Z=Z, Y=g_['c'][g_['I']])\n" % out)
        subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=dict(os.environ, RTHIN=repr(rb)), check=True)
        z = np.load(out); e, V = pick(z['E'], z['Z'], nlev); Yw = z['Y']; mw = len(Yw); V = V.reshape(mw, d, -1)
        P = np.zeros((n, d, V.shape[2]), complex)
        for j in range(mw): P[key0[tuple(np.round(Yw[j], 6))]] = V[j]
    np.savez(fn, e=e, P=P); return e, P
NW = len(sh)
if os.environ.get('ONLYW'): world_states(int(os.environ['ONLYW']), NLEV); sys.exit(0)        # заготовка одного мира в отдельном процессе (память)
for i in range(NW):
    if not os.path.exists(os.path.join(WORK, 'transport_w%02d_N%d.npz' % (i, NLEV))): subprocess.run([sys.executable, __file__], env=dict(os.environ, ONLYW=str(i)), check=True)
WS = [world_states(i, NLEV) for i in range(NW)]
print('состояния миров (NLEV = %d): %s   %.0f с' % (NLEV, ' '.join('%d' % len(w[0]) for w in WS), time.time() - T0), flush=True)
# оболочечные перекрытия с Γ₇
O = {}
SH = [np.where(shell == s)[0] for s in range(NW)]
GP = [np.einsum('ab,lbn->lan', G7, w[1]) for w in WS]
for a in range(NW):
    for b in range(NW):
        Na, Nb = WS[a][1].shape[2], WS[b][1].shape[2]
        O[a, b] = [(WS[a][1][SH[s]].reshape(-1, Na).conj().T @ GP[b][SH[s]].reshape(-1, Nb)) if s <= min(a, b) else None for s in range(NW)]
# цепочка событий на толстой прямой
pts = []
bmax = int(XMAX / TAU) + 3
for b_ in range(-bmax - int(R0) - 3, bmax + int(R0) + 3):
    for a_ in range(int(np.floor(b_ / TAU - R0)) - 1, int(np.ceil(b_ / TAU + R0)) + 2):
        xp = a_ - b_ / TAU; x = a_ + b_ * TAU
        if abs(xp) < R0 and 0 <= x <= XMAX: pts.append((x, xp))
pts.sort(); L = len(pts); xs = np.array([p[0] for p in pts]); xps = np.array([p[1] for p in pts]); rb2 = R2 - xps ** 2
wid = np.array([max(i for i in range(NW) if edges[i] < r) for r in rb2])                   # мир события: метки с |y′|² ≤ sh[i]
cnt = np.bincount(wid, minlength=NW)
print('событий %d на отрезке [0, %g]; доли миров (по числу меток): %s' % (L, XMAX, ', '.join('%d: %.3f' % (int((y2 <= sh[i] + 1e-9).sum()), cnt[i] / L) for i in range(NW) if cnt[i])), flush=True)
# нити по оболочкам и сборка
off = np.concatenate([[0], np.cumsum([len(WS[w][0]) for w in wid])]); N = off[-1]
H = np.zeros((N, N), complex)
for i in range(L): H[off[i]:off[i + 1], off[i]:off[i + 1]] = np.diag(WS[wid[i]][0])
for s in range(NW):
    ev = np.where(wid >= s)[0]                                                              # события, в мир которых входит оболочка s
    for p_, i in enumerate(ev):
        for q_, j in enumerate(ev):
            if p_ == q_: continue
            H[off[i]:off[i + 1], off[j]:off[j + 1]] += 1j * ((-1) ** (p_ - q_) / (p_ - q_)) * O[wid[i], wid[j]][s]
H = (H + H.conj().T) / 2
e, V = la.eigh(H, subset_by_value=(-0.3, 0.3), driver='evr'); print('оператор 1 + 6: размер %d; собственные числа готовы   %.0f с' % (N, time.time() - T0), flush=True)
# эталон: один свободный октет на цепочке из L событий (синк по номеру) — N(E) = 8·L·E/π
Es = [0.02, 0.05, 0.1, 0.2]
print('N(|E| < E) на событие, в единицах одного свободного октета (8E/π):')
for E_ in Es: print('   E = %.2f: %.3f' % (E_, (np.abs(e) < E_).sum() / L / (8 * E_ / np.pi)), flush=True)
# локализация и состав низших мод
o = np.argsort(np.abs(e))[:min(80, N)]
site = np.array([[np.sum(np.abs(V[off[i]:off[i + 1], k]) ** 2) for i in range(L)] for k in o])
PN = 1 / (site ** 2).sum(1)
comp = np.array([[site[k][wid == w].sum() for w in range(NW)] for k in range(len(o))])
print('низшие 80 мод: |E| от %.4f до %.4f; число участвующих событий: медиана %.0f из %d (мин %.0f, макс %.0f)' % (abs(e[o[0]]), abs(e[o[-1]]), np.median(PN), L, PN.min(), PN.max()))
print('состав низших мод по мирам (средний вес) против доли событий:')
for w in range(NW):
    if cnt[w]: print('   мир %5d меток: вес %.3f, доля событий %.3f' % (int((y2 <= sh[w] + 1e-9).sum()), comp[:, w].mean(), cnt[w] / L))
if NLEV > 1:
    lev = []
    for k in o[:40]:
        v = V[:, k]; wf = 0.0
        for i in range(L): wf += np.sum(np.abs(v[off[i]:off[i] + 8]) ** 2)
        lev.append(wf)
    print('вес семейства (первого октета мира) в 40 низших модах: медиана %.3f, мин %.3f' % (np.median(lev), min(lev)))
print('перенос: готово   %.0f с' % (time.time() - T0))
if os.environ.get('SPEC'):                                                                 # спектральная функция A(k, E): есть ли бегущая ветвь E ≈ v·k и сколько их
    Sw = {(a_, b_): np.einsum('lam,lan->mn', WS[a_][1].conj(), WS[b_][1]) for a_ in range(NW) for b_ in range(NW)}
    Sb = np.zeros((N, N), complex)
    for i in range(L):
        for j in range(L): Sb[off[i]:off[i + 1], off[j]:off[j + 1]] = Sw[wid[i], wid[j]]
    xs_full = np.concatenate([np.full(off[i + 1] - off[i], xs[i]) for i in range(L)])
    Lx = xs[-1] - xs[0]; print('спектральная функция A(k, E) (вес плоской волны по событиям в собственных модах |E| < 0.3); k = 2πj/Lx:')
    for jk in list(range(1, 13)) + [16, 20, 25, 30, 40]:
        k = 2 * np.pi * jk / Lx; Wk = np.exp(-1j * k * xs_full)[:, None] * V; A = np.real(np.sum(Wk.conj() * (Sb @ Wk), 0)) / L
        tot = A.sum(); grp = {}
        for q in range(len(e)): grp[round(abs(e[q]), 3)] = grp.get(round(abs(e[q]), 3), 0.0) + A[q]
        top = sorted(grp.items(), key=lambda kv: -kv[1])[:4]
        print('   k = %.4f: вес в окне %.3f; сильнейшие |E| (сумма весов мод с этим |E|, доля): %s' % (k, tot, '; '.join('%.3f (%.2f)' % (E_, w_ / max(tot, 1e-30)) for E_, w_ in top)), flush=True)
