"""§337: конструктор мира — новые предметы песочницы: литий 1s²2s, позитрон, нейтрон (`sandbox.py`).
(1) Литий — готовый атом в том же среднем поле, что и движение сцены (Хартри без обмена, своё отталкивание убрано): энергия отрыва внешнего электрона IE = E(Li⁺) − E(Li)
    тем же прибором против того же приближения в непрерывном (радиальный счёт ниже) и против Х — Ф с обменом (`lithium31`: 0.19638, опыт 0.19814).
    Поправка обмена первым порядком: пара 1s↑2s↑ даёт −K(1s, 2s).
(2) Готовый атом стоит: сцена «один литий» без внешних сил — перекрытие 2s с собой через время T и норма.
(3) Позитрон: те же биты наоборот, заряд обратный. Сцена «водород + позитрон», ядра движутся: полная энергия сохраняется (знаки сил и энергии согласованы)."""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import sandbox as S
from scipy.linalg import eigh_tridiagonal

def radial_hartree(Z=3.0, rmax=40.0, n=8000):
    """литий 1s²2s в непрерывном, то же приближение (Хартри без обмена): 1s в поле ядра + 1s + 2s, 2s — второе s-состояние поля ядра + 2·1s."""
    h = rmax / n; r = h * np.arange(1, n + 1); d = np.full(n, 1 / h ** 2); e = np.full(n - 1, -0.5 / h ** 2)
    def solve(V, k): w, U = eigh_tridiagonal(d + V, e, select='i', select_range=(0, k)); U /= np.sqrt(h * (U ** 2).sum(0)); return w, U
    def vH(u):                                                              # поле сферической оболочки с радиальной плотностью u²
        q = np.cumsum(u ** 2) * h; out = np.cumsum((u ** 2 / r)[::-1])[::-1] * h; return q / r + out - u ** 2 / r * h
    ua = ub = None; Va = Vb = -Z / r
    for it in range(60):
        wa, Ua = solve(Va, 0); wb, Ub = solve(Vb, 1); ua, ub = Ua[:, 0], Ub[:, 1]
        Ja, Jb = vH(ua), vH(ub); Va = -Z / r + Ja + Jb; Vb = -Z / r + 2 * Ja
    T = lambda u: float(h * (u * (d * u + np.r_[e * u[1:], 0] + np.r_[0, e * u[:-1]])).sum())
    E = 2 * (T(ua) + h * (ua ** 2 * -Z / r).sum()) + T(ub) + h * (ub ** 2 * -Z / r).sum() + h * (ua ** 2 * Ja).sum() + 2 * h * (ua ** 2 * Jb).sum()
    for it in range(60):                                                    # Li⁺ 1s²
        wp, Up = solve(-Z / r + vH(Up[:, 0]) if it else -Z / r, 0)
    up = Up[:, 0]; Ep = 2 * (T(up) + h * (up ** 2 * -Z / r).sum()) + h * (up ** 2 * vH(up)).sum()
    return float(E), float(Ep), float(h * (ua ** 2 * r).sum()), float(h * (ub ** 2 * r).sum())

if __name__ == '__main__':
    T0 = time.time()
    El, Ep, ra, rb = radial_hartree()
    print('(1) непрерывный, то же приближение (Хартри без обмена): E(Li) = %.5f, E(Li⁺) = %.5f Ha ⇒ IE = %.5f Ha; ⟨r⟩: 1s %.3f, 2s %.3f a₀' % (El, Ep, Ep - El, ra, rb), flush=True)
    for N in [int(x) for x in os.environ.get('NS', '80').split(',')]:
        sc = S.Scene(N, 1.0, 0.25); Ha = sc.m * sc.kap ** 2; a, b = sc.relaxed_li(); W = sc.W; V = W.V_nucleus(Z=3.0)
        h0 = lambda f: W.H(V)(f.ravel()).reshape(W.sh).real
        Ja, Jb = sc.Vee(a * a), sc.Vee(b * b)
        ELi = 2 * float((a * h0(a)).sum()) + float((b * h0(b)).sum()) + float((a * a * Ja).sum()) + 2 * float((a * a * Jb).sum())
        c = None; Jc = np.zeros(W.sh)                                                          # Li⁺ 1s² — тем же точным самосогласованием
        from scipy.sparse.linalg import eigsh, LinearOperator
        for it in range(30):
            mv = lambda v: (np.fft.ifftn(W.T * np.fft.fftn(v.reshape(W.sh))).real + (V + Jc) * v.reshape(W.sh)).ravel()
            _, U = eigsh(LinearOperator((N ** 3, N ** 3), matvec=mv, dtype=float), k=1, which='SA', tol=1e-9, v0=None if c is None else c.ravel()); c = U[:, 0].reshape(W.sh); Jc = sc.Vee(c * c)
        ELp = 2 * float((c * h0(c)).sum()) + float((c * c * sc.Vee(c * c)).sum())
        K = float((a * b * sc.Vee(a * b)).sum()); ie = (ELp - ELi) / Ha
        r = np.sqrt((W.X.astype(float) ** 2).sum(-1)) * sc.m * sc.kap
        print('    решётка %d³ (a₀ = 4 шага, окно %.0f a₀): E(Li) = %.5f, E(Li⁺) = %.5f Ha ⇒ IE = %.5f Ha (непрерывный %.5f, %+.2f %%); ⟨r⟩: 1s %.3f, 2s %.3f a₀ (непрерывный %.3f, %.3f); '
              'обмен 1s↑2s↑ первым порядком: K = %.5f Ha ⇒ IE ≈ %.5f (Х — Ф с обменом, lithium31: 0.19638; опыт 0.19814)   %.0f с'
              % (N, N / 4, ELi / Ha, ELp / Ha, ie, Ep - El, 100 * (ie / (Ep - El) - 1), (a * a * r).sum(), (b * b * r).sum(), ra, rb, K / Ha, ie + K / Ha, time.time() - T0), flush=True)
    # (2) атом стоит
    N = 80; sc = S.Scene(N, 1.0, 0.25); sc.hartree = True; sc.add('литий'); b0 = sc.electrons[2]['psi'].copy(); a0 = sc.electrons[0]['psi'].copy()
    sc.run(200.0, 0.25, 40)
    ov = lambda x, y: abs(np.vdot(x.ravel(), y.ravel())) / (np.linalg.norm(x) * np.linalg.norm(y))
    print('(2) литий один в мире, 80³, T = 200 (%.1f ат. ед.): перекрытие с исходным 1s %.5f, 2s %.5f; норма %.6f   %.0f с'
          % (200 * 0.0625, ov(a0, sc.electrons[0]['psi']), ov(b0, sc.electrons[2]['psi']), S._norm(sc) / 3, time.time() - T0), flush=True)
    # (3) позитрон на водород, ядра движутся
    sc = S.Scene(48, 1.0, 0.25); sc.hartree = True; sc.recoil = True; sc.Mp = 20.0
    sc.add('водород', (0, 0, 0)); sc.add('позитрон', (0, 0, -14), (0, 0, 0.3), w=3.0)
    hist = sc.run(240.0, 0.25, 40, measure=['полная энергия (с отдачей)', 'позитрон: положение вдоль z, a₀', 'электрон атома: сдвиг вдоль z, a₀'])
    Et = np.array([h_['полная энергия (с отдачей)'] for h_ in hist]); zp = [h_['позитрон: положение вдоль z, a₀'] for h_ in hist]; ze = [h_['электрон атома: сдвиг вдоль z, a₀'] for h_ in hist]
    print('(3) позитрон на водород (48³, масса нуклона 20, ядра движутся): полная энергия %.6f → %.6f (дрейф %.2e от кинетики позитрона %.4f); позитрон z: %s a₀; облако электрона z: %s a₀   %.0f с'
          % (Et[0], Et[-1], abs(Et[-1] - Et[0]) / (0.5 * 0.3 ** 2), 0.5 * 0.3 ** 2, ' '.join('%.2f' % v for v in zp), ' '.join('%+.3f' % v for v in ze), time.time() - T0), flush=True)
    print('конструктор: готово')
