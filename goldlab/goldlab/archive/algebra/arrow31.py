"""Стрела времени: где она в этой модели — в ядре, в законе движения или в начальном условии (журнал `track31-doc` §30).
Постановка (чтобы не было тавтологии: «растим вперёд — значит стрела» — не ответ):
 1. ЯДРО. Есть ли у самого кристалла направление времени? Проверка: отражение t → −t переводит множество событий в себя (точно) и порядок — в обратный.
    Если да, у ядра стрелы нет: «раньше» и «позже» в нём равноправны (как у законов механики).
 2. ЗАКОН ДВИЖЕНИЯ. Обратим ли он? Пакет на решётке счёта в беспорядочном поле (многократное рассеяние — «перемешивание») вперёд на время T и назад:
    возвращается ли он точно?
 3. НАЧАЛЬНОЕ УСЛОВИЕ. Грубая энтропия S(t) = −Σ p ln p по ячейкам 4³ (что видит наблюдатель с крупным прибором): от сосредоточенного начального состояния
    она растёт и вперёд, и назад во времени (S(t) ≈ S(−t)). Стрела — «прочь от особого момента малой энтропии»; в растущем мире (начало роста — этот момент)
    она одна и указывает от начала. Это и проверяем числами."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import worlds as Wd
import scipy.fft as sf

def coarse_S(rho, b=4):
    n = rho.shape[0] // b; p = rho[:n * b, :n * b, :n * b].reshape(n, b, n, b, n, b).sum((1, 3, 5)); p = p / p.sum(); p = p[p > 0]; return float(-(p * np.log(p)).sum()), math.log(n ** 3)

if __name__ == '__main__':
    T0 = time.time()
    # 1. ядро: отражение времени
    for rho, L in ((4.0, 12.0), (8.0, 10.0)):
        w = Wd.gold11(rho, L); X = w.X; Xr = X.copy(); Xr[:, 0] *= -1
        key = lambda A: set(map(tuple, np.round(A, 9)))
        same = len(key(X) & key(Xr)) / len(X)
        i = np.random.default_rng(0).choice(len(X), 300, replace=False); d = X[i][:, None, :] - X[None, i, :]; prec = (d[..., 0] > np.abs(d[..., 1]) + 1e-12)
        dr = Xr[i][:, None, :] - Xr[None, i, :]; precr = (dr[..., 0] > np.abs(dr[..., 1]) + 1e-12)
        print('ядро (1+1, ρ = %g, ромб L = %g, событий %d): отражение t → −t переводит мир в себя — совпало %.6f событий; порядок отражённого = обратный порядок: %s'
              % (rho, L, len(X), same, bool(np.all(precr == prec.T))), flush=True)
    w = Wd.gold31(4.0, 'diamond', H=7.0); X = w.X; Xr = X.copy(); Xr[:, 0] *= -1; k3 = lambda A: set(map(tuple, np.round(A, 9)))
    print('ядро (3+1, ρ = 4, ромб H = 7, событий %d): отражение t → −t переводит мир в себя — совпало %.6f событий' % (len(X), len(k3(X) & k3(Xr)) / len(X)), flush=True)
    # 2–3. закон движения и грубая энтропия (3+1, решётка счёта)
    Ng = int(os.environ.get('NG', '64')); m = 1.0; rs = np.random.default_rng(5)
    p = 2 * np.pi * np.fft.fftfreq(Ng); K2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2
    Vr = np.real(sf.ifftn(sf.fftn(rs.normal(size=(Ng,) * 3)) * np.exp(-K2 * 4.0))); Vr *= 0.6 / Vr.std()       # беспорядочное гладкое поле (условие опыта)
    x = np.arange(Ng) - Ng // 2; X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    psi0 = np.exp(-(X ** 2 + Y ** 2 + Z ** 2) / (4 * 2.0 ** 2)).astype(complex); psi0 /= np.linalg.norm(psi0)
    dt = 0.1; eV = np.exp(-0.5j * dt * Vr); eT = np.exp(-1j * dt * K2 / (2 * m))
    def run(psi, n, back=False):
        a, b = (eV.conj(), eT.conj()) if back else (eV, eT); out = []
        for k in range(n):
            psi = a * sf.ifftn(b * sf.fftn(a * psi, workers=2), workers=2)
            if k % 20 == 19: out.append(coarse_S(np.abs(psi) ** 2)[0])
        return psi, out
    n = int(os.environ.get('NT', '400'))
    pf, Sf = run(psi0, n); pb, _ = run(pf, n, back=True)
    print('закон движения (решётка %d³, беспорядочное поле, время %g вперёд и столько же назад): возврат ‖ψ − ψ₀‖ = %.1e — обратим точно   %.0f с'
          % (Ng, n * dt, np.linalg.norm(pb - psi0), time.time() - T0), flush=True)
    _, Sb = run(psi0, n, back=True); S0, Smax = coarse_S(np.abs(psi0) ** 2)
    ts = [(k + 1) * 20 * dt for k in range(len(Sf))]
    print('грубая энтропия (ячейки 4³, максимум ln N = %.2f): S(0) = %.3f; вперёд S(+t) = %s; назад S(−t) = %s (t = %s)' % (Smax, S0, ' '.join('%.2f' % v for v in Sf[::4]), ' '.join('%.2f' % v for v in Sb[::4]), ' '.join('%.0f' % v for v in ts[::4])), flush=True)
    print('== |S(t) − S(−t)| ≤ %.1e: энтропия растёт в обе стороны от момента малой энтропии; стрела — «прочь от начала», а не в законе   %.0f с'
          % (max(abs(a - b) for a, b in zip(Sf, Sb)), time.time() - T0), flush=True)
    print('ряд: t = %s; S+ = %s; S− = %s' % (' '.join('%.1f' % v for v in ts), ' '.join('%.4f' % v for v in Sf), ' '.join('%.4f' % v for v in Sb)), flush=True)
    psi1 = psi0 * np.exp(1j * 1.0 * X); psi1 /= np.linalg.norm(psi1); _, Sf1 = run(psi1, n); _, Sb1 = run(psi1, n, back=True)
    print('   то же с импульсом (k = 1 вдоль x, начальное состояние не симметрично по t): S(+t) %s; S(−t) %s — растёт в обе стороны и тут' % (' '.join('%.2f' % v for v in Sf1[::4]), ' '.join('%.2f' % v for v in Sb1[::4])), flush=True)
    if os.environ.get('VOLSAVE'):
        fr = []; psi = psi0.copy()
        for k in range(9): fr.append(np.abs(psi) ** 2); psi, _ = run(psi, n // 8)
        np.savez_compressed(os.environ['VOLSAVE'], frames=np.array(fr, dtype=np.float32), Sf=np.array(Sf), Sb=np.array(Sb), ts=np.array(ts), S0=S0, Smax=Smax)
