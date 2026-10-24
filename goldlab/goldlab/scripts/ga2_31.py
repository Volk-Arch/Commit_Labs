"""А2: второй прибор для G — запутанность полей на решётке счёта (журнал `track31-doc` §92).
Идея (Сахаров, Сасскинд — Углум, Якобсон): энтропия запутанности полей через плоскость растёт как площадь, S = s·A/ā², и тот же ультрафиолетовый коэффициент даёт 1/(4G):
если вся гравитация наведена полями, A/(4ℓ_P²) = Σ s_i·A/ā² ⇒ ā/ℓ_P = 2√(Σ s_i). Счёт точный для свободных полей (гауссовы состояния): плоский разрез, разложение по поперечному
импульсу k⊥ — для каждого k⊥ одномерная цепочка; энтропия половины цепочки (две точки разреза на кольце ⇒ /2), среднее по k⊥ = коэффициент на площадь ā².
Поля: вещественный скаляр (дисперсия соседей 4sin²(k/2) и «точный импульс» k² решётки счёта); фермион Дирака — Вильсон (r = 1, без удвоителей), 4 компоненты.
Состав СМ: 4 скаляра Хиггса, 12 калибровочных полей × 2 поляризации (как пары скаляров; контактный член Кабата не учитывается), 48 вейлевских = 24 дираковских."""
import os, sys, math, time, numpy as np

def S_boson(nu):
    nu = nu[nu > 0.5 + 1e-12]; return float(np.sum((nu + 0.5) * np.log(nu + 0.5) - (nu - 0.5) * np.log(nu - 0.5)))
def S_fermion(lam):
    lam = np.clip(lam, 1e-15, 1 - 1e-15); return float(-np.sum(lam * np.log(lam) + (1 - lam) * np.log(1 - lam)))

def scalar_coeff(N, nk, disp):
    kx = 2 * np.pi * (np.arange(N) + 0.5) / N; A = np.arange(N // 2); D = A[:, None] - A[None, :]; ph = np.cos(kx[None, None, :] * D[..., None])
    ks = 2 * np.pi * (np.arange(nk) + 0.5) / nk; tot = 0.0
    w2x = (4 * np.sin(kx / 2) ** 2) if disp == 'nn' else np.minimum(kx, 2 * np.pi - kx) ** 2
    for ky in ks:
        for kz in ks:
            m2 = (4 * np.sin(ky / 2) ** 2 + 4 * np.sin(kz / 2) ** 2) if disp == 'nn' else (min(ky, 2 * np.pi - ky) ** 2 + min(kz, 2 * np.pi - kz) ** 2)
            w = np.sqrt(w2x + m2); X = (ph / w).sum(-1) / (2 * N); P = (ph * w).sum(-1) / (2 * N)
            ev = np.linalg.eigvals(X @ P).real; tot += S_boson(np.sqrt(np.maximum(ev, 0.25)))
    return tot / nk ** 2 / 2                                            # две точки разреза на кольце

def dirac_coeff(N, nk, r=1.0, M=0.0, slac=False):
    s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]; Z = np.zeros((2, 2))
    al = [np.block([[Z, si], [si, Z]]) for si in s]; be = np.diag([1, 1, -1, -1]).astype(complex)
    kx = 2 * np.pi * (np.arange(N) + 0.5) / N; ks = 2 * np.pi * (np.arange(nk) + 0.5) / nk; half = N // 2; tot = 0.0
    E = np.exp(1j * np.outer(np.arange(half), kx))                        # e^{i k x}
    for ky in ks:
        for kz in ks:
            Pm = np.zeros((N, 4, 4), complex)
            for a, k in enumerate(kx):
                if slac:                                                   # «точный импульс» (как кинетика решётки счёта): без удвоителей и без члена Вильсона
                    f = lambda q: q if q <= math.pi else q - 2 * math.pi; h = al[0] * f(k) + al[1] * f(ky) + al[2] * f(kz) + be * M
                else: h = al[0] * math.sin(k) + al[1] * math.sin(ky) + al[2] * math.sin(kz) + be * (M + r * ((1 - math.cos(k)) + (1 - math.cos(ky)) + (1 - math.cos(kz))))
                w, V = np.linalg.eigh(h); Vm = V[:, w < 0]; Pm[a] = Vm @ Vm.conj().T
            C = np.einsum('ik,kab,jk->iajb', E, Pm, E.conj()) / N; C = C.reshape(half * 4, half * 4)
            tot += S_fermion(np.linalg.eigvalsh((C + C.conj().T) / 2))
    return tot / nk ** 2 / 2

if __name__ == '__main__':
    T0 = time.time(); out = {}
    for N, nk in ((48, 16), (96, 24)):
        sS = scalar_coeff(N, nk, 'nn'); sX = scalar_coeff(N, nk, 'exact'); sD = dirac_coeff(N, nk); sDx = dirac_coeff(N, nk, slac=True)
        out[N] = (sS, sX, sD, sDx)
        print('А2. цепочка N = %d, поперечная сетка %d²: скаляр (соседи) s = %.4f (литература ≈ 0.024), скаляр («точный импульс» решётки счёта) s = %.4f; Дирак — Вильсон s = %.4f '
              '(с тяжёлыми удвоителями), Дирак «точный импульс» (без удвоителей) s = %.4f на ā²   %.0f с' % (N, nk, sS, sX, sD, sDx, time.time() - T0), flush=True)
    sS, sX, sD, sDx = out[96]
    for nm, s_sc, s_d in (('соседи + Вильсон', sS, sD), ('точный импульс — правило решётки счёта', sX, sDx)):
        tot = (4 + 24) * s_sc + 24 * s_d; ratio = 2 * math.sqrt(tot)
        conv = '' if nm.startswith('соседи') else ' — НЕ сходится: у фермиона «точного импульса» скачок на краю зоны даёт дальние корреляции, энтропия растёт с длиной цепочки (%.3f → %.3f), закона площади нет' % (out[48][3], out[96][3])
        print('А2-итог (%s%s). СМ: 4 скаляра Хиггса + 24 поляризации калибровочных полей (как скаляры) + 24 дираковских фермиона: Σs = %.3f на ā² ⇒ если гравитация вся наведена '
              'запутанностью этих полей, ā = 2√Σs · ℓ_P = %.2f ℓ_P (прибор А1, молекулы горизонта: ℓ = 0.71 ℓ_P)' % (nm, conv, tot, ratio), flush=True)
