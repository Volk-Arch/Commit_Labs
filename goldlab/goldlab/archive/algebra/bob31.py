"""Пункт 14: «Боб из динамики двух атомов» — запутанность спинов, созданная настоящим взаимодействием двух готовых атомов при пролёте (журнал `track31-doc` §67).
Два готовых атома водорода (предмет движка) пролетают друг мимо друга по прямой R(t) = √(b² + v²t²). Пока электронные облака перекрываются, обменное взаимодействие расщепляет
синглет и триплет: J(R) = E_триплет − E_синглет (Гайтлер — Лондон на той же решётке, §52; интегралы — теми же правилами). Спины: H = J(R(t)) S₁·S₂, начало |↑↓⟩ (Алиса и Боб — каждый
со своим атомом), набег φ = ∫J dt ⇒ состояние cos(φ/2)|↑↓⟩ − i sin(φ/2)|↓↑⟩, согласованность C = |sin φ|, наибольшее CHSH для чистого состояния 2√(1 + C²) (Горóдецкие).
Атомы разлетаются — Алиса и Боб меряют спины своих атомов: нарушение Белла — из динамики, а не вписанного состояния. Руками: прямые траектории (без отклонения и химической связи),
скорость. Эталон тем же методом — непрерывный Гайтлер — Лондон (Сугиура)."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab import engine31 as E
from engine_h2_31 import hl_continuum

if __name__ == '__main__':
    N, m, kap = 80, 1.0, 0.25; a0 = 1 / (m * kap); Ha = m * kap ** 2
    U, obj = E.load('Hlev', N, m, kap); a = U[..., 0].copy(); a /= np.linalg.norm(a); a *= np.sign(a.sum()); E1 = obj['E'][0]
    W = E.World(N, m, kap); G = W.G; Gq = np.fft.fftn(G).real; conv = lambda r: np.fft.ifftn(np.fft.fftn(r) * Gq).real
    VA = W.V_nucleus(); phiA2 = conv(a * a); Rs = list(range(4, 33, 2)); Jl = []
    for R in Rs:
        b = np.roll(a, R, axis=0); VB = W.V_nucleus((R, 0, 0))
        S = float((a * b).sum()); C = float((a * VB * a).sum()); X = float((a * VA * b).sum()); J = kap * float((phiA2 * b * b).sum()); ab = a * b; K = kap * float((conv(ab) * ab).sum())
        D = 2 * E1 + 2 * C + J; Ex = 2 * S * (E1 * S + X) + K                              # ядра одинаковы в обоих — сокращаются
        Es = (D + Ex) / (1 + S * S); Et = (D - Ex) / (1 - S * S); Jl.append(Et - Es)
    Jl = np.array(Jl); Jc = np.array([hl_continuum(R / a0)[1] - hl_continuum(R / a0)[0] for R in Rs]) * Ha
    print('обмен J(R) = E_т − E_с (решётка / непрерывный ГЛ, Ha): %s' % '; '.join('%.1f a₀: %.2e / %.2e' % (R / a0, j / Ha, jc / Ha) for R, j, jc in zip(Rs[::3], Jl[::3], Jc[::3])), flush=True)
    lnJ = np.log(np.abs(Jl)); fit = np.polyfit(np.array(Rs, float), lnJ, 1)
    Jof = lambda R: np.exp(np.interp(R, Rs, lnJ, left=lnJ[0], right=np.nan)) if R <= Rs[-1] else math.exp(fit[1] + fit[0] * R)
    for v_au in (0.001, 0.01):
        v = v_au * kap                                                                     # атомная единица скорости v₀ = κ (ħ = m = 1)
        rows = []
        for b_a0 in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0):
            bb = b_a0 * a0; ts = np.linspace(-60 * a0 / v, 60 * a0 / v, 20001); Rt = np.sqrt(bb ** 2 + (v * ts) ** 2)
            Jt = np.array([Jof(r) for r in Rt]); phi = np.trapezoid(Jt, ts); Cc = abs(math.sin(phi)); chsh = 2 * math.sqrt(1 + Cc ** 2)
            rows.append('b = %.0f a₀: φ = %.3g, C = %.3f, CHSH = %.3f' % (b_a0, phi, Cc, chsh))
        print('скорость %.3f а.е. (%.0f км/с): %s' % (v_au, v_au * 2187.7, '; '.join(rows)), flush=True)
    # прицельный параметр, дающий полную запутанность (φ = π/2) при v = 0.001
    v = 0.001 * kap
    def phi_of(b_a0):
        bb = b_a0 * a0; ts = np.linspace(-60 * a0 / v, 60 * a0 / v, 20001); Rt = np.sqrt(bb ** 2 + (v * ts) ** 2); return np.trapezoid(np.array([Jof(r) for r in Rt]), ts)
    lo, hi = 3.0, 12.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if phi_of(mid) > math.pi / 2: lo = mid
        else: hi = mid
    print('полная запутанность (φ = π/2, CHSH = 2√2 = 2.828) при v = 0.001 а.е. — прицельный параметр b = %.2f a₀ (дальше — частичная, ближе — перекручивание)' % lo, flush=True)
