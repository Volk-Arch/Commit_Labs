"""11б, шаг 1: уравнение щели лёгких кварков в непрерывном радиальном виде — без окна (журнал `track31-doc` §73).
§17: на решётке-окне лёгкий нуклон бежал с окном — киральный масштаб мгновенного линейного ядра ниже ИК-разрешения окна (2π/L). Здесь то же уравнение (то же ядро: мгновенный
конфайнмент Ṽ(q) = −8πσ_g/q⁴, C_Fσ_g = σ — мезонная струна; Дирак α·p + βm; вакуум БКШ с киральным углом φ(p)) решается в непрерывном виде по |p|: углы — аналитически,
p s − m c = −(σ/π)∫k²dk [s(k)c(p)I₀ − s(p)c(k)I₁], I₀ = ∫dx/q⁴, I₁ = ∫x dx/q⁴ (двойной полюс при k = p сокращается, остаток — главное значение: равномерная сетка, узел исключён);
решение — Ньютон по всей сетке. Читаем: φ(p), одетую массу M(p) = p·tg φ, конденсат на цвет −(1/π²)∫p² sin φ dp (в σ^{3/2}); сходимость по шагу и по обрезке.
Эталоны: решётка §17 (sin φ падает с 1 до 0.29 к p = 0.25√σ; конденсат на цвет ≈ −0.002σ^{3/2}); опыт: ⟨q̄q⟩ ≈ −(250 МэВ)³ = −0.18σ^{3/2} (на все цвета, √σ = 440 МэВ),
масса составляющего кварка ≈ 0.75√σ."""
import os, sys, math, time, numpy as np

def kernels(k, mu):
    """углы аналитически с ИК-регулятором μ: Ṽ = −8πσ/(q² + μ²)²; при μ ≫ шага ядро гладкое, двойной полюс сокращается в разности (проверка — предел μ → 0)."""
    P = k[:, None]; K = k[None, :]; a = P * P + K * K + mu * mu; b = 2 * P * K; t = b / a
    I0 = 2 / (a * a - b * b)
    with np.errstate(divide='ignore', invalid='ignore'):
        I1 = np.where(t < 0.05, (4 / 3) * b / a ** 3 + (8 / 5) * b ** 3 / a ** 5 + (12 / 7) * b ** 5 / a ** 7,
                      (np.log((a - b) / (a + b)) + 2 * a * b / (a * a - b * b)) / b ** 2)
    return I0, I1

def solve(m=0.0, dk=0.01, kmax=12.0, sig=1.0, phi0=None, it=60, tol=1e-11, mu=0.1):
    k = (np.arange(int(round(kmax / dk))) + 0.5) * dk; w = dk * k * k; Kc = sig / math.pi
    I0, I1 = kernels(k, mu)
    phi = phi0(k) if phi0 is not None else 0.5 * math.pi * np.exp(-k ** 2 / 0.3) + np.arctan2(m, k) * (m > 0)
    for n in range(it):
        s, c = np.sin(phi), np.cos(phi)
        S0 = I0 @ (w * s); C1 = I1 @ (w * c)
        f = k * s - m * c + Kc * (c * S0 - s * C1)
        J = Kc * (np.outer(c, c) * I0 + np.outer(s, s) * I1) * w[None, :]
        np.fill_diagonal(J, k * c + m * s + Kc * (-s * S0 - c * C1))
        dphi = np.linalg.solve(J, -f); lam = 1.0
        while lam > 1e-3:
            ph2 = phi + lam * dphi; s2, c2 = np.sin(ph2), np.cos(ph2)
            f2 = k * s2 - m * c2 + Kc * (c2 * (I0 @ (w * s2)) - s2 * (I1 @ (w * c2)))
            if np.linalg.norm(f2) < np.linalg.norm(f): break
            lam /= 2
        phi = ph2
        if np.abs(f2).max() < tol: break
    cond = -(1 / math.pi ** 2) * np.sum(k * k * np.sin(phi)) * dk
    return k, phi, cond, np.abs(f2).max(), n + 1

if __name__ == '__main__':
    T0 = time.time(); rows = []
    def branch(dk, kmax, mu):
        k = (np.arange(int(round(kmax / dk))) + 0.5) * dk; ph = np.arctan2(3.0, k)
        for mm in list(np.geomspace(3.0, 0.01, 24)) + [0.0]:
            kk, ph, cond, res, n = solve(mm, dk, kmax, phi0=lambda x, ph=ph: ph, it=40, mu=mu)
        return kk, ph, cond, res, n
    for mu, dk, kmax in ((0.2, 0.02, 10.0), (0.1, 0.01, 10.0), (0.05, 0.005, 8.0), (0.05, 0.0025, 6.0), (0.025, 0.0025, 6.0)):
        k, phi, cond, res, n = branch(dk, kmax, mu)
        s = np.sin(phi); M = k * np.tan(phi); i25 = np.argmin(np.abs(k - 0.25)); nodes = int(np.sum(np.diff(np.sign(s)) != 0))
        rows.append((mu, dk, cond, s[i25], M[np.argmin(np.abs(k - 0.1))]))
        print('μ = %.3f√σ, шаг %.4f, обрезка %.0f (узлов sin φ: %d): невязка %.1e; sin φ(0.25) = %.4f, sin φ(0.5) = %.4f, sin φ(1) = %.4f; M(0.1) = %.4f√σ, M(0.25) = %.4f√σ; конденсат на цвет %.5f σ^{3/2}   %.0f с'
              % (mu, dk, kmax, nodes, res, s[i25], s[np.argmin(np.abs(k - 0.5))], s[np.argmin(np.abs(k - 1))], M[np.argmin(np.abs(k - 0.1))], M[i25], cond, time.time() - T0), flush=True)
    cond = rows[-1][2]; tot = 3 * cond
    print('итог: конденсат на цвет %.5f σ^{3/2} (решётка §17: ≈ −0.002), на три цвета %.4f σ^{3/2} = −(%.0f МэВ)³ при √σ = 440 МэВ; опыт −(250 МэВ)³ = −0.18σ^{3/2} → мгновенное линейное ядро '
          'ломает киральную симметрию в %.0f раз слабее нужного' % (cond, tot, 440 * abs(tot) ** (1 / 3), 0.18 / abs(tot)), flush=True)
