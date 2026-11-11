"""§379: смешивание нейтрино (PMNS) той же сборкой, что CKM в §378 — без новых чисел; решающий тест.
Заряженные лептоны — как низ (те же копии 0, 1, 2): левый поворот U_e = R₂₃(a)·R₁₂(b), a = √(C₁/C₀) = 0.183, b = √(C₂/C₁) = 0.141.
Дираковская масса нейтрино = верх (П6 автомата): левый поворот — зеркальный, как у верха в §378: U_D = R₂₃(b)·R₁₂(a, фаза 90°); массы — t, c, u, переведённые бегом на M_R (как `rules_31`).
Майорановская лестница ν^c: M_k = M_R·τ⁻²⁰ᵏ (П6), самая тяжёлая — у третьего поколения. Лёгкие: m_ν = m_D·M⁻¹·m_Dᵀ (качели), ×0.752 бег оператора Вайнберга.
Правый поворот дираковской массы не задан автоматом: три прочтения — (Л) правого нет: m_D = U_D·diag; (С) симметричная: m_D = U_D·diag·U_Dᵀ; (Э) эрмитова: m_D = U_D·diag·U_D†.
Опыт (NuFIT 5.x, нормальная иерархия): θ₁₂ ≈ 33.4°, θ₂₃ ≈ 49°, θ₁₃ ≈ 8.6°; Δm²₂₁/Δm²₃₁ ≈ 0.0295; m₃ ≈ 0.050 эВ."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules_31 as R
from masses11_31 import C
from mirrormix_31 import rot
tau = R.tau; u, d, e, d10 = R.model()
lread = R.lgMG - 20 * np.log10(tau); MR = 2 * R.MG * tau ** -20; lMR = np.log10(MR)
mDk = u * (R.Yx(lMR)[[2, 1, 0]] / R.Yx(lread)[[2, 1, 0]])                     # k = 0, 1, 2: t, c, u
mD = mDk[::-1]                                                                 # индексы 0, 1, 2 = поколения 1, 2, 3
Mg = (MR * tau ** (-20 * np.arange(3)))[::-1]                                   # поколение 3 — самая тяжёлая ν^c
a, b = np.sqrt(C[1] / C[0]), np.sqrt(C[2] / C[1])
Ue = rot(1, 2, a) @ rot(0, 1, b); UD = rot(1, 2, b, 0.0) @ rot(0, 1, a, np.pi / 2)
def light(mDm):
    m = mDm @ np.diag(1 / Mg) @ mDm.T * 1e9 * 0.752                            # эВ
    w, U = np.linalg.eigh(m @ m.conj().T); o = np.argsort(w); return np.sqrt(np.abs(w[o])), U[:, o]
def angles(P):
    s13 = abs(P[0, 2]); c13 = np.sqrt(1 - s13 ** 2); return np.degrees(np.arcsin(abs(P[0, 1]) / c13)), np.degrees(np.arcsin(abs(P[1, 2]) / c13)), np.degrees(np.arcsin(s13))
if __name__ == '__main__':
    print('дираковские (на M_R), ГэВ: %s; майорановские M_k: %s ГэВ; a = %.4f, b = %.4f' % (', '.join('%.3g' % x for x in mD), ', '.join('%.2e' % x for x in Mg), a, b))
    for nm, mDm in (('Л: правого поворота нет', UD @ np.diag(mD)), ('С: симметричная', UD @ np.diag(mD) @ UD.T), ('Э: эрмитова', UD @ np.diag(mD) @ UD.conj().T),
                    ('контроль: без поворотов (как автомат)', np.diag(mD).astype(complex))):
        m, U = light(mDm); P = Ue.conj().T @ U; t12, t23, t13 = angles(P)
        print('   %-40s θ₁₂ %5.1f°  θ₂₃ %5.1f°  θ₁₃ %5.2f° | m = %s эВ, Δm²₂₁/Δm²₃₁ = %.4f' % (nm, t12, t23, t13, ', '.join('%.2e' % x for x in m), (m[1] ** 2 - m[0] ** 2) / (m[2] ** 2 - m[0] ** 2)))
    print('   опыт: θ₁₂ 33.4°, θ₂₃ 49°, θ₁₃ 8.6°; m₃ ≈ 0.050 эВ, отношение 0.0295')
    print('перекрёстные переходы и в лестнице вакуума (правило §376: M_k,k+1 = √(M_k·M_k+1)·e^{iφ}); фаза φ не задана — перебор 0…180° шагом 5°, дирак Л:')
    rows = []
    for ph in np.radians(np.arange(0, 181, 5)):
        Mm = np.diag(Mg).astype(complex)
        for i in (0, 1): Mm[i, i + 1] = Mm[i + 1, i] = np.sqrt(Mg[i] * Mg[i + 1]) * np.exp(1j * ph)
        mm = UD @ np.diag(mD); m_ = mm @ np.linalg.inv(Mm) @ mm.T * 1e9 * 0.752; w, U = np.linalg.eigh(m_ @ m_.conj().T); o = np.argsort(w); mv = np.sqrt(np.abs(w[o])); U = U[:, o]
        t = angles(Ue.conj().T @ U); r = (mv[1] ** 2 - mv[0] ** 2) / (mv[2] ** 2 - mv[0] ** 2)
        rows.append((abs(np.log(t[0] / 33.4)) + abs(np.log(t[1] / 49)) + abs(np.log(t[2] / 8.6)) + abs(np.log(r / 0.0295)), np.degrees(ph), t, r, mv[2]))
    for sc_, ph, t, r, m3 in sorted(rows)[:1] + [x for x in rows if x[1] in (0.0, 90.0)]:
        print('   φ = %3.0f°: θ₁₂ %5.1f°  θ₂₃ %5.1f°  θ₁₃ %5.2f°  отношение %.4f  m₃ %.3f эВ' % (ph, *t, r, m3))
    print('   при любой фазе, где отношение Δm² верно (≈ 0.03), θ₂₃ ≤ %.0f° (опыт 49°)' % max(x[2][1] for x in rows if 0.02 < x[3] < 0.04))
    print('смешивание нейтрино: готово')
