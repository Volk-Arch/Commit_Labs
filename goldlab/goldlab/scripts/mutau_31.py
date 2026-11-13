"""§381: откуда симметрия μ ↔ τ в вакууме нейтрино — из перекрытий семейств кристалла (без входа).
Вакуум ν^c = 00000 не знает метки поколения (§380) ⇒ один вектор — демократический. Остальное он может «видеть» только через сами семейства — их перекрытия G (матрица Грама, `instruments.thin_families`, §337):
семейства нормированы (G₂₂ = G₃₃ = 1 точно), семейства поколений 2 и 3 (миры 245 и 5917) перекрываются на 40 %, а с семейством поколения 1 (мир 13) — почти нет (0.067 и 0.040).
Значит, G почти симметрична по перестановке 2 ↔ 3 — это и есть μ ↔ τ; нарушение — разность G₁₂ − G₁₃. Причина в строении миров: у миров 5917 и 245 есть нити и море
(нитей на метку 1.36 и 1.25), мир 13 — почти точка (0.46).
Счёт: (1) мера симметрии G; (2) собственные векторы G против μ ↔ τ-векторов; (3) PMNS = (лептонная CKM §378)·U_вакуум, где U_вакуум — демократический столбец + собственный вектор G,
ортогонализованный к нему, + третий; перебор: 3 собственных вектора × 6 назначений столбцов массам × с CKM и без = 36; попадание — три угла в 15 %."""
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments import thin_families as FM
from tbmvac_31 import angles, Ue, UD, jarlskog
EXP = (33.4, 49.0, 8.6)
P = np.eye(3)[::-1]; Gg = P @ FM.G @ P                                          # индексы 0, 1, 2 = поколения 1, 2, 3
if __name__ == '__main__':
    print('перекрытия семейств в поколениях: G₁₂ %.4f, G₁₃ %.4f, G₂₃ %.4f; G₂₂ = G₃₃ = %.4f' % (Gg[0, 1], Gg[0, 2], Gg[1, 2], Gg[1, 1]))
    sw = np.eye(3)[[0, 2, 1]]; print('нарушение μ ↔ τ: |G − S·G·S| / |G − 1| = %.3f (0 — точная симметрия)' % (np.linalg.norm(Gg - sw @ Gg @ sw) / np.linalg.norm(Gg - np.eye(3))))
    w, U = np.linalg.eigh(Gg)
    for i in range(3):
        u = U[:, i]; anti = np.array([0, 1, -1]) / np.sqrt(2); sym = np.array([0, 1, 1]) / np.sqrt(2); e1 = np.array([1, 0, 0])
        print('   собственный вектор λ = %.3f: %s — угол до ближайшего μ ↔ τ-вектора %.1f°' % (w[i], ' '.join('%+.3f' % x for x in u), min(np.degrees(np.arccos(min(1, abs(u @ v)))) for v in (anti, sym, e1))))
    dem = np.ones(3) / np.sqrt(3); VL = Ue(0, 0).conj().T @ UD; rows = []
    for i in range(3):
        x = U[:, i] - (U[:, i] @ dem) * dem; x /= np.linalg.norm(x); y = np.cross(dem, x); cols = {'G%d' % i: x, 'демокр.': dem, 'третий': y}
        for perm in itertools.permutations(cols):
            for nm, Lm in (('с CKM', VL), ('без', np.eye(3))):
                Pm = Lm @ np.stack([cols[k] for k in perm], 1)
                with np.errstate(invalid='ignore'): t = angles(Pm)
                ok = not np.any(np.isnan(t)) and all(abs(a_ / b_ - 1) < .15 for a_, b_ in zip(t, EXP)); rows.append((i, w[i], perm, nm, t, ok, abs(jarlskog(Pm))))
    hits = [r for r in rows if r[5]]
    print('PMNS = (лептонная CKM)·U_вакуум: вариантов %d, три угла в 15 %% — %d' % (len(rows), len(hits)))
    for i, lam, perm, nm, t, ok, J in hits: print('   G-вектор λ = %.3f, ν₁, ν₂, ν₃ = %s, %s: θ₁₂ %.1f°  θ₂₃ %.1f°  θ₁₃ %.2f°  |J| %.4f' % (lam, ', '.join(perm), nm, *t, J))
    near = [r for r in rows if r[3] == 'с CKM' and r[2][1] == 'демокр.' and not np.any(np.isnan(r[4])) and abs(r[4][1] / 49 - 1) < .15]
    print('с CKM, ν₂ — демократический, θ₂₃ в 15 %% — %d из 6:' % len(near))
    for i, lam, perm, nm, t, ok, J in near: print('   G-вектор λ = %.3f, ν₁, ν₂, ν₃ = %s: θ₁₂ %.1f°  θ₂₃ %.1f°  θ₁₃ %.2f°' % (lam, ', '.join(perm), *t))
    print('опыт: θ₁₂ 33.4°, θ₂₃ 49°, θ₁₃ 8.6°')
    print('μ ↔ τ из перекрытий семейств: готово')
