"""Н1-ответ: что держит нули чистой тройки — антиунитарная «частица ↔ дырка» C = U·K (K — комплексное сопряжение, U Γ_a* U⁻¹ = Γ_a, тогда U Γ₇* U⁻¹ = −Γ₇): C H C⁻¹ = −H для
оператора Вильсона, массы стенки, спаривания и любого «вещественная функция × Γ₇» (наклон); ломается скаляром y·1, полем Γ_c (Хосотани), iΓ_cΓ₇ — ровно теми, что дают массу (журнал `track31-doc` §169)."""
import os, sys, numpy as np, scipy.sparse as sp, scipy.linalg as la
D=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); os.chdir(D)
src = open('sec6_31.py').read().split('# нуль тройки')[0]
if os.environ.get('B'):
    exec(open('flux6_31.py').read().split('BFL = ')[0]); BFL = [float(x) for x in os.environ['B'].split(',')]
    src = src.replace('H0, G7, d = dirac(c, I, w, 1.0)', 'H0, G7, d = dirac_flux(c, I, w, 1.0, BFL)')
src = src.split("H = (H0 - 11.72")[0]
exec(src)
Gm=[np.array(g,complex) for g in G]; g7=G7[:d,:d].toarray()
# U: U Γ_a* = Γ_a U для всех a — нуль-пространство линейной системы
Us = {}
for sg in (+1, -1):
    ns = la.null_space(np.vstack([np.kron(Gm[a].conj().T, np.eye(d)) - sg * np.kron(np.eye(d), Gm[a]) for a in range(6)]))
    print('знак %+d: размер решения %d' % (sg, ns.shape[1]))
    if ns.shape[1]:
        U = ns[:, 0].reshape(d, d, order='F'); U = U / np.sqrt(np.abs(U @ U.conj().T)[0, 0])
        print('   невязка U Γ* − (%+d)Γ U: %.1e; унитарность %.1e; U Γ₇* U⁻¹ = (%s)Γ₇' % (sg, max(np.abs(U @ Gm[a].conj() - sg * Gm[a] @ U).max() for a in range(6)), np.abs(U @ U.conj().T - np.eye(d)).max(),
              '+' if np.allclose(U @ g7.conj() @ np.linalg.inv(U), g7) else ('−' if np.allclose(U @ g7.conj() @ np.linalg.inv(U), -g7) else '?')))
        Us[sg] = U
def test(nm, Hx):
    out = []
    for sg, U in Us.items():
        UU = sp.kron(sp.identity(n), sp.csr_matrix(U)).tocsr(); Ui = sp.kron(sp.identity(n), sp.csr_matrix(np.linalg.inv(U))).tocsr(); X = UU @ Hx.conj() @ Ui
        out.append('U(%+d): ‖UH*U⁻¹ + H‖ %.1e, ‖UH*U⁻¹ − H‖ %.1e' % (sg, abs(X + Hx).max() / abs(Hx).max(), abs(X - Hx).max() / abs(Hx).max()))
    print('%-30s %s' % (nm, ' | '.join(out)))
test('H₀ (Вильсон + наивный)', H0.tocsr())
test('H₀ − M·Γ₇', (H0 - 11.5 * G7).tocsr())
test('+ спаривание ε·V (×Γ₇)', (H0 - 11.5 * G7 - 0.05 * Vp).tocsr())
Yy = c[I]
test('+ наклон y₀·Γ₇', (H0 - 11.5*G7 + 0.1*(sp.kron(sp.diags(Yy[:,0]), sp.identity(d)) @ G7)).tocsr())
test('+ скаляр y₀·1', (H0 - 11.5*G7 + 0.1*sp.kron(sp.diags(Yy[:,0]), sp.identity(d))).tocsr())
test('+ поле Γ₀ (Хосотани)', (H0 - 11.5*G7 + 0.1*sp.kron(sp.identity(n), sp.csr_matrix(Gm[0]))).tocsr())
test('+ iΓ₀Γ₇', (H0 - 11.5*G7 + 0.1*sp.kron(sp.identity(n), sp.csr_matrix(1j*Gm[0]@g7))).tocsr())
