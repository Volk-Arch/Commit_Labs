import os; os.environ['LL']='16'
src=open('h2_order.py').read().split("# атом H той же машиной")[0]
exec(src)
Uf, Uev, F = field([-1.0, 1.0], e2); K, pa, pb, (Eg, Eu) = one_body(Uf)
print('n', n, 'Eg', Eg, 'inc frac', inc.mean(), 'Uev range', Uev.min(), Uev.max())
for on in (0, 1):
    A = np.zeros((n, n), complex); H = np.zeros((n, n), complex); nz = Eg - Uev; Wv = (e2 / rho ** 2) * nz; Fm = np.outer(fa, fa)
    for Zl in layers:
        A[Zl] = K[:, Zl].T @ H; G = Fm[Zl] + (1j * (Wv[Zl, None] * Wv[None, :]) * inc[Zl] * A[Zl] if on else 0)
        if np.any(G): H[Zl] = G @ K
    print(on, 'норма A', np.abs(A).sum(), 'Wv mean', Wv.mean())
    if on == 0: A0 = A.copy()
print('разница', np.abs(A - A0).sum() / np.abs(A0).sum())
