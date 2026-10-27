"""Ступень 3в (журнал `track31-doc` §175): выгодно ли морю, чтобы Хиггс ломал повороты куба (тогда пара поколений может расколоться сама).
Профиль Хиггса с зарядом поворота c = (c₀, c₁, c₂) (R_j φ = i^{c_j} φ, c_j ∈ {0..3}) — по одному числу на орбиту: φ = Σ_o f_o χ_o^c + к. с. Отклик моря (как §174, тот же прибор):
Π_c(o, o′) = Σ_{m,n: λ_m λ_n < 0} 2/(|λ_m| + |λ_n|) ⟨m|χ_o|n⟩·conj⟨m|χ_o′|n⟩; E₂/Σφ² = главное число Π_c — сравнимо между зарядами (c = 0 — симметричные профили §174).
Пары мод — по K низшим |λ| в каждом секторе (сверка с полным счётом §174 при c = 0). Для победителя — юкава ⟨C z_L|φ|z_R⟩ (12 × 12): массы по четвёркам, состав поколений."""
import os, sys, math, time, itertools, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
Gm = [np.array(g, complex) for g in G]
ns_ = la.null_space(np.vstack([np.kron(Gm[a].conj().T, np.eye(d)) - np.kron(np.eye(d), Gm[a]) for a in range(6)]))
U = ns_[:, 0].reshape(d, d, order='F'); U = U / np.sqrt(np.abs(U @ U.conj().T)[0, 0])
K = int(os.environ.get('K', '120'))
orb_of = np.empty(n, int)
for o, orb in enumerate(orbits): orb_of[np.array(orb)] = o
no = len(orbits)
# характеры заряда c на орбитах (обход по поворотам; несовместимость — орбита заряд c не несёт)
def chars(c):
    out = {}
    for o, orb in enumerate(orbits):
        chi = {orb[0]: 1.0 + 0j}; fr = [orb[0]]; ok = True
        while fr and ok:
            x = fr.pop()
            for j in range(3):
                y = int(maps[j][x]); val = chi[x] * (1j) ** c[j]                                       # φ(R ℓ) = i^{c} φ(ℓ) — соглашение; знак c неважен (берём ±c вместе)
                if y in chi:
                    if abs(chi[y] - val) > 1e-9: ok = False; break
                else: chi[y] = val; fr.append(y)
        if ok:
            lab = np.array(sorted(chi)); v = np.array([chi[l] for l in lab]); out[o] = (lab, v / np.linalg.norm(v))
    return out
# секторы: собственные пары и базис на каждой орбите
SE = {}; Vo = {}
for kk, B in Bs.items():
    Bc = B.tocsc(); co = np.array([orb_of[Bc.indices[Bc.indptr[q]] // d] for q in range(B.shape[1])]); Vo[kk] = co
rows_o = [(np.array(orb)[:, None] * d + np.arange(d)[None, :]).ravel() for orb in orbits]
def run_point(rho, Mo):
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6) + float(os.environ.get('DEL', '0')) * np.array([1, -1, 0]) / math.sqrt(2); SE.clear(); Z = []      # DEL — ломка S₂ пары (§178)
    for kk, (h0, gg, _) in blk.items():
        Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, Uq = la.eigh(Hs); sel = np.argsort(np.abs(e))[:2 * K]; SE[kk] = (e[sel], Uq[:, sel])
        _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((Uq * np.sign(e)) @ Uq.conj().T)); z = Wh[sv < 1e-9].conj().T
        if z.shape[1]:
            c7, Rr = la.eigh(z.conj().T @ gg @ z); z = z @ Rr; V = (Bs[kk] @ z).reshape(n, d, -1)
            sj = [j for j in range(3) if kk[j] in (3, 5)]
            for i in range(z.shape[1]): Z.append(dict(kk=kk, j=sj[0] if len(sj) == 1 else -1, side='L' if c7[i] > 0 else 'R', v=V[:, :, i]))
    return Z
# быстрый счёт: каждая упорядоченная пара секторов (s, s′) — один раз; её заряд c = (s′ − s)/2 (mod 4) определён однозначно
def all_Pi(chs):
    full = {kk: (Bs[kk] @ SE[kk][1]).astype(np.complex64) for kk in SE}                                                    # (N, 2K) моды целиком
    P = {c: np.zeros((len(chs[c][0]), len(chs[c][0])), complex) for c in chs}
    t0 = time.time(); keys = list(SE)
    for i1, kk in enumerate(keys):
        e1 = SE[kk][0]; A1 = full[kk]
        for k2 in keys:
            c = tuple(((k2[j] - kk[j]) % 8) // 2 for j in range(3))
            if c not in chs: continue
            os_, ch = chs[c]; e2 = SE[k2][0]; A2 = full[k2]
            opp = (e1[:, None] * e2[None, :]) < 0; sw = np.sqrt(np.where(opp, 2.0 / (np.abs(e1)[:, None] + np.abs(e2)[None, :]), 0.0))
            rows = []; ts = []
            for t, o in enumerate(os_):
                lab, v = ch[o]; ri = (lab[:, None] * d + np.arange(d)[None, :]).ravel()
                Bm = A1[ri].conj().T @ (np.repeat(v, d)[:, None] * A2[ri])
                if np.abs(Bm).max() < 1e-12: continue
                rows.append((sw * Bm).ravel()); ts.append(t)
            if rows:
                Yr = np.array(rows); P[c][np.ix_(ts, ts)] += Yr @ Yr.conj().T
        if i1 % 8 == 7: print('    … секторов %d/64   %.0f с' % (i1 + 1, time.time() - t0), flush=True)
    return {c: 0.5 * (P[c] + P[c].conj().T) for c in P}
all_c = list(itertools.product(range(4), repeat=3))
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0.2:11.466').split(',')]:
    Z = run_point(rho, Mo); L = [x for x in Z if x['side'] == 'L']; R = [x for x in Z if x['side'] == 'R']
    blk.clear(); blkP.clear(); import gc; gc.collect()                                                 # одна точка за прогон — память под моды
    print('\n=== ρ = %.2f, M = %.3f, K = %d: нулей L %d   %.0f с' % (rho, Mo, K, len(L), time.time() - T0), flush=True)
    chs = {}
    for c in all_c:
        ch = chars(c)
        if ch: chs[c] = (sorted(ch), ch)
    Ps = all_Pi(chs); res = []
    for c in chs:
        if tuple((-x) % 4 for x in c) < c: continue                                                 # c и −c — одно и то же (вещественный профиль)
        os_, ch = chs[c]; lam, V = la.eigh(Ps[c]); res.append((lam[-1], c, os_, V[:, -1], ch, lam[-2] if len(lam) > 1 else 0))
    res.sort(key=lambda t: -t[0])
    print('  главные числа отклика по зарядам (c и −c вместе; c = 0 — симметричный):', flush=True)
    print('   ' + '  '.join('%s:%.3f' % (''.join(map(str, r[1])), r[0]) for r in res), flush=True)
    l0 = [r for r in res if r[1] == (0, 0, 0)][0][0]
    print('  c = 000: %.4f; лучший заряженный: %s %.4f (×%.3f)' % (l0, ''.join(map(str, res[0][1] if res[0][1] != (0, 0, 0) else res[1][1])), res[0][0] if res[0][1] != (0, 0, 0) else res[1][0], (res[0][0] if res[0][1] != (0, 0, 0) else res[1][0]) / l0), flush=True)
    # юкавы для трёх лучших заряженных профилей (вещественный φ = χ + к. с.)
    ALLOW = {}                                                                                          # правило отбора по факту: 2c = разность секторов двух правых нулей (кого с кем сцепляет)
    for a_ in R:
        for b_ in R:
            if a_ is b_: continue
            dk = tuple(((b_['kk'][j] - a_['kk'][j]) % 8) // 2 for j in range(3)); c_ = min(dk, tuple((-x) % 4 for x in dk))
            ALLOW.setdefault(c_, set()).add(tuple(sorted(('P' if a_['j'] < 0 else str(a_['j']), 'P' if b_['j'] < 0 else str(b_['j'])))))
    print('  разрешённые заряды и кого сцепляют: %s' % '; '.join('%s: %s' % (''.join(map(str, c_)), ' '.join('%s–%s' % pr for pr in sorted(v))) for c_, v in sorted(ALLOW.items())), flush=True)
    for r in [x for x in res if x[1] != (0, 0, 0)][:2] + [x for x in res if x[1] in ALLOW and any('P' in pr for pr in ALLOW[x[1]])][:6] + [x for x in res if x[1] == (0, 0, 0)]:
        lamc, c, os_, vec, ch = r[:5]; phi = np.zeros(n, complex)
        for t, o in enumerate(os_):
            lab, v = ch[o]; phi[lab] += vec[t] * v
        phi = (phi + phi.conj()).real if c != (0, 0, 0) else phi.real * np.sign(phi.real.sum() or 1)
        phi /= np.linalg.norm(phi) / math.sqrt(n)                                                      # норма как у постоянного φ = 1
        Yb = np.array([[np.sum(phi[:, None] * np.einsum('xy,ly->lx', U, a['v'].conj()).conj() * b['v']) for b in R] for a in L])
        u_, s_, vh = la.svd(Yb); gL = np.array([x['j'] for x in L]); nq = len(L) // 4; gs_ = sorted(set(gL))
        q4 = [s_[4*k:4*k+4] for k in range(nq)]; comp = [[(np.abs(u_[:, 4*k:4*k+4][gL == g]) ** 2).sum() / 4 for g in gs_] for k in range(nq)]
        print('  заряд %s (λ = %.3f): юкавы по четвёркам %s; состав четвёрок по семьям (P = партнёр — последний) %s'
              % (''.join(map(str, c)), lamc, ' | '.join(' '.join('%.3f' % x for x in g_) for g_ in q4), ' | '.join('/'.join('%.2f' % x for x in cc) for cc in comp)), flush=True)
print('ступень 3в: готово   %.0f с' % (time.time() - T0))
