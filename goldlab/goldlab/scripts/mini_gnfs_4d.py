"""4D/10D Алгебраическое Решето Числовых Полей (Мини-GNFS степени d=3) с теневым сжатием E_perp!

Полностью замкнутый честный GNFS:
  1) Полином f(x) степени d=3 с f(m) = N + теневое центрирование и сжатие осей (skewness);
  2) Двусторонний сбор гладких пар (a, b): |a − b·m| (RFB) и |b³ f(a/b)| (AFB) + квадратичные характеры Adleman (QCB);
  3) Линейная алгебра GF(2) сразу по обеим сторонам;
  4) Точное извлечение алгебраического квадратного корня √(∏(a_i − b_i·α)) ∈ Z[α] через поле F_{q³} + подъём Гензеля;
  5) Гомоморфизм α ↦ m (mod N) и реальное расщепление N = gcd(X − Y, N)!
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from numba import njit, prange

from goldlab.quantum.crystal_factor import _PRIMES_CACHE, _gf2_nullspace, is_prime


@njit(parallel=True, cache=True)
def _gnfs_line_sieve_parallel(
    b_start: int,
    n_lines: int,
    a_span: int,
    m_val: np.int64,
    c0: np.float64,
    c1: np.float64,
    c2: np.float64,
    c3: np.float64,
    rfb_p: np.ndarray,
    rfb_lp: np.ndarray,
    afb_p: np.ndarray,
    afb_r: np.ndarray,
    afb_lp: np.ndarray,
    r_slack: int,
    a_slack: int,
    max_per_line: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """12-ядерное параллельное 2-стороннее просеивание с ТОЧНЫМ локальным порогом log2(|norm(a,b)|) в каждой точке!"""
    size = 2 * a_span + 1
    out_a = np.empty((n_lines, max_per_line), dtype=np.int32)
    out_cnt = np.zeros(n_lines, dtype=np.int32)
    n_rfb = len(rfb_p)
    n_afb = len(afb_p)
    for k in prange(n_lines):
        b = b_start + k
        r_acc = np.zeros(size, dtype=np.uint8)
        a_acc = np.zeros(size, dtype=np.uint8)
        bm = np.int64(b) * m_val
        for i in range(n_rfb):
            p = rfb_p[i]
            lp = rfb_lp[i]
            idx = (bm + np.int64(a_span)) % np.int64(p)
            if idx < 0:
                idx += p
            while idx < size:
                r_acc[idx] += lp
                idx += p
        for i in range(n_afb):
            p = afb_p[i]
            r = afb_r[i]
            lp = afb_lp[i]
            idx = (np.int64(b) * np.int64(r) + np.int64(a_span)) % np.int64(p)
            if idx < 0:
                idx += p
            while idx < size:
                a_acc[idx] += lp
                idx += p
        pos = 0
        bf = np.float64(b)
        b2 = bf * bf
        b3 = b2 * bf
        bmf = np.float64(bm)
        for j in range(size):
            af = np.float64(j - a_span)
            vr = abs(af - bmf)
            if vr < 2.0:
                continue
            r_need = int(math.log2(vr)) - r_slack
            if r_need < 0:
                r_need = 0
            if int(r_acc[j]) >= r_need:
                # ИСПРАВЛЕНИЕ: в _poly_homog(coeffs, a, b) = c3*a^3 + c2*a^2*b + c1*a*b^2 + c0*b^3,
                # а в _gnfs_line_sieve_parallel выше мы передавали (c0f, c1f, c2f, c3f), проверяем формулу!
                va = abs(((c3 * af + c2 * bf) * af + c1 * b2) * af + c0 * b3)
                if va < 2.0:
                    continue
                a_need = int(math.log2(va)) - a_slack
                if a_need < 0:
                    a_need = 0
                if int(a_acc[j]) >= a_need:
                    if pos < max_per_line:
                        out_a[k, pos] = j - a_span
                        pos += 1
        out_cnt[k] = pos
    return out_a, out_cnt


def next_prime(n: int) -> int:
    n = n + 1 if (n & 1) == 0 else n
    while not is_prime(n):
        n += 2
    return n


def _poly_eval(coeffs: List[int], x: int) -> int:
    v = 0
    for c in coeffs:
        v = v * x + c
    return v


def _poly_homog(coeffs: List[int], a: int, b: int) -> int:
    """Однородная норма b^d · f(a/b) = Σ c_k a^k b^{d-k} (coeffs = [c_d, ..., c_0])."""
    d = len(coeffs) - 1
    res = 0
    for idx in range(d + 1):
        # coeffs[idx] — коэффициент при x^{d - idx} -> a^{d - idx} * b^{idx}!
        res += coeffs[idx] * (a ** (d - idx)) * (b ** idx)
    return res


def _poly_mul_mod_f(A: List[int], B: List[int], f_monic: List[int], mod_p: Optional[int] = None) -> List[int]:
    d = len(f_monic) - 1
    res = [0] * (2 * d - 1)
    for i, a in enumerate(A):
        if a:
            for j, b in enumerate(B):
                res[i + j] += a * b
    if mod_p is not None:
        res = [x % mod_p for x in res]
    for deg in range(2 * d - 2, d - 1, -1):
        coef = res[deg]
        if coef:
            shift = deg - d
            for k in range(d):
                res[shift + k] -= coef * f_monic[d - k]
                if mod_p is not None:
                    res[shift + k] %= mod_p
        res[deg] = 0
    return [x % mod_p if mod_p is not None else x for x in res[:d]]


def _poly_pow_mod_f(base: List[int], exp: int, f_monic: List[int], mod_p: int) -> List[int]:
    d = len(f_monic) - 1
    res = [1] + [0] * (d - 1)
    cur = [x % mod_p for x in base]
    while exp:
        if exp & 1:
            res = _poly_mul_mod_f(res, cur, f_monic, mod_p)
        cur = _poly_mul_mod_f(cur, cur, f_monic, mod_p)
        exp >>= 1
    return res


def _find_inert_prime(f_monic: List[int], start_p: int = 1009) -> int:
    for p in _PRIMES_CACHE:
        if p < start_p:
            continue
        if not any(_poly_eval(f_monic, r) % p == 0 for r in range(p)):
            return p
    raise RuntimeError("inert prime not found")


def _alg_sqrt_hensel(
    pairs: List[Tuple[int, int]],
    f_monic: List[int],
    m: int,
    N: int,
) -> Optional[int]:
    """Точный алгебраический квадратный корень √(∏(a_i − b_i·α)) ∈ Z[α] через F_{q^d} + подъём Гензеля."""
    d = len(f_monic) - 1
    f_prime = [(d - idx) * f_monic[idx] for idx in range(d)]
    fp_asc = list(reversed(f_prime))
    P = _poly_mul_mod_f(fp_asc, fp_asc, f_monic, None)
    for a, b in pairs:
        lin = [a, -b] + [0] * (d - 2)
        P = _poly_mul_mod_f(P, lin, f_monic, None)

    max_P = max(abs(c) for c in P)
    if max_P == 0:
        return None
    need_bits = (max_P.bit_length() // 2) + 96

    q = _find_inert_prime(f_monic, start_p=1009)
    Q = q ** d
    P_mod = [c % q for c in P]
    one = [1] + [0] * (d - 1)
    if _poly_pow_mod_f(P_mod, (Q - 1) // 2, f_monic, q) != one:
        return None

    if Q % 4 == 3:
        S = _poly_pow_mod_f(P_mod, (Q + 1) // 4, f_monic, q)
    else:
        qq, ss = Q - 1, 0
        while (qq & 1) == 0:
            qq >>= 1
            ss += 1
        z = [1, 1] + [0] * (d - 2)
        while _poly_pow_mod_f(z, (Q - 1) // 2, f_monic, q) == one:
            z[0] = (z[0] + 1) % q
        mm, cc = ss, _poly_pow_mod_f(z, qq, f_monic, q)
        tt = _poly_pow_mod_f(P_mod, qq, f_monic, q)
        rr = _poly_pow_mod_f(P_mod, (qq + 1) // 2, f_monic, q)
        while tt != one:
            t2, i = tt, 0
            while t2 != one:
                t2 = _poly_mul_mod_f(t2, t2, f_monic, q)
                i += 1
            bb = _poly_pow_mod_f(cc, 1 << (mm - i - 1), f_monic, q)
            mm = i
            cc = _poly_mul_mod_f(bb, bb, f_monic, q)
            tt = _poly_mul_mod_f(tt, cc, f_monic, q)
            rr = _poly_mul_mod_f(rr, bb, f_monic, q)
        S = rr

    inv_2S = _poly_pow_mod_f([(2 * c) % q for c in S], Q - 2, f_monic, q)
    mod_cur = q
    while mod_cur.bit_length() < need_bits + 4:
        mod_next = mod_cur * mod_cur
        S2 = _poly_mul_mod_f(S, S, f_monic, mod_next)
        diff = [(S2[i] - P[i]) % mod_next for i in range(d)]
        corr = _poly_mul_mod_f(diff, inv_2S, f_monic, mod_next)
        S = [(S[i] - corr[i]) % mod_next for i in range(d)]
        prod = _poly_mul_mod_f([(2 * c) % mod_next for c in S], inv_2S, f_monic, mod_next)
        two_m = [(2 - prod[0]) % mod_next] + [(-prod[i]) % mod_next for i in range(1, d)]
        inv_2S = _poly_mul_mod_f(inv_2S, two_m, f_monic, mod_next)
        mod_cur = mod_next

    half = mod_cur // 2
    S_int = [c - mod_cur if c > half else c for c in S]
    if _poly_mul_mod_f(S_int, S_int, f_monic, None) != P:
        return None

    val_S, mp = 0, 1
    for c in S_int:
        val_S = (val_S + c * mp) % N
        mp = (mp * m) % N
    fp_m = _poly_eval(f_prime, m) % N
    g = math.gcd(fp_m, N)
    if 1 < g < N:
        return -g
    return (val_S * pow(fp_m, -1, N)) % N


def mini_gnfs_factor(N: int, B_rat: int = 350, B_alg: int = 450, n_qcb: int = 18) -> Tuple[Optional[int], str, float]:
    """Полный 4D/10D мини-GNFS степени d=3 с теневым сжатием (skewness), QCB и точным корнем в Z[α]."""
    t0 = time.perf_counter()
    deg = 3
    lo, hi = 1, 1 << (N.bit_length() // deg + 2)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** deg <= N:
            lo = mid
        else:
            hi = mid - 1
    m = lo
    coeffs = []
    # В базе d=3 выбираем m ≈ N^{1/3} (начиная с dm=0, чтобы c_2=0 и коэффициенты были МАЛЫ, а не dm=-10!)
    for dm in range(0, 400):
        mt = m - dm
        if mt < 2:
            break
        rem, cc = N, []
        for _ in range(deg + 1):
            cc.append(rem % mt)
            rem //= mt
        cc.reverse()
        for idx in range(deg, 0, -1):
            if cc[idx] > mt // 2:
                cc[idx] -= mt
                cc[idx - 1] += 1
        if cc[0] == 1 and _poly_eval(cc, mt) == N:
            m, coeffs = mt, cc
            break
    if not coeffs:
        return None, "Не удалось построить монический полином d=3", time.perf_counter() - t0

    rfb = [p for p in _PRIMES_CACHE if p <= B_rat]
    afb: List[Tuple[int, int]] = []
    for p in _PRIMES_CACHE:
        if p > B_alg:
            break
        for r in range(p):
            if _poly_eval(coeffs, r) % p == 0:
                afb.append((p, r))

    qcb: List[Tuple[int, int]] = []
    f_prime = [3 * coeffs[0], 2 * coeffs[1], coeffs[2]]
    for p in _PRIMES_CACHE:
        if p <= B_alg:
            continue
        for r in range(p):
            if _poly_eval(coeffs, r) % p == 0 and _poly_eval(f_prime, r) % p != 0:
                qcb.append((p, r))
                if len(qcb) >= n_qcb:
                    break
        if len(qcb) >= n_qcb:
            break

    n_rfb, n_afb = len(rfb), len(afb)
    need_rels = 1 + n_rfb + n_afb + len(qcb) + 18
    s_opt = max(1.0, min(12.0, (max(1, abs(coeffs[-1])) / max(1, abs(coeffs[0]))) ** (1.0 / deg)))
    rels_ab: List[Tuple[int, int]] = []
    rels_mask: List[int] = []
    rels_rfacs: List[List[Tuple[int, int]]] = []

    afb_by_p: Dict[int, List[Tuple[int, int]]] = {}
    for idx_a, (p, r) in enumerate(afb):
        afb_by_p.setdefault(p, []).append((r, idx_a))
    afb_primes = sorted(afb_by_p.keys())

    rfb_p_arr = np.array(rfb, dtype=np.int32)
    rfb_lp_arr = np.array([max(1, int(round(math.log2(p)))) for p in rfb], dtype=np.uint8)
    afb_p_arr = np.array([p for p, _ in afb], dtype=np.int32)
    afb_r_arr = np.array([r for _, r in afb], dtype=np.int32)
    afb_lp_arr = np.array([max(1, int(round(math.log2(p)))) for p, _ in afb], dtype=np.uint8)

    b_cur = 1
    batch_b = 48
    # Для 31+ цифр: увеличиваем ширину `a_span` пропорционально N^{1/3}, чтобы оставаться в окне малых b!
    a_span = int(max(12_000, min(140_000, round(10_000 * s_opt))))
    c3f, c2f, c1f, c0f = float(coeffs[0]), float(coeffs[1]), float(coeffs[2]), float(coeffs[3])
    while len(rels_ab) < need_rels and b_cur < 150_000:
        out_a, out_cnt = _gnfs_line_sieve_parallel(
            b_cur, batch_b, a_span, np.int64(m),
            c0f, c1f, c2f, c3f,
            rfb_p_arr, rfb_lp_arr, afb_p_arr, afb_r_arr, afb_lp_arr,
            7, 10, 4096,
        )
        for k_line in range(batch_b):
            b = b_cur + k_line
            bm = b * m
            cnt_k = int(out_cnt[k_line])
            for pos in range(cnt_k):
                a = int(out_a[k_line, pos])
                if a == 0 or math.gcd(abs(a), b) != 1:
                    continue
                vr = a - bm
                if vr == 0:
                    continue
                mask = 1 if vr < 0 else 0
                rem_r = -vr if vr < 0 else vr
                rfacs: List[Tuple[int, int]] = []
                for idx_p, p in enumerate(rfb):
                    if rem_r % p == 0:
                        cnt = 0
                        while rem_r % p == 0:
                            rem_r //= p
                            cnt += 1
                        rfacs.append((idx_p, cnt))
                        if cnt & 1:
                            mask |= (1 << (1 + idx_p))
                        if rem_r == 1:
                            break
                if rem_r != 1:
                    continue

                va = _poly_homog(coeffs, a, b)
                if va == 0:
                    continue
                rem_a, alg_ok = abs(va), True
                for p in afb_primes:
                    if rem_a % p == 0:
                        matched_idx = -1
                        for r_root, idx_a in afb_by_p[p]:
                            if (a - b * r_root) % p == 0:
                                matched_idx = idx_a
                                break
                        if matched_idx < 0:
                            alg_ok = False
                            break
                        cnt = 0
                        while rem_a % p == 0:
                            rem_a //= p
                            cnt += 1
                        if cnt & 1:
                            mask |= (1 << (1 + n_rfb + matched_idx))
                        if rem_a == 1:
                            break
                if not alg_ok or rem_a != 1:
                    continue

                qcb_ok = True
                for idx_q, (qp, qr) in enumerate(qcb):
                    val_q = (a - b * qr) % qp
                    if val_q == 0:
                        qcb_ok = False
                        break
                    if pow(val_q, (qp - 1) // 2, qp) == qp - 1:
                        mask |= (1 << (1 + n_rfb + n_afb + idx_q))
                if not qcb_ok:
                    continue

                rels_ab.append((a, b))
                rels_mask.append(mask)
                rels_rfacs.append(rfacs)
                if len(rels_ab) >= need_rels:
                    break
            if len(rels_ab) >= need_rels:
                break
        b_cur += batch_b
    b = b_cur

    if len(rels_ab) < need_rels:
        return None, f"Собрано {len(rels_ab)}/{need_rels} 2-стор. пар (b={b})", time.perf_counter() - t0

    deps = _gf2_nullspace(rels_mask)
    for dep in deps:
        r_exps = [0] * n_rfb
        pairs_dep: List[Tuple[int, int]] = []
        for r_idx in dep:
            pairs_dep.append(rels_ab[r_idx])
            for p_idx, cnt in rels_rfacs[r_idx]:
                r_exps[p_idx] += cnt
        X = 1
        for p_idx, e in enumerate(r_exps):
            if e:
                X = (X * pow(rfb[p_idx], e // 2, N)) % N

        Y = _alg_sqrt_hensel(pairs_dep, coeffs, m, N)
        if Y is None:
            continue
        if Y < 0:
            return -Y, f"Mini-GNFS d=3 прямой делитель f'(m) ({len(rels_ab)} пар, b≤{b})", time.perf_counter() - t0
        for cand in (X - Y, X + Y):
            g = math.gcd(cand % N, N)
            if 1 < g < N:
                return g, (
                    f"Mini-GNFS d=3 ЗАМКНУТ! (RFB={n_rfb}, AFB={n_afb}, QCB={len(qcb)}, "
                    f"пар={len(rels_ab)}, skew={s_opt:.1f}, b≤{b})"
                ), time.perf_counter() - t0

    return None, f"Mini-GNFS d=3: {len(deps)} зависимостей GF(2) тривиальны", time.perf_counter() - t0


def main() -> int:
    print("=" * 112)
    print("  ЗАМКНУТЫЙ 4D/10D МИНИ-GNFS (d=3, теневое сжатие skewness + QCB + точный корень в Z[α] Гензелем)")
    print("=" * 112)
    pi_s = "3141592653589793238462643383279502884197"
    e_s = "2718281828459045235360287471352662497757"
    # Проверяем лестницу жёстких случайных π × e до 31+ цифр на ЗАМКНУТОМ 4D/10D мини-GNFS d=3!
    # Прогрев Numba
    mini_gnfs_factor(next_prime(314159) * next_prime(271828), B_rat=250, B_alg=400)
    for hd, br, ba in [
        (7, 450, 750),
        (8, 650, 1100),
        (10, 1100, 1900),
        (12, 2000, 3200),
        (14, 3800, 5800),
        (15, 5200, 7800),
    ]:
        p = next_prime(int(pi_s[:hd]))
        q = next_prime(int(e_s[:hd]))
        N = p * q
        g, info, dt = mini_gnfs_factor(N, B_rat=br, B_alg=ba)
        ok = (g is not None and 1 < g < N and N % g == 0)
        mark = "OK  " if ok else "FAIL"
        print(f"  [{mark}] {len(str(N)):2d}-знач. ({N.bit_length():2d} бит) N={N} | {dt:6.2f}s | p={g} | {info}")
    print("=" * 112)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
