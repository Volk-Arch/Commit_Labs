"""Единая многоуровневая система кристаллического резонанса (`CrystalFactorEngine`).

Объединяет в один конвейер сильные стороны всех 3 механизмов на кристалле Z[τ]:
  Слой 1 — Обобщённый световой конус t² − x² ≡ 0 mod (k·N);
  Слой 2 — Золотой буст G^M (Z[τ], p ± 1) + Проективные кривые окна (ECM, O(1) RAM);
  Слой 3 — Многополиномиальное решето с множителем Кнута–Шрёппеля (MPQS + Numba JIT + 1-LP + GF(2)).
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from numba import njit
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False

    def njit(*args, **kwargs):
        def deco(fn):
            return fn
        return deco


def _sieve_primes(limit: int) -> List[int]:
    s = bytearray(b"\x01") * (limit + 1)
    s[0:2] = b"\x00\x00"
    for p in range(2, int(limit ** 0.5) + 1):
        if s[p]:
            s[p * p : limit + 1 : p] = b"\x00" * ((limit - p * p) // p + 1)
    return [i for i, v in enumerate(s) if v]


_PRIMES_CACHE = _sieve_primes(550_000)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _sqrt_mod_prime(a: int, p: int) -> Optional[int]:
    a %= p
    if p == 2:
        return a
    if a == 0:
        return 0
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        t2, i = t, 0
        while t2 != 1:
            t2 = (t2 * t2) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, (b * b) % p, (t * b * b) % p, (r * b) % p
    return r


@njit(cache=True)
def _numba_sieve_poly(
    fb_p: np.ndarray,
    fb_log: np.ndarray,
    r1_arr: np.ndarray,
    r2_arr: np.ndarray,
    M: int,
    thresh: int,
) -> np.ndarray:
    size = 2 * M + 1
    acc = np.zeros(size, dtype=np.int16)
    for i in range(len(fb_p)):
        p = fb_p[i]
        lp = fb_log[i]
        idx1 = r1_arr[i]
        if idx1 >= 0:
            while idx1 < size:
                acc[idx1] += lp
                idx1 += p
        idx2 = r2_arr[i]
        if idx2 >= 0:
            while idx2 < size:
                acc[idx2] += lp
                idx2 += p
    cnt = 0
    for j in range(size):
        if acc[j] >= thresh:
            cnt += 1
    out = np.empty(cnt, dtype=np.int32)
    pos = 0
    for j in range(size):
        if acc[j] >= thresh:
            out[pos] = j - M
            pos += 1
    return out


# ==============================================================================
# СЛОЙ 1: Обобщённый световой конус t² − x² ≡ 0 mod (k·N)
# ==============================================================================
def _stage1_lightcone(N: int, steps_per_k: int = 800) -> Tuple[Optional[int], str]:
    for k in (1, 3, 5, 7, 2, 6, 10, 15):
        kN = k * N
        t0 = math.isqrt(kN)
        if t0 * t0 < kN:
            t0 += 1
        for s in range(steps_per_k):
            t = t0 + s
            x2 = t * t - kN
            x = math.isqrt(x2)
            if x * x == x2:
                g = math.gcd(t - x, N)
                if 1 < g < N:
                    return g, f"Слой 1 (Световой конус k={k}, шаг={s})"
    return None, ""


# ==============================================================================
# СЛОЙ 2: Золотой буст G^M (Z[τ]) + Проективные кривые окна (ECM)
# ==============================================================================
def _stage2_boost_and_ecm(N: int, B_boost: int = 4000, B1_ecm: int = 4000, ecm_curves: int = 12) -> Tuple[Optional[int], str]:
    def mm(A, B_):
        return (
            (A[0] * B_[0] + A[1] * B_[2]) % N, (A[0] * B_[1] + A[1] * B_[3]) % N,
            (A[2] * B_[0] + A[3] * B_[2]) % N, (A[2] * B_[1] + A[3] * B_[3]) % N,
        )

    def mpow(M, e):
        res, base = (1, 0, 0, 1), M
        while e:
            if e & 1:
                res = mm(res, base)
            base = mm(base, base)
            e >>= 1
        return res

    for P in (1, 3, 5):
        M = (P, 1, 1, 0)
        for p in _PRIMES_CACHE:
            if p > B_boost:
                break
            e = p
            while e * p <= B_boost:
                e *= p
            M = mpow(M, e)
        g = math.gcd(M[1], N)
        if 1 < g < N:
            return g, f"Слой 2A (Золотой буст G^M, P={P}, O(1) RAM)"

    def xdbl(X, Z, a24):
        u, v = (X + Z) % N, (X - Z) % N
        u2, v2 = (u * u) % N, (v * v) % N
        diff = (u2 - v2) % N
        return (u2 * v2) % N, (diff * (v2 + a24 * diff)) % N

    def xadd(X1, Z1, X2, Z2, Xd, Zd):
        u = ((X1 - Z1) * (X2 + Z2)) % N
        v = ((X1 + Z1) * (X2 - Z2)) % N
        s, d = (u + v) % N, (u - v) % N
        return (Zd * s * s) % N, (Xd * d * d) % N

    def ladder(X0, Z0, k, a24):
        X1, Z1 = X0, Z0
        X2, Z2 = xdbl(X0, Z0, a24)
        for bit in bin(k)[3:]:
            if bit == "1":
                X1, Z1 = xadd(X1, Z1, X2, Z2, X0, Z0)
                X2, Z2 = xdbl(X2, Z2, a24)
            else:
                X2, Z2 = xadd(X1, Z1, X2, Z2, X0, Z0)
                X1, Z1 = xdbl(X1, Z1, a24)
        return X1, Z1

    for sig in range(6, 6 + ecm_curves):
        u, v = (sig * sig - 5) % N, (4 * sig) % N
        X, Z = pow(u, 3, N), pow(v, 3, N)
        den = (4 * X * v) % N
        g = math.gcd(den, N)
        if 1 < g < N:
            return g, f"Слой 2B (ECM кривая #{sig})"
        if g == N:
            continue
        a24 = (pow(v - u, 3, N) * (3 * u + v) * pow(den, -1, N)) % N
        for p in _PRIMES_CACHE:
            if p > B1_ecm:
                break
            e = p
            while e * p <= B1_ecm:
                e *= p
            X, Z = ladder(X, Z, e, a24)
        g = math.gcd(Z, N)
        if 1 < g < N:
            return g, f"Слой 2B (ECM кривая #{sig}, B1={B1_ecm})"
    return None, ""


# ==============================================================================
# СЛОЙ 3: Многополиномиальное решето с золотым множителем (MPQS + Numba + 1-LP + GF(2))
# ==============================================================================
def _choose_ks_multiplier(N: int) -> int:
    best_k, best_score = 1, -1e9
    small_p = _PRIMES_CACHE[:45]
    for k in (1, 2, 3, 5, 6, 7, 10, 11, 13, 14, 15, 17, 19, 21, 23, 29, 30, 31, 33, 35, 37, 41, 43):
        kN = k * N
        score = -0.5 * math.log(k)
        m8 = kN & 7
        if m8 == 1:
            score += 2.0 * math.log(2)
        elif m8 == 5:
            score += 1.0 * math.log(2)
        elif m8 in (3, 7):
            score += 0.5 * math.log(2)
        for p in small_p[1:]:
            r = kN % p
            if r == 0:
                score += math.log(p) / p
            elif pow(r, (p - 1) // 2, p) == 1:
                score += 2.0 * math.log(p) / p
        if score > best_score:
            best_score, best_k = score, k
    return best_k


def _gf2_nullspace(masks: List[int]) -> List[List[int]]:
    pivots: Dict[int, Tuple[int, int]] = {}
    deps: List[List[int]] = []
    for idx, mask in enumerate(masks):
        m, comb = mask, 1 << idx
        while m:
            b = m.bit_length() - 1
            if b in pivots:
                pm, pc = pivots[b]
                m ^= pm
                comb ^= pc
            else:
                pivots[b] = (m, comb)
                break
        else:
            rel_idx, c, i = [], comb, 0
            while c:
                if c & 1:
                    rel_idx.append(i)
                c >>= 1
                i += 1
            deps.append(rel_idx)
    return deps


@njit(cache=True)
def _compute_poly_roots(
    fb_p: np.ndarray,
    fb_sqrt: np.ndarray,
    a_mod_p: np.ndarray,
    b_mod_p: np.ndarray,
    M: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Numba-расчёт корней Q(x) ≡ 0 (mod p) для всех p в факторной базе за микросекунды."""
    n = len(fb_p)
    r1 = np.empty(n, dtype=np.int32)
    r2 = np.empty(n, dtype=np.int32)
    for i in range(n):
        p = fb_p[i]
        am = a_mod_p[i]
        if am == 0:
            r1[i] = -1
            r2[i] = -1
            continue
        # Расширенный Евклид для inv(am, p)
        t0, t1 = 0, 1
        rr0, rr1 = p, am
        while rr1 != 0:
            q = rr0 // rr1
            rr0, rr1 = rr1, rr0 - q * rr1
            t0, t1 = t1, t0 - q * t1
        inv_a = t0 + p if t0 < 0 else t0
        sq = fb_sqrt[i]
        bm = b_mod_p[i]
        d1 = (sq - bm) % p
        if d1 < 0:
            d1 += p
        d2 = (-sq - bm) % p
        if d2 < 0:
            d2 += p
        x1 = (d1 * inv_a) % p
        x2 = (d2 * inv_a) % p
        r1[i] = (x1 + M) % p
        r2[i] = (x2 + M) % p if x2 != x1 else -1
    return r1, r2


def _stage3_mpqs(N: int, timeout_s: float = 45.0) -> Tuple[Optional[int], str]:
    t_start = time.perf_counter()
    digits = len(str(N))
    if digits <= 25:
        B, M, slack = 1600, 12_000, 22
    elif digits <= 32:
        B, M, slack = 5200, 26_000, 27
    elif digits <= 38:
        B, M, slack = 13_000, 46_000, 33
    elif digits <= 44:
        B, M, slack = 26_000, 64_000, 38
    elif digits <= 50:
        B, M, slack = 48_000, 82_000, 42
    else:
        B, M, slack = 80_000, 105_000, 46

    k = _choose_ks_multiplier(N)
    kN = k * N
    fb: List[int] = [2]
    fb_sqrt: List[int] = [kN & 1]
    for p in _PRIMES_CACHE[1:]:
        if p > B:
            break
        if kN % p == 0:
            g = math.gcd(p, N)
            if 1 < g < N:
                return g, f"Слой 3 (MPQS прямой делитель p={p})"
            continue
        r = _sqrt_mod_prime(kN, p)
        if r is not None:
            fb.append(p)
            fb_sqrt.append(r)

    n_fb = len(fb)
    start_sieve = 0
    while start_sieve < n_fb and fb[start_sieve] < 11:
        start_sieve += 1

    fb_p_arr = np.array(fb[start_sieve:], dtype=np.int64)
    fb_sq_arr = np.array(fb_sqrt[start_sieve:], dtype=np.int64)
    fb_log_arr = np.array([int(round(math.log2(p) * 10.0)) for p in fb[start_sieve:]], dtype=np.int16)
    LP_MAX = min(B * 70, B * B)

    target_q = math.isqrt(math.isqrt(2 * kN) // max(1, M))
    q = max(B + 2, target_q) | 1
    while q % 4 != 3 or not is_prime(q) or pow(kN % q, (q - 1) // 2, q) != 1:
        q += 2

    est_bits = int(round((math.log2(M) + 0.5 * kN.bit_length() - 1.0) * 10.0))
    thresh = max(10, est_bits - slack * 10)

    rels_x: List[int] = []
    rels_mask: List[int] = []
    rels_facs: List[List[Tuple[int, int]]] = []
    partials: Dict[int, Tuple[int, int, List[Tuple[int, int]]]] = {}
    need_rels = n_fb + 22
    polys_done, full_cnt, lp_merged = 0, 0, 0
    fb_p_i32 = fb_p_arr.astype(np.int32)

    while len(rels_x) < need_rels:
        if time.perf_counter() - t_start > timeout_s:
            return None, (
                f"Слой 3 (MPQS k={k}, B={B}, полин={polys_done}, "
                f"отнош={len(rels_x)}/{need_rels} [full={full_cnt}, 1LP={lp_merged}], таймаут {timeout_s:.0f}s)"
            )
        while True:
            q += 4
            if is_prime(q) and pow(kN % q, (q - 1) // 2, q) == 1:
                break
        a = q * q
        b0 = pow(kN % q, (q + 1) // 4, q)
        inv_2b0 = pow((2 * b0) % q, -1, q)
        h = (((kN - b0 * b0) // q) * inv_2b0) % q
        b = b0 + h * q
        if b > a // 2:
            b = a - b
        c = (b * b - kN) // a
        inv_q_N = pow(q, -1, N)
        polys_done += 1

        a_mod = np.array([a % int(p) for p in fb_p_arr], dtype=np.int64)
        b_mod = np.array([b % int(p) for p in fb_p_arr], dtype=np.int64)
        r1_arr, r2_arr = _compute_poly_roots(fb_p_arr, fb_sq_arr, a_mod, b_mod, M)
        cands = _numba_sieve_poly(fb_p_i32, fb_log_arr, r1_arr, r2_arr, M, thresh)

        for xi in cands:
            x = int(xi)
            val = (a * x + 2 * b) * x + c
            if val == 0:
                continue
            mask = 0
            facs: List[Tuple[int, int]] = []
            rem = val
            if rem < 0:
                mask |= 1
                rem = -rem
            for idx_p, p in enumerate(fb):
                if rem % p == 0:
                    cnt = 0
                    while rem % p == 0:
                        rem //= p
                        cnt += 1
                    facs.append((idx_p, cnt))
                    if cnt & 1:
                        mask |= (1 << (idx_p + 1))
                    if rem == 1:
                        break
            if rem == 1:
                X = (q * x + (b * inv_q_N)) % N
                rels_x.append(X)
                rels_mask.append(mask)
                rels_facs.append(facs)
                full_cnt += 1
            elif rem <= LP_MAX:
                X = (q * x + (b * inv_q_N)) % N
                if rem in partials:
                    X0, m0, f0 = partials[rem]
                    g = math.gcd(rem, N)
                    if 1 < g < N:
                        return g, f"Слой 3 (MPQS LP-делитель p={g})"
                    inv_lp = pow(rem, -1, N)
                    rels_x.append((X * X0 * inv_lp) % N)
                    rels_mask.append(mask ^ m0)
                    rels_facs.append(facs + f0)
                    lp_merged += 1
                else:
                    partials[rem] = (X, mask, facs)

    deps = _gf2_nullspace(rels_mask)
    for dep in deps:
        lhs = 1
        exps = [0] * n_fb
        for r_idx in dep:
            lhs = (lhs * rels_x[r_idx]) % N
            for p_idx, cnt in rels_facs[r_idx]:
                exps[p_idx] += cnt
        rhs = 1
        for p_idx, e in enumerate(exps):
            if e:
                rhs = (rhs * pow(fb[p_idx], e // 2, N)) % N
        for cand in (lhs - rhs, lhs + rhs):
            g = math.gcd(cand % N, N)
            if 1 < g < N:
                return g, (
                    f"Слой 3 (MPQS+Numba+1LP, k={k}, B={B}, полин={polys_done}, "
                    f"отнош={len(rels_x)} [full={full_cnt}, 1LP={lp_merged}])"
                )
    return None, f"Слой 3 (MPQS: {len(deps)} зависимостей GF(2) тривиальны)"


def crystal_factor(N: int, timeout_s: float = 45.0) -> Tuple[Optional[int], str, float]:
    """Единая 3-слойная система кристаллического резонанса (`CrystalFactorEngine`)."""
    t0 = time.perf_counter()
    if N < 4 or is_prime(N):
        return None, "Простое или < 4", time.perf_counter() - t0
    for p in _PRIMES_CACHE[:500]:
        if N % p == 0:
            return p, f"Слой 0 (малый резонанс p={p})", time.perf_counter() - t0

    g, info = _stage1_lightcone(N)
    if g is not None:
        return g, info, time.perf_counter() - t0

    g, info = _stage2_boost_and_ecm(N)
    if g is not None:
        return g, info, time.perf_counter() - t0

    rem_t = max(1.0, timeout_s - (time.perf_counter() - t0))
    if len(str(N)) >= 28 and _HAS_NUMBA:
        from .siqs_parallel import stage3_siqs_parallel
        g, info = stage3_siqs_parallel(N, timeout_s=rem_t)
        return g, info, time.perf_counter() - t0

    g, info = _stage3_mpqs(N, timeout_s=rem_t)
    return g, info, time.perf_counter() - t0
