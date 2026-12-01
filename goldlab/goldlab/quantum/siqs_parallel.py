"""12-ядерный SIQS (Self-Initializing Quadratic Sieve) с кодом Грея на Numba JIT.

Главное ускорение:
  - выбираем факторизованное a = q₁·q₂·...·q_s из простых факторной базы -> сразу 2^{s-1} полиномов;
  - переход между полиномами по коду Грея: корни обновляются простым сложением ±Bainv[v] (без инверсий);
  - все 2^{s-1} полиномов просеиваются ПАРАЛЛЕЛЬНО на всех 12 ядрах CPU через `@njit(parallel=True)`.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit, prange

from .crystal_factor import _PRIMES_CACHE, _choose_ks_multiplier, _gf2_nullspace, _sqrt_mod_prime


@njit(cache=True)
def _siqs_gray_roots(
    fb_p: np.ndarray,
    fb_sqrt: np.ndarray,
    a_mod_p: np.ndarray,
    b0_mod_p: np.ndarray,
    b_delta_mod_p: np.ndarray,
    M: int,
    n_polys: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_fb = len(fb_p)
    r1 = np.empty((n_polys, n_fb), dtype=np.int32)
    r2 = np.empty((n_polys, n_fb), dtype=np.int32)
    s_m1 = b_delta_mod_p.shape[0]
    Bainv = np.empty((s_m1, n_fb), dtype=np.int32)

    for i in range(n_fb):
        p = fb_p[i]
        am = a_mod_p[i]
        if am == 0:
            r1[0, i] = -1
            r2[0, i] = -1
            for j in range(s_m1):
                Bainv[j, i] = 0
            continue
        t0, t1 = 0, 1
        rr0, rr1 = p, am
        while rr1 != 0:
            q = rr0 // rr1
            rr0, rr1 = rr1, rr0 - q * rr1
            t0, t1 = t1, t0 - q * t1
        inv_a = t0 + p if t0 < 0 else t0
        sq = fb_sqrt[i]
        bm = b0_mod_p[i]
        d1 = (sq - bm) % p
        if d1 < 0:
            d1 += p
        d2 = (-sq - bm) % p
        if d2 < 0:
            d2 += p
        r1[0, i] = ((d1 * inv_a) % p + M) % p
        x2 = ((d2 * inv_a) % p + M) % p
        r2[0, i] = x2 if x2 != r1[0, i] else -1
        for j in range(s_m1):
            Bainv[j, i] = (2 * b_delta_mod_p[j, i] * inv_a) % p

    for k in range(1, n_polys):
        v = 0
        tmp = k
        while (tmp & 1) == 0:
            tmp >>= 1
            v += 1
        add_sign = ((k >> (v + 1)) & 1) == 0
        for i in range(n_fb):
            p = fb_p[i]
            x1 = r1[k - 1, i]
            if x1 < 0:
                r1[k, i] = -1
                r2[k, i] = -1
                continue
            step = Bainv[v, i]
            if add_sign:
                nx1 = x1 + step
                if nx1 >= p:
                    nx1 -= p
                r1[k, i] = nx1
                x2 = r2[k - 1, i]
                if x2 >= 0:
                    nx2 = x2 + step
                    if nx2 >= p:
                        nx2 -= p
                    r2[k, i] = nx2
                else:
                    r2[k, i] = -1
            else:
                nx1 = x1 - step
                if nx1 < 0:
                    nx1 += p
                r1[k, i] = nx1
                x2 = r2[k - 1, i]
                if x2 >= 0:
                    nx2 = x2 - step
                    if nx2 < 0:
                        nx2 += p
                    r2[k, i] = nx2
                else:
                    r2[k, i] = -1
    return r1, r2


@njit(parallel=True, cache=True)
def _siqs_sieve_parallel(
    fb_p: np.ndarray,
    fb_log: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    M: int,
    thresh: int,
    max_per_poly: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_polys = r1.shape[0]
    n_fb = len(fb_p)
    size = 2 * M + 1
    out_x = np.empty((n_polys, max_per_poly), dtype=np.int32)
    out_cnt = np.zeros(n_polys, dtype=np.int32)

    for k in prange(n_polys):
        acc = np.zeros(size, dtype=np.int16)
        for i in range(n_fb):
            p = fb_p[i]
            lp = fb_log[i]
            idx1 = r1[k, i]
            if idx1 >= 0:
                while idx1 < size:
                    acc[idx1] += lp
                    idx1 += p
            idx2 = r2[k, i]
            if idx2 >= 0:
                while idx2 < size:
                    acc[idx2] += lp
                    idx2 += p
        pos = 0
        for j in range(size):
            if acc[j] >= thresh:
                if pos < max_per_poly:
                    out_x[k, pos] = j - M
                    pos += 1
        out_cnt[k] = pos
    return out_x, out_cnt


def _pick_siqs_a(
    fb: List[int],
    fb_sqrt: List[int],
    target_a: int,
    rng: np.random.Generator,
) -> Tuple[int, List[int], List[int]]:
    lo = 0
    while lo < len(fb) and fb[lo] < 350:
        lo += 1
    hi = len(fb)
    while hi > lo + 16 and fb[hi - 1] > 18_000:
        hi -= 1
    if hi - lo < 10:
        lo = max(1, len(fb) // 3)
        hi = len(fb)

    mid_p = fb[(lo + hi) // 2]
    s = max(4, min(9, int(round(math.log(max(10, target_a)) / math.log(max(3, mid_p))))))
    best_err = 1e100
    best_idx: List[int] = []
    for _ in range(12):
        chosen = [int(x) for x in rng.choice(range(lo, hi), size=s - 1, replace=False)]
        prod = 1
        for idx in chosen:
            prod *= fb[idx]
        need = max(fb[lo], target_a // max(1, prod))
        l2, r2 = lo, hi - 1
        while l2 < r2:
            m2 = (l2 + r2) // 2
            if fb[m2] < need:
                l2 = m2 + 1
            else:
                r2 = m2
        last_idx = l2
        while last_idx in chosen and last_idx + 1 < hi:
            last_idx += 1
        while last_idx in chosen and last_idx - 1 >= lo:
            last_idx -= 1
        cand = sorted(chosen + [last_idx])
        a_val = prod * fb[last_idx]
        err = abs(math.log(max(1, a_val)) - math.log(max(1, target_a)))
        if err < best_err:
            best_err = err
            best_idx = cand
    a_val = 1
    for idx in best_idx:
        a_val *= fb[idx]
    return a_val, best_idx, [fb_sqrt[i] for i in best_idx]


def _siqs_setup_fb(N: int) -> Tuple[int, int, int, int, int, List[int], List[int], Optional[int]]:
    digits = len(str(N))
    if digits <= 28:
        B, M, slack = 3200, 18_000, 24
    elif digits <= 36:
        B, M, slack = 10_000, 36_000, 30
    elif digits <= 44:
        B, M, slack = 26_000, 56_000, 35
    elif digits <= 52:
        B, M, slack = 56_000, 78_000, 40
    elif digits <= 58:
        B, M, slack = 95_000, 100_000, 44
    else:
        B, M, slack = 155_000, 130_000, 47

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
                return k, kN, B, M, slack, fb, fb_sqrt, g
            continue
        r = _sqrt_mod_prime(kN, p)
        if r is not None:
            fb.append(p)
            fb_sqrt.append(r)
    return k, kN, B, M, slack, fb, fb_sqrt, None


def stage3_siqs_parallel(N: int, timeout_s: float = 90.0) -> Tuple[Optional[int], str]:
    """12-ядерный SIQS с кодом Грея + 1-Large-Prime + GF(2)."""
    t_start = time.perf_counter()
    k, kN, B, M, slack, fb, fb_sqrt, direct_g = _siqs_setup_fb(N)
    if direct_g is not None:
        return direct_g, f"Слой 3 (SIQS прямой делитель p={direct_g})"

    n_fb = len(fb)
    start_sieve = 0
    while start_sieve < n_fb and fb[start_sieve] < 13:
        start_sieve += 1

    fb_p_i64 = np.array(fb[start_sieve:], dtype=np.int64)
    fb_p_i32 = fb_p_i64.astype(np.int32)
    fb_sq_i64 = np.array(fb_sqrt[start_sieve:], dtype=np.int64)
    fb_log = np.array([int(round(math.log2(p) * 10.0)) for p in fb[start_sieve:]], dtype=np.int16)

    LP_MAX = min(B * 80, B * B)
    target_a = max(1000, math.isqrt(2 * kN) // max(1, M))
    est_bits = int(round((math.log2(M) + 0.5 * kN.bit_length() - 1.0) * 10.0))
    thresh = max(10, est_bits - slack * 10)

    rels_x: List[int] = []
    rels_mask: List[int] = []
    rels_facs: List[List[Tuple[int, int]]] = []
    partials: Dict[int, Tuple[int, int, List[Tuple[int, int]]]] = {}
    need_rels = n_fb + 24

    rng = np.random.default_rng(2026)
    seen_a = set()
    polys_done, full_cnt, lp_merged = 0, 0, 0

    while len(rels_x) < need_rels:
        if time.perf_counter() - t_start > timeout_s:
            return None, (
                f"SIQS-12T (k={k}, B={B}, полин={polys_done}, "
                f"отнош={len(rels_x)}/{need_rels} [full={full_cnt}, 1LP={lp_merged}], таймаут {timeout_s:.0f}s)"
            )
        a, q_idx, q_sq = _pick_siqs_a(fb, fb_sqrt, target_a, rng)
        if a in seen_a:
            continue
        seen_a.add(a)
        s = len(q_idx)
        n_polys = 1 << (s - 1)

        B_vec: List[int] = []
        for j, idx_q in enumerate(q_idx):
            q = fb[idx_q]
            aq = a // q
            gamma = (q_sq[j] * pow(aq % q, -1, q)) % q
            if gamma > q // 2:
                gamma = q - gamma
            B_vec.append(aq * gamma)

        b_list: List[int] = [sum(B_vec)]
        for kk in range(1, n_polys):
            v = (kk & -kk).bit_length() - 1
            sign = -1 if ((kk >> (v + 1)) & 1) == 0 else 1
            b_list.append(b_list[-1] + 2 * sign * B_vec[v + 1])

        a_mod = np.array([a % int(p) for p in fb_p_i64], dtype=np.int64)
        b0_mod = np.array([b_list[0] % int(p) for p in fb_p_i64], dtype=np.int64)
        b_delta_mod = np.empty((s - 1, len(fb_p_i64)), dtype=np.int64)
        for j in range(s - 1):
            bv = B_vec[j + 1]
            b_delta_mod[j] = [bv % int(p) for p in fb_p_i64]

        r1, r2 = _siqs_gray_roots(fb_p_i64, fb_sq_i64, a_mod, b0_mod, b_delta_mod, M, n_polys)
        out_x, out_cnt = _siqs_sieve_parallel(fb_p_i32, fb_log, r1, r2, M, thresh, 128)
        polys_done += n_polys

        a_facs = [(idx_q, 1) for idx_q in q_idx]
        a_mask = 0
        for idx_q in q_idx:
            a_mask ^= (1 << (idx_q + 1))

        for kk in range(n_polys):
            cnt_k = int(out_cnt[kk])
            if cnt_k == 0:
                continue
            b = b_list[kk]
            c = (b * b - kN) // a
            for pos in range(cnt_k):
                x = int(out_x[kk, pos])
                val = (a * x + 2 * b) * x + c
                if val == 0:
                    continue
                mask = a_mask
                facs: List[Tuple[int, int]] = list(a_facs)
                rem = val
                if rem < 0:
                    mask ^= 1
                    rem = -rem
                for idx_p, p in enumerate(fb):
                    if rem % p == 0:
                        cnt = 0
                        while rem % p == 0:
                            rem //= p
                            cnt += 1
                        facs.append((idx_p, cnt))
                        if cnt & 1:
                            mask ^= (1 << (idx_p + 1))
                        if rem == 1:
                            break
                if rem == 1:
                    X = (a * x + b) % N
                    rels_x.append(X)
                    rels_mask.append(mask)
                    rels_facs.append(facs)
                    full_cnt += 1
                elif rem <= LP_MAX:
                    X = (a * x + b) % N
                    if rem in partials:
                        X0, m0, f0 = partials[rem]
                        g = math.gcd(rem, N)
                        if 1 < g < N:
                            return g, f"Слой 3 (SIQS-12T LP-делитель p={g})"
                        inv_lp = pow(rem, -1, N)
                        rels_x.append((X * X0 * inv_lp) % N)
                        rels_mask.append(mask ^ m0)
                        rels_facs.append(facs + f0)
                        lp_merged += 1
                    else:
                        partials[rem] = (X, mask, facs)
            if len(rels_x) >= need_rels:
                break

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
                    f"Слой 3 (SIQS-12T Gray, k={k}, B={B}, полин={polys_done}, "
                    f"отнош={len(rels_x)} [full={full_cnt}, 1LP={lp_merged}])"
                )
    return None, f"SIQS-12T: {len(deps)} зависимостей GF(2) тривиальны"
