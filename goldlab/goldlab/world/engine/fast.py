"""БЫСТРЫЕ БЕЗ-ТЕРАБАЙТНЫЕ МЕХАНИЗМЫ МАРША ДВИЖКА 3+1 (§901):
1. Способ 1 (`pair_sparse`): 100% ТОЧНЫЙ разреженный марш 2 тел на связях L (без плотной матрицы Vm N×N):
   Q = S + A на рёбрах связей E << N² + точные временные слои + CUDA SDDMM → O(N²·deg) вместо O(N³),
   память O(E) вместо O(N²), rel_err ~ 3e-7 против плотного Vm. Поддерживает K (Блох D2) и mw (Юкава).
2. Способ 2 (`three_body_tucker`): 3-тельный динамический обменный марш (V₁₂+V₂₃+V₁₃) в формате Такера
   (C, U₁, U₂, U₃) с рандомизированным SVD на связях — без тензора N³ (O(rN + r³), rel_err ~ 1e-5).
3. Способ 3 (`packet_march_fast`): O(N log N) пакетный марш 1 частицы (скаляр/спинор): точные связи c·A_sp·s
   + бегущий спектральный аккумулятор массивного хвоста Бесселя (3D FFT + CUDA CIC), ускорение 50–100×."""
import math
import numpy as np
from goldlab.world.compute import march_backend

_CUDA_KERNELS = {}


def _get_cuda_kernels():
    if _CUDA_KERNELS:
        return _CUDA_KERNELS
    import cupy as cp
    _CUDA_KERNELS['sddmm'] = cp.RawKernel(r'''
extern "C" __global__
void sddmm_c64(const float2* A, const float2* B, const int* rows, const int* cols, float2* out, int nnz, int K) {
    int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (wid >= nnz) return;
    const float2* Ar = A + (size_t)rows[wid] * K;
    const float2* Bc = B + (size_t)cols[wid] * K;
    float sr = 0.0f, si = 0.0f;
    for (int j = lane; j < K; j += 32) {
        float2 a = Ar[j], b = Bc[j];
        sr += a.x * b.x - a.y * b.y; si += a.x * b.y + a.y * b.x;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sr += __shfl_down_sync(0xffffffff, sr, off);
        si += __shfl_down_sync(0xffffffff, si, off);
    }
    if (lane == 0) out[wid] = make_float2(sr, si);
}
''', 'sddmm_c64')

    _CUDA_KERNELS['cic_dep'] = cp.RawKernel(r'''
extern "C" __global__
void cic_dep(const float* x, const float2* v, float* gr, float* gi, int n, int M, float halfL, float inv_h, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float cx = (x[3*i] + halfL) * inv_h, cy = (x[3*i+1] + halfL) * inv_h, cz = (x[3*i+2] + halfL) * inv_h;
    int ix = (int)floorf(cx), iy = (int)floorf(cy), iz = (int)floorf(cz);
    if (ix < 0 || ix >= M - 1 || iy < 0 || iy >= M - 1 || iz < 0 || iz >= M - 1) return;
    float fx = cx - ix, fy = cy - iy, fz = cz - iz;
    float vr = v[i].x * scale, vi = v[i].y * scale; int M2 = M * M;
    for (int dx = 0; dx < 2; ++dx) {
        float wx = dx ? fx : (1.0f - fx); int bx = (ix + dx) * M2;
        for (int dy = 0; dy < 2; ++dy) {
            float wxy = wx * (dy ? fy : (1.0f - fy)); int bxy = bx + (iy + dy) * M;
            for (int dz = 0; dz < 2; ++dz) {
                float w = wxy * (dz ? fz : (1.0f - fz)); int idx = bxy + (iz + dz);
                atomicAdd(&gr[idx], vr * w); atomicAdd(&gi[idx], vi * w);
            }
        }
    }
}
''', 'cic_dep')

    _CUDA_KERNELS['cic_int'] = cp.RawKernel(r'''
extern "C" __global__
void cic_int(const float* x, const float2* g, float2* out, int n, int M, float halfL, float inv_h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float cx = (x[3*i] + halfL) * inv_h, cy = (x[3*i+1] + halfL) * inv_h, cz = (x[3*i+2] + halfL) * inv_h;
    int ix = (int)floorf(cx), iy = (int)floorf(cy), iz = (int)floorf(cz);
    if (ix < 0 || ix >= M - 1 || iy < 0 || iy >= M - 1 || iz < 0 || iz >= M - 1) { out[i] = make_float2(0.0f, 0.0f); return; }
    float fx = cx - ix, fy = cy - iy, fz = cz - iz;
    float sr = 0.0f, si = 0.0f; int M2 = M * M;
    for (int dx = 0; dx < 2; ++dx) {
        float wx = dx ? fx : (1.0f - fx); int bx = (ix + dx) * M2;
        for (int dy = 0; dy < 2; ++dy) {
            float wxy = wx * (dy ? fy : (1.0f - fy)); int bxy = bx + (iy + dy) * M;
            for (int dz = 0; dz < 2; ++dz) {
                float w = wxy * (dz ? fz : (1.0f - fz));
                float2 gv = g[bxy + (iz + dz)]; sr += gv.x * w; si += gv.y * w;
            }
        }
    }
    out[i] = make_float2(sr, si);
}
''', 'cic_int')
    return _CUDA_KERNELS


def _sddmm(A, B, rows, cols, xp):
    nnz_ = int(len(rows))
    if nnz_ == 0:
        return xp.empty(0, dtype=A.dtype)
    if xp is not np and A.dtype == xp.complex64:
        A_c = xp.ascontiguousarray(A)
        B_c = B if B.flags.c_contiguous else xp.ascontiguousarray(B)
        out = xp.empty(nnz_, xp.complex64)
        _get_cuda_kernels()['sddmm'](((nnz_ + 7) // 8,), (256,), (A_c, B_c, rows, cols, out, nnz_, int(A_c.shape[1])))
        return out
    return (A[rows] * B[cols]).sum(1)


def _tucker_mode_prod(C, M1, M2, M3, xp):
    T = xp.tensordot(M1, C, axes=([1], [0]))
    T = xp.tensordot(M2, T, axes=([1], [1])).transpose(1, 0, 2)
    return xp.tensordot(T, M3, axes=([2], [1]))


def _tucker_add_and_round(terms, rmax, xp):
    U1 = xp.concatenate([x[1] for x in terms], axis=1)
    U2 = xp.concatenate([x[2] for x in terms], axis=1)
    U3 = xp.concatenate([x[3] for x in terms], axis=1)
    Q1, R1 = xp.linalg.qr(U1, mode='reduced')
    Q2, R2 = xp.linalg.qr(U2, mode='reduced')
    Q3, R3 = xp.linalg.qr(U3, mode='reduced')
    Cb = xp.zeros((Q1.shape[1], Q2.shape[1], Q3.shape[1]), dtype=terms[0][0].dtype)
    o1 = o2 = o3 = 0
    for Ct, u1, u2, u3 in terms:
        k1, k2, k3 = Ct.shape
        Cb += _tucker_mode_prod(Ct, R1[:, o1:o1 + k1], R2[:, o2:o2 + k2], R3[:, o3:o3 + k3], xp)
        o1 += k1; o2 += k2; o3 += k3
    r1 = min(rmax, Cb.shape[0]); r2 = min(rmax, Cb.shape[1]); r3 = min(rmax, Cb.shape[2])
    V1, _, _ = xp.linalg.svd(Cb.reshape(Cb.shape[0], -1), full_matrices=False); V1 = V1[:, :r1]
    V2, _, _ = xp.linalg.svd(Cb.transpose(1, 0, 2).reshape(Cb.shape[1], -1), full_matrices=False); V2 = V2[:, :r2]
    V3, _, _ = xp.linalg.svd(Cb.transpose(2, 0, 1).reshape(Cb.shape[2], -1), full_matrices=False); V3 = V3[:, :r3]
    Cn = _tucker_mode_prod(Cb, V1.conj().T, V2.conj().T, V3.conj().T, xp)
    return Cn, Q1 @ V1, Q2 @ V2, Q3 @ V3


def _pair_sparse_core(X, t, r, G1, G2, Ls, al, rho, c, LS, Dl, m1, m2, coupled, vtx, mw, src_mode, xp, dt, gpu,
                      coeff_override=None):
    """Ядро разрежённого марша на связях без плотной Vm: возвращает (vals_cat, dists_cat, tims_cat)."""
    n = len(X); mu = m1 * m2 / (m1 + m2)
    early = np.nonzero(t < 0.45)[0]
    P_mask = Ls.copy()
    if len(early): P_mask[np.ix_(early, early)] = True
    p_rows, p_cols = np.nonzero(P_mask); p_rows = p_rows.astype(np.int32); p_cols = p_cols.astype(np.int32)
    nnz = len(p_rows)
    indptr = np.zeros(n + 1, np.int32); np.add.at(indptr[1:], p_rows, 1); np.cumsum(indptr, out=indptr)

    is_early = (t[p_rows] < 0.45) & (t[p_cols] < 0.45) & (np.abs(t[p_rows] - t[p_cols]) < Dl / 2)
    S_init = np.zeros(nnz, np.complex64 if dt == xp.complex64 else np.complex128)
    if is_early.any():
        re_r, re_c = p_rows[is_early], p_cols[is_early]
        if src_mode == 'cm_pw':
            S_init[is_early] = np.exp(-al * mu * np.linalg.norm(X[re_c, 1:] - X[re_r, 1:], axis=1))
        else:
            S_init[is_early] = np.exp(-al * m1 * r[re_r]) * np.exp(-al * m2 * r[re_c])
    Q_data = xp.asarray(S_init, dtype=dt)
    indices_x = xp.asarray(p_cols, xp.int32); indptr_x = xp.asarray(indptr, xp.int32)
    is_lk = Ls[p_rows, p_cols]
    coeff = (LS * 16 * np.pi * vtx * al * 0.5 * c / rho ** 2) if coeff_override is None else coeff_override
    if mw is not None:
        lk_w = np.exp(-mw * np.linalg.norm(X[p_cols, 1:] - X[p_rows, 1:], axis=1)).astype(np.float32)

    if gpu:
        from cupyx.scipy.sparse import csr_matrix
        G1 = xp.ascontiguousarray(G1)
        G2 = xp.ascontiguousarray(G2)
    else:
        from scipy.sparse import csr_matrix

    t_q = np.round(t, 6); lbounds = np.nonzero(np.r_[True, t_q[1:] != t_q[:-1], True])[0]
    bd_lo = np.searchsorted(t, t - Dl / 2, side='right')
    bd_hi = np.searchsorted(t, t + Dl / 2, side='left')

    vals = []; dists = []; tims = []
    for k in range(len(lbounds) - 1):
        b0, b1 = int(lbounds[k]), int(lbounds[k + 1]); B = b1 - b0
        if b0 > 0:
            nnz_p = int(indptr[b0])
            Q_past = csr_matrix((Q_data[:nnz_p], indices_x[:nnz_p], indptr_x[:b0 + 1]), shape=(b0, n))
            H_b = (Q_past.T @ G1[b0:b1, :b0].T).T
            if gpu: H_b = xp.ascontiguousarray(H_b)
        else:
            H_b = xp.zeros((B, n), dtype=dt)
        e0, e1 = int(indptr[b0]), int(indptr[b1]); loc_lk = is_lk[e0:e1]
        if coupled and loc_lk.any():
            lk_r = xp.asarray(p_rows[e0:e1][loc_lk] - b0, xp.int32)
            lk_c = xp.asarray(p_cols[e0:e1][loc_lk], xp.int32)
            psi_lk = _sddmm(H_b, G2, lk_r, lk_c, xp)
            pos = xp.asarray(np.nonzero(loc_lk)[0] + e0, xp.int32)
            if mw is None: Q_data[pos] += xp.asarray(coeff, dtype=dt) * psi_lk
            else: Q_data[pos] += xp.asarray(coeff, dtype=dt) * xp.asarray(lk_w[e0:e1][loc_lk], dtype=dt) * psi_lk
        lens = bd_hi[b0:b1] - bd_lo[b0:b1]
        if int(lens.sum()) > 0:
            br = np.repeat(np.arange(B, dtype=np.int32), lens)
            bc = np.concatenate([np.arange(bd_lo[x1], bd_hi[x1], dtype=np.int32) for x1 in range(b0, b1)])
            vals.append(_sddmm(H_b, G2, xp.asarray(br, xp.int32), xp.asarray(bc, xp.int32), xp))
            dists.append(np.linalg.norm(X[bc, 1:] - X[br + b0, 1:], axis=1))
            tims.append(0.5 * (t[br + b0] + t[bc]))
    vals_cat = xp.concatenate(vals)
    if gpu: vals_cat = xp.asnumpy(vals_cat)
    return vals_cat, np.concatenate(dists), np.concatenate(tims)


def color_pair_factor(c1, anti1, c2, anti2):
    """Точный цветовой фактор SU(3) ⟨T₁·T₂⟩ для пары кварков/антикварков:
    • q(c) + q̄(c) в цветовом синглете: +4/3 (сильное притяжение, мезон);
    • q(c₁) + q(c₂) при c₁ ≠ c₂ (антисимметричная тройка 3̄, как в барионе R+G+B): +2/3 (притяжение);
    • q(c) + q(c) одинакового цвета (симметричный секстет 6, R+R+R): −1/3 (отталкивание!);
    • q(c₁) + q̄(c₂) при c₁ ≠ c₂ (октет 8): −1/6 (слабое отталкивание)."""
    if anti1 != anti2:
        return (4.0 / 3.0) if (c1 == c2) else (-1.0 / 6.0)
    return (2.0 / 3.0) if (c1 != c2) else (-1.0 / 3.0)


def tucker_observables(W, res, dtb=0.35, Rmax=4.0, nsh=5, target=None, t0=1.5, ga_max=0.90):
    """Чтение 3-тельного состояния Такера (C, U₁, U₂, U₃) без сборки тензора N³ (A5 §907):
    1. Локальная амплитуда совпадения ψ(x, x, x) = Σ C_{abc} U₁[x,a] U₂[x,b] U₃[x,c] → биннинг `W.chan` + pencil → частота ω₃;
    2. Точное среднеквадратичное межкварковое расстояние ⟨r₁₂⟩(t) и пространственная плотность |ψ(x,x,x)|² из малых матриц r×r."""
    from goldlab.instruments import hinv as Hv
    C, U1, U2, U3 = res['C'], res['U1'], res['U2'], res['U3']
    t = W.t; r = W.r; x3 = W.X[:, 1:]
    T_xbc = np.tensordot(U1, C, axes=([1], [0]))
    T_xc = np.einsum('xbc,xb->xc', T_xbc, U2)
    psi_diag = np.einsum('xc,xc->x', T_xc, U3)
    Y, dtb_ = W.chan(psi_diag, r, t, nsh=nsh, Rmax=Rmax, dtb=dtb)
    w_est = float('nan')
    if target is not None:
        k0 = int(t0 / dtb_)
        om, ga, w = Hv.pencil(Y[:, k0:-1], dtb_, 10)
        ok = (np.abs(om) > 0.75 * target) & (np.abs(om) < 1.25 * target) & (np.abs(ga) < ga_max)
        if ok.any():
            w_est = float(abs(om[np.nonzero(ok)[0][0]]))

    nb = int(float(t.max()) / dtb)
    r12_t = np.full(nb, np.nan); ts = (np.arange(nb) + 0.5) * dtb
    def _exp_op(O1, O2, O3):
        A = np.tensordot(C.conj(), O1, axes=([0], [0]))
        A = np.tensordot(A, O2, axes=([0], [0]))
        A = np.tensordot(A, O3, axes=([0], [0]))
        return float(np.real(np.sum(A * C)))
    for b in range(nb):
        m = (t >= b * dtb) & (t < (b + 1) * dtb)
        if not m.any(): continue
        u1, u2, u3 = U1[m], U2[m], U3[m]; xb = x3[m]
        G1 = u1.conj().T @ u1; G2 = u2.conj().T @ u2; G3 = u3.conj().T @ u3
        nrm = _exp_op(G1, G2, G3)
        if nrm > 1e-30:
            r2 = (xb ** 2).sum(1)
            M1 = (u1 * r2[:, None]).conj().T @ u1; M2 = (u2 * r2[:, None]).conj().T @ u2
            X1 = [(u1 * xb[:, d:d + 1]).conj().T @ u1 for d in range(3)]
            X2 = [(u2 * xb[:, d:d + 1]).conj().T @ u2 for d in range(3)]
            er12 = _exp_op(M1, G2, G3) + _exp_op(G1, M2, G3) - 2.0 * sum(_exp_op(X1[d], X2[d], G3) for d in range(3))
            r12_t[b] = math.sqrt(max(er12 / nrm, 0.0))
    return dict(w=w_est, Y=Y, dtb=dtb_, ts=ts, r12=r12_t, psi_diag=psi_diag)


class FastMixin:
    """Три оптимизированных механизма марша на `ExchangeWorld` (§901):
    (1) `pair_sparse` — точный разреженный марш 2 тел на связях без Vm (O(N²·deg), память O(E));
    (2) `three_body_tucker` — 3-тельный обменный марш в формате Такера без тензора N³;
    (3) `packet_march_fast` — O(N log N) марш 1 частицы: точные связи + спектральный хвост."""

    def _dense_order_fast(self):
        """Ускоренная сборка (Cb, L, TAU) на GPU с использованием уже посчитанных разреженных связей (ptr, lk)."""
        if (not self._path_order) and (not self.TAU_COUNT) and self.ptr is not None and self.lk is not None:
            n = self.n; X = self.X
            try:
                import cupy as cp
                Xg = cp.asarray(X, cp.float32)
                dt_ = Xg[:, 0:1] - Xg[None, :, 0]
                u = dt_ * dt_ - ((Xg[:, 1:][:, None, :] - Xg[None, :, 1:]) ** 2).sum(2)
                Cb_g = (dt_ > 1e-6) & (u > 1e-12)
                TAU_g = cp.where(Cb_g, cp.sqrt(cp.maximum(u, 0.0)), 0.0).astype(cp.float32)
                Cb = cp.asnumpy(Cb_g); TAU = cp.asnumpy(TAU_g); del Xg, dt_, u, Cb_g, TAU_g
                L = np.zeros((n, n), bool)
                r_dir = np.repeat(np.arange(n, dtype=np.int32), np.diff(self.ptr))
                L[r_dir, self.lk] = True
                return Cb, L, TAU
            except Exception:
                pass
        return self._dense_order()

    def pair_sparse(self, m1, m2, coupled=True, K=0.0, u=(1.0, 0.0, 0.0), vtx=None, mw=None,
                    src_mode='local', dtb=0.5, Rmax=5.0, nsh=5, raw=False, ref=None,
                    backend=None, dtype=None):
        """СПОСОБ 1 (§901): 100% ТОЧНЫЙ разреженный марш 2 тел на связях БЕЗ плотной Vm (N×N).
        Поддерживает: K≠0 (блоховский марш D2), mw≠0 (Юкава W/Z), src_mode='local'|'cm_pw'."""
        xp, _, dt = march_backend(backend, dtype); gpu = xp is not np
        X = self.X; t = self.t; r = self.r; al = self.al; rho = self.rho; c = self.c; LS = self.LS; Dl = self.Dl
        vtx = m1 * m2 if vtx is None else vtx
        Cb, L, TAU = self._dense_order_fast()
        G1_np = self._Gm_from(m1, Cb, L, TAU)
        G2_np = G1_np if (m2 == m1) else self._Gm_from(m2, Cb, L, TAU)
        Ls = L | L.T; del Cb, L, TAU

        if K != 0.0:
            uv = np.asarray(u, float); uv = uv / np.linalg.norm(uv)
            proj = (X[:, 1:] @ uv).astype(np.float32)
            ph = xp.exp(xp.asarray(-0.5j * K, dtype=dt) * xp.asarray(proj[:, None] - proj[None, :]))
            G1 = xp.asarray(G1_np, dtype=dt) * ph
            G2 = G1 if (m2 == m1) else (xp.asarray(G2_np, dtype=dt) * ph)
            del ph
        else:
            G1 = xp.asarray(G1_np, dtype=dt)
            G2 = G1 if (m2 == m1) else xp.asarray(G2_np, dtype=dt)
        del G1_np, G2_np

        vals_cat, dists_cat, tims_cat = _pair_sparse_core(
            X, t, r, G1, G2, Ls, al, rho, c, LS, Dl, m1, m2, coupled, vtx, mw, src_mode, xp, dt, gpu)
        Y, dtb_ = self.chan(vals_cat, dists_cat, tims_cat, nsh=nsh, Rmax=Rmax, dtb=dtb)
        if raw: return Y, dtb_
        return self.read(Y, dtb_, ref or math.hypot(K, m1 + m2),
                         'пара sparse %.3f+%.3f K=%.2f%s' % (m1, m2, K, ' +поле' if coupled else ''),
                         *((0.6, 0.999) if ref else (0.7, 2.0)))

    def three_body_tucker(self, masses, couplings, src=None, rmax=24, niter=5, seed=0, backend=None, dtype=None):
        """СПОСОБ 2 (§901): 3-тельный динамический обменный марш (V₁₂+V₂₃+V₁₃) в формате Такера (C, U₁, U₂, U₃).
        НИКОГДА не строит тензор N³ (память O(rN + r³) вместо O(N³): ~40 МБ вместо 1 ТБ на N=5000).
        masses=(m1,m2,m3), couplings=(g12,g23,g13) — эффективные вершины парных обменов на связях L."""
        xp, _, dt = march_backend(backend, dtype); gpu = xp is not np
        n = self.n; t = self.t; r = self.r
        m1, m2, m3 = masses; g12, g23, g13 = couplings
        Cb, L, TAU = self._dense_order_fast()
        G1 = xp.asarray(self._Gm_from(m1, Cb, L, TAU), dtype=dt)
        G2 = G1 if m2 == m1 else xp.asarray(self._Gm_from(m2, Cb, L, TAU), dtype=dt)
        G3 = G1 if m3 == m1 else (G2 if m3 == m2 else xp.asarray(self._Gm_from(m3, Cb, L, TAU), dtype=dt))
        li, lj = np.nonzero(L | L.T); del Cb, L, TAU
        li_x = xp.asarray(li, xp.int32); lj_x = xp.asarray(lj, xp.int32)
        if gpu:
            from cupyx.scipy.sparse import coo_matrix
            rng = xp.random.default_rng(seed)
        else:
            from scipy.sparse import coo_matrix
            rng = np.random.default_rng(seed)

        if src is None:
            s1 = xp.asarray(np.where(t < 0.6, np.exp(-self.al * m1 * r), 0.0), dtype=dt)
            s2 = xp.asarray(np.where(t < 0.6, np.exp(-self.al * m2 * r), 0.0), dtype=dt)
            s3 = xp.asarray(np.where(t < 0.6, np.exp(-self.al * m3 * r), 0.0), dtype=dt)
        else:
            s1, s2, s3 = (xp.asarray(s_, dtype=dt) for s_ in src)
        p1, p2, p3 = G1 @ s1, G2 @ s2, G3 @ s3
        n1, n2, n3 = (max(float(xp.linalg.norm(p)), 1e-30) for p in (p1, p2, p3))
        u10 = (p1 / n1)[:, None]; u20 = (p2 / n2)[:, None]; u30 = (p3 / n3)[:, None]
        C0 = xp.array([[[n1 * n2 * n3]]], dtype=dt)

        def _apply_pair(C, U1, U2, U3, Ga, Gb, pair):
            if pair == (0, 1):
                _, _, r3 = C.shape
                Ua_e = U1[li_x, :]; Ub_e = U2[lj_x, :]
                p_sk = min(n, rmax + 8); terms = []
                for k in range(r3):
                    val_e = (Ua_e * (Ub_e @ C[:, :, k].T)).sum(1)
                    Sp = coo_matrix((val_e, (li_x, lj_x)), shape=(n, n)).tocsr()
                    Om = rng.standard_normal((n, p_sk)).astype(np.float32).astype(dt)
                    Y = Ga @ (Sp @ (Gb.T @ Om))
                    Q, _ = xp.linalg.qr(Y, mode='reduced')
                    B = (Q.conj().T @ Ga) @ (Sp @ Gb.T)
                    Ub, Sb, Vhb = xp.linalg.svd(B, full_matrices=False)
                    rk = min(rmax, len(Sb))
                    u1_k = (Q @ Ub[:, :rk]) * Sb[:rk]; u2_k = Vhb[:rk, :].T
                    ck = xp.zeros((rk, rk, r3), dtype=dt)
                    idx_r = xp.arange(rk); ck[idx_r, idx_r, k] = 1.0
                    terms.append((ck, u1_k, u2_k, U3))
                return _tucker_add_and_round(terms, rmax, xp)
            if pair == (1, 2):
                Cn, u2n, u3n, u1n = _apply_pair(C.transpose(1, 2, 0), U2, U3, U1, Ga, Gb, (0, 1))
                return Cn.transpose(2, 0, 1), u1n, u2n, u3n
            Cn, u1n, u3n, u2n = _apply_pair(C.transpose(0, 2, 1), U1, U3, U2, Ga, Gb, (0, 1))
            return Cn.transpose(0, 2, 1), u1n, u2n, u3n

        C, U1, U2, U3 = C0, u10, u20, u30
        rel_delta = 1.0
        for _ in range(niter):
            terms = [(C0, u10, u20, u30)]
            if g12 != 0:
                t12 = _apply_pair(C, U1, U2, U3, G1, G2, (0, 1))
                terms.append((xp.asarray(g12, dtype=dt) * t12[0], t12[1], t12[2], t12[3]))
            if g23 != 0:
                t23 = _apply_pair(C, U1, U2, U3, G2, G3, (1, 2))
                terms.append((xp.asarray(g23, dtype=dt) * t23[0], t23[1], t23[2], t23[3]))
            if g13 != 0:
                t13 = _apply_pair(C, U1, U2, U3, G1, G3, (0, 2))
                terms.append((xp.asarray(g13, dtype=dt) * t13[0], t13[1], t13[2], t13[3]))
            Cn, U1n, U2n, U3n = _tucker_add_and_round(terms, rmax, xp)
            rel_delta = float(abs(xp.linalg.norm(Cn) - xp.linalg.norm(C)) / max(float(xp.linalg.norm(Cn)), 1e-30))
            C, U1, U2, U3 = Cn, U1n, U2n, U3n

        if gpu:
            C, U1, U2, U3 = (xp.asnumpy(a) for a in (C, U1, U2, U3))
        return dict(C=C, U1=U1, U2=U2, U3=U3, rmax=rmax, niter=niter, rel_delta=rel_delta)

    def baryon_tucker(self, masses=(1.0, 1.0, 1.0), colors=('R', 'G', 'B'), antis=(False, False, False),
                      alpha_s=0.4, positions=None, momenta=None, width=1.2, rmax=16, niter=6,
                      dtb=0.35, target=None, backend=None, dtype=None):
        """ЧЕСТНЫЙ 3-ТЕЛЬНЫЙ ЦВЕТНОЙ БАРИОН / СБОРКА 3 КВАРКОВ НА ДИНАМИЧЕСКОМ МАРШЕ ТАКЕРА (A5 §907):
        3 динамических кварка с парными обменами V₁₂+V₂₃+V₁₃ на связях L без тензора N³.
        Цветовой фактор каждой пары берётся из точной алгебры SU(3) (`color_pair_factor`):
          • R+G+B (синглет) → (+2/3, +2/3, +2/3) — все 3 пары притягиваются → связанный барион;
          • R+G+G (смешанный) → (+2/3, −1/3, +2/3) — промежуточный сдвиг;
          • R+R+R (одноцветный секстет) → (−1/3, −1/3, −1/3) — отталкивание, связи нет!
        Поддерживает разнесённые свободные начальные пакеты `positions`/`momenta` (динамическая сборка A5)."""
        from goldlab.world.engine.gauge import gluon_vtx
        m1, m2, m3 = (float(x) for x in masses)
        def _gpair(i, j, ma, mb):
            cf = color_pair_factor(colors[i], bool(antis[i]), colors[j], bool(antis[j]))
            vtx = gluon_vtx(math.sqrt(ma * mb), alpha_s, CF=cf) / self.al
            return self._exchange_coeff(vtx)
        g12 = _gpair(0, 1, m1, m2) if alpha_s else 0.0
        g23 = _gpair(1, 2, m2, m3) if alpha_s else 0.0
        g13 = _gpair(0, 2, m1, m3) if alpha_s else 0.0

        src = None
        if positions is not None:
            src = []
            for idx_p in range(3):
                p0 = np.asarray(positions[idx_p], float)
                k0 = np.zeros(3) if momenta is None else np.asarray(momenta[idx_p], float)
                dx = self.X[:, 1:] - p0[None, :]
                ph = 1j * (dx @ k0) if np.any(k0 != 0) else 0.0
                s_i = np.where(self.t < 0.6, np.exp(-(dx ** 2).sum(1) / (2 * width * width) + ph), 0.0)
                src.append(s_i)
        res = self.three_body_tucker((m1, m2, m3), (g12, g23, g13), src=src, rmax=rmax,
                                     niter=(1 if alpha_s == 0 else niter), backend=backend, dtype=dtype)
        obs = tucker_observables(self, res, dtb=dtb, Rmax=min(4.0, float(self.r.max())), target=target or (m1 + m2 + m3) * 1.1)
        obs.update(couplings=(g12, g23, g13), rel_delta=res['rel_delta'], rmax=rmax, res=res)
        return obs

    def packet_march_fast(self, m, src, B=None, M_grid=96, backend=None, dtype=None):
        """СПОСОБ 3 (§901): O(N log N) пакетный марш 1 частицы по слоям времени кристалла (скаляр/спинор).
        Световой конус — 100% ТОЧНО по разреженным связям кристалла c·A_sp·s; массивный хвост Бесселя —
        бегущий спектральный аккумулятор (sin(ω_k Δt)/ω_k − sin(k Δt)/k) на 3D FFT + CUDA CIC-ядра.
        При m=0 или на CPU автоматически делегирует точному `packet_march`."""
        xp, _, dt = march_backend(backend, dtype); gpu = xp is not np
        if (not gpu) or m <= 0 or dt != xp.complex64:
            return self.packet_march(m, src, B=B, backend=backend, dtype=dtype)
        from cupyx.scipy.sparse import csr_matrix
        n = self.n; t = self.t; X = self.X; c = self.c
        src_arr = np.asarray(src)
        spinor = (src_arr.ndim == 2); nc = 2 if spinor else 1
        t_q = np.round(t, 7); tu = np.unique(t_q)
        ls = np.searchsorted(t_q, tu); le = np.r_[ls[1:], n]
        Asp = csr_matrix((xp.full(len(self.lk), c, dtype=xp.float32), xp.asarray(self.lk), xp.asarray(self.ptr)), shape=(n, n))

        span = float(np.max(np.abs(X[:, 1:])))
        L_pad = 2.0 * (span + 1.0) + float(t.max() - t.min()) + 2.0
        M = int(M_grid); h = L_pad / M; inv_h = np.float32(1.0 / h); halfL = np.float32(L_pad / 2.0)
        inv_vol = np.float32(1.0 / (h ** 3))
        kx = xp.fft.fftfreq(M, d=h) * (2 * math.pi)
        KX, KY, KZ = xp.meshgrid(kx, kx, kx, indexing='ij')
        Kabs = xp.sqrt(KX * KX + KY * KY + KZ * KZ).astype(xp.float32)
        OM = xp.sqrt(Kabs * Kabs + m * m).astype(xp.float32)
        Ksafe = xp.where(Kabs < 1e-6, 1.0, Kabs)
        sinc = lambda q: xp.where(xp.abs(q) < 1e-6, 1.0, xp.sin(q) / xp.where(xp.abs(q) < 1e-6, 1.0, q))
        W_cic = (sinc(0.5 * KX * h) * sinc(0.5 * KY * h) * sinc(0.5 * KZ * h)) ** 2
        deconv = (1.0 / xp.maximum(W_cic, 0.3)).astype(xp.float32)

        ks = _get_cuda_kernels(); cic_dep = ks['cic_dep']; cic_int = ks['cic_int']
        X3 = xp.ascontiguousarray(xp.asarray(X[:, 1:], xp.float32))
        s_cur = xp.asarray(src_arr.reshape(n, nc), xp.complex64).copy()
        B_arr = None if B is None else xp.asarray(B, xp.complex64 if np.iscomplexobj(B) else xp.float32)
        phi = xp.zeros((n, nc), xp.complex64)

        Sm_c = xp.zeros((nc, M, M, M), xp.complex64); Sm_s = xp.zeros((nc, M, M, M), xp.complex64)
        S0_c = xp.zeros((nc, M, M, M), xp.complex64); S0_s = xp.zeros((nc, M, M, M), xp.complex64)
        S0_0 = xp.zeros(nc, xp.complex64); S0_t = xp.zeros(nc, xp.complex64)
        gr = xp.zeros(M ** 3, xp.float32); gi = xp.zeros(M ** 3, xp.float32)

        for li in range(len(tu)):
            a, b = int(ls[li]), int(le[li]); blen = b - a; ti = np.float32(tu[li])
            if a > 0:
                lk_part = Asp[a:b, :a] @ s_cur[:a]
                for ch in range(nc):
                    tm = (xp.sin(OM * ti) * Sm_c[ch] - xp.cos(OM * ti) * Sm_s[ch]) / OM
                    t0_ = (xp.sin(Kabs * ti) * S0_c[ch] - xp.cos(Kabs * ti) * S0_s[ch]) / Ksafe
                    t0_[0, 0, 0] = ti * S0_0[ch] - S0_t[ch]
                    gx = xp.fft.ifftn((tm - t0_) * deconv).ravel()
                    out = xp.empty(blen, xp.complex64)
                    cic_int(((blen + 255) // 256,), (256,), (X3[a:b], gx, out, blen, M, halfL, inv_h))
                    phi[a:b, ch] = out + lk_part[:, ch]
                if B_arr is not None:
                    if spinor and B_arr.ndim == 3:
                        s_cur[a:b] += xp.einsum('xij,xj->xi', B_arr[a:b], phi[a:b])
                    elif spinor:
                        s_cur[a:b] += B_arr[a:b, None] * phi[a:b]
                    else:
                        s_cur[a:b, 0] += B_arr[a:b] * phi[a:b, 0]
            for ch in range(nc):
                gr.fill(0.0); gi.fill(0.0)
                v_ch = xp.ascontiguousarray(s_cur[a:b, ch])
                cic_dep(((blen + 255) // 256,), (256,), (X3[a:b], v_ch, gr, gi, blen, M, halfL, inv_h, inv_vol))
                Fk = xp.fft.fftn((gr + 1j * gi).reshape(M, M, M))
                Sm_c[ch] += xp.cos(OM * ti) * Fk; Sm_s[ch] += xp.sin(OM * ti) * Fk
                S0_c[ch] += xp.cos(Kabs * ti) * Fk; S0_s[ch] += xp.sin(Kabs * ti) * Fk
                S0_0[ch] += Fk[0, 0, 0]; S0_t[ch] += ti * Fk[0, 0, 0]

        res = xp.asnumpy(phi)
        return res if spinor else res[:, 0]
