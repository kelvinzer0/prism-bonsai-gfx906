#!/usr/bin/env python3
"""HIP PTQ1_0 multi-column MMVQ: share packed-weight unpack across columns (decode bandwidth).
Mirrors the HIP branch of vec_dot_ptq1_0_q8_1 (amdgcn_perm + sdot4 via ggml_cuda_dp4a),
extended with a column loop so each weight block is unpacked once for all columns.
Usage: patch_ptq1_hip.py apply|revert
"""
import sys
mode = sys.argv[1]
vec = "/mnt/models/prism-src/ggml/src/ggml-cuda/vecdotq.cuh"
mmvq = "/mnt/models/prism-src/ggml/src/ggml-cuda/mmvq.cu"

MULTI_FN = r'''
#if defined(GGML_USE_HIP)
// Multi-column PTQ1_0 x Q8_1 dot for the planar (generic MMVQ) activation layout.
// Identical arithmetic to the HIP branch of vec_dot_ptq1_0_q8_1, but the packed
// trit unpacking is done once per weight block and reused for every column:
// with ncols_dst > 1 the per-column loop in mul_mat_vec_q would otherwise
// re-read and re-unpack the same weight block for each column.
template <int ncols_dst>
static __device__ __forceinline__ void vec_dot_ptq1_0_q8_1_multi_hip(const void * __restrict__            vbq,
                                                                     const block_q8_1 * __restrict__      y_col0,
                                                                     const int                            stride_col_y,
                                                                     const int &                          kbx,
                                                                     const int &                          iqs,
                                                                     float *                              result) {
    const block_ptq1_0 * bq = (const block_ptq1_0 *) vbq + kbx;
    int sumi[ncols_dst][4];
    int sumu[ncols_dst][4];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi[j][k] = 0;
            sumu[j][k] = 0;
        }
    }
    const uint32_t * qs32 = (const uint32_t *) bq->qs;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t packed = qs32[w];
        uint32_t v_lo = __builtin_amdgcn_perm(0, packed, 0x0C010C00);
        uint32_t v_hi = __builtin_amdgcn_perm(0, packed, 0x0C030C02);
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t w_lo = v_lo * 3u;
            const uint32_t w_hi = v_hi * 3u;
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
            const int e = t * 16 + 4 * w;
            const int q = (int) __builtin_amdgcn_perm(w_hi, w_lo, 0x07050301);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 * bq8_1 = y_col0 + j * stride_col_y;
                const int u = get_int_b4(bq8_1[iqs + (e >> 5)].qs, (e & 31) >> 2);
                sumi[j][e >> 5] += ggml_cuda_dp4a(q, u, 0);
                sumu[j][e >> 5] += ggml_cuda_dp4a(0x01010101, u, 0);
            }
        }
    }
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t packed = qs32[4 + w];
        uint32_t v_lo = __builtin_amdgcn_perm(0, packed, 0x0C010C00);
        uint32_t v_hi = __builtin_amdgcn_perm(0, packed, 0x0C030C02);
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t w_lo = v_lo * 3u;
            const uint32_t w_hi = v_hi * 3u;
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
            const int e = 80 + t * 8 + 4 * w;
            const int q = (int) __builtin_amdgcn_perm(w_hi, w_lo, 0x07050301);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 * bq8_1 = y_col0 + j * stride_col_y;
                const int u = get_int_b4(bq8_1[iqs + (e >> 5)].qs, (e & 31) >> 2);
                sumi[j][e >> 5] += ggml_cuda_dp4a(q, u, 0);
                sumu[j][e >> 5] += ggml_cuda_dp4a(0x01010101, u, 0);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t v = bq->qh[h];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t w = v * 3;
            const int      q = (int) (w >> 8);
            v                = w & 0xFF;
            const int      e = 120 + t * 2 + h;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 * bq8_1 = y_col0 + j * stride_col_y;
                const int a = (int) bq8_1[iqs + (e >> 5)].qs[e & 31];
                sumi[j][e >> 5] += q * a;
                sumu[j][e >> 5] += a;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const block_q8_1 * bq8_1 = y_col0 + j * stride_col_y;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc += __low2float(bq8_1[iqs + k].ds) * (float) (sumi[j][k] - sumu[j][k]);
        }
        result[j] = (float) bq->d * acc;
    }
}
#endif // defined(GGML_USE_HIP)

'''

VEC_ANCHOR = "static __device__ __forceinline__ float vec_dot_pq2_0_q8_1("

GENERIC_OLD = """        } else
#endif
        {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {"""

GENERIC_NEW = """        } else
#endif
#if defined(GGML_USE_HIP)
        if constexpr (type == GGML_TYPE_PTQ1_0 && ncols_dst > 1) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                float dots[ncols_dst];
                vec_dot_ptq1_0_q8_1_multi_hip<ncols_dst>(vx, y + kby, stride_col_y, kbx_offset + i * stride_row_x + kbx, kqs, dots);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmp[j][i] += dots[j];
                }
                if constexpr (has_fusion) {
                    if constexpr (has_gate) {
                        vec_dot_ptq1_0_q8_1_multi_hip<ncols_dst>(vgate, y + kby, stride_col_y, kbx_offset + i * stride_row_x + kbx, kqs, dots);
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            tmp_gate[j][i] += dots[j];
                        }
                    }
                }
            }
        } else
#endif
        {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {"""

def sub(path, old, new, tag):
    s = open(path).read()
    n = s.count(old)
    assert n == 1, f"{tag}: count={n} in {path}"
    open(path, "w").write(s.replace(old, new))
    print(f"{tag}: patched")

if mode == "apply":
    sub(vec, VEC_ANCHOR, MULTI_FN + VEC_ANCHOR, "vecdotq-multi-hip")
    sub(mmvq, GENERIC_OLD, GENERIC_NEW, "mmvq-hook")
elif mode == "revert":
    sub(vec, MULTI_FN + VEC_ANCHOR, VEC_ANCHOR, "vecdotq-multi-hip")
    sub(mmvq, GENERIC_NEW, GENERIC_OLD, "mmvq-hook")
else:
    sys.exit(f"usage: {sys.argv[0]} apply|revert")
print("OK", mode)
