#!/usr/bin/env python3
"""Iter3: HIP warp-per-row PTQ1_0 MMVQ geometry for GCN (ncols==1: 4 warps, rows==nwarps).
Adapted from the CUDA MoE warp-per-row branch, using the HIP planar vec_dot.
Usage: patch_warp_per_row.py apply|revert   (apply expects iter2 state: nwarps=1/rows=1)
"""
import sys
mode = sys.argv[1]
path = "/mnt/models/prism-src/ggml/src/ggml-cuda/mmvq.cu"
src = open(path).read()

NW_OLD = """        if (type == GGML_TYPE_PTQ1_0 && ncols_dst <= 4) {
            return 1;
        }"""
NW_NEW = """        if (type == GGML_TYPE_PTQ1_0 && ncols_dst == 1) {
            return 4;
        }
        if (type == GGML_TYPE_PTQ1_0 && ncols_dst <= 4) {
            return 1;
        }"""

ROWS_OLD = """                if (table_id == MMVQ_PARAMETERS_GCN && type == GGML_TYPE_PTQ1_0) {
                    return 1;
                }"""
ROWS_NEW = """                if (table_id == MMVQ_PARAMETERS_GCN && type == GGML_TYPE_PTQ1_0) {
                    return nwarps;
                }"""

BRANCH = r'''
#if defined(GGML_USE_HIP)
    // HIP warp-per-row PTQ1_0 (GCN): warp w owns row row0+w; lanes stride that row's
    // 128-weight blocks through the planar HIP vec_dot. The generic loop strides blocks
    // across the whole CTA, so for K=5120 (40 blocks) only 40 of 256 threads load while
    // the rest idle; here every warp streams its own row and lanes coalesce along K.
    if constexpr (type == GGML_TYPE_PTQ1_0 && ncols_dst == 1 && table_id == MMVQ_PARAMETERS_GCN && nwarps > 1 && rows_per_cuda_block == nwarps) {
        const int  warp   = threadIdx.y;
        const int  lane   = threadIdx.x;
        const bool row_ok = uint32_t(row0 + warp) < nrows_dst;

        float acc      = 0.0f;
        float acc_gate = 0.0f;
        if (row_ok) {
            const int kbx_row_x = kbx_offset + warp * stride_row_x;
            for (int kbx = lane; kbx < blocks_per_row_x; kbx += warp_size) {
                const int kby = kbx * (qk / QK8_1);
                acc += vec_dot_ptq1_0_q8_1(vx, y + kby, kbx_row_x + kbx, 0);
                if constexpr (has_fusion && has_gate) {
                    acc_gate += vec_dot_ptq1_0_q8_1(vgate, y + kby, kbx_row_x + kbx, 0);
                }
            }
        }
        acc = warp_reduce_sum<warp_size>(acc);
        if constexpr (has_fusion && has_gate) {
            acc_gate = warp_reduce_sum<warp_size>(acc_gate);
        }
        if (lane == 0 && row_ok) {
            float * dst_row = dst + sample_dst * stride_sample_dst + channel_dst * stride_channel_dst + row0 + warp;
            [[maybe_unused]] const uint32_t channel_bias = ids ? channel_x : channel_dst;
            [[maybe_unused]] const int64_t  bias_off     = sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0 + warp;
            float result = acc;
            if constexpr (has_fusion) {
                if (use_bias) {
                    result += ((const float *) fusion.x_bias)[bias_off];
                }
                if constexpr (has_gate) {
                    float gate_value = acc_gate;
                    if (use_gate_bias) {
                        gate_value += ((const float *) fusion.gate_bias)[bias_off];
                    }
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst_row[0] = result;
        }
        GGML_UNUSED_VARS(use_gate, use_scale, use_gate_scale, gate_bias, x_bias, x_scale, gate_scale, x_scales,
                         gate_scales, x_biases, gate_biases, tmp, tmp_gate, vec_dot_q_cuda, blocks_per_iter);
        return;
    }
#endif // defined(GGML_USE_HIP)

'''

ANCHOR = """#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if constexpr ((type == GGML_TYPE_Q1_0 || type == GGML_TYPE_Q2_0 || type == GGML_TYPE_PQ2_0) &&"""

def sub(old, new, tag):
    global src
    n = src.count(old)
    assert n == 1, f"{tag}: count={n}"
    src = src.replace(old, new)
    print(f"{tag}: patched")

if mode == "apply":
    sub(NW_OLD, NW_NEW, "nwarps-ptq1-gcn")
    sub(ROWS_OLD, ROWS_NEW, "rows-ptq1-gcn")
    sub(ANCHOR, "#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)\n" + BRANCH + ANCHOR.split("\n", 1)[1], "warp-per-row-branch")
elif mode == "revert":
    sub(NW_NEW, NW_OLD, "nwarps-ptq1-gcn")
    sub(ROWS_NEW, ROWS_OLD, "rows-ptq1-gcn")
    sub("#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)\n" + BRANCH + ANCHOR.split("\n", 1)[1], ANCHOR, "warp-per-row-branch")
else:
    sys.exit(f"usage: {sys.argv[0]} apply|revert")
open(path, "w").write(src)
print("OK", mode)
