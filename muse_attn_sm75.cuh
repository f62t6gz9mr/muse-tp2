// muse_attn_sm75.cuh - Native SM75 (Turing) Split-KV GQA FlashAttention using mma.sync.m16n8k8
// Designed for 2x RTX 2080 Ti 22G TP=2 Muse-Glimmer-1.5-30B:
//   - Target: n_head=16, n_kv=1 (GQA 16:1), head_dim=128, FP16 KV (ring cap 2048 SW or max_seq global)
//   - Draft:  n_head=16, n_kv=4 (GQA 4:1),  head_dim=128, FP16 KV (ring cap 2048 SW, non-causal)
//   - Shared memory: ONLY 17 KiB (s_k + s_v padded to avoid bank conflicts). All Q/S/P/O live in regs!
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace muse_attn {

static constexpr int kHD = 128;
static constexpr int kKT = 32;
static constexpr int kLdKV = 136; // 128 + 8 halves (16-byte aligned, avoids bank conflicts)
static constexpr float kLog2e = 1.4426950408889634074f;
static constexpr int kMaxPartSlots = 16384; // fits (T<=16, splits<=64) AND (T<=64, splits<=8) for n_head=16

__device__ __forceinline__ int ring_slot(int abs_pos, int kv_cap, int kv_mask) {
    if (kv_mask > 0) return abs_pos & kv_mask;
    return (abs_pos >= 0) ? (int)((uint32_t)abs_pos % (uint32_t)kv_cap) : ((abs_pos % kv_cap) + kv_cap) % kv_cap;
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ float fast_exp2(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

template <int kWarps, int kHpk, bool kCausal>
__global__ void __launch_bounds__(kWarps * 32) k_gqa_splitk_sm75(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k,
    const __half* __restrict__ cache_v,
    float* __restrict__ out_or_part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv,
    int sw_win, int kv_cap, float scale,
    int num_splits, int split_stride) {

    constexpr int kTok = 16 / kHpk;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int t4  = lane & 3;   // 0..3

    __shared__ __align__(16) __half s_k[kKT * kLdKV];
    __shared__ __align__(16) __half s_v[kKT * kLdKV];

    const int kv_h = blockIdx.y;
    const int split = blockIdx.z;
    const int blk_tok = blockIdx.x * (kWarps * kTok);
    const int tok0 = blk_tok + warp * kTok;
    const int h_base = kv_h * kHpk;
    const int nv = n_kv * kHD;
    const int kv_mask = (kv_cap > 0 && (kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0;

    const int pos0 = *d_pos;
    auto key_end = [&](int t) { return kCausal ? (pos0 + t + 1) : pos0; };
    auto key_beg = [&](int e) { return (sw_win > 0 && e > sw_win) ? (e - sw_win) : 0; };

    const int blk_last_tok = min(T - 1, blk_tok + kWarps * kTok - 1);
    const int all_beg = key_beg(key_end(blk_tok));
    const int all_end = key_end(blk_last_tok);
    const int total_keys = max(0, all_end - all_beg);
    const int total_tiles = (total_keys + kKT - 1) / kKT;
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    const int sp_t0 = all_beg + split * tiles_per_split * kKT;
    const int sp_t1 = min(all_end, sp_t0 + tiles_per_split * kKT);

    const int r0 = gid;
    const int r1 = gid + 8;
    const int tok_r0 = tok0 + r0 / kHpk;
    const int tok_r1 = tok0 + r1 / kHpk;
    const int h_r0   = h_base + (r0 % kHpk);
    const int h_r1   = h_base + (r1 % kHpk);
    const bool v_r0  = (tok_r0 < T);
    const bool v_r1  = (tok_r1 < T);
    const int end_r0 = v_r0 ? key_end(tok_r0) : 0;
    const int end_r1 = v_r1 ? key_end(tok_r1) : 0;
    const int beg_r0 = v_r0 ? key_beg(end_r0) : 0;
    const int beg_r1 = v_r1 ? key_beg(end_r1) : 0;

    if (sp_t0 >= sp_t1) {
        if (t4 == 0 && num_splits > 1) {
            if (v_r0) {
                size_t idx = ((size_t)tok_r0 * n_head + h_r0) * split_stride + split;
                part_m[idx] = -INFINITY;
                part_l[idx] = 0.0f;
            }
            if (v_r1) {
                size_t idx = ((size_t)tok_r1 * n_head + h_r1) * split_stride + split;
                part_m[idx] = -INFINITY;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    const float q_scale = scale * kLog2e;
    uint32_t q_frag[16][2];
    const float* q0_ptr = v_r0 ? (q + ((size_t)tok_r0 * n_head + h_r0) * kHD) : nullptr;
    const float* q1_ptr = v_r1 ? (q + ((size_t)tok_r1 * n_head + h_r1) * kHD) : nullptr;
    #pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
        int col = kc * 8 + t4 * 2;
        q_frag[kc][0] = v_r0 ? pack_h2(q0_ptr[col] * q_scale, q0_ptr[col + 1] * q_scale) : 0u;
        q_frag[kc][1] = v_r1 ? pack_h2(q1_ptr[col] * q_scale, q1_ptr[col + 1] * q_scale) : 0u;
    }

    float o_frag[16][4];
    #pragma unroll
    for (int nc = 0; nc < 16; ++nc) {
        o_frag[nc][0] = 0.0f; o_frag[nc][1] = 0.0f;
        o_frag[nc][2] = 0.0f; o_frag[nc][3] = 0.0f;
    }
    float row_m0 = -INFINITY, row_m1 = -INFINITY;
    float row_l0 = 0.0f, row_l1 = 0.0f;

    constexpr int kLoadThreads = kWarps * 32;
    constexpr int kVecsPerRow = kHD / 8; // 16 int4s per row
    constexpr int kTotalVecs = kKT * kVecsPerRow; // 512 int4s
    constexpr int kSteps = kTotalVecs / kLoadThreads;

    for (int kt0 = sp_t0; kt0 < sp_t1; kt0 += kKT) {
        #pragma unroll
        for (int st = 0; st < kSteps; ++st) {
            int idx = tid + st * kLoadThreads;
            int r = idx >> 4;
            int c8 = (idx & 15) * 8;
            int kt = kt0 + r;
            int4 kv = make_int4(0, 0, 0, 0), vv = make_int4(0, 0, 0, 0);
            if (kt < sp_t1) {
                int slot = ring_slot(kt, kv_cap, kv_mask);
                size_t off = ((size_t)slot * nv + kv_h * kHD + c8);
                kv = *reinterpret_cast<const int4*>(cache_k + off);
                vv = *reinterpret_cast<const int4*>(cache_v + off);
            }
            *reinterpret_cast<int4*>(s_k + r * kLdKV + c8) = kv;
            *reinterpret_cast<int4*>(s_v + r * kLdKV + c8) = vv;
        }
        __syncthreads();

        float s_frag[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int k_row = nt * 8 + gid;
            #pragma unroll
            for (int kc = 0; kc < 16; ++kc) {
                int k_col = kc * 8 + t4 * 2;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_k + k_row * kLdKV + k_col);
                mma_m16n8k8(d0, d1, d2, d3, q_frag[kc][0], q_frag[kc][1], b0, d0, d1, d2, d3);
            }
            s_frag[nt][0] = d0; s_frag[nt][1] = d1;
            s_frag[nt][2] = d2; s_frag[nt][3] = d3;
        }

        float lm0 = -INFINITY, lm1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = kt0 + nt * 8 + t4 * 2;
            int c1 = c0 + 1;
            if (!(v_r0 && c0 >= beg_r0 && c0 < end_r0)) s_frag[nt][0] = -INFINITY;
            if (!(v_r0 && c1 >= beg_r0 && c1 < end_r0)) s_frag[nt][1] = -INFINITY;
            if (!(v_r1 && c0 >= beg_r1 && c0 < end_r1)) s_frag[nt][2] = -INFINITY;
            if (!(v_r1 && c1 >= beg_r1 && c1 < end_r1)) s_frag[nt][3] = -INFINITY;
            lm0 = fmaxf(lm0, fmaxf(s_frag[nt][0], s_frag[nt][1]));
            lm1 = fmaxf(lm1, fmaxf(s_frag[nt][2], s_frag[nt][3]));
        }
        lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 1));
        lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 2));
        lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 1));
        lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 2));

        float nm0 = fmaxf(row_m0, lm0);
        float nm1 = fmaxf(row_m1, lm1);
        float a0 = (row_m0 > -INFINITY && nm0 > -INFINITY) ? fast_exp2(row_m0 - nm0) : 0.0f;
        float a1 = (row_m1 > -INFINITY && nm1 > -INFINITY) ? fast_exp2(row_m1 - nm1) : 0.0f;

        uint32_t p_frag[4][2];
        float lp0 = 0.0f, lp1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p00 = (s_frag[nt][0] > -INFINITY) ? fast_exp2(s_frag[nt][0] - nm0) : 0.0f;
            float p01 = (s_frag[nt][1] > -INFINITY) ? fast_exp2(s_frag[nt][1] - nm0) : 0.0f;
            float p10 = (s_frag[nt][2] > -INFINITY) ? fast_exp2(s_frag[nt][2] - nm1) : 0.0f;
            float p11 = (s_frag[nt][3] > -INFINITY) ? fast_exp2(s_frag[nt][3] - nm1) : 0.0f;
            lp0 += p00 + p01;
            lp1 += p10 + p11;
            p_frag[nt][0] = pack_h2(p00, p01);
            p_frag[nt][1] = pack_h2(p10, p11);
        }
        lp0 += __shfl_xor_sync(0xffffffffu, lp0, 1);
        lp0 += __shfl_xor_sync(0xffffffffu, lp0, 2);
        lp1 += __shfl_xor_sync(0xffffffffu, lp1, 1);
        lp1 += __shfl_xor_sync(0xffffffffu, lp1, 2);

        if (a0 != 1.0f || a1 != 1.0f) {
            #pragma unroll
            for (int nc = 0; nc < 16; ++nc) {
                o_frag[nc][0] *= a0; o_frag[nc][1] *= a0;
                o_frag[nc][2] *= a1; o_frag[nc][3] *= a1;
            }
        }
        row_l0 = row_l0 * a0 + lp0;
        row_l1 = row_l1 * a1 + lp1;
        row_m0 = nm0;
        row_m1 = nm1;

        #pragma unroll
        for (int nc = 0; nc < 16; ++nc) {
            int d_col = nc * 8 + gid;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int v_r = nt * 8 + t4 * 2;
                __half2 vh = __halves2half2(s_v[v_r * kLdKV + d_col], s_v[(v_r + 1) * kLdKV + d_col]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vh);
                mma_m16n8k8(o_frag[nc][0], o_frag[nc][1], o_frag[nc][2], o_frag[nc][3],
                            p_frag[nt][0], p_frag[nt][1], b0,
                            o_frag[nc][0], o_frag[nc][1], o_frag[nc][2], o_frag[nc][3]);
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        float inv0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
        float inv1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
        if (v_r0) {
            float* dst = out_or_part_o + ((size_t)tok_r0 * n_head + h_r0) * kHD;
            #pragma unroll
            for (int nc = 0; nc < 16; ++nc) {
                int c = nc * 8 + t4 * 2;
                dst[c]     = o_frag[nc][0] * inv0;
                dst[c + 1] = o_frag[nc][1] * inv0;
            }
        }
        if (v_r1) {
            float* dst = out_or_part_o + ((size_t)tok_r1 * n_head + h_r1) * kHD;
            #pragma unroll
            for (int nc = 0; nc < 16; ++nc) {
                int c = nc * 8 + t4 * 2;
                dst[c]     = o_frag[nc][2] * inv1;
                dst[c + 1] = o_frag[nc][3] * inv1;
            }
        }
    } else {
        if (v_r0) {
            size_t midx = ((size_t)tok_r0 * n_head + h_r0) * split_stride + split;
            if (t4 == 0) { part_m[midx] = row_m0; part_l[midx] = row_l0; }
            float* dst = out_or_part_o + midx * kHD;
            #pragma unroll
            for (int nc = 0; nc < 16; ++nc) {
                int c = nc * 8 + t4 * 2;
                dst[c]     = o_frag[nc][0];
                dst[c + 1] = o_frag[nc][1];
            }
        }
        if (v_r1) {
            size_t midx = ((size_t)tok_r1 * n_head + h_r1) * split_stride + split;
            if (t4 == 0) { part_m[midx] = row_m1; part_l[midx] = row_l1; }
            float* dst = out_or_part_o + midx * kHD;
            #pragma unroll
            for (int nc = 0; nc < 16; ++nc) {
                int c = nc * 8 + t4 * 2;
                dst[c]     = o_frag[nc][2];
                dst[c + 1] = o_frag[nc][3];
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_gqa_split_reduce_sm75(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ out,
    int n_head, int num_splits, int split_stride) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int d = threadIdx.x;
    const size_t base = ((size_t)tok * n_head + h) * split_stride;

    float mx = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        float m = part_m[base + s];
        if (m > mx) mx = m;
    }
    float denom = 0.0f, acc = 0.0f;
    if (mx > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            float m = part_m[base + s];
            if (m > -INFINITY) {
                float w = fast_exp2(m - mx);
                denom += part_l[base + s] * w;
                acc += part_o[(base + s) * kHD + d] * w;
            }
        }
    }
    out[((size_t)tok * n_head + h) * kHD + d] = (denom > 0.0f) ? (acc / denom) : 0.0f;
}

inline bool launch_gqa_sm75(
    const float* q, const __half* cache_k, const __half* cache_v,
    float* out, float* part_o, float* part_m, float* part_l,
    const int* d_pos, int pos_hint, int T, int n_head, int n_kv,
    int sw_win, int kv_cap, bool causal, float scale,
    cudaStream_t stream) {

    const int hpk = n_head / n_kv;
    const int end_hint = causal ? (pos_hint + T) : pos_hint;
    const int eff_len = (sw_win > 0 && end_hint > sw_win) ? sw_win : std::max(1, end_hint);
    if (T <= 16 && eff_len < 192) return false; // caller uses scalar kernel (faster < 192 keys)

    const int total_tiles = (eff_len + kKT - 1) / kKT;
    int splits = 1;
    int split_stride = 1;
    if (T <= 16) {
        split_stride = 64;
        int base_ctas = (hpk == 16) ? ((T + 7) / 8 * n_kv) : ((T + 15) / 16 * n_kv);
        if (total_tiles >= 2 && base_ctas < 64) {
            int want = (68 + base_ctas - 1) / base_ctas;
            splits = std::min(want, std::min(total_tiles, split_stride));
        }
        if (eff_len >= 8192) {
            splits = std::max(splits, std::min(split_stride, std::min(total_tiles, 64)));
        } else if (eff_len >= 2048) {
            splits = std::max(splits, std::min(split_stride, std::min(total_tiles, (hpk == 16 ? 32 : 16))));
        }
        if (splits < 1) splits = 1;
    } else {
        // Chunked prefill (T = 17..64, kWarps = 8 -> up to 8 CTAs on x)
        split_stride = 8;
        if (eff_len >= 16384)     splits = std::min(8, total_tiles);
        else if (eff_len >= 4096) splits = std::min(4, total_tiles);
        else if (eff_len >= 1024) splits = std::min(2, total_tiles);
        if (splits < 1) splits = 1;
    }

    float* dst = (splits == 1) ? out : part_o;
    if (hpk == 16) {
        if (T <= 1) {
            dim3 g(1, n_kv, splits);
            if (causal) k_gqa_splitk_sm75<1, 16, true><<<g, 32, 0, stream>>>(q, cache_k, cache_v, dst, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale, splits, split_stride);
            else        k_gqa_splitk_sm75<1, 16, false><<<g, 32, 0, stream>>>(q, cache_k, cache_v, dst, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale, splits, split_stride);
        } else if (T <= 4) {
            dim3 g(1, n_kv, splits);
            if (causal) k_gqa_splitk_sm75<4, 16, true><<<g, 128, 0, stream>>>(q, cache_k, cache_v, dst, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale, splits, split_stride);
            else        k_gqa_splitk_sm75<4, 16, false><<<g, 128, 0, stream>>>(q, cache_k, cache_v, dst, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale, splits, split_stride);
        } else {
            dim3 g((T + 7) / 8, n_kv, splits);
            if (causal) k_gqa_splitk_sm75<8, 16, true><<<g, 256, 0, stream>>>(q, cache_k, cache_v, dst, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale, splits, split_stride);
            else        k_gqa_splitk_sm75<8, 16, false><<<g, 256, 0, stream>>>(q, cache_k, cache_v, dst, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale, splits, split_stride);
        }
    } else if (hpk == 4) {
        dim3 g((T + 15) / 16, n_kv, splits);
        if (causal) k_gqa_splitk_sm75<4, 4, true><<<g, 128, 0, stream>>>(q, cache_k, cache_v, dst, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale, splits, split_stride);
        else        k_gqa_splitk_sm75<4, 4, false><<<g, 128, 0, stream>>>(q, cache_k, cache_v, dst, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, scale, splits, split_stride);
    } else {
        return false;
    }
    if (splits > 1) {
        k_gqa_split_reduce_sm75<<<dim3(n_head, T), 128, 0, stream>>>(part_o, part_m, part_l, out, n_head, splits, split_stride);
    }
    return true;
}

} // namespace muse_attn
