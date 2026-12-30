// muse_tp2_df.cu - Zero-NCCL True TP=2 Muse-Glimmer-1.5-30B + TP=2 DFlash2 (+ selector_chain15)
// Target hardware: 2x RTX 2080 Ti 22G (SM75, NVLink NV2)
// Supports:
//   - Ping-pong NVLink FP32 AllReduce (race-free under inter-GPU skew)
//   - Exact scaled+softcapped Top-16 merge across TP=2 LM head shards
//   - DFlash2 fused selector_chain15 (BF16 pred/succ + FP16 hidden gate)
//   - Correct sliding-window ring wraparound beyond 2048 tokens (df_d_kv_len = df_pos0 + M)
//   - Up to 262,144-token context (full FP16 KV on 13 global layers, 1.625 GiB/GPU)
//   - CLI benchmark mode AND persistent --stdio-server mode for Python HTTP/OpenAI wrapper
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <sstream>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <stdexcept>
#include <atomic>
#include <csignal>
#include <thread>

#include "glimmer_gguf.hpp"
#include "glimmer_kernels.cuh"
#include "glimmer_tiled_sm86.cuh"
#include "muse_attn_sm75.cuh"

using namespace strata::glimmer;

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERR %s:%d: %s (%s)\n", __FILE__, __LINE__, cudaGetErrorString(_e), #x); \
        std::exit(1); \
    } \
} while (0)

#define CB(x) do { \
    cublasStatus_t _s = (x); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "CUBLAS ERR %s:%d: %d (%s)\n", __FILE__, __LINE__, (int)_s, #x); \
        std::exit(1); \
    } \
} while (0)

static constexpr int H = 6656;
static constexpr int I_FULL = 19968;
static constexpr int I_HALF = 9984;          // 39 * 256
static constexpr int NH_FULL = 32;
static constexpr int NH_HALF = 16;
static constexpr int NKV_HALF = 1;           // Target: 2 KV heads -> 1/GPU
static constexpr int DF_NKV_HALF = 4;        // Draft: 8 KV heads -> 4/GPU
static constexpr int DF_KV_DIM_HALF = DF_NKV_HALF * 128; // 512
static constexpr int DF_LAYERS = 5;
static constexpr int DF_BLOCK = 16;
static constexpr int DF_STEPS = 15;
static constexpr int DF_CONV_OUT = 1664;
static constexpr int DF_SEL_RANK = 256;
static constexpr int DF_TOPK_SPLITS = 16;
static constexpr int DF_TAP_LAYERS[5] = {1, 13, 25, 37, 49}; // 0-indexed (GGUF target_layers=[2,14,26,38,50])
static constexpr int32_t DF_MASK_TOKEN = 201818;
static constexpr int HD = 128;
static constexpr int QDIM_HALF = NH_HALF * HD; // 2048
static constexpr int V_FULL = 202048;
static constexpr int V_HALF = 101024;
static constexpr int N_LAYERS = 52;
static constexpr int SW_WIN = 2048;
static constexpr float RMS_EPS = 1e-5f;
static constexpr float POST_EPS = 1e-8f;
static constexpr float ROPE_BASE = 500000.0f;
static constexpr float LOGIT_SCALE = 0.1961161345243454f;
static constexpr float LOGIT_SOFTCAP = 20.0f;
static constexpr size_t Q4K_BLOCK_BYTES = 144;
static constexpr int MAX_T = 64;
static constexpr int MAX_GPU_SLOTS = 2;

static volatile sig_atomic_t g_abort_req = 0;

// Ping-pong NVLink FP32 AllReduce (double-buffered by step & 1, race-free under inter-GPU skew).
__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
    uint32_t r;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(r) : "l"(p) : "memory");
    return r;
}

__global__ void k_nvlink_ar_fp32(
    const float* __restrict__ my_part,
    const float* __restrict__ peer_part,
    float* __restrict__ my_out,
    uint32_t* __restrict__ my_flag,
    const uint32_t* __restrict__ peer_flag,
    uint32_t step, int n4) {
    if (threadIdx.x == 0) {
        st_release_sys_u32(my_flag, step);
        while (ld_acquire_sys_u32(peer_flag) < step) {}
    }
    __syncthreads();
    const float4* a = reinterpret_cast<const float4*>(my_part);
    const float4* b = reinterpret_cast<const float4*>(peer_part);
    float4* c = reinterpret_cast<float4*>(my_out);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 va = a[i];
        float4 vb = b[i];
        c[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
}

// Signal that peer-readable buffer (e.g., GPU1 top-16 cands) is ready over NVLink.
__global__ void k_nvlink_signal(uint32_t* flag, uint32_t step) {
    if (threadIdx.x == 0) {
        st_release_sys_u32(flag, step);
    }
}

// Merge GPU0's top-16 (ids 0..V_HALF-1) and GPU1's top-16 (ids shifted +V_HALF) per row.
// Launch: <<<15, 32, 0, stream0>>>
__global__ void k_merge_topk16_tp2(
    const kernels::DraftCand* __restrict__ c0,
    const uint8_t* __restrict__ n0,
    const kernels::DraftCand* __restrict__ c1,
    const uint8_t* __restrict__ n1,
    kernels::DraftCand* __restrict__ out,
    uint8_t* __restrict__ out_cnt,
    const uint32_t* __restrict__ peer_flag,
    uint32_t step,
    int n_active_rows,
    int id_offset) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    if (row >= n_active_rows) {
        if (lane == 0) out_cnt[row] = 0;
        if (lane < 16) out[row * 16 + lane] = {-INFINITY, 0};
        return;
    }
    if (lane == 0) {
        while (ld_acquire_sys_u32(peer_flag) < step) {}
    }
    __syncwarp();

    // Load 16 candidates from GPU0 (lanes 0..15) and 16 from GPU1 (lanes 16..31)
    const int is_p1 = (lane >= 16) ? 1 : 0;
    const int src_i = lane & 15;
    const int cnt = is_p1 ? (int)n1[row] : (int)n0[row];
    bool valid = (src_i < cnt);
    kernels::DraftCand my_c = valid
        ? (is_p1 ? c1[row * 16 + src_i] : c0[row * 16 + src_i])
        : kernels::DraftCand{-INFINITY, 0};
    if (valid && is_p1) my_c.id += id_offset;
    if (valid && (isnan(my_c.score) || isinf(my_c.score))) {
        if (isnan(my_c.score)) valid = false;
    }

    uint8_t merged = 0;
    for (int k = 0; k < 16; ++k) {
        int bval = valid ? 1 : 0;
        float bv = my_c.score;
        int bi = my_c.id;
        int bl = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            int oval = __shfl_xor_sync(0xffffffffu, bval, off);
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            int ol = __shfl_xor_sync(0xffffffffu, bl, off);
            if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                bval = oval; bv = ov; bi = oi; bl = ol;
            }
        }
        if (lane == 0) {
            if (bval) { out[row * 16 + k] = {bv, bi}; ++merged; }
            else      { out[row * 16 + k] = {-INFINITY, 0}; }
        }
        if (bval && lane == bl) valid = false;
    }
    if (lane == 0) out_cnt[row] = merged;
}

__global__ void k_set_i32(int32_t* p, int32_t v) { *p = v; }

__global__ void k_bf16_to_f16(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__bfloat162float(src[i]));
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// Fast exact argmax (monotonic softcap preserves argmax, so raw logits give exact same token).
__global__ void k_argmax_rows_val_idx(const float* __restrict__ logits, int V, float* out_val, int32_t* out_idx, int offset) {
    const int row = blockIdx.x;
    const float* x = logits + (size_t)row * V;
    __shared__ float sv[32];
    __shared__ int si[32];
    float best_v = -1e30f; int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = x[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < 32) ? sv[lane] : -1e30f;
        best_i = (lane < 32) ? si[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { out_val[row] = best_v; out_idx[row] = best_i + offset; }
    }
}

// Extract top-K scaled+softcapped candidates from each GPU's logit shard for temperature sampling.
// Launch: <<<rows, 256, 0, stream>>>
// Actually reuse k_logits_epilogue_topk16 via launch_logits_epilogue_topk16 (already fast & exact!).

__device__ __forceinline__ float q4k_elem(const uint8_t* blk, int idx) {
    const half2 dm = *reinterpret_cast<const half2*>(blk);
    const float d = __low2float(dm), dmin = __high2float(dm);
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    const int sb = idx >> 5, in_sb = idx & 31;
    uint8_t s_val, m_val;
    if (sb < 4) { s_val = sc[sb] & 63; m_val = sc[sb + 4] & 63; }
    else {
        s_val = (sc[sb + 4] & 0x0F) | ((sc[sb - 4] >> 6) << 4);
        m_val = (sc[sb + 4] >> 4)   | ((sc[sb]     >> 6) << 4);
    }
    const int grp = sb >> 1;
    const uint8_t qbyte = qs[grp * 32 + in_sb];
    const float q = static_cast<float>((sb & 1) ? (qbyte >> 4) : (qbyte & 0x0F));
    return d * static_cast<float>(s_val) * q - dmin * static_cast<float>(m_val);
}

__global__ void k_gather_embed_q4k(
    const uint8_t* __restrict__ table, const int32_t* __restrict__ ids,
    float* __restrict__ out, int n_embd, int vocab, bool rms_norm, float eps) {
    const int t = blockIdx.x;
    int32_t tid = ids[t];
    if (tid < 0) tid = 0; if (tid >= vocab) tid = vocab - 1;
    const int n_blks = n_embd >> 8;
    const uint8_t* row = table + (size_t)tid * (size_t)n_blks * 144u;
    float* y = out + (size_t)t * n_embd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float v = q4k_elem(row + (i >> 8) * 144, i & 255);
        y[i] = v;
        if (rms_norm) ss += v * v;
    }
    if (!rms_norm) return;
    __shared__ float s_warp[16];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        ss = (lane < 16) ? s_warp[lane] : 0.0f;
        for (int off = 8; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
        if (lane == 0) s_warp[0] = rsqrtf(ss / (float)n_embd + eps);
    }
    __syncthreads();
    float inv = s_warp[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) y[i] *= inv;
}

struct TargetLayer {
    void *wq=0, *wk=0, *wv=0, *wgate=0, *wo=0, *wffn_gate=0, *wffn_up=0, *wffn_down=0;
    float *attn_norm=0, *post_attn_norm=0, *ffn_norm=0, *post_ffn_norm=0, *q_norm=0, *k_norm=0;
    __half *cache_k=0, *cache_v=0;
    __half *slot_k[MAX_GPU_SLOTS]={0,0}, *slot_v[MAX_GPU_SLOTS]={0,0};
    bool use_rope = true;
};

struct DraftLayer {
    void *wq=0, *wk=0, *wv=0, *wo=0, *wffn_gate=0, *wffn_up=0, *wffn_down=0;
    __half *attn_conv_proj_f16=0, *ffn_conv_proj_f16=0;
    float *attn_conv_base=0, *ffn_conv_base=0;
    float *attn_norm=0, *ffn_norm=0, *q_norm=0, *k_norm=0;
    __half *cache_k=0, *cache_v=0;
    __half *slot_k[MAX_GPU_SLOTS]={0,0}, *slot_v[MAX_GPU_SLOTS]={0,0};
};

struct DevCtx {
    int dev = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    TargetLayer layers[N_LAYERS];
    void* output_weight = nullptr;
    void* tok_embd = nullptr;
    float* output_norm = nullptr;

    void* df_fc = nullptr;
    float* df_hidden_norm = nullptr;
    float* df_output_norm = nullptr;
    float* df_mask_emb = nullptr;
    DraftLayer df_layers[DF_LAYERS];

    // Selector (resident on GPU0 only: ~210 MB total)
    __half* df_sel_hidden_f16 = nullptr;
    __nv_bfloat16* df_sel_pred = nullptr;
    __nv_bfloat16* df_sel_succ = nullptr;

    int32_t *d_ids=0, *d_pos=0, *df_d_kv_len=0, *df_anchor=0, *best_idx=0;
    float *res=0, *x_norm=0, *branch[2]={0,0}, *branch_sum=0;
    void *q8_1=0, *ffn_q8_1=0, *df_fc_q8_1=0;
    float *q=0, *k=0, *v=0, *attn_gate=0, *attn_out=0;
    float *attn_part_o=0, *attn_part_m=0, *attn_part_l=0;
    float *part_buf=0; size_t part_floats=0;
    float *logits=0, *best_val=0;
    uint32_t* ar_flag = nullptr; uint32_t ar_step = 0;
    uint32_t* cands_flag = nullptr; uint32_t cands_step = 0;

    float *taps=0, *df_ctx=0, *df_x=0, *df_norm=0, *df_delta=0, *df_gate=0;
    __half *df_x_f16=0, *df_delta_f16=0;

    // Top-16 candidates & selector buffers
    kernels::DraftCand *topk_part=0, *df_cands=0, *df_cands_merged=0;
    uint8_t *topk_part_cnt=0, *df_cand_cnt=0, *df_cand_cnt_merged=0;
    int32_t *df_out_ids=0;
    float *df_cand_q=0;

    int32_t *h_best_idx=0, *h_df_ids=0;
    float *h_best_val=0;
    kernels::DraftCand *h_cands=0;
    uint8_t *h_cand_cnt=0;
};

static void* load_q4k_row_slice_tiled(GgufReader& r, const std::string& name, int K, int row0, int rows_out, int dev, cudaStream_t s) {
    size_t sidx = 0;
    const auto* ti = r.find_tensor(name, &sidx);
    if (!ti || ti->qtype != 12) throw std::runtime_error("missing/non-Q4_K: " + name);
    const size_t row_bytes = (size_t)(K / 256) * Q4K_BLOCK_BYTES;
    const size_t bytes = (size_t)rows_out * row_bytes;
    const uint8_t* src = r.shard(sidx).tensor_ptr(*ti) + (size_t)row0 * row_bytes;
    CK(cudaSetDevice(dev));
    void *raw=0, *tiled=0;
    CK(cudaMalloc(&raw, bytes)); CK(cudaMalloc(&tiled, bytes));
    CK(cudaMemcpyAsync(raw, src, bytes, cudaMemcpyHostToDevice, s));
    if (!tiled86::launch_repack_to_tiled(tiled86::kQ4K, raw, tiled, K, rows_out, s)) throw std::runtime_error("repack failed: " + name);
    CK(cudaStreamSynchronize(s)); CK(cudaFree(raw));
    return tiled;
}

static void* load_q4k_col_slice_tiled(GgufReader& r, const std::string& name, int N, int K_total, int k0, int k_out, int dev, cudaStream_t s) {
    size_t sidx = 0;
    const auto* ti = r.find_tensor(name, &sidx);
    if (!ti || ti->qtype != 12) throw std::runtime_error("missing/non-Q4_K: " + name);
    const size_t src_row_bytes = (size_t)(K_total / 256) * Q4K_BLOCK_BYTES;
    const size_t dst_row_bytes = (size_t)(k_out / 256) * Q4K_BLOCK_BYTES;
    const size_t col_off_bytes = (size_t)(k0 / 256) * Q4K_BLOCK_BYTES;
    const size_t bytes = (size_t)N * dst_row_bytes;
    const uint8_t* src = r.shard(sidx).tensor_ptr(*ti) + col_off_bytes;
    std::vector<uint8_t> hbuf(bytes);
    for (int row = 0; row < N; ++row)
        std::memcpy(hbuf.data() + (size_t)row * dst_row_bytes, src + (size_t)row * src_row_bytes, dst_row_bytes);
    CK(cudaSetDevice(dev));
    void *raw=0, *tiled=0;
    CK(cudaMalloc(&raw, bytes)); CK(cudaMalloc(&tiled, bytes));
    CK(cudaMemcpyAsync(raw, hbuf.data(), bytes, cudaMemcpyHostToDevice, s));
    if (!tiled86::launch_repack_to_tiled(tiled86::kQ4K, raw, tiled, k_out, N, s)) throw std::runtime_error("repack failed: " + name);
    CK(cudaStreamSynchronize(s)); CK(cudaFree(raw));
    return tiled;
}

static float* load_f32_vec(GgufReader& r, const std::string& name, int n, int offset, int dev) {
    size_t sidx = 0;
    const auto* ti = r.find_tensor(name, &sidx);
    if (!ti || ti->qtype != 0) throw std::runtime_error("missing/non-F32: " + name);
    const float* src = reinterpret_cast<const float*>(r.shard(sidx).tensor_ptr(*ti)) + offset;
    CK(cudaSetDevice(dev));
    float* p = nullptr;
    CK(cudaMalloc(&p, (size_t)n * sizeof(float)));
    CK(cudaMemcpy(p, src, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    return p;
}

static __half* load_bf16_as_f16(GgufReader& r, const std::string& name, size_t n, int dev, cudaStream_t s) {
    size_t sidx = 0;
    const auto* ti = r.find_tensor(name, &sidx);
    if (!ti || ti->qtype != 30) throw std::runtime_error("missing/non-BF16: " + name);
    const uint8_t* src = r.shard(sidx).tensor_ptr(*ti);
    CK(cudaSetDevice(dev));
    void* tmp = nullptr; __half* out = nullptr;
    CK(cudaMalloc(&tmp, n * 2)); CK(cudaMalloc(&out, n * 2));
    CK(cudaMemcpyAsync(tmp, src, n * 2, cudaMemcpyHostToDevice, s));
    k_bf16_to_f16<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(reinterpret_cast<const __nv_bfloat16*>(tmp), out, n);
    CK(cudaStreamSynchronize(s)); CK(cudaFree(tmp));
    return out;
}

static __nv_bfloat16* load_bf16_raw(GgufReader& r, const std::string& name, size_t n, int dev, cudaStream_t s) {
    size_t sidx = 0;
    const auto* ti = r.find_tensor(name, &sidx);
    if (!ti || ti->qtype != 30) throw std::runtime_error("missing/non-BF16: " + name);
    const uint8_t* src = r.shard(sidx).tensor_ptr(*ti);
    CK(cudaSetDevice(dev));
    __nv_bfloat16* out = nullptr;
    CK(cudaMalloc(&out, n * 2));
    CK(cudaMemcpyAsync(out, src, n * 2, cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
    return out;
}

static void proj_f16_cublas(DevCtx& c, const __half* W_rowmajor_NK, const float* X_rowmajor_MK, float* Y_rowmajor_MN, int M, int N, int K) {
    k_f32_to_f16<<<(unsigned)((M * K + 255) / 256), 256, 0, c.stream>>>(X_rowmajor_MK, c.df_x_f16, M * K);
    const float alpha = 1.0f, beta = 0.0f;
    CB(cublasGemmEx(c.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, K, &alpha,
                    W_rowmajor_NK, CUDA_R_16F, K,
                    c.df_x_f16, CUDA_R_16F, K,
                    &beta,
                    c.df_delta_f16, CUDA_R_16F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    k_f16_to_f32<<<(unsigned)((M * N + 255) / 256), 256, 0, c.stream>>>(c.df_delta_f16, Y_rowmajor_MN, M * N);
}

static void proj_q4k(DevCtx& ctx, void* W, void* xq8, float* Y, int K, int N, int T) {
    if (T <= 3) {
        if (!tiled86::launch_q4k_tiled_gemv(W, xq8, Y, K, N, T, ctx.stream)) throw std::runtime_error("gemv failed");
    } else {
        if (!tiled86::launch_q4k_tiled_tc(W, xq8, Y, ctx.part_buf, ctx.part_floats, K, N, T, ctx.stream)) throw std::runtime_error("tc failed");
    }
}

static inline float* cur_branch(DevCtx& c) {
    return c.branch[(c.ar_step + 1) & 1];
}

static void allreduce_branch(DevCtx ctxs[2], int n_elems) {
    const uint32_t step = ++ctxs[0].ar_step;
    ctxs[1].ar_step = step;
    const int slot = step & 1;
    for (int d = 0; d < 2; ++d) {
        CK(cudaSetDevice(d));
        k_nvlink_ar_fp32<<<1, 1024, 0, ctxs[d].stream>>>(
            ctxs[d].branch[slot], ctxs[1 - d].branch[slot], ctxs[d].branch_sum,
            ctxs[d].ar_flag, ctxs[1 - d].ar_flag, step, n_elems / 4);
    }
}

static bool g_use_attn75 = true;
static bool g_prof_pp = false;
static void forward_target_tp2(DevCtx ctxs[2], int T, int kv_cap, int pos_hint, bool capture_taps, int logit_rows, bool want_topk16 = false) {
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const bool prof = g_prof_pp && (T >= 32);
    double t_qkv = 0, t_attn = 0, t_wo = 0, t_ar1 = 0, t_gu = 0, t_dn = 0, t_ar2 = 0, t_res = 0;
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    auto sync0 = [&]() { CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(ctxs[0].stream)); CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(ctxs[1].stream)); };
    for (int d = 0; d < 2; ++d) {
        auto& c = ctxs[d];
        CK(cudaSetDevice(d));
        k_gather_embed_q4k<<<T, 512, 0, c.stream>>>(static_cast<const uint8_t*>(c.tok_embd), c.d_ids, c.res, H, V_FULL, true, RMS_EPS);
        kernels::launch_rmsnorm_q8_1(c.res, c.layers[0].attn_norm, c.x_norm, reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), T, H, RMS_EPS, c.stream);
    }
    int next_tap = 0;
    for (int l = 0; l < N_LAYERS; ++l) {
        double a0 = 0;
        if (prof) { sync0(); a0 = now_ms(); }
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d]; auto& lw = c.layers[l];
            CK(cudaSetDevice(d));
            if (T >= 4) {
                tiled86::launch_q4k_tiled_multi_tc(lw.wq, c.q, QDIM_HALF, lw.wgate, c.attn_gate, QDIM_HALF,
                                                   lw.wk, c.k, HD, lw.wv, c.v, HD, c.q8_1, H, T, c.stream);
            } else {
                proj_q4k(c, lw.wq, c.q8_1, c.q, H, QDIM_HALF, T);
                proj_q4k(c, lw.wk, c.q8_1, c.k, H, HD, T);
                proj_q4k(c, lw.wv, c.q8_1, c.v, H, HD, T);
                proj_q4k(c, lw.wgate, c.q8_1, c.attn_gate, H, QDIM_HALF, T);
            }
        }
        if (prof) { sync0(); double a1 = now_ms(); t_qkv += a1 - a0; a0 = a1; }
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d]; auto& lw = c.layers[l];
            CK(cudaSetDevice(d));
            kernels::k_qk_norm_rope_kv<<<dim3(NH_HALF + NKV_HALF, T), HD / 2, 0, c.stream>>>(
                c.q, c.k, c.v, lw.q_norm, lw.k_norm, lw.cache_k, lw.cache_v,
                c.d_pos, kv_cap, NH_HALF, NKV_HALF, HD, RMS_EPS, ROPE_BASE, lw.use_rope, kv_cap, true);
            if (!(g_use_attn75 && muse_attn::launch_gqa_sm75(
                    c.q, lw.cache_k, lw.cache_v, c.attn_out,
                    c.attn_part_o, c.attn_part_m, c.attn_part_l,
                    c.d_pos, pos_hint, T, NH_HALF, NKV_HALF,
                    lw.use_rope ? SW_WIN : 0, kv_cap, true, attn_scale, c.stream))) {
                kernels::k_gqa_attention_fp16_w<<<dim3(NH_HALF, T), 256, 0, c.stream>>>(
                    c.q, lw.cache_k, lw.cache_v, c.attn_out,
                    c.d_pos, NH_HALF, NKV_HALF, HD, lw.use_rope ? SW_WIN : 0, kv_cap, true, attn_scale);
            }
        }
        if (prof) { sync0(); double a1 = now_ms(); t_attn += a1 - a0; a0 = a1; }
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d]; auto& lw = c.layers[l];
            CK(cudaSetDevice(d));
            kernels::launch_attn_gate_quant_q8_1(c.attn_out, c.attn_gate, reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), T * QDIM_HALF, c.stream);
            proj_q4k(c, lw.wo, c.q8_1, cur_branch(c), QDIM_HALF, H, T);
        }
        if (prof) { sync0(); double a1 = now_ms(); t_wo += a1 - a0; a0 = a1; }
        allreduce_branch(ctxs, T * H);
        if (prof) { sync0(); double a1 = now_ms(); t_ar1 += a1 - a0; a0 = a1; }
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d]; auto& lw = c.layers[l];
            CK(cudaSetDevice(d));
            kernels::launch_residual_rmsnorm_q8_1(c.res, c.branch_sum, lw.post_attn_norm, lw.ffn_norm, c.x_norm,
                                                  reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), T, H, POST_EPS, RMS_EPS, c.stream);
            tiled86::launch_q4k_tiled_ffn_gu_tc(lw.wffn_gate, lw.wffn_up, c.q8_1, c.ffn_q8_1, H, I_HALF, T, c.stream);
        }
        if (prof) { sync0(); double a1 = now_ms(); t_gu += a1 - a0; a0 = a1; }
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d]; auto& lw = c.layers[l];
            CK(cudaSetDevice(d));
            if (T <= 3) tiled86::launch_q4k_tiled_gemv(lw.wffn_down, c.ffn_q8_1, cur_branch(c), I_HALF, H, T, c.stream);
            else        tiled86::launch_q4k_tiled_tc(lw.wffn_down, c.ffn_q8_1, cur_branch(c), c.part_buf, c.part_floats, I_HALF, H, T, c.stream);
        }
        if (prof) { sync0(); double a1 = now_ms(); t_dn += a1 - a0; a0 = a1; }
        allreduce_branch(ctxs, T * H);
        if (prof) { sync0(); double a1 = now_ms(); t_ar2 += a1 - a0; a0 = a1; }
        const bool is_tap = capture_taps && (next_tap < 5) && (l == DF_TAP_LAYERS[next_tap]);
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d];
            CK(cudaSetDevice(d));
            const float* next_w = (l + 1 < N_LAYERS) ? c.layers[l + 1].attn_norm : c.output_norm;
            kernels::launch_residual_rmsnorm_q8_1(c.res, c.branch_sum, c.layers[l].post_ffn_norm, next_w, c.x_norm,
                                                  reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), T, H, POST_EPS, RMS_EPS, c.stream);
            if (is_tap) {
                CK(cudaMemcpy2DAsync(c.taps + (size_t)next_tap * H, 5ULL * H * 4,
                                     c.res, (size_t)H * 4, (size_t)H * 4, (size_t)T,
                                     cudaMemcpyDeviceToDevice, c.stream));
            }
        }
        if (prof) { sync0(); t_res += now_ms() - a0; }
        if (is_tap) ++next_tap;
    }
    if (prof) {
        static int pc = 0;
        if (pc < 3) {
            fprintf(stderr, "[prof-pp T=%d pos=%d] qkv=%.2f attn=%.2f wo=%.2f ar1=%.2f gu=%.2f dn=%.2f ar2=%.2f res=%.2f sum=%.2f ms\n",
                    T, pos_hint, t_qkv, t_attn, t_wo, t_ar1, t_gu, t_dn, t_ar2, t_res,
                    t_qkv + t_attn + t_wo + t_ar1 + t_gu + t_dn + t_ar2 + t_res);
            ++pc;
        }
    }
    if (logit_rows > 0) {
        const int off = (T - logit_rows);
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d];
            CK(cudaSetDevice(d));
            const void* xq_ptr = static_cast<const uint8_t*>(c.q8_1) + (size_t)off * (H / 32) * 36;
            proj_q4k(c, c.output_weight, const_cast<void*>(xq_ptr), c.logits, H, V_HALF, logit_rows);
            if (want_topk16) {
                kernels::launch_logits_epilogue_topk16(
                    c.logits, c.topk_part, c.topk_part_cnt, c.df_cands, c.df_cand_cnt,
                    logit_rows, V_HALF, LOGIT_SCALE, LOGIT_SOFTCAP, c.stream);
            } else {
                k_argmax_rows_val_idx<<<logit_rows, 1024, 0, c.stream>>>(c.logits, V_HALF, c.best_val, c.best_idx, d * V_HALF);
            }
        }
        if (want_topk16) {
            const uint32_t cstep = ++ctxs[0].cands_step;
            ctxs[1].cands_step = cstep;
            CK(cudaSetDevice(1));
            k_nvlink_signal<<<1, 1, 0, ctxs[1].stream>>>(ctxs[1].cands_flag, cstep);
            CK(cudaSetDevice(0));
            k_merge_topk16_tp2<<<logit_rows, 32, 0, ctxs[0].stream>>>(
                ctxs[0].df_cands, ctxs[0].df_cand_cnt,
                ctxs[1].df_cands, ctxs[1].df_cand_cnt,
                ctxs[0].df_cands_merged, ctxs[0].df_cand_cnt_merged,
                ctxs[1].cands_flag, cstep, logit_rows, V_HALF);
        }
    }
}

static void ingest_draft_taps_tp2(DevCtx ctxs[2], int T, int df_pos0, int kv_cap) {
    if (T <= 0) return;
    for (int d = 0; d < 2; ++d) {
        auto& c = ctxs[d];
        CK(cudaSetDevice(d));
        k_set_i32<<<1, 1, 0, c.stream>>>(c.d_pos, df_pos0);
        kernels::launch_quantize_q8_1(c.taps, reinterpret_cast<kernels::Q81BlockRaw*>(c.df_fc_q8_1), T * 5 * H, c.stream);
        proj_q4k(c, c.df_fc, c.df_fc_q8_1, c.df_ctx, 5 * H, H, T);
        kernels::launch_rmsnorm_q8_1(c.df_ctx, c.df_hidden_norm, c.df_ctx, reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), T, H, RMS_EPS, c.stream);
        for (int l = 0; l < DF_LAYERS; ++l) {
            auto& dl = c.df_layers[l];
            proj_q4k(c, dl.wk, c.q8_1, c.k, H, DF_KV_DIM_HALF, T);
            proj_q4k(c, dl.wv, c.q8_1, c.v, H, DF_KV_DIM_HALF, T);
            kernels::k_qk_norm_rope_kv<<<dim3(DF_NKV_HALF, T), HD / 2, 0, c.stream>>>(
                nullptr, c.k, c.v, dl.q_norm, dl.k_norm, dl.cache_k, dl.cache_v,
                c.d_pos, kv_cap, NH_HALF, DF_NKV_HALF, HD, RMS_EPS, ROPE_BASE, true, kv_cap, false);
        }
    }
}

static void draft_propose_tp2(DevCtx ctxs[2], int32_t anchor, int df_pos0, int kv_cap, int draft_k, bool use_selector, int32_t* out_draft_ids) {
    const int M = DF_BLOCK;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int kv_len = df_pos0 + M;
    for (int d = 0; d < 2; ++d) {
        auto& c = ctxs[d];
        CK(cudaSetDevice(d));
        k_set_i32<<<1, 1, 0, c.stream>>>(c.df_anchor, anchor);
        k_set_i32<<<1, 1, 0, c.stream>>>(c.d_pos, df_pos0);
        k_set_i32<<<1, 1, 0, c.stream>>>(c.df_d_kv_len, kv_len);
        k_gather_embed_q4k<<<1, 512, 0, c.stream>>>(static_cast<const uint8_t*>(c.tok_embd), c.df_anchor, c.df_x, H, V_FULL, false, RMS_EPS);
        kernels::k_fill_mask_rows<<<((H >> 2) + 255) / 256, 256, 0, c.stream>>>(c.df_x, c.df_mask_emb, M, H);
        kernels::launch_rmsnorm(c.df_x, c.df_layers[0].attn_norm, c.df_norm, M, H, RMS_EPS, c.stream);
    }
    for (int l = 0; l < DF_LAYERS; ++l) {
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d]; auto& dl = c.df_layers[l];
            CK(cudaSetDevice(d));
            proj_f16_cublas(c, dl.attn_conv_proj_f16, c.df_norm, c.df_delta, M, DF_CONV_OUT, H);
            kernels::launch_dflash_conv_q8_1(c.df_norm, c.df_delta, dl.attn_conv_base, nullptr,
                                             reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), M, H, 0, c.stream);
            tiled86::launch_q4k_tiled_multi_tc(dl.wq, c.q, QDIM_HALF, dl.wk, c.k, DF_KV_DIM_HALF,
                                               dl.wv, c.v, DF_KV_DIM_HALF, nullptr, nullptr, 0, c.q8_1, H, M, c.stream);
            kernels::k_qk_norm_rope_kv<<<dim3(NH_HALF + DF_NKV_HALF, M), HD / 2, 0, c.stream>>>(
                c.q, c.k, c.v, dl.q_norm, dl.k_norm, dl.cache_k, dl.cache_v,
                c.d_pos, kv_cap, NH_HALF, DF_NKV_HALF, HD, RMS_EPS, ROPE_BASE, true, kv_cap, false);
            if (!(g_use_attn75 && muse_attn::launch_gqa_sm75(
                    c.q, dl.cache_k, dl.cache_v, c.attn_out,
                    c.attn_part_o, c.attn_part_m, c.attn_part_l,
                    c.df_d_kv_len, kv_len, M, NH_HALF, DF_NKV_HALF,
                    SW_WIN, kv_cap, false, attn_scale, c.stream))) {
                kernels::k_gqa_attention_fp16_w<<<dim3(NH_HALF, M), 256, 0, c.stream>>>(
                    c.q, dl.cache_k, dl.cache_v, c.attn_out,
                    c.df_d_kv_len, NH_HALF, DF_NKV_HALF, HD, SW_WIN, kv_cap, false, attn_scale);
            }
            kernels::launch_quantize_q8_1(c.attn_out, reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), M * QDIM_HALF, c.stream);
            proj_q4k(c, dl.wo, c.q8_1, cur_branch(c), QDIM_HALF, H, M);
        }
        allreduce_branch(ctxs, M * H);
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d]; auto& dl = c.df_layers[l];
            CK(cudaSetDevice(d));
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(c.df_x, c.branch_sum, c.df_delta, dl.attn_conv_base,
                                                         dl.ffn_norm, c.df_norm, nullptr, M, H, 1, RMS_EPS, c.stream, 0);
            proj_f16_cublas(c, dl.ffn_conv_proj_f16, c.df_norm, c.df_delta, M, DF_CONV_OUT, H);
            kernels::launch_dflash_conv_q8_1(c.df_norm, c.df_delta, dl.ffn_conv_base, nullptr,
                                             reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), M, H, 0, c.stream);
            tiled86::launch_q4k_tiled_ffn_gu_tc(dl.wffn_gate, dl.wffn_up, c.q8_1, c.ffn_q8_1, H, I_HALF, M, c.stream);
            tiled86::launch_q4k_tiled_tc(dl.wffn_down, c.ffn_q8_1, cur_branch(c), c.part_buf, c.part_floats, I_HALF, H, M, c.stream);
        }
        allreduce_branch(ctxs, M * H);
        const bool last = (l == DF_LAYERS - 1);
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d]; auto& dl = c.df_layers[l];
            CK(cudaSetDevice(d));
            const float* next_nw = last ? c.df_output_norm : c.df_layers[l + 1].attn_norm;
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(c.df_x, c.branch_sum, c.df_delta, dl.ffn_conv_base,
                                                         next_nw, c.df_norm,
                                                         last ? reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1) : nullptr,
                                                         M, H, 1, RMS_EPS, c.stream, last ? 1 : 0);
        }
    }

    if (use_selector) {
        // Compute local scaled+softcapped top-16 candidates on each GPU for draft_k rows
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d];
            CK(cudaSetDevice(d));
            proj_q4k(c, c.output_weight, c.q8_1, c.logits, H, V_HALF, draft_k);
            kernels::launch_logits_epilogue_topk16(
                c.logits, c.topk_part, c.topk_part_cnt, c.df_cands, c.df_cand_cnt,
                draft_k, V_HALF, 1.0f, 0.0f, c.stream);
        }
        // Signal GPU1 cands ready & merge on GPU0
        const uint32_t cstep = ++ctxs[0].cands_step;
        ctxs[1].cands_step = cstep;
        CK(cudaSetDevice(1));
        k_nvlink_signal<<<1, 1, 0, ctxs[1].stream>>>(ctxs[1].cands_flag, cstep);

        CK(cudaSetDevice(0));
        auto& c0 = ctxs[0];
        // Run selector_hidden gate projection while/before merge (uses only GPU0 df_norm)
        proj_f16_cublas(c0, c0.df_sel_hidden_f16, c0.df_norm, c0.df_gate, draft_k, DF_SEL_RANK, H);
        k_merge_topk16_tp2<<<DF_STEPS, 32, 0, c0.stream>>>(
            c0.df_cands, c0.df_cand_cnt,
            ctxs[1].df_cands, ctxs[1].df_cand_cnt,
            c0.df_cands_merged, c0.df_cand_cnt_merged,
            ctxs[1].cands_flag, cstep, draft_k, V_HALF);
        kernels::launch_dflash_selector_chain15(
            c0.df_sel_pred, c0.df_sel_succ,
            c0.df_cands_merged, c0.df_gate, c0.df_out_ids, c0.df_cand_q, c0.df_anchor,
            DF_SEL_RANK, V_FULL, c0.df_cand_cnt_merged, c0.stream);
        CK(cudaMemcpyAsync(c0.h_df_ids, c0.df_out_ids, (draft_k + 1) * 4, cudaMemcpyDeviceToHost, c0.stream));
        CK(cudaStreamSynchronize(c0.stream));
        for (int i = 0; i < draft_k; ++i) out_draft_ids[i] = c0.h_df_ids[1 + i];
    } else {
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d];
            CK(cudaSetDevice(d));
            proj_q4k(c, c.output_weight, c.q8_1, c.logits, H, V_HALF, draft_k);
            k_argmax_rows_val_idx<<<draft_k, 1024, 0, c.stream>>>(c.logits, V_HALF, c.best_val, c.best_idx, d * V_HALF);
            CK(cudaMemcpyAsync(c.h_best_val, c.best_val, draft_k * 4, cudaMemcpyDeviceToHost, c.stream));
            CK(cudaMemcpyAsync(c.h_best_idx, c.best_idx, draft_k * 4, cudaMemcpyDeviceToHost, c.stream));
        }
        CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(ctxs[0].stream));
        CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(ctxs[1].stream));
        for (int i = 0; i < draft_k; ++i) {
            out_draft_ids[i] = (ctxs[0].h_best_val[i] >= ctxs[1].h_best_val[i])
                                   ? ctxs[0].h_best_idx[i] : ctxs[1].h_best_idx[i];
        }
    }
}

static void pick_rows_argmax(DevCtx ctxs[2], int n, int32_t* out) {
    CK(cudaSetDevice(0));
    CK(cudaMemcpyAsync(ctxs[0].h_best_val, ctxs[0].best_val, n * 4, cudaMemcpyDeviceToHost, ctxs[0].stream));
    CK(cudaMemcpyAsync(ctxs[0].h_best_idx, ctxs[0].best_idx, n * 4, cudaMemcpyDeviceToHost, ctxs[0].stream));
    CK(cudaSetDevice(1));
    CK(cudaMemcpyAsync(ctxs[1].h_best_val, ctxs[1].best_val, n * 4, cudaMemcpyDeviceToHost, ctxs[1].stream));
    CK(cudaMemcpyAsync(ctxs[1].h_best_idx, ctxs[1].best_idx, n * 4, cudaMemcpyDeviceToHost, ctxs[1].stream));
    CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(ctxs[0].stream));
    CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(ctxs[1].stream));
    for (int i = 0; i < n; ++i)
        out[i] = (ctxs[0].h_best_val[i] >= ctxs[1].h_best_val[i]) ? ctxs[0].h_best_idx[i] : ctxs[1].h_best_idx[i];
}

// Simple xorshift64* PRNG for temperature/top_p/top_k sampling over merged top-16 candidates.
struct SamplerState {
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    float next_u01() {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return (float)((rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
    }
};

static int32_t sample_from_topk16(const kernels::DraftCand* cands, int cnt, float temp, float top_p, int top_k, SamplerState& st) {
    if (cnt <= 0) return 0;
    if (temp <= 1e-4f || cnt == 1) return cands[0].id;
    int lim = cnt;
    if (top_k > 0 && top_k < lim) lim = top_k;
    float mx = cands[0].score / temp;
    float probs[16];
    float sum = 0.0f;
    for (int i = 0; i < lim; ++i) {
        float p = std::exp((cands[i].score / temp) - mx);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0f) return cands[0].id;
    for (int i = 0; i < lim; ++i) probs[i] /= sum;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cs = 0.0f;
        int cut = lim;
        for (int i = 0; i < lim; ++i) {
            cs += probs[i];
            if (cs >= top_p) { cut = i + 1; break; }
        }
        lim = cut;
        sum = 0.0f;
        for (int i = 0; i < lim; ++i) sum += probs[i];
        if (sum > 0.0f) for (int i = 0; i < lim; ++i) probs[i] /= sum;
    }
    float r = st.next_u01();
    float cs = 0.0f;
    for (int i = 0; i < lim; ++i) {
        cs += probs[i];
        if (r <= cs) return cands[i].id;
    }
    return cands[lim - 1].id;
}

static void pick_rows_topk16(DevCtx ctxs[2], int n, kernels::DraftCand* out_cands, uint8_t* out_cnt) {
    CK(cudaSetDevice(0));
    CK(cudaMemcpyAsync(out_cands, ctxs[0].df_cands_merged, (size_t)n * 16 * sizeof(kernels::DraftCand), cudaMemcpyDeviceToHost, ctxs[0].stream));
    CK(cudaMemcpyAsync(out_cnt, ctxs[0].df_cand_cnt_merged, (size_t)n, cudaMemcpyDeviceToHost, ctxs[0].stream));
    CK(cudaStreamSynchronize(ctxs[0].stream));
}

// Compute common prefix length between prev_tokens and new prompt tokens (for instant multi-turn KV reuse!)
static int common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const int n = (int)std::min(a.size(), b.size());
    int i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

static void handle_sigint(int) { g_abort_req = 1; }

struct GpuKvSlot {
    int cap = 0;
    int sw_valid_start = 0; // lowest position whose SW+draft KV is materialized (0 for fresh GPU slot)
    uint64_t last_used = 0;
    std::vector<int32_t> tokens;
    int min_valid_reuse() const { return (sw_valid_start == 0) ? 0 : (sw_valid_start + SW_WIN); }
};

struct PinnedHostBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    bool pinned = false;
    PinnedHostBuf() = default;
    PinnedHostBuf(const PinnedHostBuf&) = delete;
    PinnedHostBuf& operator=(const PinnedHostBuf&) = delete;
    PinnedHostBuf(PinnedHostBuf&& o) noexcept : ptr(o.ptr), cap(o.cap), pinned(o.pinned) {
        o.ptr = nullptr; o.cap = 0; o.pinned = false;
    }
    PinnedHostBuf& operator=(PinnedHostBuf&& o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr; cap = o.cap; pinned = o.pinned;
            o.ptr = nullptr; o.cap = 0; o.pinned = false;
        }
        return *this;
    }
    ~PinnedHostBuf() { release(); }
    void release() {
        if (ptr) {
            if (pinned) cudaFreeHost(ptr);
            else std::free(ptr);
            ptr = nullptr; cap = 0; pinned = false;
        }
    }
    void ensure(size_t need) {
        if (ptr && cap >= need) return;
        release();
        const size_t gran = 64ULL * 1024ULL * 1024ULL;
        const size_t alloc_sz = ((need + gran - 1) / gran) * gran;
        void* p = nullptr;
        if (cudaMallocHost(&p, alloc_sz) == cudaSuccess && p) {
            ptr = static_cast<uint8_t*>(p);
            cap = alloc_sz;
            pinned = true;
        } else {
            cudaGetLastError();
            ptr = static_cast<uint8_t*>(std::malloc(need));
            cap = ptr ? need : 0;
            pinned = false;
        }
    }
};

struct HostKvSession {
    std::vector<int32_t> tokens;
    int len = 0;
    int sw_start = 0;
    int min_valid_reuse = 0;
    uint64_t last_used = 0;
    size_t total_bytes = 0;
    PinnedHostBuf buf[2]; // per-GPU pinned DMA buffer: 13 global K+V [0..len) + 39 SW K+V [sw_start..len) + 5 draft K+V [sw_start..len)
};

// Reusable pinned DMA buffer pool (eliminates 400ms+ cudaMallocHost/cudaFreeHost on every SAVE/LOAD swap!)
static std::vector<PinnedHostBuf> g_pinned_pool[2];

static PinnedHostBuf pool_acquire(int d, size_t need) {
    int best = -1;
    size_t best_cap = SIZE_MAX;
    for (int i = 0; i < (int)g_pinned_pool[d].size(); ++i) {
        if (g_pinned_pool[d][i].cap >= need && g_pinned_pool[d][i].cap < best_cap) {
            best_cap = g_pinned_pool[d][i].cap;
            best = i;
        }
    }
    if (best >= 0) {
        PinnedHostBuf b = std::move(g_pinned_pool[d][best]);
        g_pinned_pool[d].erase(g_pinned_pool[d].begin() + best);
        return b;
    }
    if (!g_pinned_pool[d].empty()) {
        g_pinned_pool[d].erase(g_pinned_pool[d].begin());
    }
    PinnedHostBuf b;
    b.ensure(need);
    return b;
}

static void pool_release(int d, PinnedHostBuf&& b) {
    if (!b.ptr) return;
    if (g_pinned_pool[d].size() < 4) {
        g_pinned_pool[d].push_back(std::move(b));
    } else {
        b.release();
    }
}

static void bind_gpu_slot(DevCtx ctxs[2], int slot_idx) {
    for (int d = 0; d < 2; ++d) {
        auto& c = ctxs[d];
        for (int l = 0; l < N_LAYERS; ++l) {
            c.layers[l].cache_k = c.layers[l].slot_k[slot_idx];
            c.layers[l].cache_v = c.layers[l].slot_v[slot_idx];
        }
        for (int l = 0; l < DF_LAYERS; ++l) {
            c.df_layers[l].cache_k = c.df_layers[l].slot_k[slot_idx];
            c.df_layers[l].cache_v = c.df_layers[l].slot_v[slot_idx];
        }
    }
}

static bool is_tier1_match(int old_len, int reuse) {
    if (reuse < 256) return false;
    const int evicted = old_len - reuse;
    return (evicted <= 8192) || ((int64_t)reuse * 4 >= (int64_t)old_len * 3);
}

static size_t calc_host_session_bytes_per_gpu(int len, int sw_start) {
    const int sw_len = len - sw_start;
    const size_t t_row = (size_t)NKV_HALF * HD * 2;
    const size_t d_row = (size_t)DF_NKV_HALF * HD * 2;
    int n_glob = 0, n_sw = 0;
    for (int l = 0; l < N_LAYERS; ++l) { if ((l % 4) == 3) ++n_glob; else ++n_sw; }
    return (size_t)n_glob * 2 * (size_t)len * t_row
         + (size_t)n_sw * 2 * (size_t)sw_len * t_row
         + (size_t)DF_LAYERS * 2 * (size_t)sw_len * d_row;
}

static void save_gpu_slot_to_host(
    DevCtx ctxs[2], int slot_idx, const GpuKvSlot& gslot,
    std::vector<HostKvSession>& host_slots,
    int max_host_slots, size_t max_host_bytes, int sw_save_len, uint64_t tick) {
    const int len = (int)gslot.tokens.size();
    if (len <= 0 || max_host_slots <= 0) return;

    const int sw_start = std::max(gslot.sw_valid_start, std::max(0, len - sw_save_len));
    if (sw_start > 0 && sw_start + SW_WIN > len) return;
    const int sw_len = len - sw_start;
    const size_t per_gpu_bytes = calc_host_session_bytes_per_gpu(len, sw_start);
    if (per_gpu_bytes * 2 > max_host_bytes) return;

    auto t0 = std::chrono::steady_clock::now();
    // Replace existing host session representing the same conversation (avoid duplicates!)
    int replace_idx = -1;
    int best_reuse = 0;
    for (int i = 0; i < (int)host_slots.size(); ++i) {
        int r = common_prefix_len(host_slots[i].tokens, gslot.tokens);
        if (is_tier1_match(host_slots[i].len, r) && r > best_reuse) {
            best_reuse = r;
            replace_idx = i;
        }
    }
    PinnedHostBuf reuse_buf[2];
    if (replace_idx >= 0) {
        reuse_buf[0] = std::move(host_slots[replace_idx].buf[0]);
        reuse_buf[1] = std::move(host_slots[replace_idx].buf[1]);
        host_slots.erase(host_slots.begin() + replace_idx);
    }

    auto total_bytes = [&]() {
        size_t s = 0;
        for (const auto& h : host_slots) s += h.total_bytes;
        return s;
    };
    while (!host_slots.empty() &&
           ((int)host_slots.size() >= max_host_slots || total_bytes() + per_gpu_bytes * 2 > max_host_bytes)) {
        int lru = 0;
        for (int i = 1; i < (int)host_slots.size(); ++i)
            if (host_slots[i].last_used < host_slots[lru].last_used) lru = i;
        if ((!reuse_buf[0].ptr || reuse_buf[0].cap < per_gpu_bytes) && host_slots[lru].buf[0].cap >= per_gpu_bytes) {
            reuse_buf[0] = std::move(host_slots[lru].buf[0]);
            reuse_buf[1] = std::move(host_slots[lru].buf[1]);
        }
        host_slots.erase(host_slots.begin() + lru);
    }

    HostKvSession hs;
    hs.tokens = gslot.tokens;
    hs.len = len;
    hs.sw_start = sw_start;
    hs.min_valid_reuse = (sw_start == 0) ? 0 : (sw_start + SW_WIN);
    hs.last_used = tick;
    hs.total_bytes = per_gpu_bytes * 2;
    hs.buf[0] = std::move(reuse_buf[0]);
    hs.buf[1] = std::move(reuse_buf[1]);
    if (!hs.buf[0].ptr || hs.buf[0].cap < per_gpu_bytes) {
        pool_release(0, std::move(hs.buf[0]));
        hs.buf[0] = pool_acquire(0, per_gpu_bytes);
    }
    if (!hs.buf[1].ptr || hs.buf[1].cap < per_gpu_bytes) {
        pool_release(1, std::move(hs.buf[1]));
        hs.buf[1] = pool_acquire(1, per_gpu_bytes);
    }

    auto copy_dev = [&](int d) {
        CK(cudaSetDevice(d));
        CK(cudaStreamSynchronize(ctxs[d].stream));
        uint8_t* dst = hs.buf[d].ptr;
        const size_t t_row = (size_t)NKV_HALF * HD * 2;
        const size_t d_row = (size_t)DF_NKV_HALF * HD * 2;
        for (int l = 0; l < N_LAYERS; ++l) {
            auto& lw = ctxs[d].layers[l];
            const int start = lw.use_rope ? sw_start : 0;
            const size_t cnt = (size_t)(len - start);
            const size_t bytes = cnt * t_row;
            CK(cudaMemcpyAsync(dst, lw.slot_k[slot_idx] + (size_t)start * NKV_HALF * HD, bytes, cudaMemcpyDeviceToHost, ctxs[d].stream));
            dst += bytes;
            CK(cudaMemcpyAsync(dst, lw.slot_v[slot_idx] + (size_t)start * NKV_HALF * HD, bytes, cudaMemcpyDeviceToHost, ctxs[d].stream));
            dst += bytes;
        }
        for (int l = 0; l < DF_LAYERS; ++l) {
            auto& dl = ctxs[d].df_layers[l];
            const size_t bytes = (size_t)sw_len * d_row;
            CK(cudaMemcpyAsync(dst, dl.slot_k[slot_idx] + (size_t)sw_start * DF_NKV_HALF * HD, bytes, cudaMemcpyDeviceToHost, ctxs[d].stream));
            dst += bytes;
            CK(cudaMemcpyAsync(dst, dl.slot_v[slot_idx] + (size_t)sw_start * DF_NKV_HALF * HD, bytes, cudaMemcpyDeviceToHost, ctxs[d].stream));
            dst += bytes;
        }
        CK(cudaStreamSynchronize(ctxs[d].stream));
    };
    std::thread th0(copy_dev, 0);
    std::thread th1(copy_dev, 1);
    th0.join(); th1.join();

    const bool was_pinned = hs.buf[0].pinned && hs.buf[1].pinned;
    host_slots.push_back(std::move(hs));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[kv-bank] SAVE slot=%d len=%d sw=[%d..%d) %.1f MiB in %.1f ms (pinned=%d host_slots=%zu, used=%.2f GiB)\n",
            slot_idx, len, sw_start, len, (per_gpu_bytes * 2) / 1048576.0, ms,
            was_pinned ? 1 : 0, host_slots.size(), total_bytes() / 1073741824.0);
}

static void restore_host_to_gpu_slot(
    DevCtx ctxs[2], int slot_idx, GpuKvSlot& gslot, HostKvSession&& hs, uint64_t tick) {
    auto t0 = std::chrono::steady_clock::now();
    const int len = hs.len;
    const int sw_start = hs.sw_start;
    const int sw_len = len - sw_start;
    auto copy_dev = [&](int d) {
        CK(cudaSetDevice(d));
        CK(cudaStreamSynchronize(ctxs[d].stream));
        const uint8_t* src = hs.buf[d].ptr;
        const size_t t_row = (size_t)NKV_HALF * HD * 2;
        const size_t d_row = (size_t)DF_NKV_HALF * HD * 2;
        for (int l = 0; l < N_LAYERS; ++l) {
            auto& lw = ctxs[d].layers[l];
            const int start = lw.use_rope ? sw_start : 0;
            const size_t cnt = (size_t)(len - start);
            const size_t bytes = cnt * t_row;
            CK(cudaMemcpyAsync(lw.slot_k[slot_idx] + (size_t)start * NKV_HALF * HD, src, bytes, cudaMemcpyHostToDevice, ctxs[d].stream));
            src += bytes;
            CK(cudaMemcpyAsync(lw.slot_v[slot_idx] + (size_t)start * NKV_HALF * HD, src, bytes, cudaMemcpyHostToDevice, ctxs[d].stream));
            src += bytes;
        }
        for (int l = 0; l < DF_LAYERS; ++l) {
            auto& dl = ctxs[d].df_layers[l];
            const size_t bytes = (size_t)sw_len * d_row;
            CK(cudaMemcpyAsync(dl.slot_k[slot_idx] + (size_t)sw_start * DF_NKV_HALF * HD, src, bytes, cudaMemcpyHostToDevice, ctxs[d].stream));
            src += bytes;
            CK(cudaMemcpyAsync(dl.slot_v[slot_idx] + (size_t)sw_start * DF_NKV_HALF * HD, src, bytes, cudaMemcpyHostToDevice, ctxs[d].stream));
            src += bytes;
        }
        CK(cudaStreamSynchronize(ctxs[d].stream));
    };
    std::thread th0(copy_dev, 0);
    std::thread th1(copy_dev, 1);
    th0.join(); th1.join();

    gslot.tokens = std::move(hs.tokens);
    gslot.sw_valid_start = hs.sw_start;
    gslot.last_used = tick;
    pool_release(0, std::move(hs.buf[0]));
    pool_release(1, std::move(hs.buf[1]));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[kv-bank] LOAD slot=%d len=%d sw=[%d..%d) %.1f MiB in %.1f ms\n",
            slot_idx, len, sw_start, len, hs.total_bytes / 1048576.0, ms);
}

struct GenResult {
    std::vector<int32_t> generated;
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int slot_idx = 0;
    int rounds = 0;
    int accepted = 0;
    double pp_s = 0.0;
    double dec_s = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double tap_ms = 0.0;
    std::string finish_reason = "length";
};

static GenResult run_generate(
    DevCtx ctxs[2],
    GpuKvSlot& gslot,
    int slot_idx,
    const std::vector<int32_t>& prompt,
    int max_tokens,
    int draft_k,
    bool use_selector,
    float temp,
    float top_p,
    int top_k,
    uint64_t seed,
    const std::vector<int32_t>& stop_ids,
    bool stream_tokens,
    bool no_prefix_cache = false) {

    const int slot_cap = gslot.cap;
    bind_gpu_slot(ctxs, slot_idx);
    auto& kv_cache_tokens = gslot.tokens;

    GenResult res;
    res.prompt_tokens = (int)prompt.size();
    res.slot_idx = slot_idx;
    if (prompt.empty()) { res.finish_reason = "stop"; return res; }
    if ((int)prompt.size() >= slot_cap - DF_BLOCK - 2) { res.finish_reason = "length"; return res; }
    const int eff_max_gen = std::min(max_tokens, slot_cap - (int)prompt.size() - DF_BLOCK - 2);
    if (eff_max_gen <= 0) { res.finish_reason = "length"; return res; }

    const bool use_sampling = (temp > 1e-4f);
    SamplerState rng;
    if (seed != 0) rng.rng = seed ^ 0x9e3779b97f4a7c15ULL;
    else rng.rng = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^ 0x517cc1b727220a95ULL;

    auto is_stop = [&](int32_t tok) {
        for (int32_t s : stop_ids) if (tok == s) return true;
        return false;
    };

    // Linear full KV cache for BOTH target (all 52 layers) and draft (all 5 layers)!
    // Any prefix >= gslot.min_valid_reuse is 100% exact and O(1) to roll back (zero ring-buffer loss).
    int reuse = 0;
    if (!no_prefix_cache && !kv_cache_tokens.empty()) {
        reuse = common_prefix_len(kv_cache_tokens, prompt);
        // Must recompute at least the last prompt token so we get fresh logits for token 0.
        if (reuse >= (int)prompt.size()) reuse = (int)prompt.size() - 1;
        if (reuse < gslot.min_valid_reuse()) reuse = 0;
    }
    if (reuse == 0) gslot.sw_valid_start = 0;
    res.reused_tokens = reuse;
    kv_cache_tokens.resize(reuse);

    auto t_pp0 = std::chrono::steady_clock::now();
    int pos = reuse;
    while (pos < (int)prompt.size()) {
        int ch = std::min((int)prompt.size() - pos, MAX_T);
        bool last = (pos + ch == (int)prompt.size());
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaMemcpyAsync(ctxs[d].d_ids, prompt.data() + pos, ch * 4, cudaMemcpyHostToDevice, ctxs[d].stream));
            k_set_i32<<<1, 1, 0, ctxs[d].stream>>>(ctxs[d].d_pos, pos);
        }
        forward_target_tp2(ctxs, ch, slot_cap, pos, true, last ? 1 : 0, last && use_sampling);
        ingest_draft_taps_tp2(ctxs, ch, pos, slot_cap);
        for (int i = 0; i < ch; ++i) kv_cache_tokens.push_back(prompt[pos + i]);
        pos += ch;
    }

    int32_t first_tok = 0;
    if (use_sampling) {
        pick_rows_topk16(ctxs, 1, ctxs[0].h_cands, ctxs[0].h_cand_cnt);
        first_tok = sample_from_topk16(ctxs[0].h_cands, ctxs[0].h_cand_cnt[0], temp, top_p, top_k, rng);
    } else {
        pick_rows_argmax(ctxs, 1, &first_tok);
    }
    res.pp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pp0).count();

    auto emit_tok = [&](int32_t t) {
        if (stream_tokens) {
            printf("TOK %d\n", t);
            fflush(stdout);
        }
    };

    res.generated.push_back(first_tok);
    if (is_stop(first_tok)) {
        res.finish_reason = "stop";
        return res;
    }
    emit_tok(first_tok);

    int32_t anchor = first_tok;
    int32_t draft_ids[DF_BLOCK];
    int32_t verify_in[DF_BLOCK];
    int32_t verify_out[DF_BLOCK];
    double sum_draft_ms = 0, sum_verify_ms = 0, sum_tap_ms = 0;
    g_abort_req = 0;

    auto t_dec0 = std::chrono::steady_clock::now();
    while ((int)res.generated.size() < eff_max_gen && !g_abort_req) {
        const int cur_dk = std::min(draft_k, std::min(eff_max_gen - (int)res.generated.size(), DF_STEPS));
        if (cur_dk <= 0) break;

        auto td0 = std::chrono::steady_clock::now();
        draft_propose_tp2(ctxs, anchor, pos, slot_cap, cur_dk, use_selector, draft_ids);
        auto td1 = std::chrono::steady_clock::now();

        verify_in[0] = anchor;
        for (int i = 0; i < cur_dk; ++i) verify_in[1 + i] = draft_ids[i];
        const int W = cur_dk + 1;
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaMemcpyAsync(ctxs[d].d_ids, verify_in, W * 4, cudaMemcpyHostToDevice, ctxs[d].stream));
            k_set_i32<<<1, 1, 0, ctxs[d].stream>>>(ctxs[d].d_pos, pos);
        }
        forward_target_tp2(ctxs, W, slot_cap, pos, true, W, use_sampling);

        int acc = 0;
        int32_t bonus = 0;
        if (use_sampling) {
            // Greedy-reject speculative verification over target top-16 (exact on top-1 match, fast bonus sampling).
            // For faithful distribution under temp>0, we sample from target row's top-16 at first mismatch or accept if draft matches target argmax/sample.
            pick_rows_topk16(ctxs, W, ctxs[0].h_cands, ctxs[0].h_cand_cnt);
            while (acc < cur_dk) {
                int32_t t_tok = sample_from_topk16(ctxs[0].h_cands + acc * 16, ctxs[0].h_cand_cnt[acc], temp, top_p, top_k, rng);
                if (t_tok == draft_ids[acc]) {
                    res.generated.push_back(draft_ids[acc]);
                    if (is_stop(draft_ids[acc])) { res.finish_reason = "stop"; ++acc; bonus = draft_ids[acc - 1]; break; }
                    emit_tok(draft_ids[acc]);
                    ++acc;
                    if ((int)res.generated.size() >= eff_max_gen) break;
                } else {
                    bonus = t_tok;
                    break;
                }
            }
            if (res.finish_reason != "stop" && acc == cur_dk) {
                bonus = sample_from_topk16(ctxs[0].h_cands + acc * 16, ctxs[0].h_cand_cnt[acc], temp, top_p, top_k, rng);
            }
        } else {
            pick_rows_argmax(ctxs, W, verify_out);
            while (acc < cur_dk && verify_out[acc] == draft_ids[acc]) {
                res.generated.push_back(draft_ids[acc]);
                if (is_stop(draft_ids[acc])) { res.finish_reason = "stop"; ++acc; bonus = draft_ids[acc - 1]; break; }
                emit_tok(draft_ids[acc]);
                ++acc;
                if ((int)res.generated.size() >= eff_max_gen) break;
            }
            if (res.finish_reason != "stop") bonus = verify_out[acc];
        }
        auto td2 = std::chrono::steady_clock::now();

        int adv = (res.finish_reason == "stop") ? acc : (acc + 1);
        if (res.finish_reason != "stop" && (int)res.generated.size() < eff_max_gen) {
            res.generated.push_back(bonus);
            if (is_stop(bonus)) {
                res.finish_reason = "stop";
            } else {
                emit_tok(bonus);
            }
        }
        // IMPORTANT: only commit the `adv` accepted tokens into draft KV AND kv_cache_tokens!
        // Note: target forward already wrote `anchor` at pos and `draft[0..acc-1]` at pos+1..pos+acc
        // (and unaccepted draft slots past pos+adv will be overwritten by next step).
        // Record exact ingested tokens in kv_cache_tokens:
        if (adv > 0) {
            ingest_draft_taps_tp2(ctxs, adv, pos, slot_cap);
            for (int i = 0; i < adv; ++i) kv_cache_tokens.push_back(verify_in[i]);
            pos += adv;
        }
        CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(ctxs[0].stream));
        CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(ctxs[1].stream));
        auto td3 = std::chrono::steady_clock::now();

        sum_draft_ms  += std::chrono::duration<double, std::milli>(td1 - td0).count();
        sum_verify_ms += std::chrono::duration<double, std::milli>(td2 - td1).count();
        sum_tap_ms    += std::chrono::duration<double, std::milli>(td3 - td2).count();
        res.accepted += (res.finish_reason == "stop" && acc > 0 && is_stop(draft_ids[acc - 1])) ? (acc - 1) : acc;
        ++res.rounds;
        anchor = bonus;
        if (res.finish_reason == "stop") break;
    }
    res.dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    if (res.rounds > 0) {
        res.draft_ms = sum_draft_ms / res.rounds;
        res.verify_ms = sum_verify_ms / res.rounds;
        res.tap_ms = sum_tap_ms / res.rounds;
    }
    return res;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage:\n  %s <model.gguf> <draft.gguf> <ids_file> [max_tokens=256] [draft_k=7] [max_seq=262144]\n", argv[0]);
        fprintf(stderr, "  %s <model.gguf> <draft.gguf> --stdio-server [max_seq=262144] [draft_k=7]\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string draft_path = argv[2];
    const std::string arg3 = argv[3];
    const bool stdio_mode = (arg3 == "--stdio-server");

    int max_tokens = 256, draft_k = 7, max_seq = 262144;
    if (stdio_mode) {
        if (argc > 4) max_seq = std::atoi(argv[4]);
        if (argc > 5) draft_k = std::atoi(argv[5]);
    } else {
        if (argc > 4) max_tokens = std::atoi(argv[4]);
        if (argc > 5) draft_k = std::atoi(argv[5]);
        if (argc > 6) max_seq = std::atoi(argv[6]);
    }
    if (const char* e = std::getenv("MUSE_MAX_SEQ")) max_seq = std::atoi(e);
    int side_seq = stdio_mode ? 16384 : 0;
    if (const char* e = std::getenv("MUSE_SIDE_SEQ")) side_seq = std::atoi(e);
    int host_max_slots = 8;
    if (const char* e = std::getenv("MUSE_HOST_SLOTS")) host_max_slots = std::max(0, std::atoi(e));
    size_t host_max_bytes = (size_t)28 * 1024 * 1024 * 1024ULL;
    if (const char* e = std::getenv("MUSE_HOST_RAM_GB")) host_max_bytes = (size_t)std::max(0, std::atoi(e)) * 1024ULL * 1024ULL * 1024ULL;
    int host_sw_save = 8192;
    if (const char* e = std::getenv("MUSE_HOST_SW_SAVE")) host_sw_save = std::max(SW_WIN, std::atoi(e));
    int host_min_toks = 2048;
    if (const char* e = std::getenv("MUSE_HOST_MIN_TOKS")) host_min_toks = std::max(256, std::atoi(e));
    const int n_gpu_slots = (side_seq > 0) ? 2 : 1;
    int gpu_caps[MAX_GPU_SLOTS] = {max_seq, side_seq};
    if (const char* e = std::getenv("MUSE_DRAFT_K")) draft_k = std::atoi(e);
    bool use_selector = true;
    if (const char* e = std::getenv("MUSE_USE_SELECTOR")) use_selector = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_USE_ATTN75")) g_use_attn75 = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_PROFILE_PP")) g_prof_pp = (std::atoi(e) != 0);
    if (draft_k < 1) draft_k = 1;
    if (draft_k > DF_STEPS) draft_k = DF_STEPS;

    std::signal(SIGINT, handle_sigint);
    std::signal(SIGTERM, handle_sigint);

    auto t0_load = std::chrono::steady_clock::now();
    auto r = GgufReader::open(model_path, true);
    auto dr = GgufReader::open(draft_path, true);
    CK(cudaSetDevice(0)); cudaDeviceEnablePeerAccess(1, 0); cudaGetLastError();
    CK(cudaSetDevice(1)); cudaDeviceEnablePeerAccess(0, 0); cudaGetLastError();

    DevCtx ctxs[2];
    for (int d = 0; d < 2; ++d) {
        auto& c = ctxs[d]; c.dev = d;
        CK(cudaSetDevice(d));
        CK(cudaStreamCreate(&c.stream));
        CB(cublasCreate(&c.cublas));
        CB(cublasSetStream(c.cublas, c.stream));

        size_t sidx = 0;
        const auto* te = r.find_tensor("token_embd.weight", &sidx);
        const size_t te_bytes = (size_t)V_FULL * (H / 256) * Q4K_BLOCK_BYTES;
        CK(cudaMalloc(&c.tok_embd, te_bytes));
        CK(cudaMemcpy(c.tok_embd, r.shard(sidx).tensor_ptr(*te), te_bytes, cudaMemcpyHostToDevice));
        c.output_weight = load_q4k_row_slice_tiled(r, "output.weight", H, d * V_HALF, V_HALF, d, c.stream);
        c.output_norm = load_f32_vec(r, "output_norm.weight", H, 0, d);

        for (int l = 0; l < N_LAYERS; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& lw = c.layers[l];
            lw.use_rope = ((l % 4) != 3);
            lw.wq = load_q4k_row_slice_tiled(r, p + "attn_q.weight", H, d * QDIM_HALF, QDIM_HALF, d, c.stream);
            lw.wk = load_q4k_row_slice_tiled(r, p + "attn_k.weight", H, d * HD, HD, d, c.stream);
            lw.wv = load_q4k_row_slice_tiled(r, p + "attn_v.weight", H, d * HD, HD, d, c.stream);
            lw.wgate = load_q4k_row_slice_tiled(r, p + "attn_gate.weight", H, d * QDIM_HALF, QDIM_HALF, d, c.stream);
            lw.wo = load_q4k_col_slice_tiled(r, p + "attn_output.weight", H, NH_FULL * HD, d * QDIM_HALF, QDIM_HALF, d, c.stream);
            lw.wffn_gate = load_q4k_row_slice_tiled(r, p + "ffn_gate.weight", H, d * I_HALF, I_HALF, d, c.stream);
            lw.wffn_up = load_q4k_row_slice_tiled(r, p + "ffn_up.weight", H, d * I_HALF, I_HALF, d, c.stream);
            lw.wffn_down = load_q4k_col_slice_tiled(r, p + "ffn_down.weight", H, I_FULL, d * I_HALF, I_HALF, d, c.stream);
            lw.attn_norm = load_f32_vec(r, p + "attn_norm.weight", H, 0, d);
            lw.post_attn_norm = load_f32_vec(r, p + "post_attention_norm.weight", H, 0, d);
            lw.ffn_norm = load_f32_vec(r, p + "ffn_norm.weight", H, 0, d);
            lw.post_ffn_norm = load_f32_vec(r, p + "post_ffw_norm.weight", H, 0, d);
            lw.q_norm = load_f32_vec(r, p + "attn_q_norm.weight", HD, 0, d);
            lw.k_norm = load_f32_vec(r, p + "attn_k_norm.weight", HD, 0, d);
            for (int s_i = 0; s_i < n_gpu_slots; ++s_i) {
                size_t kv_bytes = (size_t)gpu_caps[s_i] * NKV_HALF * HD * 2;
                CK(cudaMalloc(&lw.slot_k[s_i], kv_bytes));
                CK(cudaMalloc(&lw.slot_v[s_i], kv_bytes));
            }
            lw.cache_k = lw.slot_k[0];
            lw.cache_v = lw.slot_v[0];
        }

        c.df_fc = load_q4k_row_slice_tiled(dr, "fc.weight", 5 * H, 0, H, d, c.stream);
        c.df_hidden_norm = load_f32_vec(dr, "enc.output_norm.weight", H, 0, d);
        c.df_output_norm = load_f32_vec(dr, "output_norm.weight", H, 0, d);
        for (int l = 0; l < DF_LAYERS; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& dl = c.df_layers[l];
            dl.wq = load_q4k_row_slice_tiled(dr, p + "attn_q.weight", H, d * QDIM_HALF, QDIM_HALF, d, c.stream);
            dl.wk = load_q4k_row_slice_tiled(dr, p + "attn_k.weight", H, d * DF_KV_DIM_HALF, DF_KV_DIM_HALF, d, c.stream);
            dl.wv = load_q4k_row_slice_tiled(dr, p + "attn_v.weight", H, d * DF_KV_DIM_HALF, DF_KV_DIM_HALF, d, c.stream);
            dl.wo = load_q4k_col_slice_tiled(dr, p + "attn_output.weight", H, NH_FULL * HD, d * QDIM_HALF, QDIM_HALF, d, c.stream);
            dl.wffn_gate = load_q4k_row_slice_tiled(dr, p + "ffn_gate.weight", H, d * I_HALF, I_HALF, d, c.stream);
            dl.wffn_up = load_q4k_row_slice_tiled(dr, p + "ffn_up.weight", H, d * I_HALF, I_HALF, d, c.stream);
            dl.wffn_down = load_q4k_col_slice_tiled(dr, p + "ffn_down.weight", H, I_FULL, d * I_HALF, I_HALF, d, c.stream);
            dl.attn_conv_proj_f16 = load_bf16_as_f16(dr, p + "attn_conv_proj.weight", (size_t)DF_CONV_OUT * H, d, c.stream);
            dl.ffn_conv_proj_f16 = load_bf16_as_f16(dr, p + "ffn_conv_proj.weight", (size_t)DF_CONV_OUT * H, d, c.stream);
            dl.attn_conv_base = load_f32_vec(dr, p + "attn_conv_base", (size_t)H * 4, 0, d);
            dl.ffn_conv_base = load_f32_vec(dr, p + "ffn_conv_base", (size_t)H * 4, 0, d);
            dl.attn_norm = load_f32_vec(dr, p + "attn_norm.weight", H, 0, d);
            dl.ffn_norm = load_f32_vec(dr, p + "ffn_norm.weight", H, 0, d);
            dl.q_norm = load_f32_vec(dr, p + "attn_q_norm.weight", HD, 0, d);
            dl.k_norm = load_f32_vec(dr, p + "attn_k_norm.weight", HD, 0, d);
            for (int s_i = 0; s_i < n_gpu_slots; ++s_i) {
                size_t dkv_bytes = (size_t)gpu_caps[s_i] * DF_NKV_HALF * HD * 2;
                CK(cudaMalloc(&dl.slot_k[s_i], dkv_bytes));
                CK(cudaMalloc(&dl.slot_v[s_i], dkv_bytes));
            }
            dl.cache_k = dl.slot_k[0];
            dl.cache_v = dl.slot_v[0];
        }

        if (d == 0) {
            c.df_sel_hidden_f16 = load_bf16_as_f16(dr, "selector_hidden.weight", (size_t)DF_SEL_RANK * H, 0, c.stream);
            c.df_sel_pred = load_bf16_raw(dr, "selector_predecessor.weight", (size_t)V_FULL * DF_SEL_RANK, 0, c.stream);
            c.df_sel_succ = load_bf16_raw(dr, "selector_successor.weight", (size_t)V_FULL * DF_SEL_RANK, 0, c.stream);
        }

        CK(cudaMalloc(&c.d_ids, MAX_T * 4));
        CK(cudaMalloc(&c.d_pos, 4));
        CK(cudaMalloc(&c.df_d_kv_len, 4));
        CK(cudaMalloc(&c.df_anchor, 4));
        CK(cudaMalloc(&c.res, (size_t)MAX_T * H * 4));
        CK(cudaMalloc(&c.x_norm, (size_t)MAX_T * H * 4));
        CK(cudaMalloc(&c.branch[0], (size_t)MAX_T * H * 4));
        CK(cudaMalloc(&c.branch[1], (size_t)MAX_T * H * 4));
        CK(cudaMalloc(&c.branch_sum, (size_t)MAX_T * H * 4));
        CK(cudaMalloc(&c.q8_1, (size_t)MAX_T * (H / 32) * 36));
        CK(cudaMalloc(&c.ffn_q8_1, (size_t)MAX_T * (I_HALF / 32) * 36));
        CK(cudaMalloc(&c.df_fc_q8_1, (size_t)MAX_T * (5 * H / 32) * 36));
        CK(cudaMalloc(&c.q, (size_t)MAX_T * QDIM_HALF * 4));
        CK(cudaMalloc(&c.k, (size_t)MAX_T * DF_KV_DIM_HALF * 4));
        CK(cudaMalloc(&c.v, (size_t)MAX_T * DF_KV_DIM_HALF * 4));
        CK(cudaMalloc(&c.attn_gate, (size_t)MAX_T * QDIM_HALF * 4));
        CK(cudaMalloc(&c.attn_out, (size_t)MAX_T * QDIM_HALF * 4));
        CK(cudaMalloc(&c.attn_part_o, (size_t)muse_attn::kMaxPartSlots * HD * 4));
        CK(cudaMalloc(&c.attn_part_m, (size_t)muse_attn::kMaxPartSlots * 4));
        CK(cudaMalloc(&c.attn_part_l, (size_t)muse_attn::kMaxPartSlots * 4));
        c.part_floats = (size_t)8 * MAX_T * H;
        CK(cudaMalloc(&c.part_buf, c.part_floats * 4));
        CK(cudaMalloc(&c.logits, (size_t)DF_BLOCK * V_HALF * 4));
        CK(cudaMalloc(&c.best_val, DF_BLOCK * 4));
        CK(cudaMalloc(&c.best_idx, DF_BLOCK * 4));
        CK(cudaMalloc(&c.ar_flag, 64)); CK(cudaMemset(c.ar_flag, 0, 64));
        CK(cudaMalloc(&c.cands_flag, 64)); CK(cudaMemset(c.cands_flag, 0, 64));
        CK(cudaMalloc(&c.taps, (size_t)MAX_T * 5 * H * 4));
        CK(cudaMalloc(&c.df_ctx, (size_t)MAX_T * H * 4));
        CK(cudaMalloc(&c.df_x, (size_t)DF_BLOCK * H * 4));
        CK(cudaMalloc(&c.df_norm, (size_t)DF_BLOCK * H * 4));
        CK(cudaMalloc(&c.df_delta, (size_t)DF_BLOCK * DF_CONV_OUT * 4));
        CK(cudaMalloc(&c.df_gate, (size_t)DF_STEPS * DF_SEL_RANK * 4));
        CK(cudaMalloc(&c.df_x_f16, (size_t)DF_BLOCK * H * 2));
        CK(cudaMalloc(&c.df_delta_f16, (size_t)DF_BLOCK * DF_CONV_OUT * 2));
        CK(cudaMalloc(&c.df_mask_emb, (size_t)H * 4));

        CK(cudaMalloc(&c.topk_part, (size_t)DF_BLOCK * DF_TOPK_SPLITS * 16 * sizeof(kernels::DraftCand)));
        CK(cudaMalloc(&c.topk_part_cnt, (size_t)DF_BLOCK * DF_TOPK_SPLITS));
        CK(cudaMalloc(&c.df_cands, (size_t)DF_BLOCK * 16 * sizeof(kernels::DraftCand)));
        CK(cudaMalloc(&c.df_cand_cnt, (size_t)DF_BLOCK));
        if (d == 0) {
            CK(cudaMalloc(&c.df_cands_merged, (size_t)DF_BLOCK * 16 * sizeof(kernels::DraftCand)));
            CK(cudaMalloc(&c.df_cand_cnt_merged, (size_t)DF_BLOCK));
            CK(cudaMalloc(&c.df_out_ids, (size_t)DF_BLOCK * 4));
            CK(cudaMalloc(&c.df_cand_q, (size_t)DF_STEPS * 16 * 4));
            CK(cudaMallocHost(&c.h_df_ids, (size_t)DF_BLOCK * 4));
            CK(cudaMallocHost(&c.h_cands, (size_t)DF_BLOCK * 16 * sizeof(kernels::DraftCand)));
            CK(cudaMallocHost(&c.h_cand_cnt, (size_t)DF_BLOCK));
        }

        int32_t mask_id = DF_MASK_TOKEN;
        CK(cudaMemcpy(c.df_anchor, &mask_id, 4, cudaMemcpyHostToDevice));
        k_gather_embed_q4k<<<1, 512, 0, c.stream>>>(static_cast<const uint8_t*>(c.tok_embd), c.df_anchor, c.df_mask_emb, H, V_FULL, false, RMS_EPS);
        CK(cudaMallocHost(&c.h_best_val, DF_BLOCK * 4));
        CK(cudaMallocHost(&c.h_best_idx, DF_BLOCK * 4));
        CK(cudaStreamSynchronize(c.stream));

        size_t free_b = 0, tot_b = 0; cudaMemGetInfo(&free_b, &tot_b);
        fprintf(stderr, "GPU%d ready: used=%.2f GiB / %.2f GiB (free=%.2f GiB) max_seq=%d\n",
                d, (tot_b - free_b) / 1073741824.0, tot_b / 1073741824.0, free_b / 1073741824.0, max_seq);
    }
    fprintf(stderr, "TP=2 + DFlash2 (selector=%d, attn75=%d, dk=%d, max_seq=%d) loaded in %.2fs\n",
            use_selector ? 1 : 0, g_use_attn75 ? 1 : 0, draft_k, max_seq,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_load).count());

    std::vector<GpuKvSlot> gpu_slots(n_gpu_slots);
    for (int i = 0; i < n_gpu_slots; ++i) gpu_slots[i].cap = gpu_caps[i];
    std::vector<HostKvSession> host_slots;
    uint64_t kv_tick = 0;
    fprintf(stderr, "KV-bank: gpu_slots=%d (main=%d, side=%d linear full) host_slots=%d host_ram=%.0f GiB sw_save=%d min_save=%d\n",
            n_gpu_slots, gpu_caps[0], (n_gpu_slots > 1 ? gpu_caps[1] : 0),
            host_max_slots, host_max_bytes / 1073741824.0, host_sw_save, host_min_toks);

    if (!stdio_mode) {
        std::vector<int32_t> prompt;
        FILE* f = fopen(arg3.c_str(), "r");
        if (!f) { perror("open ids"); return 1; }
        int x; while (fscanf(f, "%d,", &x) == 1) prompt.push_back(x);
        fclose(f);

        auto gr = run_generate(ctxs, gpu_slots[0], 0, prompt, max_tokens, draft_k, use_selector,
                               0.0f, 1.0f, 0, 0, {}, false, true);
        int gen_dec = std::max(0, (int)gr.generated.size() - 1);
        printf("[TP2+DF sel=%d dk=%d] prompt=%d gen=%zu rounds=%d avg_acc=%.2f (%.2f tok/r)\n",
               use_selector ? 1 : 0, draft_k, gr.prompt_tokens, gr.generated.size(), gr.rounds,
               gr.rounds ? (double)gr.accepted / gr.rounds : 0.0,
               gr.rounds ? (double)gen_dec / gr.rounds : 0.0);
        printf("[TP2+DF TIMING] draft=%.2fms verify=%.2fms tap=%.2fms total=%.2fms/r\n",
               gr.draft_ms, gr.verify_ms, gr.tap_ms, gr.draft_ms + gr.verify_ms + gr.tap_ms);
        printf("[TP2+DF SPEED] pp_s=%.4f pp_tok_s=%.1f dec_s=%.4f tok_s=%.2f\n",
               gr.pp_s, gr.pp_s > 0 ? gr.prompt_tokens / gr.pp_s : 0.0,
               gr.dec_s, gr.dec_s > 0 ? gen_dec / gr.dec_s : 0.0);
        printf("ids:");
        for (int i = 0; i < std::min((int)gr.generated.size(), 32); ++i) printf(" %d", gr.generated[i]);
        printf("\n");
        return 0;
    }

    // Persistent line-oriented stdio protocol for Python OpenAI HTTP wrapper:
    // Client sends:
    //   GEN max_tokens=<n> dk=<k> temp=<f> top_p=<f> top_k=<n> seed=<u64> stop=<id1,id2> ids=<i1,i2,...>
    //   RESET
    //   PING
    //   QUIT
    // Server replies:
    //   READY max_seq=<N> dk=<K> selector=<0|1>
    //   TOK <id>   (repeated during generation)
    //   DONE prompt=<P> reused=<R> gen=<G> rounds=<N> acc=<A> pp_s=<f> dec_s=<f> draft_ms=<f> verify_ms=<f> tap_ms=<f> reason=<stop|length> slot=<S> host=<H>
    printf("READY max_seq=%d dk=%d selector=%d\n", max_seq, draft_k, use_selector ? 1 : 0);
    fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line == "PING") { printf("PONG\n"); fflush(stdout); continue; }
        if (line == "RESET") {
            for (auto& gs : gpu_slots) { gs.tokens.clear(); gs.sw_valid_start = 0; gs.last_used = 0; }
            host_slots.clear();
            g_pinned_pool[0].clear();
            g_pinned_pool[1].clear();
            printf("OK\n"); fflush(stdout); continue;
        }
        if (line == "QUIT") { break; }
        if (line.rfind("GEN ", 0) == 0) {
            int req_max = 1024, req_dk = draft_k, req_topk = 0;
            float req_temp = 0.0f, req_topp = 1.0f;
            uint64_t req_seed = 0;
            std::vector<int32_t> stop_ids = {200001, 200008};
            std::vector<int32_t> prompt;
            std::istringstream iss(line.substr(4));
            std::string tok;
            while (iss >> tok) {
                if (tok.rfind("max_tokens=", 0) == 0) req_max = std::atoi(tok.c_str() + 11);
                else if (tok.rfind("dk=", 0) == 0) req_dk = std::max(1, std::min(DF_STEPS, std::atoi(tok.c_str() + 3)));
                else if (tok.rfind("temp=", 0) == 0) req_temp = std::strtof(tok.c_str() + 5, nullptr);
                else if (tok.rfind("top_p=", 0) == 0) req_topp = std::strtof(tok.c_str() + 6, nullptr);
                else if (tok.rfind("top_k=", 0) == 0) req_topk = std::atoi(tok.c_str() + 6);
                else if (tok.rfind("seed=", 0) == 0) req_seed = std::strtoull(tok.c_str() + 5, nullptr, 10);
                else if (tok.rfind("stop=", 0) == 0) {
                    stop_ids.clear();
                    std::string sv = tok.substr(5);
                    if (!sv.empty()) {
                        std::stringstream ss(sv); std::string item;
                        while (std::getline(ss, item, ',')) if (!item.empty()) stop_ids.push_back(std::atoi(item.c_str()));
                    }
                } else if (tok.rfind("ids=", 0) == 0) {
                    std::string iv = tok.substr(4);
                    std::stringstream ss(iv); std::string item;
                    while (std::getline(ss, item, ',')) if (!item.empty()) prompt.push_back(std::atoi(item.c_str()));
                }
            }
            if (prompt.empty()) {
                printf("ERR empty_prompt\n"); fflush(stdout); continue;
            }
            ++kv_tick;
            const int P = (int)prompt.size();

            // 1) Check live GPU slots for a Tier-1 hit.
            int chosen_slot = -1;
            int best_reuse = -1;
            int best_evict = 1 << 30;
            for (int s_i = 0; s_i < n_gpu_slots; ++s_i) {
                if (P + DF_BLOCK + 2 > gpu_slots[s_i].cap) continue;
                int r = common_prefix_len(gpu_slots[s_i].tokens, prompt);
                if (r >= P) r = P - 1;
                if (r >= gpu_slots[s_i].min_valid_reuse() && is_tier1_match((int)gpu_slots[s_i].tokens.size(), r)) {
                    int ev = (int)gpu_slots[s_i].tokens.size() - r;
                    if (r > best_reuse || (r == best_reuse && ev < best_evict)) {
                        best_reuse = r; best_evict = ev; chosen_slot = s_i;
                    }
                }
            }

            // 2) If no GPU Tier-1 hit, check Host RAM session bank.
            if (chosen_slot < 0 && host_max_slots > 0) {
                int best_h = -1, h_best_r = -1, h_best_ev = 1 << 30;
                for (int i = 0; i < (int)host_slots.size(); ++i) {
                    int r = common_prefix_len(host_slots[i].tokens, prompt);
                    if (r >= P) r = P - 1;
                    if (r >= host_slots[i].min_valid_reuse && is_tier1_match(host_slots[i].len, r)) {
                        int ev = host_slots[i].len - r;
                        if (r > h_best_r || (r == h_best_r && ev < h_best_ev)) {
                            h_best_r = r; h_best_ev = ev; best_h = i;
                        }
                    }
                }
                if (best_h >= 0) {
                    // Put back on side slot only if both saved len and new prompt fit cleanly, else main slot 0.
                    int target = 0;
                    if (n_gpu_slots > 1 && host_slots[best_h].len <= gpu_slots[1].cap &&
                        P + DF_BLOCK + 2 <= gpu_slots[1].cap &&
                        gpu_slots[0].tokens.size() > gpu_slots[1].tokens.size()) {
                        target = 1;
                    }
                    HostKvSession hs = std::move(host_slots[best_h]);
                    host_slots.erase(host_slots.begin() + best_h);
                    if ((int)gpu_slots[target].tokens.size() >= host_min_toks) {
                        save_gpu_slot_to_host(ctxs, target, gpu_slots[target], host_slots,
                                              host_max_slots, host_max_bytes, host_sw_save, kv_tick);
                    }
                    restore_host_to_gpu_slot(ctxs, target, gpu_slots[target], std::move(hs), kv_tick);
                    chosen_slot = target;
                }
            }

            // 3) No Tier-1 hit anywhere: pick smallest eligible GPU slot (protects big chat in slot 0 from probes/new chats!).
            if (chosen_slot < 0) {
                int best_sz = 1 << 30;
                uint64_t best_lru = UINT64_MAX;
                for (int s_i = 0; s_i < n_gpu_slots; ++s_i) {
                    if (P + DF_BLOCK + 2 > gpu_slots[s_i].cap) continue;
                    // For short side chats (< side cap - 4096), prefer side slot unless empty main slot.
                    int sz = (int)gpu_slots[s_i].tokens.size();
                    if (sz < best_sz || (sz == best_sz && gpu_slots[s_i].last_used < best_lru)) {
                        best_sz = sz; best_lru = gpu_slots[s_i].last_used; chosen_slot = s_i;
                    }
                }
                if (chosen_slot < 0) chosen_slot = 0;
                if ((int)gpu_slots[chosen_slot].tokens.size() >= host_min_toks) {
                    save_gpu_slot_to_host(ctxs, chosen_slot, gpu_slots[chosen_slot], host_slots,
                                          host_max_slots, host_max_bytes, host_sw_save, kv_tick);
                }
            }

            gpu_slots[chosen_slot].last_used = kv_tick;
            auto gr = run_generate(ctxs, gpu_slots[chosen_slot], chosen_slot, prompt, req_max, req_dk, use_selector,
                                   req_temp, req_topp, req_topk, req_seed, stop_ids, true, false);
            printf("DONE prompt=%d reused=%d gen=%zu rounds=%d acc=%d pp_s=%.4f dec_s=%.4f draft_ms=%.2f verify_ms=%.2f tap_ms=%.2f reason=%s slot=%d host=%zu\n",
                   gr.prompt_tokens, gr.reused_tokens, gr.generated.size(), gr.rounds, gr.accepted,
                   gr.pp_s, gr.dec_s, gr.draft_ms, gr.verify_ms, gr.tap_ms, gr.finish_reason.c_str(),
                   gr.slot_idx, host_slots.size());
            fflush(stdout);
            continue;
        }
        printf("ERR unknown_cmd\n");
        fflush(stdout);
    }
    return 0;
}
