// muse_tp2.cu - Zero-NCCL True TP=2 Engine for Muse-Glimmer-1.5-30B on 2x RTX 2080 Ti 22G (NVLink NV2, SM75)
// Reuses Strata clean-room MIT GGUF reader, kernels, and load-time 16-row tiled SM75 MMA kernels.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <thread>
#include <chrono>
#include <algorithm>
#include <stdexcept>

#include "glimmer_gguf.hpp"
#include "glimmer_kernels.cuh"
#include "glimmer_tiled_sm86.cuh"

using namespace strata::glimmer;

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERR %s:%d: %s (%s)\n", __FILE__, __LINE__, cudaGetErrorString(_e), #x); \
        std::exit(1); \
    } \
} while (0)

static constexpr int H = 6656;
static constexpr int I_FULL = 19968;
static constexpr int I_HALF = 9984;        // 39 * 256 (exact Q4_K chunk!)
static constexpr int NH_FULL = 32;
static constexpr int NH_HALF = 16;         // 16 Q heads/GPU

static constexpr int NKV_HALF = 1;         // 1 KV head/GPU (zero duplication!)
static constexpr int HD = 128;
static constexpr int QDIM_HALF = NH_HALF * HD; // 2048 (8 * 256 exact Q4_K chunk!)
static constexpr int V_FULL = 202048;
static constexpr int V_HALF = 101024;      // exact 16-row multiple!
static constexpr int N_LAYERS = 52;
static constexpr int SW_WIN = 2048;
static constexpr float RMS_EPS = 1e-5f;
static constexpr float POST_EPS = 1e-8f;
static constexpr float ROPE_BASE = 500000.0f;
static constexpr size_t Q4K_BLOCK_BYTES = 144; // 256 elems -> 144 bytes

// Zero-NCCL NVLink NV2 P2P AllReduce (single-CTA spin barrier, full FP32 precision).
// Measured on l-X99 2x RTX 2080 Ti NV2: 16.6 us @ T=8 (104x = 1.73 ms), 26.7 us @ T=16 (104x = 2.77 ms).
__global__ void k_nvlink_ar_fp32(
    const float* __restrict__ my_part,
    const float* __restrict__ peer_part,
    float* __restrict__ my_out,
    volatile uint32_t* __restrict__ my_flag,
    volatile uint32_t* __restrict__ peer_flag,
    uint32_t step, int n4) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        *my_flag = step;
        while (*peer_flag < step) {}
        __threadfence_system();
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

__global__ void k_set_i32(int32_t* p, int32_t v) { *p = v; }

// Argmax over local shard [0..n), writing (max_val, local_idx) to pair out.
__global__ void k_argmax_val_idx(const float* __restrict__ x, int n, float* out_val, int32_t* out_idx, int offset) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < 32) ? sv[lane] : -1e30f;
        best_i = (lane < 32) ? si[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { *out_val = best_v; *out_idx = best_i + offset; }
    }
}

struct ShardedLayer {
    void* wq = nullptr;        // [QDIM_HALF, H] tiled Q4_K
    void* wk = nullptr;        // [HD, H] tiled Q4_K
    void* wv = nullptr;        // [HD, H] tiled Q4_K
    void* wgate = nullptr;     // [QDIM_HALF, H] tiled Q4_K
    void* wo = nullptr;        // [H, QDIM_HALF] tiled Q4_K
    void* wffn_gate = nullptr; // [I_HALF, H] tiled Q4_K
    void* wffn_up = nullptr;   // [I_HALF, H] tiled Q4_K
    void* wffn_down = nullptr; // [H, I_HALF] tiled Q4_K
    float* attn_norm = nullptr;
    float* post_attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* post_ffn_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    __half* cache_k = nullptr;
    __half* cache_v = nullptr;
    bool use_rope = true;
};

struct DevCtx {
    int dev = 0;
    cudaStream_t stream = nullptr;
    ShardedLayer layers[N_LAYERS];
    void* output_weight = nullptr; // [V_HALF, H] tiled Q4_K
    void* tok_embd = nullptr;      // full [V_FULL, H] raw Q4_K (or only on dev0 -> bcast)
    float* output_norm = nullptr;

    // Scratch buffers
    int32_t* d_ids = nullptr;
    int32_t* d_pos = nullptr;
    float* res = nullptr;
    float* x_norm = nullptr;
    float* branch = nullptr;
    float* branch_sum = nullptr;
    void* q8_1 = nullptr;
    void* ffn_q8_1 = nullptr;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* attn_gate = nullptr;
    float* attn_out = nullptr;
    float* part_buf = nullptr;
    size_t part_floats = 0;
    float* logits = nullptr;
    float* best_val = nullptr;
    int32_t* best_idx = nullptr;
    uint32_t* ar_flag = nullptr;
    uint32_t ar_step = 0;
};

// Load a row-sliced Q4_K matrix [rows_total, K] -> slice [row0, row0 + rows_out) onto device and repack to tiled SM75.
static void* load_q4k_row_slice_tiled(GgufReader& r, const std::string& name, int K, int row0, int rows_out, int dev, cudaStream_t s) {
    size_t sidx = 0;
    const auto* ti = r.find_tensor(name, &sidx);
    if (!ti || ti->qtype != 12) throw std::runtime_error("missing or non-Q4_K: " + name);
    const size_t row_bytes = (size_t)(K / 256) * Q4K_BLOCK_BYTES;
    const size_t bytes = (size_t)rows_out * row_bytes;
    const uint8_t* src = static_cast<const uint8_t*>(r.shard(sidx).tensor_ptr(*ti)) + (size_t)row0 * row_bytes;
    CK(cudaSetDevice(dev));
    void* raw = nullptr; void* tiled = nullptr;
    CK(cudaMalloc(&raw, bytes));
    CK(cudaMalloc(&tiled, bytes));
    CK(cudaMemcpyAsync(raw, src, bytes, cudaMemcpyHostToDevice, s));
    if (!tiled86::launch_repack_to_tiled(tiled86::kQ4K, raw, tiled, K, rows_out, s)) {
        throw std::runtime_error("repack failed: " + name);
    }
    CK(cudaStreamSynchronize(s));
    CK(cudaFree(raw));
    return tiled;
}

// Load a K-sliced Q4_K matrix [N, K_total] -> slice K=[k0, k0 + k_out) per row onto device and repack to tiled SM75.
static void* load_q4k_col_slice_tiled(GgufReader& r, const std::string& name, int N, int K_total, int k0, int k_out, int dev, cudaStream_t s) {
    size_t sidx = 0;
    const auto* ti = r.find_tensor(name, &sidx);
    if (!ti || ti->qtype != 12) throw std::runtime_error("missing or non-Q4_K: " + name);
    const size_t src_row_bytes = (size_t)(K_total / 256) * Q4K_BLOCK_BYTES;
    const size_t dst_row_bytes = (size_t)(k_out / 256) * Q4K_BLOCK_BYTES;
    const size_t col_off_bytes = (size_t)(k0 / 256) * Q4K_BLOCK_BYTES;
    const size_t bytes = (size_t)N * dst_row_bytes;
    const uint8_t* src = static_cast<const uint8_t*>(r.shard(sidx).tensor_ptr(*ti)) + col_off_bytes;
    std::vector<uint8_t> hbuf(bytes);
    for (int row = 0; row < N; ++row) {
        std::memcpy(hbuf.data() + (size_t)row * dst_row_bytes, src + (size_t)row * src_row_bytes, dst_row_bytes);
    }
    CK(cudaSetDevice(dev));
    void* raw = nullptr; void* tiled = nullptr;
    CK(cudaMalloc(&raw, bytes));
    CK(cudaMalloc(&tiled, bytes));
    CK(cudaMemcpyAsync(raw, hbuf.data(), bytes, cudaMemcpyHostToDevice, s));
    if (!tiled86::launch_repack_to_tiled(tiled86::kQ4K, raw, tiled, k_out, N, s)) {
        throw std::runtime_error("repack failed: " + name);
    }
    CK(cudaStreamSynchronize(s));
    CK(cudaFree(raw));
    return tiled;
}

static float* load_f32_vec(GgufReader& r, const std::string& name, int n, int offset, int dev) {
    size_t sidx = 0;
    const auto* ti = r.find_tensor(name, &sidx);
    if (!ti || ti->qtype != 0) throw std::runtime_error("missing or non-F32: " + name);
    const float* src = reinterpret_cast<const float*>(r.shard(sidx).tensor_ptr(*ti)) + offset;
    CK(cudaSetDevice(dev));
    float* p = nullptr;
    CK(cudaMalloc(&p, (size_t)n * sizeof(float)));
    CK(cudaMemcpy(p, src, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    return p;
}


__device__ __forceinline__ float q4k_elem(const uint8_t* blk, int idx) {
    // Q4_K block = 144 bytes: half d (0..1), half dmin (2..3), uint8_t scales[12] (4..15), uint8_t qs[128] (16..143)
    const half2 dm = *reinterpret_cast<const half2*>(blk);
    const float d = __low2float(dm);
    const float dmin = __high2float(dm);
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    const int sb = idx >> 5;       // 0..7 (32-element subblock)
    const int in_sb = idx & 31;    // 0..31
    uint8_t s_val, m_val;
    if (sb < 4) {
        s_val = sc[sb] & 63;
        m_val = sc[sb + 4] & 63;
    } else {
        s_val = (sc[sb + 4] & 0x0F) | ((sc[sb - 4] >> 6) << 4);
        m_val = (sc[sb + 4] >> 4)   | ((sc[sb]     >> 6) << 4);
    }
    const int grp = sb >> 1;       // 0..3 (64-element group sharing 32 bytes of qs)
    const uint8_t qbyte = qs[grp * 32 + in_sb];
    const float q = static_cast<float>((sb & 1) ? (qbyte >> 4) : (qbyte & 0x0F));
    return d * static_cast<float>(s_val) * q - dmin * static_cast<float>(m_val);
}

__global__ void k_gather_embed_q4k_rmsnorm(
    const uint8_t* __restrict__ table,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int n_embd, int vocab, float eps) {
    const int t = blockIdx.x;
    int32_t tid = ids[t];
    if (tid < 0) tid = 0;
    if (tid >= vocab) tid = vocab - 1;
    const int n_blks = n_embd >> 8;
    const uint8_t* row = table + (size_t)tid * (size_t)n_blks * 144u;
    float* y = out + (size_t)t * n_embd;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float v = q4k_elem(row + (i >> 8) * 144, i & 255);
        y[i] = v;
        ss += v * v;
    }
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
    const float inv = s_warp[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        y[i] *= inv;
    }
}

static void proj_q4k(DevCtx& ctx, void* W, float* Y, int K, int N, int T, bool reuse_q8) {
    (void)reuse_q8;
    if (T <= 3) {
        if (!tiled86::launch_q4k_tiled_gemv(W, ctx.q8_1, Y, K, N, T, ctx.stream)) {
            throw std::runtime_error("gemv failed");
        }
    } else {
        if (!tiled86::launch_q4k_tiled_tc(W, ctx.q8_1, Y, ctx.part_buf, ctx.part_floats, K, N, T, ctx.stream)) {
            throw std::runtime_error("tc failed");
        }
    }
}

// Forward T tokens starting at pos0 on BOTH GPUs in lockstep (no CPU sync between layers!).
static inline const float* lw_post_ffn(const DevCtx& c, int l) { return c.layers[l].post_ffn_norm; }

static void forward_tp2_step(DevCtx ctxs[2], int T, int max_seq, bool compute_logits) {
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int n_ar = T * H;
    const int n4_ar = n_ar / 4;

    // 1. Embed + RMSNorm + Q8_1 on both GPUs (identical input token ids).
    for (int d = 0; d < 2; ++d) {
        auto& c = ctxs[d];
        CK(cudaSetDevice(d));
        k_gather_embed_q4k_rmsnorm<<<T, 512, 0, c.stream>>>(static_cast<const uint8_t*>(c.tok_embd), c.d_ids, c.res, H, V_FULL, RMS_EPS);
        kernels::launch_rmsnorm_q8_1(c.res, c.layers[0].attn_norm, c.x_norm,
                                     reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), T, H, RMS_EPS, c.stream);
    }

    // 2. All 52 layers in lockstep (GPU spin-barriers on NVLink NV2 synchronize inside hardware!).
    for (int l = 0; l < N_LAYERS; ++l) {
        const uint32_t step_wo = ++ctxs[0].ar_step;
        ctxs[1].ar_step = step_wo;
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d];
            auto& lw = c.layers[l];
            CK(cudaSetDevice(d));
            if (T >= 4) {
                tiled86::launch_q4k_tiled_multi_tc(
                    lw.wq, c.q, QDIM_HALF,
                    lw.wgate, c.attn_gate, QDIM_HALF,
                    lw.wk, c.k, HD,
                    lw.wv, c.v, HD,
                    c.q8_1, H, T, c.stream);
            } else {
                proj_q4k(c, lw.wq, c.q, H, QDIM_HALF, T, true);
                proj_q4k(c, lw.wk, c.k, H, HD, T, true);
                proj_q4k(c, lw.wv, c.v, H, HD, T, true);
                proj_q4k(c, lw.wgate, c.attn_gate, H, QDIM_HALF, T, true);
            }
            const int kv_cap = lw.use_rope ? SW_WIN : max_seq;
            kernels::k_qk_norm_rope_kv<<<dim3(NH_HALF + NKV_HALF, T), HD / 2, 0, c.stream>>>(
                c.q, c.k, c.v, lw.q_norm, lw.k_norm, lw.cache_k, lw.cache_v,
                c.d_pos, kv_cap, NH_HALF, NKV_HALF, HD, RMS_EPS, ROPE_BASE, lw.use_rope, kv_cap, true);
            kernels::k_gqa_attention_fp16_w<<<dim3(NH_HALF, T), 256, 0, c.stream>>>(
                c.q, lw.cache_k, lw.cache_v, c.attn_out,
                c.d_pos, NH_HALF, NKV_HALF, HD, lw.use_rope ? SW_WIN : 0, kv_cap, true, attn_scale);
            kernels::launch_attn_gate_quant_q8_1(
                c.attn_out, c.attn_gate, reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), T * QDIM_HALF, c.stream);
            proj_q4k(c, lw.wo, c.branch, QDIM_HALF, H, T, true);
        }
        // NVLink P2P AllReduce #1 (wo partial sum across GPU0 <-> GPU1)
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d];
            auto& p = ctxs[1 - d];
            CK(cudaSetDevice(d));
            k_nvlink_ar_fp32<<<1, 1024, 0, c.stream>>>(
                c.branch, p.branch, c.branch_sum, c.ar_flag, p.ar_flag, step_wo, n4_ar);
        }
        const uint32_t step_ffn = ++ctxs[0].ar_step;
        ctxs[1].ar_step = step_ffn;
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d];
            auto& lw = c.layers[l];
            CK(cudaSetDevice(d));
            kernels::launch_residual_rmsnorm_q8_1(
                c.res, c.branch_sum, lw.post_attn_norm, lw.ffn_norm, c.x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), T, H, POST_EPS, RMS_EPS, c.stream);
            if (T >= 4) {
                tiled86::launch_q4k_tiled_ffn_gu_tc(lw.wffn_gate, lw.wffn_up, c.q8_1, c.ffn_q8_1, H, I_HALF, T, c.stream);
            } else {
                // T<=3: compute gate/up into branch? Wait: use q8_1 gemv or tiled_ffn_gu_tc (works for T=1..64!)
                tiled86::launch_q4k_tiled_ffn_gu_tc(lw.wffn_gate, lw.wffn_up, c.q8_1, c.ffn_q8_1, H, I_HALF, T, c.stream);
            }
            if (T <= 3) {
                tiled86::launch_q4k_tiled_gemv(lw.wffn_down, c.ffn_q8_1, c.branch, I_HALF, H, T, c.stream);
            } else {
                tiled86::launch_q4k_tiled_tc(lw.wffn_down, c.ffn_q8_1, c.branch, c.part_buf, c.part_floats, I_HALF, H, T, c.stream);
            }
        }
        // NVLink P2P AllReduce #2 (ffn_down partial sum across GPU0 <-> GPU1)
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d];
            auto& p = ctxs[1 - d];
            CK(cudaSetDevice(d));
            k_nvlink_ar_fp32<<<1, 1024, 0, c.stream>>>(
                c.branch, p.branch, c.branch_sum, c.ar_flag, p.ar_flag, step_ffn, n4_ar);
            const float* next_w = (l + 1 < N_LAYERS) ? ctxs[d].layers[l + 1].attn_norm : c.output_norm;
            kernels::launch_residual_rmsnorm_q8_1(
                c.res, c.branch_sum, lw_post_ffn(c, l), next_w, c.x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(c.q8_1), T, H, POST_EPS, RMS_EPS, c.stream);
        }
    }
    if (compute_logits) {
        for (int d = 0; d < 2; ++d) {
            auto& c = ctxs[d];
            CK(cudaSetDevice(d));
            proj_q4k(c, c.output_weight, c.logits, H, V_HALF, T, true);
            k_argmax_val_idx<<<1, 1024, 0, c.stream>>>(
                c.logits + (size_t)(T - 1) * V_HALF, V_HALF, c.best_val, c.best_idx, d * V_HALF);
        }
    }
}


int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: muse_tp2 <model.gguf> <ids_csv_file> [max_tokens=64] [verify_T=0]\n");
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string ids_path = argv[2];
    const int max_tokens = (argc > 3) ? std::atoi(argv[3]) : 64;
    const int verify_T = (argc > 4) ? std::atoi(argv[4]) : 0;
    const int max_seq = 16384;

    std::vector<int32_t> prompt;
    {
        FILE* f = fopen(ids_path.c_str(), "r");
        if (!f) { perror("open ids"); return 1; }
        int x;
        while (fscanf(f, "%d,", &x) == 1) prompt.push_back(x);
        fclose(f);
    }
    printf("Loaded prompt: %zu tokens\n", prompt.size());

    auto t_load0 = std::chrono::steady_clock::now();
    auto r = GgufReader::open(model_path, true);
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, 0, 1);
    cudaDeviceCanAccessPeer(&can10, 1, 0);
    if (!can01 || !can10) throw std::runtime_error("NVLink P2P required");
    CK(cudaSetDevice(0)); cudaDeviceEnablePeerAccess(1, 0); cudaGetLastError();
    CK(cudaSetDevice(1)); cudaDeviceEnablePeerAccess(0, 0); cudaGetLastError();

    DevCtx ctxs[2];
    const int max_T = 64;
    for (int d = 0; d < 2; ++d) {
        auto& c = ctxs[d];
        c.dev = d;
        CK(cudaSetDevice(d));
        CK(cudaStreamCreate(&c.stream));
        // Load full token_embd raw Q4_K (only 0.72 GB)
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
            lw.use_rope = ((l % 4) != 3); // [T, T, T, F] x 13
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
            const int kv_cap = lw.use_rope ? SW_WIN : max_seq;
            const size_t kv_bytes = (size_t)kv_cap * NKV_HALF * HD * sizeof(__half);
            CK(cudaMalloc(&lw.cache_k, kv_bytes));
            CK(cudaMalloc(&lw.cache_v, kv_bytes));
        }

        // Scratch allocations
        CK(cudaMalloc(&c.d_ids, max_T * sizeof(int32_t)));
        CK(cudaMalloc(&c.d_pos, sizeof(int32_t)));
        CK(cudaMalloc(&c.res, (size_t)max_T * H * sizeof(float)));
        CK(cudaMalloc(&c.x_norm, (size_t)max_T * H * sizeof(float)));
        CK(cudaMalloc(&c.branch, (size_t)max_T * H * sizeof(float)));
        CK(cudaMalloc(&c.branch_sum, (size_t)max_T * H * sizeof(float)));
        CK(cudaMalloc(&c.q8_1, (size_t)max_T * (H / 32) * 36));
        CK(cudaMalloc(&c.ffn_q8_1, (size_t)max_T * (I_HALF / 32) * 36));
        CK(cudaMalloc(&c.q, (size_t)max_T * QDIM_HALF * sizeof(float)));
        CK(cudaMalloc(&c.k, (size_t)max_T * HD * sizeof(float)));
        CK(cudaMalloc(&c.v, (size_t)max_T * HD * sizeof(float)));
        CK(cudaMalloc(&c.attn_gate, (size_t)max_T * QDIM_HALF * sizeof(float)));
        CK(cudaMalloc(&c.attn_out, (size_t)max_T * QDIM_HALF * sizeof(float)));
        c.part_floats = (size_t)8 * max_T * H;
        CK(cudaMalloc(&c.part_buf, c.part_floats * sizeof(float)));
        CK(cudaMalloc(&c.logits, (size_t)max_T * V_HALF * sizeof(float)));
        CK(cudaMalloc(&c.best_val, sizeof(float)));
        CK(cudaMalloc(&c.best_idx, sizeof(int32_t)));
        CK(cudaMalloc(&c.ar_flag, 64));
        CK(cudaMemset(c.ar_flag, 0, 64));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        printf("GPU%d ready: used=%.2f GiB / %.2f GiB (free=%.2f GiB)\n",
               d, (tot_b - free_b) / 1073741824.0, tot_b / 1073741824.0, free_b / 1073741824.0);
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    printf("TP=2 loaded & repacked in %.2fs\n", load_s);

    // Optional verify-step timing benchmark (T=8 or T=16)
    if (verify_T > 0) {
        std::vector<int32_t> dummy(verify_T, 100);
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaMemcpyAsync(ctxs[d].d_ids, dummy.data(), verify_T * 4, cudaMemcpyHostToDevice, ctxs[d].stream));
            k_set_i32<<<1, 1, 0, ctxs[d].stream>>>(ctxs[d].d_pos, 64);
        }
        for (int w = 0; w < 5; ++w) forward_tp2_step(ctxs, verify_T, max_seq, true);
        CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(ctxs[0].stream));
        CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(ctxs[1].stream));

        const int ITERS = 40;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ITERS; ++i) forward_tp2_step(ctxs, verify_T, max_seq, true);
        CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(ctxs[0].stream));
        CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(ctxs[1].stream));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / ITERS;
        printf("[TP2 VERIFY] T=%d: %.3f ms/round (at 2.56 tok/r=%.1f tok/s, at 3.30 tok/r=%.1f tok/s, at 4.5 tok/r=%.1f tok/s)\n",
               verify_T, ms, 2.56 * 1000.0 / ms, 3.30 * 1000.0 / ms, 4.5 * 1000.0 / ms);
        return 0;
    }

    // Prefill prompt in chunks of <= 64
    int pos = 0;
    auto t_pp0 = std::chrono::steady_clock::now();
    while (pos < (int)prompt.size()) {
        int ch = std::min((int)prompt.size() - pos, 64);
        bool last = (pos + ch == (int)prompt.size());
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaMemcpyAsync(ctxs[d].d_ids, prompt.data() + pos, ch * 4, cudaMemcpyHostToDevice, ctxs[d].stream));
            k_set_i32<<<1, 1, 0, ctxs[d].stream>>>(ctxs[d].d_pos, pos);
        }
        forward_tp2_step(ctxs, ch, max_seq, last);
        pos += ch;
    }
    auto pick_next = [&]() -> int32_t {
        float v0, v1; int32_t i0, i1;
        CK(cudaSetDevice(0)); CK(cudaMemcpy(&v0, ctxs[0].best_val, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&i0, ctxs[0].best_idx, 4, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(1)); CK(cudaMemcpy(&v1, ctxs[1].best_val, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&i1, ctxs[1].best_idx, 4, cudaMemcpyDeviceToHost));
        return (v0 >= v1) ? i0 : i1;
    };
    CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(ctxs[0].stream));
    CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(ctxs[1].stream));
    int32_t next_tok = pick_next();
    double pp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pp0).count();

    std::vector<int32_t> out;
    out.push_back(next_tok);
    auto t_dec0 = std::chrono::steady_clock::now();
    for (int g = 1; g < max_tokens; ++g) {
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaMemcpyAsync(ctxs[d].d_ids, &next_tok, 4, cudaMemcpyHostToDevice, ctxs[d].stream));
            k_set_i32<<<1, 1, 0, ctxs[d].stream>>>(ctxs[d].d_pos, pos);
        }
        forward_tp2_step(ctxs, 1, max_seq, true);
        CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(ctxs[0].stream));
        CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(ctxs[1].stream));
        next_tok = pick_next();
        out.push_back(next_tok);
        ++pos;
    }
    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    printf("[TP2 AR] prompt=%zu gen=%zu pp_s=%.4f dec_s=%.4f tok_s=%.2f (%.2f ms/tok)\n",
           prompt.size(), out.size(), pp_s, dec_s, (out.size() - 1) / dec_s, dec_s * 1000.0 / (out.size() - 1));
    printf("ids:");
    for (auto t : out) printf(" %d", t);
    printf("\n");
    return 0;
}
