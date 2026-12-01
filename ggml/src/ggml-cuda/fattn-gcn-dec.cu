// Single-token flash attention ("flash decoding") for gfx906 (Radeon VII, MI50, MI60; GCN5, wave64).
// Adapted from HerRei/gfx906-decode-kernels to upstream llama.cpp fattn_bias_indexed.
//
// Mode 1: one query token, head size 128, 3 Q heads per K/V head, K and V in q8_0, an F16 mask, optional sinks and
// the optional Inkling 2 indexed bias. Grid: (chunks, K/V heads).
// Mode 2: 1..16 query tokens, head size 256, G in {4, 6, 8}, K in q8_0 and V in q8_0 or q4_0, an F16 mask, optional sinks.
// Used from GGML_CUDA_GCN_FA_DEC_MIN_KV keys on (default 6144 for D=128); GGML_CUDA_GCN_FA_DEC=0 turns it off.
#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-gcn-dec.cuh"
#include <algorithm>

#define GCN_FA_D   128
#define GCN_FA_G   3
#define GCN_FA_NB  (GCN_FA_D/32)       // q8_0 blocks per row
#define GCN_FA_ROW (GCN_FA_NB*34)      // bytes per q8_0 row = 136

typedef uint32_t gcn_u32x4 __attribute__((ext_vector_type(4), aligned(4)));

template <int NT>   // threads per workgroup = keys per tile
static __global__ void __launch_bounds__(NT, 1) gcn_fa_dec_split(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const half * __restrict__ mask,
        float * __restrict__ part, float2 * __restrict__ meta, const float scale, const int n_kv, const int n_head,
        const int nb02, const int nb11, const int nb12, const int nb21, const int nb22, const fattn_bias_indexed bias,
        const int tiles) {
#if defined(GCN)
    constexpr int G = GCN_FA_G, D = GCN_FA_D, NB = GCN_FA_NB, NW = NT/64;
    const int chunk = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int head0 = kvh*G;
    const int tid   = threadIdx.x;
    const int lane  = tid & 63;
    const int wave  = tid >> 6;
    const int k0    = chunk*tiles*NT;            // first key of this workgroup's chunk

    __shared__ int    q_i[G][D/4];       // Q as int8 x4, scale folded in
    __shared__ float  q_d[G][NB];
    __shared__ int8_t q_b[G][D];
    __shared__ float  p_s[G][NT];
    __shared__ float  red[G][NW];
    __shared__ float  acc_s[NW][G][D];

    // 1. quantize Q once per workgroup (each 32-value block sits in 32 consecutive lanes)
    for (int i = tid; i < G*D; i += NT) {
        const int g = i / D, dd = i % D;
        const float v = ((const float *) (Q + (size_t) (head0 + g)*nb02))[dd]*scale;
        float amax = warp_reduce_max<32>(fabsf(v));
        const float d = amax/127.0f;
        q_b[g][dd] = (int8_t) (d > 0.0f ? __float2int_rn(v/d) : 0);
        if ((dd & 31) == 0) q_d[g][dd >> 5] = d;
    }
    __syncthreads();
    for (int i = tid; i < G*D/4; i += NT) {
        const int g = i / (D/4), j = i % (D/4);
        q_i[g][j] = *(const int *) &q_b[g][4*j];
    }
    __syncthreads();

    // V mapping: 16 values of a row per lane (half a q8_0 block), 8 lanes per row, RG rows at a time
    constexpr int RG  = NT/8;
    constexpr int RPL = NT/RG;
    constexpr int VB  = 4;                   // rows whose loads are in flight together
    const int l8 = tid & 7, rg = tid >> 3;
    const int vb = l8 >> 1, hb = l8 & 1;
    const int qbyte = 34*vb + 2 + 16*hb;
    const int qal   = qbyte & ~3;
    const bool qsh  = (qbyte & 3) != 0;

    float m_run[G], l_run[G];
    half2 a2[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_run[g] = -INFINITY; l_run[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a2[g][i] = make_half2(0.0f, 0.0f);
    }

    // K of one tile: the mask, the row and the key bias bin, loaded together
    uint32_t w[GCN_FA_ROW/4];
    half mh = __float2half(0.0f);
    int  kbin = -1;
    bool in_range = false;
    auto load_k = [&](const int t) {
        const int k  = k0 + t*NT + tid;
        in_range     = k < n_kv;
        const int kc = in_range ? k : n_kv - 1;
        mh = mask[kc];
        const uint32_t * row = (const uint32_t *) (K + (size_t) kc*nb11 + (size_t) kvh*nb12);   // 4-byte aligned
#pragma unroll
        for (int i = 0; i < GCN_FA_ROW/16; ++i) {
            const gcn_u32x4 v4 = *(const gcn_u32x4 *) (row + 4*i);
            w[4*i] = v4.x; w[4*i + 1] = v4.y; w[4*i + 2] = v4.z; w[4*i + 3] = v4.w;
        }
        w[32] = row[32]; w[33] = row[33];
        kbin = bias.bias ? bias.bias_idxs[kc] : -1;
    };
    load_k(0);

    for (int t = 0; t < tiles; ++t) {
        const int kt = k0 + t*NT;            // first key of the tile (uniform)
        if (kt >= n_kv) {
            break;
        }
        // 2. scores of this lane's key
        float s[G];
        const float mf = __half2float(mh);
        const bool valid = in_range && mf > -INFINITY && mf > -65000.0f;
        if (valid) {
            float sc[G] = {};
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const int  wi  = (34*b) / 4;
                const bool off = (34*b) % 4 != 0;
                const uint16_t dh = off ? (uint16_t) (w[wi] >> 16) : (uint16_t) (w[wi] & 0xFFFF);
                const float dkb = __half2float(*(const half *) &dh);
                int si[G] = {};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int qk = off ? (int) w[wi + 1 + j] : (int) __builtin_amdgcn_alignbyte(w[wi + 1 + j], w[wi + j], 2);
#pragma unroll
                    for (int g = 0; g < G; ++g) si[g] = ggml_cuda_dp4a(qk, q_i[g][8*b + j], si[g]);
                }
#pragma unroll
                for (int g = 0; g < G; ++g) sc[g] += dkb*q_d[g][b]*(float) si[g];
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float m = mf;
                if (bias.bias && kbin >= 0 && kbin < bias.n_bins) {
                    m += bias.bias[(head0 + g) * bias.n_bins + kbin];
                }
                s[g] = sc[g] + m;
            }
        } else {
#pragma unroll
            for (int g = 0; g < G; ++g) s[g] = -INFINITY;
        }
        // the next tile's K is in flight while this tile does its softmax and V
        if (t + 1 < tiles && kt + NT < n_kv) {
            load_k(t + 1);
        }

        // 3. online softmax over the tiles
        float mt[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float v = s[g];
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
            if (lane == 0) red[g][wave] = v;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float v = red[g][0];
#pragma unroll
            for (int w2 = 1; w2 < NW; ++w2) v = fmaxf(v, red[g][w2]);
            mt[g] = v;
        }
        __syncthreads();
        float corr[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float m_new = fmaxf(m_run[g], mt[g]);
            corr[g] = m_run[g] == -INFINITY ? 0.0f : expf(m_run[g] - m_new);
            m_run[g] = m_new;
            const float p = valid && m_new > -INFINITY ? expf(s[g] - m_new) : 0.0f;
            p_s[g][tid] = p;
            float v = p;
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
            if (lane == 0) red[g][wave] = v;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float v = 0.0f;
#pragma unroll
            for (int w2 = 0; w2 < NW; ++w2) v += red[g][w2];
            l_run[g] = l_run[g]*corr[g] + v;
            const half2 c2 = make_half2(corr[g], corr[g]);
#pragma unroll
            for (int i = 0; i < 8; ++i) a2[g][i] = __hmul2(a2[g][i], c2);
        }

        // 4. V of this tile
        const int k_end = min(NT, n_kv - kt);
        const char * vbase = V + (size_t) kt*nb21 + (size_t) kvh*nb22;
#pragma unroll
        for (int u0 = 0; u0 < RPL; u0 += VB) {
            uint32_t ww[VB][5];
            float    dv[VB];
#pragma unroll
            for (int u = 0; u < VB; ++u) {
                const int kk = min(rg + (u0 + u)*RG, k_end - 1);
                const char * vr = vbase + (size_t) kk*nb21;
                const gcn_u32x4 w4 = *(const gcn_u32x4 *) (vr + qal);
                ww[u][0] = w4.x; ww[u][1] = w4.y; ww[u][2] = w4.z; ww[u][3] = w4.w;
                ww[u][4] = *(const uint32_t *) (vr + qal + 16);
                dv[u] = __half2float(*(const half *) (vr + 34*vb));
            }
#pragma unroll
            for (int u = 0; u < VB; ++u) {
                const int kk = rg + (u0 + u)*RG;
                if (kk >= k_end) break;
                half2 pg[G];
                bool any = false;
#pragma unroll
                for (int g = 0; g < G; ++g) { const float pf = p_s[g][kk]; any |= pf != 0.0f; pg[g] = make_half2(pf, pf); }
                if (!any) continue;
                const half2 dv2 = make_half2(dv[u], dv[u]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t q = qsh ? __builtin_amdgcn_alignbyte(ww[u][j + 1], ww[u][j], 2) : ww[u][j];
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const half2 x2 = __hmul2(dv2, make_half2((float) (int8_t) (q >> (16*c)), (float) (int8_t) (q >> (16*c + 8))));
#pragma unroll
                        for (int g = 0; g < G; ++g) a2[g][2*j + c] = __hfma2(pg[g], x2, a2[g][2*j + c]);
                    }
                }
            }
        }
        __syncthreads();                         // p_s and red are reused by the next tile
    }

    // 5. sum the row groups (shuffles within a wave, then the waves in LDS) and write this chunk's partial result
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = (i & 1) ? __high2float(a2[g][i >> 1]) : __low2float(a2[g][i >> 1]);
            v += __shfl_xor(v, 8, 64);
            v += __shfl_xor(v, 16, 64);
            v += __shfl_xor(v, 32, 64);
            if (lane < 8) acc_s[wave][g][32*vb + 16*hb + i] = v;
        }
    __syncthreads();
    for (int i = tid; i < G*D; i += NT) {
        const int g = i / D, d = i % D;
        float v = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < NW; ++w2) v += acc_s[w2][g][d];
        part[((size_t) chunk*n_head + head0 + g)*D + d] = v;
    }
    if (tid < G) {
        meta[(size_t) chunk*n_head + head0 + tid] = make_float2(m_run[tid], l_run[tid]);
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, part, meta, scale, n_kv, n_head, nb02, nb11, nb12, nb21, nb22, bias, tiles);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

// combine the splits of every head; dst[head*D + d] (one token, one sequence)
static __global__ void __launch_bounds__(GCN_FA_D, 1) gcn_fa_dec_combine(
        const float * __restrict__ part, const float2 * __restrict__ meta, const float * __restrict__ sinks,
        float * __restrict__ dst, const int n_split, const int n_head) {
    const int h = blockIdx.x, d = threadIdx.x;
    float M = sinks ? sinks[h] : -INFINITY;
    for (int s = 0; s < n_split; ++s) M = fmaxf(M, meta[(size_t) s*n_head + h].x);
    float L = sinks ? expf(sinks[h] - M) : 0.0f, O = 0.0f;
    if (M > -INFINITY) {
        for (int s = 0; s < n_split; ++s) {
            const float2 ml = meta[(size_t) s*n_head + h];
            if (ml.x == -INFINITY) continue;
            const float w = expf(ml.x - M);
            L += w*ml.y;
            O += w*part[((size_t) s*n_head + h)*GCN_FA_D + d];
        }
    }
    dst[(size_t) h*GCN_FA_D + d] = L > 0.0f ? O/L : 0.0f;
}

// =================================================================================================
// gfx906 flash-decoding for D=256, G in {4, 6, 8}, q8_0 K + (q8_0 or q4_0) V, nq in [1..16]
// (Qwen3.5/3.8 single-token decode + MTP / DFlash2 / Ngram speculative verify)
// =================================================================================================
#define GCN_FA256_D  256
#define GCN_FA256_NB (GCN_FA256_D/32)   // 8 q8_0 blocks per row (272 bytes = two 136-byte halves)

template <int G, int NT, ggml_type VType>
static __global__ void __launch_bounds__(NT, 2) gcn_fa_dec_split_256(
        const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V, const half * __restrict__ mask,
        float * __restrict__ part, float2 * __restrict__ meta, const float scale, const int n_kv, const int n_head,
        const int nb01, const int nb02, const int nb11, const int nb12, const int nb21, const int nb22,
        const size_t mask_s1, const int n_split, const int tiles) {
#if defined(GCN)
    static_assert(VType == GGML_TYPE_Q8_0 || VType == GGML_TYPE_Q4_0, "unsupported VType");
    constexpr int D = GCN_FA256_D, NB = GCN_FA256_NB, NW = NT/64;
    const int chunk = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int qi    = blockIdx.z;
    const int head0 = kvh*G;
    const int tid   = threadIdx.x;
    const int lane  = tid & 63;
    const int wave  = tid >> 6;
    const int k0    = chunk*tiles*NT;

    __shared__ int   q_i[G][D/4];
    __shared__ float q_d[G][NB];
    __shared__ float red[G][NW];
    __shared__ union {
        int8_t q_b[G][D];
        float  p_s[G][NT];
        float  acc_s[NW][G][D];
    } sh;

    // 1. quantize Q[qi, head0..head0+G-1, 0..255] once per workgroup
    for (int i = tid; i < G*D; i += NT) {
        const int g = i >> 8, dd = i & 255;
        const float v = ((const float *) (Q + (size_t) qi*nb01 + (size_t) (head0 + g)*nb02))[dd]*scale;
        float amax = warp_reduce_max<32>(fabsf(v));
        const float d = amax/127.0f;
        sh.q_b[g][dd] = (int8_t) (d > 0.0f ? __float2int_rn(v/d) : 0);
        if ((dd & 31) == 0) q_d[g][dd >> 5] = d;
    }
    __syncthreads();
    for (int i = tid; i < G*(D/4); i += NT) {
        const int g = i >> 6, j = i & 63;
        q_i[g][j] = *(const int *) &sh.q_b[g][4*j];
    }
    __syncthreads();

    // V mapping for D=256: 16 values per lane (half a 32-value block), 16 lanes per row, RG=NT/16 rows at a time
    constexpr int RG  = NT/16;
    constexpr int RPL = NT/RG;
    constexpr int V_BS = (VType == GGML_TYPE_Q8_0) ? 34 : 18;
    const int l16 = tid & 15, rg = tid >> 4;
    const int vb  = l16 >> 1, hb = l16 & 1;
    const int qbyte = (VType == GGML_TYPE_Q8_0) ? (34*vb + 2 + 16*hb) : (18*vb + 2);
    const int qal   = qbyte & ~3;
    const bool qsh  = (qbyte & 3) != 0;

    float m_run[G], l_run[G];
    half2 a2[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_run[g] = -INFINITY; l_run[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a2[g][i] = make_half2(0.0f, 0.0f);
    }

    const half * mask_q = mask + (size_t) qi*mask_s1;
    const char * kbase  = K + (size_t) kvh*nb12;

    for (int t = 0; t < tiles; ++t) {
        const int kt = k0 + t*NT;
        if (kt >= n_kv) {
            break;
        }
        // 2. scores of this lane's key: 4 chunks of 2 q8_0 blocks (68 bytes = 17 dwords) to keep VGPRs <= 128
        const int k = kt + tid;
        const bool in_range = k < n_kv;
        const int kc = in_range ? k : n_kv - 1;
        const float mf = __half2float(mask_q[kc]);
        const bool valid = in_range && mf > -INFINITY && mf > -65000.0f;
        float s[G];
        if (valid) {
            float sc[G] = {};
            const uint32_t * row = (const uint32_t *) (kbase + (size_t) kc*nb11);
            for (int c2 = 0; c2 < 4; ++c2) {
                const uint32_t * rp = row + c2*17;
                uint32_t w[17];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const gcn_u32x4 v4 = *(const gcn_u32x4 *) (rp + 4*i);
                    w[4*i] = v4.x; w[4*i + 1] = v4.y; w[4*i + 2] = v4.z; w[4*i + 3] = v4.w;
                }
                w[16] = rp[16];
                // Block 0 of pair (offset 0, wi=0, off=false)
                {
                    const uint16_t dh = (uint16_t) (w[0] & 0xFFFF);
                    const float dkb = __half2float(*(const half *) &dh);
                    int si[G] = {};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int qk = (int) __builtin_amdgcn_alignbyte(w[1 + j], w[j], 2);
#pragma unroll
                        for (int g = 0; g < G; ++g) si[g] = ggml_cuda_dp4a(qk, q_i[g][16*c2 + j], si[g]);
                    }
#pragma unroll
                    for (int g = 0; g < G; ++g) sc[g] += dkb*q_d[g][2*c2]*(float) si[g];
                }
                // Block 1 of pair (offset 34, wi=8, off=true)
                {
                    const uint16_t dh = (uint16_t) (w[8] >> 16);
                    const float dkb = __half2float(*(const half *) &dh);
                    int si[G] = {};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int qk = (int) w[9 + j];
#pragma unroll
                        for (int g = 0; g < G; ++g) si[g] = ggml_cuda_dp4a(qk, q_i[g][16*c2 + 8 + j], si[g]);
                    }
#pragma unroll
                    for (int g = 0; g < G; ++g) sc[g] += dkb*q_d[g][2*c2 + 1]*(float) si[g];
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) s[g] = sc[g] + mf;
        } else {
#pragma unroll
            for (int g = 0; g < G; ++g) s[g] = -INFINITY;
        }

        // 3. online softmax over the tile
        float mt[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float v = warp_reduce_max<64>(s[g]);
            if (lane == 0) red[g][wave] = v;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float v = red[g][0];
#pragma unroll
            for (int w2 = 1; w2 < NW; ++w2) v = fmaxf(v, red[g][w2]);
            mt[g] = v;
        }
        __syncthreads();
        float corr[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float m_new = fmaxf(m_run[g], mt[g]);
            corr[g] = m_run[g] == -INFINITY ? 0.0f : expf(m_run[g] - m_new);
            m_run[g] = m_new;
            const float p = valid && m_new > -INFINITY ? expf(s[g] - m_new) : 0.0f;
            sh.p_s[g][tid] = p;
            const float v = warp_reduce_sum<64>(p);
            if (lane == 0) red[g][wave] = v;
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float v = 0.0f;
#pragma unroll
            for (int w2 = 0; w2 < NW; ++w2) v += red[g][w2];
            l_run[g] = l_run[g]*corr[g] + v;
            const half2 c2 = make_half2(corr[g], corr[g]);
#pragma unroll
            for (int i = 0; i < 8; ++i) a2[g][i] = __hmul2(a2[g][i], c2);
        }

        // 4. V of this tile (non-unrolled outer loop to keep VGPRs <= 128 for 2x occupancy)
        const int k_end = min(NT, n_kv - kt);
        const char * vbase = V + (size_t) kt*nb21 + (size_t) kvh*nb22;
        for (int u = 0; u < RPL; ++u) {
            const int kk = rg + u*RG;
            if (kk >= k_end) break;
            half2 pg[G];
            bool any = false;
#pragma unroll
            for (int g = 0; g < G; ++g) { const float pf = sh.p_s[g][kk]; any |= pf != 0.0f; pg[g] = make_half2(pf, pf); }
            if (!any) continue;
            const char * vr = vbase + (size_t) kk*nb21;
            const gcn_u32x4 w4 = *(const gcn_u32x4 *) (vr + qal);
            uint32_t ww[5] = { w4.x, w4.y, w4.z, w4.w, qsh ? *(const uint32_t *) (vr + qal + 16) : 0u };
            const float dv = __half2float(*(const half *) (vr + V_BS*vb));
            const half2 dv2 = make_half2(dv, dv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t q = qsh ? __builtin_amdgcn_alignbyte(ww[j + 1], ww[j], 2) : ww[j];
                if constexpr (VType == GGML_TYPE_Q4_0) {
                    if (hb) q >>= 4;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const float v0 = (float) (((int) (q >> (16*c))     & 15) - 8);
                        const float v1 = (float) (((int) (q >> (16*c + 8)) & 15) - 8);
                        const half2 x2 = __hmul2(dv2, make_half2(v0, v1));
#pragma unroll
                        for (int g = 0; g < G; ++g) a2[g][2*j + c] = __hfma2(pg[g], x2, a2[g][2*j + c]);
                    }
                } else {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const half2 x2 = __hmul2(dv2, make_half2((float) (int8_t) (q >> (16*c)), (float) (int8_t) (q >> (16*c + 8))));
#pragma unroll
                        for (int g = 0; g < G; ++g) a2[g][2*j + c] = __hfma2(pg[g], x2, a2[g][2*j + c]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // 5. reduce across row groups (16 lanes/row -> 4 rows/wave) and across waves in LDS
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = (i & 1) ? __high2float(a2[g][i >> 1]) : __low2float(a2[g][i >> 1]);
            v += __shfl_xor(v, 16, 64);
            v += __shfl_xor(v, 32, 64);
            if (lane < 16) sh.acc_s[wave][g][32*vb + 16*hb + i] = v;
        }
    __syncthreads();
    const size_t split_off = ((size_t) qi*n_split + chunk)*n_head + head0;
    for (int i = tid; i < G*D; i += NT) {
        const int g = i >> 8, d = i & 255;
        float v = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < NW; ++w2) v += sh.acc_s[w2][g][d];
        part[(split_off + g)*D + d] = v;
    }
    if (tid < G) {
        meta[split_off + tid] = make_float2(m_run[tid], l_run[tid]);
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, part, meta, scale, n_kv, n_head, nb01, nb02, nb11, nb12, nb21, nb22, mask_s1, n_split, tiles);
    NO_DEVICE_CODE;
#endif // defined(GCN)
}

static __global__ void __launch_bounds__(GCN_FA256_D, 1) gcn_fa_dec_combine_256(
        const float * __restrict__ part, const float2 * __restrict__ meta, const float * __restrict__ sinks,
        float * __restrict__ dst, const int n_split, const int n_head) {
    const int h  = blockIdx.x;
    const int qi = blockIdx.y;
    const int d  = threadIdx.x;
    const size_t q_base = (size_t) qi*n_split*n_head;
    float M = sinks ? sinks[h] : -INFINITY;
    for (int s = 0; s < n_split; ++s) M = fmaxf(M, meta[q_base + (size_t) s*n_head + h].x);
    float L = sinks ? expf(sinks[h] - M) : 0.0f, O = 0.0f;
    if (M > -INFINITY) {
        for (int s = 0; s < n_split; ++s) {
            const float2 ml = meta[q_base + (size_t) s*n_head + h];
            if (ml.x == -INFINITY) continue;
            const float w = expf(ml.x - M);
            L += w*ml.y;
            O += w*part[(q_base + (size_t) s*n_head + h)*GCN_FA256_D + d];
        }
    }
    dst[((size_t) qi*n_head + h)*GCN_FA256_D + d] = L > 0.0f ? O/L : 0.0f;
}

enum gcn_fa_dec_mode {
    GCN_FA_DEC_NONE = 0,
    GCN_FA_DEC_D128_G3,
    GCN_FA_DEC_D256,
};

static gcn_fa_dec_mode ggml_cuda_gcn_fa_dec_check(int device, const ggml_tensor * dst, int & out_nt, int & out_g) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC"); return !(e && e[0] == '0'); }();
    static const int  nt = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC_NT"); return e ? atoi(e) : 256; }();
    out_nt = nt;
    out_g  = 0;
    if (!on) {
        return GCN_FA_DEC_NONE;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_GCN(cc)) {
        return GCN_FA_DEC_NONE;
    }
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3], * sinks = dst->src[4], * kv_rows = dst->src[5];
    if (kv_rows != nullptr || (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst))) {
        return GCN_FA_DEC_NONE;
    }
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    const bool v_ok = (V->type == GGML_TYPE_Q8_0 && V->nb[0] == sizeof(block_q8_0)) ||
                      (Q->ne[0] == GCN_FA256_D && V->type == GGML_TYPE_Q4_0 && V->nb[0] == sizeof(block_q4_0));
    if (Q->type != GGML_TYPE_F32 || Q->ne[3] != 1 || Q->nb[0] != sizeof(float) ||
        K->type != GGML_TYPE_Q8_0 || !v_ok || K->ne[0] != Q->ne[0] || V->ne[0] != Q->ne[0] ||
        K->ne[2] <= 0 || V->ne[2] != K->ne[2] || K->ne[3] != 1 || V->ne[3] != 1 ||
        K->nb[0] != sizeof(block_q8_0) || K->nb[1] % 4 != 0 || K->nb[2] % 4 != 0 ||
        V->nb[1] % 2 != 0 || V->nb[2] % 2 != 0 ||
        !mask || mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1] ||
        max_bias != 0.0f || softcap != 0.0f || (sinks && sinks->type != GGML_TYPE_F32) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return GCN_FA_DEC_NONE;
    }

    const int n_kv = K->ne[1];
    const int nq   = Q->ne[1];

    // Mode 1: Inkling-2 D=128, G=3, nq=1 (with optional indexed bias)
    if (Q->ne[0] == GCN_FA_D && nq == 1 && V->type == GGML_TYPE_Q8_0 && Q->ne[2] == GCN_FA_G*K->ne[2] && (nt == 128 || nt == 256 || nt == 512)) {
        static const int min_kv = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC_MIN_KV"); return e ? atoi(e) : 6144; }();
        if (n_kv < min_kv) {
            return GCN_FA_DEC_NONE;
        }
        out_g = GCN_FA_G;
        return GCN_FA_DEC_D128_G3;
    }

    // Mode 2: Qwen3.5/3.8 D=256, G in {4, 6, 8}, nq in [1..16], q8_0 K + (q8_0 or q4_0) V
    if (Q->ne[0] == GCN_FA256_D && nq >= 1 && nq <= 16 && !ggml_flash_attn_ext_has_bias(dst) &&
        Q->ne[2] % K->ne[2] == 0) {
        const int g = Q->ne[2] / K->ne[2];
        if (g != 4 && g != 6 && g != 8) {
            return GCN_FA_DEC_NONE;
        }
        static const int min_kv_256_1 = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC256_MIN_KV"); return e ? atoi(e) : 1024; }();
        static const int min_kv_256_m = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC256_SPEC_MIN_KV"); return e ? atoi(e) : 512; }();
        // When V is Q4_0, upstream fattn-vec has no q8_0-q4_0 kernel and would dequantize KV to F16;
        // prefer gcn_fa_dec_split_256 for any n_kv >= 1 to avoid F16 conversion overhead and scratch VRAM.
        const int min_kv_req = (V->type == GGML_TYPE_Q4_0) ? 1 : (nq == 1 ? min_kv_256_1 : min_kv_256_m);
        if (n_kv < min_kv_req) {
            return GCN_FA_DEC_NONE;
        }
        out_g  = g;
        out_nt = 256;
        return GCN_FA_DEC_D256;
    }

    return GCN_FA_DEC_NONE;
}

bool ggml_cuda_gcn_fa_dec_supported(int device, const ggml_tensor * dst) {
    int nt = 0, g = 0;
    return ggml_cuda_gcn_fa_dec_check(device, dst, nt, g) != GCN_FA_DEC_NONE;
}

bool ggml_cuda_gcn_fa_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    int nt = 0, g = 0;
    const gcn_fa_dec_mode mode = ggml_cuda_gcn_fa_dec_check(ctx.device, dst, nt, g);
    if (mode == GCN_FA_DEC_NONE) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3], * sinks = dst->src[4];
    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const int n_kv   = K->ne[1];
    const int n_head = Q->ne[2];
    const int nq     = Q->ne[1];
    static const int tiles_env = [] { const char * e = getenv("GGML_CUDA_GCN_FA_DEC_TILES"); return e ? atoi(e) : 0; }();
    const int n_tiles = (n_kv + nt - 1)/nt;
    const int tiles   = tiles_env > 0 ? tiles_env : std::max(1, (int) lrintf(sqrtf((float) n_tiles)*0.5f));
    const int n_split = (n_tiles + tiles - 1)/tiles;
    cudaStream_t stream = ctx.stream();

    if (mode == GCN_FA_DEC_D128_G3) {
        const bool has_bias = ggml_flash_attn_ext_bias_is_indexed(dst);
        const ggml_tensor * bias_table   = has_bias ? dst->src[6] : nullptr;
        const ggml_tensor * bias_indices = has_bias ? dst->src[7] : nullptr;
        const fattn_bias_indexed bias{
            has_bias ? (const float   *) bias_table->data : nullptr,
            has_bias ? (const int32_t *) bias_indices->data : nullptr,
            has_bias ? bias_table->ne[0] : 0,
            has_bias ? bias_indices->ne[0] : 0,
            has_bias ? bias_table->ne[0]*bias_table->ne[1] : 0
        };
        ggml_cuda_pool_alloc<float>  part(ctx.pool(), (size_t) n_split*n_head*GCN_FA_D);
        ggml_cuda_pool_alloc<float2> meta(ctx.pool(), (size_t) n_split*n_head);
        const dim3 grid(n_split, K->ne[2], 1);
#define GCN_FA_LAUNCH(NT_) gcn_fa_dec_split<NT_><<<grid, NT_, 0, stream>>>((const char *) Q->data, (const char *) K->data, \
            (const char *) V->data, (const half *) mask->data, part.ptr, meta.ptr, scale, n_kv, n_head, (int) Q->nb[2], (int) K->nb[1], \
            (int) K->nb[2], (int) V->nb[1], (int) V->nb[2], bias, tiles)
        if (nt == 128) { GCN_FA_LAUNCH(128); } else if (nt == 512) { GCN_FA_LAUNCH(512); } else { GCN_FA_LAUNCH(256); }
#undef GCN_FA_LAUNCH
        gcn_fa_dec_combine<<<n_head, GCN_FA_D, 0, stream>>>(part.ptr, meta.ptr, sinks ? (const float *) sinks->data : nullptr,
                (float *) dst->data, n_split, n_head);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Mode 2: D=256, G in {4, 6, 8}, nq in [1..16], q8_0 K + (q8_0 or q4_0) V
    ggml_cuda_pool_alloc<float>  part(ctx.pool(), (size_t) nq*n_split*n_head*GCN_FA256_D);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), (size_t) nq*n_split*n_head);
    const dim3 grid(n_split, K->ne[2], nq);
    const size_t mask_s1 = mask->nb[1] / sizeof(half);
#define GCN_FA256_LAUNCH(G_, VT_) gcn_fa_dec_split_256<G_, 256, VT_><<<grid, 256, 0, stream>>>((const char *) Q->data, (const char *) K->data, \
        (const char *) V->data, (const half *) mask->data, part.ptr, meta.ptr, scale, n_kv, n_head, (int) Q->nb[1], (int) Q->nb[2], \
        (int) K->nb[1], (int) K->nb[2], (int) V->nb[1], (int) V->nb[2], mask_s1, n_split, tiles)
    if (V->type == GGML_TYPE_Q4_0) {
        if (g == 4) { GCN_FA256_LAUNCH(4, GGML_TYPE_Q4_0); } else if (g == 8) { GCN_FA256_LAUNCH(8, GGML_TYPE_Q4_0); } else { GCN_FA256_LAUNCH(6, GGML_TYPE_Q4_0); }
    } else {
        if (g == 4) { GCN_FA256_LAUNCH(4, GGML_TYPE_Q8_0); } else if (g == 8) { GCN_FA256_LAUNCH(8, GGML_TYPE_Q8_0); } else { GCN_FA256_LAUNCH(6, GGML_TYPE_Q8_0); }
    }
#undef GCN_FA256_LAUNCH
    gcn_fa_dec_combine_256<<<dim3(n_head, nq, 1), GCN_FA256_D, 0, stream>>>(
            part.ptr, meta.ptr, sinks ? (const float *) sinks->data : nullptr,
            (float *) dst->data, n_split, n_head);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
