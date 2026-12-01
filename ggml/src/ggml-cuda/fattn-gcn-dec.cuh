#pragma once

#include "common.cuh"

// gfx906 flash-decoding kernels for q8_0 K/V:
//   - D=128, G=3, nq=1 (Inkling-2, with optional indexed bias & sinks)
//   - D=256, G in {4, 6, 8}, nq in [1..8] (Qwen3.5/3.8 single-token decode + MTP speculative verify)
// Returns false (and does nothing) when the op is not eligible; GGML_CUDA_GCN_FA_DEC=0 turns it off.
bool ggml_cuda_gcn_fa_dec_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_gcn_fa_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
