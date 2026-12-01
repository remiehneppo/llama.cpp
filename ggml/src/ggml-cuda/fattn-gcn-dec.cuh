#pragma once

#include "common.cuh"

// gfx906 flash-decoding kernels:
//   - D=128, G=3, nq=1, q8_0 K/V (Inkling-2, with optional indexed bias & sinks)
//   - D=256, G in {4, 6, 8}, nq in [1..16], q8_0 K + (q8_0 or q4_0) V (Qwen3.5/3.8 + MTP/DFlash2 verify)
// Returns false (and does nothing) when the op is not eligible; GGML_CUDA_GCN_FA_DEC=0 turns it off.
bool ggml_cuda_gcn_fa_dec_supported(int device, const ggml_tensor * dst);
bool ggml_cuda_gcn_fa_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
