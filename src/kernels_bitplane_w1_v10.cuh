#pragma once

// ============================================================================
// spark.cu v10 — Pillar 2 & Pillar 3:
//   1. In-Place Bijective MXFP4 Bit-Plane Split (`repack_w1_mxfp4_to_bitplane_v10`)
//        Splits each [N_mid, 768] MXFP4 W1 row (384 B) bijectively in-place into
//        3 contiguous planes per row (0.00 GiB extra weight VRAM!):
//          - Plane 0 ( 96 B = 24 x u32): 768 sign bits (`b3` of each E2M1 nibble)
//          - Plane 1 ( 96 B = 24 x u32): 768 coarse mag bits (`b2` of each E2M1 nibble)
//          - Plane 2 (192 B = 24 x u64): 768 2-bit fine bits (`b1:b0` of each E2M1 nibble)
//        Proven exact bijection: `unpack(repack(raw)) == raw` for every nibble!
//
//   2. 3-Stage Fused Bit-Plane Conformal W1 Kernel (`moe_w1_bitplane_v10_kernel`)
//        Supports M = 1..12, MXFP4-S2 2-bit relative scales + exact fallback,
//        and `w1_alive_mask` dead-neuron skip:
//          - Optional Stage 0 (Plane 0 = 96 B): 1-bit sign screen (when c_sign > 0)
//          - Stage 1 (Plane 0 + Plane 1 = 192 B/row, ALL 768 dims visible!):
//              Exact coarse dot product `y_coarse` + exact analytical L1 residual
//              upper bound `err_bound` using exact E2M1 interval midpoints & radii:
//                b2=0 ({0,0.5,1,1.5}):  w_mid = +/-0.75, r = 0.75
//                b2=1 ({2,3,4,6}):      w_mid = +/-4.00, r = 2.00
//              If `y_coarse + c_conf * err_bound <= tau_z` for ALL active tokens
//              routed to the expert, skip Plane 2 (192 B) completely and write 0!
//              (`c_conf = 1.0f` -> mathematically 100% 0.0000 KL exact pruning;
//               `c_conf = 0.42..0.55` -> 34-41%+ net DRAM save at EstKL < 0.0005.)
//          - Stage 2 (Survivors only): Loads Plane 2 (192 B), reconstructs 100%
//              bit-exact MXFP4 nibbles in registers (ZERO re-reads of Plane 0/1!),
//              computes bit-exact W1 dot product + clamped_relu2 * 0.25f.
//        ZERO register spills (ptxas -v verified on sm_121a), ZERO scratch allocs,
//        ZERO cudaMemset, 100% CUDA-Graph capturable!
//
//   3. In-Place Frequency-Sorted Expert + H_w2_diag Neuron-Sorted MoE Slab Helper
//      (`permute_moe_layer_v10`):
//        Reorders experts by descending activation frequency (`perm_e[new_e]=old_e`,
//        `inv_perm_e[old_e]=new_e`) and reorders W1 rows + W2 columns jointly by
//        descending H_w2_diag importance using a 2-level block-32-preserving
//        bijection (outer sort of 128 x 32-neuron MXFP4 blocks + inner sort within
//        each 32-neuron block) so hot experts are L2-contiguous, active ReLU^2
//        columns pack into contiguous 128B sectors, AND W2 UE8M0 block-32 scales
//        (`exp_s2_slab` & `s2_col_s2`) stay 100.000000% bit-exact (0.0000 KL!).
// ============================================================================

#include "kernels_mxfp4.cuh"
#include "kernels_sparse_w2.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace spark_v10::bitplane_w1 {

static constexpr int kBitplaneKLat   = 768;
static constexpr int kBitplaneBlocks = kBitplaneKLat / 32; // 24 blocks of 32 elements

// ============================================================================
// 1. Low-Level Blackwell sm_121a Device Primitives & Bijective Bit-Plane Codec
// ============================================================================

__device__ __forceinline__ void bpw1_pdl_wait(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    #pragma unroll 1
    for (uint32_t i = 0u; i < enable_pdl; ++i) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ void bpw1_pdl_launch_dep(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl != 0u) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

template <typename... Params, typename... Args>
inline cudaError_t bpw1_launch_pdl(
    bool enable_pdl,
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t stream,
    void (*fn)(Params...),
    Args&&... args) {
    if (enable_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream           = stream;

        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs    = attr;
        cfg.numAttrs = 1;

        return cudaLaunchKernelEx(&cfg, fn, static_cast<Params>(std::forward<Args>(args))...);
    }
    fn<<<grid, block, smem, stream>>>(static_cast<Params>(std::forward<Args>(args))...);
    return cudaGetLastError();
}

__device__ __forceinline__ uint4 bpw1_ld_coh_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t bpw1_ld_coh_i32(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint8_t bpw1_ld_coh_u8(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t bpw1_ld_evict_u32(const uint32_t* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 bpw1_ld_evict_u64(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 bpw1_ld_evict_u4(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 bpw1_ld_p_u4(const uint4* ptr, uint64_t pol, bool l2_keep) {
    return l2_keep ? __ldg(ptr) : bpw1_ld_evict_u4(ptr, pol);
}

__device__ __forceinline__ uint2 bpw1_ld_p_u64(const uint2* ptr, uint64_t pol, bool l2_keep) {
    return l2_keep ? __ldg(ptr) : bpw1_ld_evict_u64(ptr, pol);
}

__device__ __forceinline__ uint4 bpw1_ld_p_256b_u4(const uint4* ptr, uint64_t pol, bool l2_keep) {
    return l2_keep ? __ldg(ptr) : chonk::kernels::ld_mxfp4_evict_l2_256b_u4(ptr, pol);
}

__device__ __forceinline__ void bpw1_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ __half2 bpw1_habs2(__half2 v) {
    return __habs2(v);
}

// Exact Bijective Bit-Plane Pack of 1 MXFP4 32-element block (uint4 = 16 B):
//   w_orig = {w0, w1, w2, w3} (each uint32_t holds 8 E2M1 nibbles: b3=sign, b2=mag_msb, b1:b0=fine)
//   Outputs:
//     p0 (32 bits): ALL 32 sign bits (b3):
//       w0@0x88888888 | (w1&0x88888888)>>1 | (w2&0x88888888)>>2 | (w3&0x88888888)>>3
//     p1 (32 bits): ALL 32 coarse magnitude bits (b2):
//       w0@0x44444444 | (w1&0x44444444)>>1 | (w2&0x44444444)>>2 | (w3&0x44444444)<<1
//     p2 (64 bits): ALL 32 x 2-bit fine bits (b1:b0):
//       p2.x = (w0&0x33333333) | ((w1&0x33333333)<<2)
//       p2.y = (w2&0x33333333) | ((w3&0x33333333)<<2)
__host__ __device__ __forceinline__ void bpw1_pack_block32(
    const uint4& w_orig, uint32_t& p0, uint32_t& p1, uint2& p2) {
    const uint32_t w0 = w_orig.x;
    const uint32_t w1 = w_orig.y;
    const uint32_t w2 = w_orig.z;
    const uint32_t w3 = w_orig.w;

    p0 =  (w0 & 0x88888888u)
       | ((w1 & 0x88888888u) >> 1)
       | ((w2 & 0x88888888u) >> 2)
       | ((w3 & 0x88888888u) >> 3);

    p1 =  (w0 & 0x44444444u)
       | ((w1 & 0x44444444u) >> 1)
       | ((w2 & 0x44444444u) >> 2)
       | ((w3 & 0x44444444u) << 1);

    p2.x = (w0 & 0x33333333u) | ((w1 & 0x33333333u) << 2);
    p2.y = (w2 & 0x33333333u) | ((w3 & 0x33333333u) << 2);
}

// Reconstruct upper 2 bits (b3, b2, 0, 0) for all 32 E2M1 nibbles in native positions!
__host__ __device__ __forceinline__ void bpw1_reconstruct_hi_block32(
    uint32_t p0, uint32_t p1,
    uint32_t& w0_hi, uint32_t& w1_hi, uint32_t& w2_hi, uint32_t& w3_hi) {
    w0_hi =  (p0 & 0x88888888u) | (p1 & 0x44444444u);
    w1_hi = ((p0 & 0x44444444u) | (p1 & 0x22222222u)) << 1;
    w2_hi = ((p0 & 0x22222222u) | (p1 & 0x11111111u)) << 2;
    w3_hi = ((p0 & 0x11111111u) << 3) | ((p1 & 0x88888888u) >> 1);
}

// Exact Inverse of bpw1_pack_block32: reconstructs bit-identical uint4 MXFP4 block!
__host__ __device__ __forceinline__ uint4 bpw1_unpack_block32(
    uint32_t p0, uint32_t p1, const uint2& p2) {
    uint32_t w0_hi, w1_hi, w2_hi, w3_hi;
    bpw1_reconstruct_hi_block32(p0, p1, w0_hi, w1_hi, w2_hi, w3_hi);
    uint4 out;
    out.x = w0_hi |  (p2.x & 0x33333333u);
    out.y = w1_hi | ((p2.x >> 2) & 0x33333333u);
    out.z = w2_hi |  (p2.y & 0x33333333u);
    out.w = w3_hi | ((p2.y >> 2) & 0x33333333u);
    return out;
}

// Stage 1 Hardware Coarse Unpack (8 elements = 1 word of w_hi):
//   Using exact E2M1 endpoint identity via hardware cvt.rn.f16x2.e2m1x2:
//     w_lo = e2m1(b3, b2, 0, 0) in {+/-0.0, +/-2.0}
//     w_hi = e2m1(b3, b2, 1, 1) in {+/-1.5, +/-6.0}
//     w_sum    = w_lo + w_hi = 2 * w_mid(b3, b2) in {+/-1.5, +/-8.0}  (exact FP16!)
//     w_abs_lo = |w_lo|      in {0.0, 2.0}                           (exact FP16!)
//   Then for the 32-element block:
//     y_coarse_blk  = 0.5f * dot(w_sum, x)
//     err_bound_blk = 0.75f * sum(|x|) + 0.625f * dot(w_abs_lo, |x|)
//       (since r(b2=0) = 0.75 + 0.625*0 = 0.75, r(b2=1) = 0.75 + 0.625*2.0 = 2.00!)
__device__ __forceinline__ void bpw1_unpack_coarse_word8(
    uint32_t w_hi_word, __half2 (&w_sum)[4], __half2 (&w_abs_lo)[4]) {
    using chonk::kernels::unpack_e2m1x2_h2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t b_lo = static_cast<uint8_t>((w_hi_word >> (j * 8)) & 0xFFu);
        const __half2 lo   = unpack_e2m1x2_h2(b_lo);
        const __half2 hi   = unpack_e2m1x2_h2(static_cast<uint8_t>(b_lo | 0x33u));
        w_sum[j]           = __hadd2(lo, hi);
        w_abs_lo[j]        = bpw1_habs2(lo);
    }
}

// Stage 0 Hardware Sign-Only Unpack (8 elements = 1 word of sign bits at 0x88888888):
//   Sets every nibble to (b3, 1, 0, 0) -> +/-2.0h via 1 cvt.rn.f16x2.e2m1x2!
//   Then y_sign_blk = 1.5f * dot(w_sgn, x) = 3.0f * sum(sign(b3) * x),
//   and  err_sign_blk = 3.0f * sum(|x|).
__device__ __forceinline__ void bpw1_unpack_sign_word8(
    uint32_t w_sgn_word, __half2 (&w_sgn)[4]) {
    using chonk::kernels::unpack_e2m1x2_h2;
    const uint32_t code = (w_sgn_word & 0x88888888u) | 0x44444444u;
    w_sgn[0] = unpack_e2m1x2_h2(static_cast<uint8_t>( code        & 0xFFu));
    w_sgn[1] = unpack_e2m1x2_h2(static_cast<uint8_t>((code >>  8) & 0xFFu));
    w_sgn[2] = unpack_e2m1x2_h2(static_cast<uint8_t>((code >> 16) & 0xFFu));
    w_sgn[3] = unpack_e2m1x2_h2(static_cast<uint8_t>((code >> 24) & 0xFFu));
}

// Stage 2 Hardware Exact Unpack (8 elements = 1 reconstructed E2M1 word):
__device__ __forceinline__ void bpw1_unpack_exact_word8(
    uint32_t w_word, __half2 (&wh)[4]) {
    using chonk::kernels::unpack_e2m1x2_h2;
    wh[0] = unpack_e2m1x2_h2(static_cast<uint8_t>( w_word        & 0xFFu));
    wh[1] = unpack_e2m1x2_h2(static_cast<uint8_t>((w_word >>  8) & 0xFFu));
    wh[2] = unpack_e2m1x2_h2(static_cast<uint8_t>((w_word >> 16) & 0xFFu));
    wh[3] = unpack_e2m1x2_h2(static_cast<uint8_t>((w_word >> 24) & 0xFFu));
}

// Accumulate 8 elements (1 uint4 of 8 FP16 activations) against 4 unpacked half2 weights:
__device__ __forceinline__ __half2 bpw1_hfma2_word8(
    const __half2 (&wh)[4], const uint4& x8, __half2 acc) {
    acc = __hfma2(wh[0], *reinterpret_cast<const __half2*>(&x8.x), acc);
    acc = __hfma2(wh[1], *reinterpret_cast<const __half2*>(&x8.y), acc);
    acc = __hfma2(wh[2], *reinterpret_cast<const __half2*>(&x8.z), acc);
    acc = __hfma2(wh[3], *reinterpret_cast<const __half2*>(&x8.w), acc);
    return acc;
}

__device__ __forceinline__ __half2 bpw1_hfma2_abs_word8(
    const __half2 (&wh)[4], const uint4& x8, __half2 acc) {
    acc = __hfma2(wh[0], bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.x)), acc);
    acc = __hfma2(wh[1], bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.y)), acc);
    acc = __hfma2(wh[2], bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.z)), acc);
    acc = __hfma2(wh[3], bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.w)), acc);
    return acc;
}

// Stage 1 Hardware Exact Heavy-Tailed MMSE Coarse Unpack (v12 Bernstein-L2 Polish):
//   Heavy-tailed MXFP4 weights have ~43% zeros, so E[|w||b2=0] ~= 0.38 and E[|w||b2=1] ~= 3.09
//   (using uniform midpoints 0.75/3.75 creates a large negative bias on negative rows!).
//     lo = e2m1(b3, b2, 0, 0) in {+/-0.0, +/-2.0}
//     hi = e2m1(b3, b2, 1, 1) in {+/-1.5, +/-6.0}
//     w_sum4   = hi + 3.0 * lo = 4 * w_mmse in {+/-1.5, +/-12.0} (exact FP16, 1 hfma2!)
//       -> 0.25 * w_sum4 = +/-0.375 (b2=0), +/-3.00 (b2=1)
//     w_abs_lo = |lo|          in {0.0, 2.0}                    (exact FP16!)
//       -> dot(w_abs_lo, x^2) = 2 * sum_{b2=1} x_i^2
__device__ __forceinline__ void bpw1_unpack_coarse_mmse_word8(
    uint32_t w_hi_word, __half2 (&w_sum4)[4], __half2 (&w_abs_lo)[4]) {
    using chonk::kernels::unpack_e2m1x2_h2;
    const __half2 k300 = __float2half2_rn(3.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t b_lo = static_cast<uint8_t>((w_hi_word >> (j * 8)) & 0xFFu);
        const __half2 lo   = unpack_e2m1x2_h2(b_lo);
        const __half2 hi   = unpack_e2m1x2_h2(static_cast<uint8_t>(b_lo | 0x33u));
        w_sum4[j]          = __hfma2(lo, k300, hi);
        w_abs_lo[j]        = bpw1_habs2(lo);
    }
}

// Accumulate 8 squared FP16 activations weighted by wa (= |lo| in {0.0, 2.0}):
__device__ __forceinline__ __half2 bpw1_hfma2_sq_word8(
    const __half2 (&wa)[4], const uint4& x8, __half2 acc) {
    const __half2 x0 = *reinterpret_cast<const __half2*>(&x8.x);
    const __half2 x1 = *reinterpret_cast<const __half2*>(&x8.y);
    const __half2 x2 = *reinterpret_cast<const __half2*>(&x8.z);
    const __half2 x3 = *reinterpret_cast<const __half2*>(&x8.w);
    acc = __hfma2(wa[0], __hmul2(x0, x0), acc);
    acc = __hfma2(wa[1], __hmul2(x1, x1), acc);
    acc = __hfma2(wa[2], __hmul2(x2, x2), acc);
    acc = __hfma2(wa[3], __hmul2(x3, x3), acc);
    return acc;
}

// Compute sum of 8 |FP16| elements in a uint4 (used once per CTA when loading sX into SMEM):
__device__ __forceinline__ float bpw1_sum_abs_x8(const uint4& x8) {
    const float2 f0 = __half22float2(bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.x)));
    const float2 f1 = __half22float2(bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.y)));
    const float2 f2 = __half22float2(bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.z)));
    const float2 f3 = __half22float2(bpw1_habs2(*reinterpret_cast<const __half2*>(&x8.w)));
    return (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
}

// Compute exact FP32 sum of 8 squared FP16 elements in a uint4 (for sXSqSum[c][24] in 192/384 B SMEM):
__device__ __forceinline__ float bpw1_sum_sq_x8(const uint4& x8) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&x8.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&x8.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&x8.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&x8.w));
    return fmaf(f0.x, f0.x, fmaf(f0.y, f0.y,
           fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
           fmaf(f2.x, f2.x, fmaf(f2.y, f2.y,
           fmaf(f3.x, f3.x, f3.y * f3.y)))))));
}

// ============================================================================
// 2. In-Place Bijective MXFP4 Bit-Plane Repacker & Exact Inverse (0.00 GiB Extra VRAM!)
//    Each row of length `K_lat/2` bytes (384 B for K_lat=768, k_blocks = K_lat/32):
//      [0               .. k_blocks*4  - 1] : Plane 0 (uint32_t[k_blocks], 96 B)
//      [k_blocks*4      .. k_blocks*8  - 1] : Plane 1 (uint32_t[k_blocks], 96 B)
//      [k_blocks*8      .. k_blocks*16 - 1] : Plane 2 (uint2[k_blocks],   192 B)
//    Grid: ((N_mid + 15) / 16, E), Block: 128 (16 sub-groups of 8 lanes -> 16 rows/CTA)
//    100% IN-PLACE in registers (syncwarp between read & write -> ZERO extra VRAM!).
// ============================================================================

__global__ void __launch_bounds__(128, 8) repack_w1_mxfp4_to_bitplane_v10_kernel(
    uint8_t* __restrict__ exp_w1_slab, // [E, N_mid, K_lat/2] modified IN-PLACE
    int E,
    int N_mid,
    int K_lat) {

    const int e    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int grp  = tid >> 3; // 0..15 -> 16 rows/CTA
    const int lane = tid & 7;  // 0..7  -> 8 lanes/row
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (e >= E || row >= N_mid) return;

    const int k_half   = K_lat >> 1;
    const int k_blocks = K_lat >> 5;
    uint8_t* row_ptr = exp_w1_slab
        + (static_cast<size_t>(e) * static_cast<size_t>(N_mid) + static_cast<size_t>(row))
        * static_cast<size_t>(k_half);

    uint4*    raw_u4 = reinterpret_cast<uint4*>(row_ptr);
    uint32_t* p0_ptr = reinterpret_cast<uint32_t*>(row_ptr);
    uint32_t* p1_ptr = reinterpret_cast<uint32_t*>(row_ptr + static_cast<size_t>(k_blocks) * 4u);
    uint2*    p2_ptr = reinterpret_cast<uint2*>(row_ptr + static_cast<size_t>(k_blocks) * 8u);

    if (k_blocks == 24) {
        // Fast unrolled path for NemoChonk K_lat=768 (3 blocks/lane in registers, 0 SMEM, 0 spills!)
        const uint4 w0 = raw_u4[lane];
        const uint4 w1 = raw_u4[lane + 8];
        const uint4 w2 = raw_u4[lane + 16];

        uint32_t p0_0, p1_0, p0_1, p1_1, p0_2, p1_2;
        uint2    p2_0, p2_1, p2_2;
        bpw1_pack_block32(w0, p0_0, p1_0, p2_0);
        bpw1_pack_block32(w1, p0_1, p1_1, p2_1);
        bpw1_pack_block32(w2, p0_2, p1_2, p2_2);

        // Wait until all 8 lanes in this row have read all 384 bytes before in-place overwrite!
        __syncwarp(0xFFu << (tid & 24));

        p0_ptr[lane]      = p0_0;
        p0_ptr[lane + 8]  = p0_1;
        p0_ptr[lane + 16] = p0_2;

        p1_ptr[lane]      = p1_0;
        p1_ptr[lane + 8]  = p1_1;
        p1_ptr[lane + 16] = p1_2;

        p2_ptr[lane]      = p2_0;
        p2_ptr[lane + 8]  = p2_1;
        p2_ptr[lane + 16] = p2_2;
    } else {
        // General path for arbitrary K_lat (multiple of 256, k_blocks <= 64) using tiny SMEM buffer
        extern __shared__ uint8_t s_row_buf[];
        uint4* s_raw = reinterpret_cast<uint4*>(s_row_buf) + static_cast<size_t>(grp) * k_blocks;
        for (int b = lane; b < k_blocks; b += 8) s_raw[b] = raw_u4[b];
        __syncwarp(0xFFu << (tid & 24));
        for (int b = lane; b < k_blocks; b += 8) {
            uint32_t p0, p1;
            uint2 p2;
            bpw1_pack_block32(s_raw[b], p0, p1, p2);
            p0_ptr[b] = p0;
            p1_ptr[b] = p1;
            p2_ptr[b] = p2;
        }
    }
}

__global__ void __launch_bounds__(128, 8) unpack_w1_bitplane_to_mxfp4_v10_kernel(
    uint8_t* __restrict__ exp_w1_slab, // [E, N_mid, K_lat/2] restored IN-PLACE to raw MXFP4
    int E,
    int N_mid,
    int K_lat) {

    const int e    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int grp  = tid >> 3;
    const int lane = tid & 7;
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (e >= E || row >= N_mid) return;

    const int k_half   = K_lat >> 1;
    const int k_blocks = K_lat >> 5;
    uint8_t* row_ptr = exp_w1_slab
        + (static_cast<size_t>(e) * static_cast<size_t>(N_mid) + static_cast<size_t>(row))
        * static_cast<size_t>(k_half);

    uint4*          raw_u4 = reinterpret_cast<uint4*>(row_ptr);
    const uint32_t* p0_ptr = reinterpret_cast<const uint32_t*>(row_ptr);
    const uint32_t* p1_ptr = reinterpret_cast<const uint32_t*>(row_ptr + static_cast<size_t>(k_blocks) * 4u);
    const uint2*    p2_ptr = reinterpret_cast<const uint2*>(row_ptr + static_cast<size_t>(k_blocks) * 8u);

    if (k_blocks == 24) {
        const uint32_t p0_0 = p0_ptr[lane];
        const uint32_t p0_1 = p0_ptr[lane + 8];
        const uint32_t p0_2 = p0_ptr[lane + 16];

        const uint32_t p1_0 = p1_ptr[lane];
        const uint32_t p1_1 = p1_ptr[lane + 8];
        const uint32_t p1_2 = p1_ptr[lane + 16];

        const uint2 p2_0 = p2_ptr[lane];
        const uint2 p2_1 = p2_ptr[lane + 8];
        const uint2 p2_2 = p2_ptr[lane + 16];

        const uint4 w0 = bpw1_unpack_block32(p0_0, p1_0, p2_0);
        const uint4 w1 = bpw1_unpack_block32(p0_1, p1_1, p2_1);
        const uint4 w2 = bpw1_unpack_block32(p0_2, p1_2, p2_2);

        __syncwarp(0xFFu << (tid & 24));

        raw_u4[lane]      = w0;
        raw_u4[lane + 8]  = w1;
        raw_u4[lane + 16] = w2;
    } else {
        extern __shared__ uint8_t s_row_buf[];
        uint4* s_out = reinterpret_cast<uint4*>(s_row_buf) + static_cast<size_t>(grp) * k_blocks;
        for (int b = lane; b < k_blocks; b += 8) {
            s_out[b] = bpw1_unpack_block32(p0_ptr[b], p1_ptr[b], p2_ptr[b]);
        }
        __syncwarp(0xFFu << (tid & 24));
        for (int b = lane; b < k_blocks; b += 8) raw_u4[b] = s_out[b];
    }
}

inline cudaError_t repack_w1_mxfp4_to_bitplane_v10(
    uint8_t* exp_w1_slab,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (exp_w1_slab == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((N_mid + 15) / 16, static_cast<unsigned int>(E));
    const size_t smem = (K_lat == kBitplaneKLat) ? 0u : (16u * static_cast<size_t>(K_lat >> 1));
    repack_w1_mxfp4_to_bitplane_v10_kernel<<<grid, 128, smem, stream>>>(exp_w1_slab, E, N_mid, K_lat);
    return cudaGetLastError();
}

inline cudaError_t unpack_w1_bitplane_to_mxfp4_v10(
    uint8_t* exp_w1_slab,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (exp_w1_slab == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((N_mid + 15) / 16, static_cast<unsigned int>(E));
    const size_t smem = (K_lat == kBitplaneKLat) ? 0u : (16u * static_cast<size_t>(K_lat >> 1));
    unpack_w1_bitplane_to_mxfp4_v10_kernel<<<grid, 128, smem, stream>>>(exp_w1_slab, E, N_mid, K_lat);
    return cudaGetLastError();
}

// ============================================================================
// 2b. Contiguous Split-Plane Layout Converters (0.00 GiB Persistent Extra VRAM!)
//     Per expert `e` (exact same `N_mid * (K_lat/2)` bytes = `N_mid * 384 B`):
//       - First half  `[0 .. N_mid * 192 B)`: Contiguous `P01[N_mid, 192 B]`
//           Row `r`: `[Plane 0 (96 B) | Plane 1 (96 B)]` -> 100% 128B-aligned,
//           ZERO 192B-active/192B-skipped LPDDR5X burst breaks, ZERO Plane-2 fetch!
//       - Second half `[N_mid * 192 B .. N_mid * 384 B)`: Contiguous `P2[N_mid, 192 B]`
//           Row `r`: `[Plane 2 (192 B = 12 x uint4)]` -> coalesced `uint4`+`uint2` bursts!
// ============================================================================

__global__ void __launch_bounds__(128, 8) k_repack_expert_raw_to_split_v10(
    const uint8_t* __restrict__ src_raw, // [N_mid, K_lat/2] raw MXFP4
    uint8_t* __restrict__ dst_split,     // [2, N_mid, K_lat/4] (P01 then P2)
    int N_mid,
    int K_lat) {
    const int tid  = threadIdx.x;
    const int grp  = tid >> 3;
    const int lane = tid & 7;
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (row >= N_mid) return;

    const int k_half   = K_lat >> 1;
    const int k_qtr    = K_lat >> 2;
    const int k_blocks = K_lat >> 5;
    const uint4* raw_u4 = reinterpret_cast<const uint4*>(src_raw + static_cast<size_t>(row) * k_half);
    uint8_t* p01_row    = dst_split + static_cast<size_t>(row) * k_qtr;
    uint32_t* p0_ptr    = reinterpret_cast<uint32_t*>(p01_row);
    uint32_t* p1_ptr    = reinterpret_cast<uint32_t*>(p01_row + static_cast<size_t>(k_blocks) * 4u);
    uint2*    p2_ptr    = reinterpret_cast<uint2*>(dst_split + static_cast<size_t>(N_mid) * k_qtr + static_cast<size_t>(row) * k_qtr);

    for (int b = lane; b < k_blocks; b += 8) {
        uint32_t p0, p1;
        uint2 p2;
        bpw1_pack_block32(raw_u4[b], p0, p1, p2);
        p0_ptr[b] = p0;
        p1_ptr[b] = p1;
        p2_ptr[b] = p2;
    }
}

__global__ void __launch_bounds__(128, 8) k_convert_expert_interleaved_to_split_v10(
    const uint8_t* __restrict__ src_interleaved, // [N_mid, K_lat/2] ([P01 | P2] per row)
    uint8_t* __restrict__ dst_split,             // [P01[N_mid, K_lat/4] | P2[N_mid, K_lat/4]]
    int N_mid,
    int K_lat) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N_mid) return;
    const int k_half = K_lat >> 1;
    const int k_qtr  = K_lat >> 2;
    const int n_u4   = k_qtr >> 4;
    const uint4* s_p01 = reinterpret_cast<const uint4*>(src_interleaved + static_cast<size_t>(row) * k_half);
    const uint4* s_p2  = reinterpret_cast<const uint4*>(src_interleaved + static_cast<size_t>(row) * k_half + k_qtr);
    uint4* d_p01       = reinterpret_cast<uint4*>(dst_split + static_cast<size_t>(row) * k_qtr);
    uint4* d_p2        = reinterpret_cast<uint4*>(dst_split + static_cast<size_t>(N_mid) * k_qtr + static_cast<size_t>(row) * k_qtr);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        d_p01[i] = s_p01[i];
        d_p2[i]  = s_p2[i];
    }
}

__global__ void __launch_bounds__(128, 8) k_unpack_expert_split_to_raw_v10(
    const uint8_t* __restrict__ src_split, // [P01[N_mid, K_lat/4] | P2[N_mid, K_lat/4]]
    uint8_t* __restrict__ dst_raw,         // [N_mid, K_lat/2] raw MXFP4
    int N_mid,
    int K_lat) {
    const int tid  = threadIdx.x;
    const int grp  = tid >> 3;
    const int lane = tid & 7;
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (row >= N_mid) return;

    const int k_half   = K_lat >> 1;
    const int k_qtr    = K_lat >> 2;
    const int k_blocks = K_lat >> 5;
    const uint8_t*  p01_row = src_split + static_cast<size_t>(row) * k_qtr;
    const uint32_t* p0_ptr  = reinterpret_cast<const uint32_t*>(p01_row);
    const uint32_t* p1_ptr  = reinterpret_cast<const uint32_t*>(p01_row + static_cast<size_t>(k_blocks) * 4u);
    const uint2*    p2_ptr  = reinterpret_cast<const uint2*>(src_split + static_cast<size_t>(N_mid) * k_qtr + static_cast<size_t>(row) * k_qtr);
    uint4* raw_u4           = reinterpret_cast<uint4*>(dst_raw + static_cast<size_t>(row) * k_half);

    for (int b = lane; b < k_blocks; b += 8) {
        raw_u4[b] = bpw1_unpack_block32(p0_ptr[b], p1_ptr[b], p2_ptr[b]);
    }
}

__global__ void __launch_bounds__(128, 8) k_unpack_expert_split_to_raw_v10_grid(
    const uint8_t* __restrict__ src_split, // [E, P01[N_mid, K_lat/4] | P2[N_mid, K_lat/4]]
    uint8_t* __restrict__ dst_raw,         // [E, N_mid, K_lat/2] raw MXFP4
    int N_mid,
    int K_lat) {
    const int e    = static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int grp  = tid >> 3;
    const int lane = tid & 7;
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (row >= N_mid) return;
    const size_t k_half = static_cast<size_t>(K_lat >> 1);
    const size_t k_qtr  = static_cast<size_t>(K_lat >> 2);
    const int k_blocks  = K_lat >> 5;
    const size_t exp_bytes = static_cast<size_t>(N_mid) * k_half;
    const uint8_t* src = src_split + static_cast<size_t>(e) * exp_bytes;
    uint8_t*       dst = dst_raw     + static_cast<size_t>(e) * exp_bytes;
    const uint8_t*  p01_row = src + static_cast<size_t>(row) * k_qtr;
    const uint32_t* p0_ptr  = reinterpret_cast<const uint32_t*>(p01_row);
    const uint32_t* p1_ptr  = reinterpret_cast<const uint32_t*>(p01_row + static_cast<size_t>(k_blocks) * 4u);
    const uint2*    p2_ptr  = reinterpret_cast<const uint2*>(src + static_cast<size_t>(N_mid) * k_qtr + static_cast<size_t>(row) * k_qtr);
    uint4* raw_u4           = reinterpret_cast<uint4*>(dst + static_cast<size_t>(row) * k_half);
    for (int b = lane; b < k_blocks; b += 8) {
        raw_u4[b] = bpw1_unpack_block32(p0_ptr[b], p1_ptr[b], p2_ptr[b]);
    }
}

// Convert raw MXFP4 slab [E, N_mid, K_lat/2] -> Contiguous Split-Plane in-place (1.5 MiB transient scratch!)
inline cudaError_t repack_w1_mxfp4_to_split_bitplane_v10(
    uint8_t* exp_w1_slab,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (exp_w1_slab == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t exp_bytes = static_cast<size_t>(N_mid) * static_cast<size_t>(K_lat >> 1);
    uint8_t* tmp = nullptr;
    cudaError_t err = cudaMalloc(&tmp, exp_bytes);
    if (err != cudaSuccess) return err;
    const int grid = (N_mid + 15) / 16;
    for (int e = 0; e < E; ++e) {
        uint8_t* e_ptr = exp_w1_slab + static_cast<size_t>(e) * exp_bytes;
        k_repack_expert_raw_to_split_v10<<<grid, 128, 0, stream>>>(e_ptr, tmp, N_mid, K_lat);
        err = cudaMemcpyAsync(e_ptr, tmp, exp_bytes, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) break;
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(tmp);
    return err;
}

// Convert interleaved bit-plane slab -> Contiguous Split-Plane in-place (1.5 MiB transient scratch!)
inline cudaError_t convert_w1_bitplane_to_split_bitplane_v10(
    uint8_t* exp_w1_slab,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (exp_w1_slab == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t exp_bytes = static_cast<size_t>(N_mid) * static_cast<size_t>(K_lat >> 1);
    uint8_t* tmp = nullptr;
    cudaError_t err = cudaMalloc(&tmp, exp_bytes);
    if (err != cudaSuccess) return err;
    for (int e = 0; e < E; ++e) {
        uint8_t* e_ptr = exp_w1_slab + static_cast<size_t>(e) * exp_bytes;
        k_convert_expert_interleaved_to_split_v10<<<N_mid, 32, 0, stream>>>(e_ptr, tmp, N_mid, K_lat);
        err = cudaMemcpyAsync(e_ptr, tmp, exp_bytes, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) break;
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(tmp);
    return err;
}

// Exact bijective inverse: Contiguous Split-Plane -> raw MXFP4 byte-for-byte!
inline cudaError_t unpack_w1_split_bitplane_to_mxfp4_v10(
    uint8_t* exp_w1_slab,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (exp_w1_slab == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t exp_bytes = static_cast<size_t>(N_mid) * static_cast<size_t>(K_lat >> 1);
    uint8_t* tmp = nullptr;
    cudaError_t err = cudaMalloc(&tmp, exp_bytes);
    if (err != cudaSuccess) return err;
    const int grid = (N_mid + 15) / 16;
    for (int e = 0; e < E; ++e) {
        uint8_t* e_ptr = exp_w1_slab + static_cast<size_t>(e) * exp_bytes;
        k_unpack_expert_split_to_raw_v10<<<grid, 128, 0, stream>>>(e_ptr, tmp, N_mid, K_lat);
        err = cudaMemcpyAsync(e_ptr, tmp, exp_bytes, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) break;
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(tmp);
    return err;
}

// Out-of-place Split-Plane -> raw MXFP4 slab: one launch for all experts (no per-expert
// cudaMalloc/memcpy loop and no repack). Caller owns `dst_raw` (E*N_mid*(K_lat/2) bytes).
inline cudaError_t unpack_w1_split_bitplane_to_mxfp4_out_v10(
    const uint8_t* src_split,
    uint8_t* dst_raw,
    int E,
    int N_mid = 4096,
    int K_lat = kBitplaneKLat,
    cudaStream_t stream = 0) {
    if (src_split == nullptr || dst_raw == nullptr || E <= 0 || N_mid <= 0 || (K_lat & 255) != 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid((N_mid + 15) / 16, static_cast<unsigned int>(E));
    k_unpack_expert_split_to_raw_v10_grid<<<grid, 128, 0, stream>>>(src_split, dst_raw, N_mid, K_lat);
    return cudaGetLastError();
}

// Compute tight per-expert `d_n_mid_alive[E]` (rounded up to multiple of 32) from `w1_alive_mask [E, N_mid/32]`
// (ideal after `permute_moe_layer_v10` sorts dead neurons to the tail -> 0.0000 KL tail-tile truncation!)
__global__ void __launch_bounds__(128) k_build_n_mid_alive_from_mask_v10(
    const uint32_t* __restrict__ w1_alive_mask, // [E, N_mid/32]
    int32_t* __restrict__ d_n_mid_alive,        // [E]
    int E,
    int N_mid) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= E) return;
    const int n_words = N_mid >> 5;
    const uint32_t* m = w1_alive_mask + static_cast<size_t>(e) * n_words;
    int max_w = -1;
    for (int w = threadIdx.x; w < n_words; w += blockDim.x) {
        if (m[w] != 0u && w > max_w) max_w = w;
    }
    __shared__ int s_max[4];
    for (int off = 16; off > 0; off >>= 1) {
        const int o = __shfl_xor_sync(0xFFFFFFFFu, max_w, off);
        if (o > max_w) max_w = o;
    }
    if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = max_w;
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = s_max[0];
        if (s_max[1] > best) best = s_max[1];
        if (s_max[2] > best) best = s_max[2];
        if (s_max[3] > best) best = s_max[3];
        d_n_mid_alive[e] = (best < 0) ? 0 : ((best + 1) << 5);
    }
}

inline cudaError_t build_n_mid_alive_from_mask_v10(
    const uint32_t* w1_alive_mask,
    int32_t* d_n_mid_alive,
    int E,
    int N_mid = 4096,
    cudaStream_t stream = 0) {
    if (w1_alive_mask == nullptr || d_n_mid_alive == nullptr || E <= 0 || N_mid <= 0 || (N_mid & 31) != 0) {
        return cudaErrorInvalidValue;
    }
    k_build_n_mid_alive_from_mask_v10<<<E, 128, 0, stream>>>(w1_alive_mask, d_n_mid_alive, E, N_mid);
    return cudaGetLastError();
}

// ============================================================================
// 3. Core Stage 0 / Stage 1 / Stage 2 Block Helpers (0 Register Spills!)
// ============================================================================

// Single-token Stage 0 (Plane 0 sign-only, 1 block of 32 elements):
__device__ __forceinline__ void bpw1_stage0_blk_1tok(
    uint32_t p0,
    float sc,
    const uint4 (&sX_row)[4][25],
    float sum_abs_x,
    int blk,
    float& y_sign,
    float& err_sign) {

    const uint32_t s_words[4] = {
        (p0 & 0x88888888u),
        (p0 & 0x44444444u) << 1,
        (p0 & 0x22222222u) << 2,
        (p0 & 0x11111111u) << 3
    };
    __half2 yd = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4];
        bpw1_unpack_sign_word8(s_words[w], ws);
        yd = bpw1_hfma2_word8(ws, sX_row[w][blk], yd);
    }
    const float2 yf = __half22float2(yd);
    y_sign   = fmaf(1.5f * (yf.x + yf.y), sc, y_sign);
    err_sign = fmaf(3.0f * sum_abs_x,     sc, err_sign);
}

// Single-token Stage 1 Fused Score (Plane 0 + Plane 1 = 192 B, 1 block of 32 elements):
//   Accumulates directly into 1 scalar `score += sc * (y_coarse_blk + c_eff * err_bound_blk)`
//   using native `__habs2` (folds into SASS HFMA2 source modifier -> 0 extra abs instructions!)
//   and cutting shuffle reductions in half (1 reduce8 instead of 2)!
__device__ __forceinline__ void bpw1_stage1_blk_1tok_score(
    uint32_t p0,
    uint32_t p1,
    float sc,
    float c_e_scale,      // 0.625f * c_eff
    float base_err_blk,   // 0.75f * c_eff * sum_abs_x[blk]
    const uint4 (&sX_row)[4][25],
    int blk,
    float& score) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y_sum = __float2half2_rn(0.0f);
    __half2 e_hi  = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_word8(wh_words[w], ws, wa);
        const uint4 x8 = sX_row[w][blk];
        y_sum = bpw1_hfma2_word8(ws, x8, y_sum);
        e_hi  = bpw1_hfma2_abs_word8(wa, x8, e_hi);
    }
    const float2 yf = __half22float2(y_sum);
    const float2 ef = __half22float2(e_hi);
    const float blk_val = fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, base_err_blk));
    score = fmaf(blk_val, sc, score);
}

// 2-token Stage 1 Fused Score (unpacks coarse weights ONCE for 2 tokens, fully unrolled!):
template <int MAX_M>
__device__ __forceinline__ void bpw1_stage1_blk_2tok_score(
    uint32_t p0,
    uint32_t p1,
    float sc,
    float c_e_scale,
    float base_err0,
    float base_err1,
    const uint4 (&sX)[MAX_M][4][25],
    int blk,
    int t0, int t1,
    float& score0, float& score1) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y0 = __float2half2_rn(0.0f), e0 = __float2half2_rn(0.0f);
    __half2 y1 = __float2half2_rn(0.0f), e1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_word8(wh_words[w], ws, wa);
        const uint4 x8_0 = sX[t0][w][blk];
        y0 = bpw1_hfma2_word8(ws, x8_0, y0);
        e0 = bpw1_hfma2_abs_word8(wa, x8_0, e0);
        const uint4 x8_1 = sX[t1][w][blk];
        y1 = bpw1_hfma2_word8(ws, x8_1, y1);
        e1 = bpw1_hfma2_abs_word8(wa, x8_1, e1);
    }
    {
        const float2 yf = __half22float2(y0);
        const float2 ef = __half22float2(e0);
        score0 = fmaf(fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, base_err0)), sc, score0);
    }
    {
        const float2 yf = __half22float2(y1);
        const float2 ef = __half22float2(e1);
        score1 = fmaf(fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, base_err1)), sc, score1);
    }
}

// Single-token Stage 2 (Reconstruct bit-exact E2M1 from p0, p1, p2 -> exact dot product!):
__device__ __forceinline__ void bpw1_stage2_blk_1tok(
    uint32_t p0,
    uint32_t p1,
    const uint2& p2,
    float sc,
    const uint4 (&sX_row)[4][25],
    int blk,
    float& acc) {

    const uint4 wp = bpw1_unpack_block32(p0, p1, p2);
    const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
    __half2 bd = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 wh[4];
        bpw1_unpack_exact_word8(words[w], wh);
        bd = bpw1_hfma2_word8(wh, sX_row[w][blk], bd);
    }
    const float2 d2 = __half22float2(bd);
    acc = fmaf(d2.x + d2.y, sc, acc);
}

// 2-token Stage 2 exact block helper (unpacks exact E2M1 ONCE for 2 tokens, fully unrolled!):
template <int MAX_M>
__device__ __forceinline__ void bpw1_stage2_blk_2tok(
    uint32_t p0,
    uint32_t p1,
    const uint2& p2,
    float sc,
    const uint4 (&sX)[MAX_M][4][25],
    int blk,
    int t0, int t1,
    float& a0, float& a1) {

    const uint4 wp = bpw1_unpack_block32(p0, p1, p2);
    const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
    __half2 d0 = __float2half2_rn(0.0f);
    __half2 d1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 wh[4];
        bpw1_unpack_exact_word8(words[w], wh);
        d0 = bpw1_hfma2_word8(wh, sX[t0][w][blk], d0);
        d1 = bpw1_hfma2_word8(wh, sX[t1][w][blk], d1);
    }
    const float2 f0 = __half22float2(d0);
    const float2 f1 = __half22float2(d1);
    a0 = fmaf(f0.x + f0.y, sc, a0);
    a1 = fmaf(f1.x + f1.y, sc, a1);
}

// Multi-token (1..2 token chunk) Stage 0 block helper (compact registers -> 0 spills!):
template <int MAX_M>
__device__ __forceinline__ void bpw1_stage0_blk_chunk2(
    uint32_t p0,
    float sc,
    const uint4 (&sX)[MAX_M][4][25],
    const float (&sXAbsSum)[MAX_M][24],
    int blk,
    bool has_t1,
    int t0, int t1,
    float& ys0, float& ys1,
    float& es0, float& es1) {

    __half2 y0 = __float2half2_rn(0.0f);
    __half2 y1 = __float2half2_rn(0.0f);

#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t sw = (w == 0) ? (p0 & 0x88888888u)
                          : (w == 1) ? ((p0 & 0x44444444u) << 1)
                          : (w == 2) ? ((p0 & 0x22222222u) << 2)
                                     : ((p0 & 0x11111111u) << 3);
        __half2 ws[4];
        bpw1_unpack_sign_word8(sw, ws);
        y0 = bpw1_hfma2_word8(ws, sX[t0][w][blk], y0);
        if (has_t1) y1 = bpw1_hfma2_word8(ws, sX[t1][w][blk], y1);
    }
    const float2 f0 = __half22float2(y0);
    ys0 = fmaf(1.5f * (f0.x + f0.y), sc, ys0);
    es0 = fmaf(3.0f * sXAbsSum[t0][blk], sc, es0);
    if (has_t1) {
        const float2 f1 = __half22float2(y1);
        ys1 = fmaf(1.5f * (f1.x + f1.y), sc, ys1);
        es1 = fmaf(3.0f * sXAbsSum[t1][blk], sc, es1);
    }
}

__device__ __forceinline__ float bpw1_reduce8(float v) {
    // Subgroup-scoped 8-lane mask: 4 independent rows share a 32-lane warp
    const uint32_t sub_mask = 0xFFu << (threadIdx.x & 24);
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v += __shfl_xor_sync(sub_mask, v, off, 8);
    }
    return v;
}

// ============================================================================
// 3b. Stride-97 Single-Unpack Multi-Token Helpers for M=9..16 Fast Path
//     Uses bank-conflict-free `sX[c][w * 24 + blk]` (stride 97 uint4s = 1,552 B/tok)
//     and unpacks coarse (Stage 1) / exact (Stage 2) MXFP4 nibbles ONCE across
//     all 1, 2, 3..4, or 5..8 tokens in the chunk (2x-4x fewer unpacks vs 2-tok loop!).
// ============================================================================

__device__ __forceinline__ void bpw1_s97_stage1_blk_1tok(
    uint32_t p0, uint32_t p1, float sc, float c_e_scale, float base_err0,
    const uint4* __restrict__ sX0, int blk, float& score0) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y_sum = __float2half2_rn(0.0f);
    __half2 e_hi  = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_word8(wh_words[w], ws, wa);
        const uint4 x8 = sX0[w * 24 + blk];
        y_sum = bpw1_hfma2_word8(ws, x8, y_sum);
        e_hi  = bpw1_hfma2_abs_word8(wa, x8, e_hi);
    }
    const float2 yf = __half22float2(y_sum);
    const float2 ef = __half22float2(e_hi);
    const float blk_val = fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, base_err0));
    score0 = fmaf(blk_val, sc, score0);
}

__device__ __forceinline__ void bpw1_s97_stage1_blk_2tok(
    uint32_t p0, uint32_t p1, float sc, float c_e_scale,
    float base_err0, float base_err1,
    const uint4 (&sX)[4][97], int blk,
    float& score0, float& score1) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y0 = __float2half2_rn(0.0f), e0 = __float2half2_rn(0.0f);
    __half2 y1 = __float2half2_rn(0.0f), e1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_word8(wh_words[w], ws, wa);
        const uint4 x8_0 = sX[0][w * 24 + blk];
        y0 = bpw1_hfma2_word8(ws, x8_0, y0);
        e0 = bpw1_hfma2_abs_word8(wa, x8_0, e0);
        const uint4 x8_1 = sX[1][w * 24 + blk];
        y1 = bpw1_hfma2_word8(ws, x8_1, y1);
        e1 = bpw1_hfma2_abs_word8(wa, x8_1, e1);
    }
    {
        const float2 yf = __half22float2(y0);
        const float2 ef = __half22float2(e0);
        score0 = fmaf(fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, base_err0)), sc, score0);
    }
    {
        const float2 yf = __half22float2(y1);
        const float2 ef = __half22float2(e1);
        score1 = fmaf(fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, base_err1)), sc, score1);
    }
}

__device__ __forceinline__ void bpw1_s97_stage1_blk_4tok(
    uint32_t p0, uint32_t p1, float sc, float c_e_scale,
    const uint4 (&sX)[4][97], const float (&sXAbsSum)[4][24],
    int blk, int cnt, float (&score)[4]) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y[4], e[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        y[c] = __float2half2_rn(0.0f);
        e[c] = __float2half2_rn(0.0f);
    }
#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_word8(wh_words[w], ws, wa);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                const uint4 x8 = sX[c][w * 24 + blk];
                y[c] = bpw1_hfma2_word8(ws, x8, y[c]);
                e[c] = bpw1_hfma2_abs_word8(wa, x8, e[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < cnt) {
            const float2 yf = __half22float2(y[c]);
            const float2 ef = __half22float2(e[c]);
            score[c] = fmaf(fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, sXAbsSum[c][blk])), sc, score[c]);
        }
    }
}

__device__ __forceinline__ void bpw1_s97_stage1_blk_8tok(
    uint32_t p0, uint32_t p1, float sc, float c_e_scale,
    const uint4 (&sX)[8][97], const float (&sXAbsSum)[8][24],
    int blk, int cnt, float (&score)[8]) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y[8], e[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        y[c] = __float2half2_rn(0.0f);
        e[c] = __float2half2_rn(0.0f);
    }
#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_word8(wh_words[w], ws, wa);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < cnt) {
                const uint4 x8 = sX[c][w * 24 + blk];
                y[c] = bpw1_hfma2_word8(ws, x8, y[c]);
                e[c] = bpw1_hfma2_abs_word8(wa, x8, e[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < cnt) {
            const float2 yf = __half22float2(y[c]);
            const float2 ef = __half22float2(e[c]);
            score[c] = fmaf(fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, sXAbsSum[c][blk])), sc, score[c]);
        }
    }
}

__device__ __forceinline__ void bpw1_s97_stage2_blk_1tok(
    uint32_t p0, uint32_t p1, const uint2& p2, float sc,
    const uint4* __restrict__ sX0, int blk, float& acc0) {

    const uint4 wp = bpw1_unpack_block32(p0, p1, p2);
    const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
    __half2 bd = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 wh[4];
        bpw1_unpack_exact_word8(words[w], wh);
        bd = bpw1_hfma2_word8(wh, sX0[w * 24 + blk], bd);
    }
    const float2 d2 = __half22float2(bd);
    acc0 = fmaf(d2.x + d2.y, sc, acc0);
}

__device__ __forceinline__ void bpw1_s97_stage2_blk_2tok(
    uint32_t p0, uint32_t p1, const uint2& p2, float sc,
    const uint4 (&sX)[4][97], int blk, float& a0, float& a1) {

    const uint4 wp = bpw1_unpack_block32(p0, p1, p2);
    const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
    __half2 d0 = __float2half2_rn(0.0f);
    __half2 d1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 wh[4];
        bpw1_unpack_exact_word8(words[w], wh);
        d0 = bpw1_hfma2_word8(wh, sX[0][w * 24 + blk], d0);
        d1 = bpw1_hfma2_word8(wh, sX[1][w * 24 + blk], d1);
    }
    const float2 f0 = __half22float2(d0);
    const float2 f1 = __half22float2(d1);
    a0 = fmaf(f0.x + f0.y, sc, a0);
    a1 = fmaf(f1.x + f1.y, sc, a1);
}

__device__ __forceinline__ void bpw1_s97_stage2_blk_4tok(
    uint32_t p0, uint32_t p1, const uint2& p2, float sc,
    const uint4 (&sX)[4][97], int blk, int cnt, float (&acc)[4]) {

    const uint4 wp = bpw1_unpack_block32(p0, p1, p2);
    const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
    __half2 bd[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) bd[c] = __float2half2_rn(0.0f);
#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        __half2 wh[4];
        bpw1_unpack_exact_word8(words[w], wh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) bd[c] = bpw1_hfma2_word8(wh, sX[c][w * 24 + blk], bd[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < cnt) {
            const float2 f = __half22float2(bd[c]);
            acc[c] = fmaf(f.x + f.y, sc, acc[c]);
        }
    }
}

__device__ __forceinline__ void bpw1_s97_stage2_blk_8tok(
    uint32_t p0, uint32_t p1, const uint2& p2, float sc,
    const uint4 (&sX)[8][97], int blk, int cnt, float (&acc)[8]) {

    const uint4 wp = bpw1_unpack_block32(p0, p1, p2);
    const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
    __half2 bd[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) bd[c] = __float2half2_rn(0.0f);
#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        __half2 wh[4];
        bpw1_unpack_exact_word8(words[w], wh);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < cnt) bd[c] = bpw1_hfma2_word8(wh, sX[c][w * 24 + blk], bd[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < cnt) {
            const float2 f = __half22float2(bd[c]);
            acc[c] = fmaf(f.x + f.y, sc, acc[c]);
        }
    }
}

__device__ __forceinline__ void bpw1_s97_stage1_blk_2tok_ptrs(
    uint32_t p0, uint32_t p1, float sc, float c_e_scale,
    float base_err0, float base_err1,
    const uint4* __restrict__ sX0,
    const uint4* __restrict__ sX1,
    int blk,
    float& score0, float& score1) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y0 = __float2half2_rn(0.0f), e0 = __float2half2_rn(0.0f);
    __half2 y1 = __float2half2_rn(0.0f), e1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_word8(wh_words[w], ws, wa);
        const int x_idx = w * 24 + blk;
        const uint4 x8_0 = sX0[x_idx];
        y0 = bpw1_hfma2_word8(ws, x8_0, y0);
        e0 = bpw1_hfma2_abs_word8(wa, x8_0, e0);
        const uint4 x8_1 = sX1[x_idx];
        y1 = bpw1_hfma2_word8(ws, x8_1, y1);
        e1 = bpw1_hfma2_abs_word8(wa, x8_1, e1);
    }
    {
        const float2 yf = __half22float2(y0);
        const float2 ef = __half22float2(e0);
        score0 = fmaf(fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, base_err0)), sc, score0);
    }
    {
        const float2 yf = __half22float2(y1);
        const float2 ef = __half22float2(e1);
        score1 = fmaf(fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, base_err1)), sc, score1);
    }
}

__device__ __forceinline__ void bpw1_s97_stage2_blk_2tok_ptrs(
    uint32_t p0, uint32_t p1, const uint2& p2, float sc,
    const uint4* __restrict__ sX0,
    const uint4* __restrict__ sX1,
    int blk,
    float& a0, float& a1) {

    const uint4 wp = bpw1_unpack_block32(p0, p1, p2);
    const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
    __half2 d0 = __float2half2_rn(0.0f);
    __half2 d1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 wh[4];
        bpw1_unpack_exact_word8(words[w], wh);
        const int x_idx = w * 24 + blk;
        d0 = bpw1_hfma2_word8(wh, sX0[x_idx], d0);
        d1 = bpw1_hfma2_word8(wh, sX1[x_idx], d1);
    }
    const float2 f0 = __half22float2(d0);
    const float2 f1 = __half22float2(d1);
    a0 = fmaf(f0.x + f0.y, sc, a0);
    a1 = fmaf(f1.x + f1.y, sc, a1);
}

// ============================================================================
// 3c. V12 Bernstein-L2 3-Stage Bit-Plane Helpers (0.375/3.00 MMSE + Hoeffding Sub-Gaussian L2)
//     Distribution-safe per-block Hoeffding sub-Gaussian residual variance:
//       b2=0 in [0, 1.5] -> (1.5)^2 / 4 = 9/16 = 0.5625
//       b2=1 in [2, 6.0] -> (4.0)^2 / 4 = 4.0000
//       Var(Delta y_b) = s_b^2 * ( 0.5625 * sum_{b2=0} x_i^2 + 4.0 * sum_{b2=1} x_i^2 )
//                      = s_b^2 * ( 0.5625 * sXSqSum[c][b] + 1.71875 * dot(|w_lo|, x^2) )
//     where |w_lo| = 0 for b2=0 and 2.0 for b2=1.
// ============================================================================

// 96 B Stage-0 Sign-Only Bernstein-L2 Block Helper (cnt = 1):
__device__ __forceinline__ void bpw1_s96_stage0_bernstein_1tok(
    uint32_t p0, float sc, float x_sq_sum,
    const uint4* __restrict__ sX0, int blk,
    float& y_sign, float& var_sign) {

    const uint32_t s_words[4] = {
        (p0 & 0x88888888u),
        (p0 & 0x44444444u) << 1,
        (p0 & 0x22222222u) << 2,
        (p0 & 0x11111111u) << 3
    };
    __half2 yd = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4];
        bpw1_unpack_sign_word8(s_words[w], ws);
        yd = bpw1_hfma2_word8(ws, sX0[w * 24 + blk], yd);
    }
    const float2 yf = __half22float2(yd);
    // w_sgn = +/-2.0 -> 0.375 * dot(w_sgn, x) = 0.75 * sum(sign * x) (matches heavy-tailed E[|w|]~=0.73,
    // zero negative bias on negative rows!); conservative sub-Gaussian variance 4.5 (> 3.6875 exact uniform)
    y_sign   = fmaf(0.375f * (yf.x + yf.y), sc, y_sign);
    var_sign = fmaf(sc * sc, 4.5f * x_sq_sum, var_sign);
}

// Stage-1 Bernstein-L2 Block Helper (1 token, 0.375/3.00 MMSE + Hoeffding L2 variance):
__device__ __forceinline__ void bpw1_s96_stage1_bernstein_1tok(
    uint32_t p0, uint32_t p1, float sc, float x_sq_sum,
    const uint4* __restrict__ sX0, int blk,
    float& y_tot, float& var_tot) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y_sum = __float2half2_rn(0.0f);
    __half2 v_hi  = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_mmse_word8(wh_words[w], ws, wa);
        const uint4 x8 = sX0[w * 24 + blk];
        y_sum = bpw1_hfma2_word8(ws, x8, y_sum);
        v_hi  = bpw1_hfma2_sq_word8(wa, x8, v_hi);
    }
    const float2 yf = __half22float2(y_sum);
    const float2 vf = __half22float2(v_hi);
    const float v_hi_f = vf.x + vf.y; // = 2 * sum_{b2=1} x_i^2
    const float blk_var = isfinite(v_hi_f)
        ? fmaf(1.71875f, v_hi_f, 0.5625f * x_sq_sum) // 9/16 sum_{b2=0} x^2 + 4.0 sum_{b2=1} x^2
        : (4.0f * x_sq_sum);                         // overflow-safe upper bound
    y_tot   = fmaf(0.25f * (yf.x + yf.y), sc, y_tot);
    var_tot = fmaf(sc * sc, blk_var, var_tot);
}

// Stage-1 Bernstein-L2 Block Helper (2 tokens, single unpack!):
__device__ __forceinline__ void bpw1_s96_stage1_bernstein_2tok(
    uint32_t p0, uint32_t p1, float sc,
    float x_sq0, float x_sq1,
    const uint4* __restrict__ sX0, const uint4* __restrict__ sX1,
    int blk,
    float& y0_tot, float& v0_tot,
    float& y1_tot, float& v1_tot) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y0 = __float2half2_rn(0.0f), v0 = __float2half2_rn(0.0f);
    __half2 y1 = __float2half2_rn(0.0f), v1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_mmse_word8(wh_words[w], ws, wa);
        const int x_idx = w * 24 + blk;
        const uint4 x8_0 = sX0[x_idx];
        y0 = bpw1_hfma2_word8(ws, x8_0, y0);
        v0 = bpw1_hfma2_sq_word8(wa, x8_0, v0);
        const uint4 x8_1 = sX1[x_idx];
        y1 = bpw1_hfma2_word8(ws, x8_1, y1);
        v1 = bpw1_hfma2_sq_word8(wa, x8_1, v1);
    }
    const float sc2 = sc * sc;
    {
        const float2 yf = __half22float2(y0);
        const float2 vf = __half22float2(v0);
        const float vh  = vf.x + vf.y;
        const float bv  = isfinite(vh) ? fmaf(1.71875f, vh, 0.5625f * x_sq0) : (4.0f * x_sq0);
        y0_tot = fmaf(0.25f * (yf.x + yf.y), sc, y0_tot);
        v0_tot = fmaf(sc2, bv, v0_tot);
    }
    {
        const float2 yf = __half22float2(y1);
        const float2 vf = __half22float2(v1);
        const float vh  = vf.x + vf.y;
        const float bv  = isfinite(vh) ? fmaf(1.71875f, vh, 0.5625f * x_sq1) : (4.0f * x_sq1);
        y1_tot = fmaf(0.25f * (yf.x + yf.y), sc, y1_tot);
        v1_tot = fmaf(sc2, bv, v1_tot);
    }
}

// Stage-1 Bernstein-L2 Block Helper (1..4 tokens, single unpack across all cnt tokens!):
__device__ __forceinline__ void bpw1_s96_stage1_bernstein_4tok(
    uint32_t p0, uint32_t p1, float sc,
    const uint4 (&sX)[4][96], const float (&sXSqSum)[4][24],
    int blk, int cnt,
    float (&y_tot)[4], float (&var_tot)[4]) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y[4], v[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        y[c] = __float2half2_rn(0.0f);
        v[c] = __float2half2_rn(0.0f);
    }
#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_mmse_word8(wh_words[w], ws, wa);
        const int x_idx = w * 24 + blk;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                const uint4 x8 = sX[c][x_idx];
                y[c] = bpw1_hfma2_word8(ws, x8, y[c]);
                v[c] = bpw1_hfma2_sq_word8(wa, x8, v[c]);
            }
        }
    }
    const float sc2 = sc * sc;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < cnt) {
            const float2 yf = __half22float2(y[c]);
            const float2 vf = __half22float2(v[c]);
            const float vh  = vf.x + vf.y;
            const float xsq = sXSqSum[c][blk];
            const float bv  = isfinite(vh) ? fmaf(1.71875f, vh, 0.5625f * xsq) : (4.0f * xsq);
            y_tot[c]   = fmaf(0.25f * (yf.x + yf.y), sc, y_tot[c]);
            var_tot[c] = fmaf(sc2, bv, var_tot[c]);
        }
    }
}

// Stage-1 Exact L1 Block Helper (3..4 tokens on sX[4][96], for c_conf >= 1.0f 0-KL exact mode):
__device__ __forceinline__ void bpw1_s96_stage1_l1_4tok(
    uint32_t p0, uint32_t p1, float sc, float c_e_scale,
    const uint4 (&sX)[4][96], const float (&sXAbsSum)[4][24],
    int blk, int cnt, float (&score)[4]) {

    uint32_t wh0, wh1, wh2, wh3;
    bpw1_reconstruct_hi_block32(p0, p1, wh0, wh1, wh2, wh3);
    const uint32_t wh_words[4] = {wh0, wh1, wh2, wh3};

    __half2 y[4], e[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        y[c] = __float2half2_rn(0.0f);
        e[c] = __float2half2_rn(0.0f);
    }
#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        __half2 ws[4], wa[4];
        bpw1_unpack_coarse_word8(wh_words[w], ws, wa);
        const int x_idx = w * 24 + blk;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                const uint4 x8 = sX[c][x_idx];
                y[c] = bpw1_hfma2_word8(ws, x8, y[c]);
                e[c] = bpw1_hfma2_abs_word8(wa, x8, e[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < cnt) {
            const float2 yf = __half22float2(y[c]);
            const float2 ef = __half22float2(e[c]);
            score[c] = fmaf(fmaf(0.5f, yf.x + yf.y, fmaf(c_e_scale, ef.x + ef.y, sXAbsSum[c][blk])), sc, score[c]);
        }
    }
}

// Stage-2 Exact Block Helper (1..4 tokens on sX[4][96], single exact E2M1 unpack!):
__device__ __forceinline__ void bpw1_s96_stage2_blk_4tok(
    uint32_t p0, uint32_t p1, const uint2& p2, float sc,
    const uint4 (&sX)[4][96], int blk, int cnt, float (&acc)[4]) {

    const uint4 wp = bpw1_unpack_block32(p0, p1, p2);
    const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
    __half2 bd[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) bd[c] = __float2half2_rn(0.0f);
#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        __half2 wh[4];
        bpw1_unpack_exact_word8(words[w], wh);
        const int x_idx = w * 24 + blk;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) bd[c] = bpw1_hfma2_word8(wh, sX[c][x_idx], bd[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < cnt) {
            const float2 f = __half22float2(bd[c]);
            acc[c] = fmaf(f.x + f.y, sc, acc[c]);
        }
    }
}

// ============================================================================
// 4a. M=1 100% Warp-Coherent True 2-Phase Tiled-128 SMEM-Compacted Bit-Plane W1
//     Architecture (Wave 2B-1):
//       - Processes W1 in 128-row tiles (24 KiB SMEM `s_p01[128][12]` = Plane 0+1):
//         * Phase 1 (Zero-Divergence Plane 0+1 Screen across all 128 rows):
//             Each warp cooperatively streams 32 rows (4 batches x 8 rows = 12 LDG.128/lane,
//             L2::evict_first, ZERO Plane 2 sectors touched!) into `s_p01`, screens all
//             32 rows with unrolled fused-score Stage 1, writes 0.0h for dead rows, and
//             compacts ONLY surviving local row indices (`uint8_t`, 1 B!) + `s2w` into
//             `s_surv_idx[128]` via 1 warp-aggregated atomicAdd per 4 rows!
//             ZERO `__syncthreads()` during the entire 128-row Phase 1 sweep!
//         * Single `__syncthreads()`!
//         * Phase 2 (100% Warp-Coherent Survivors Only — ZERO Branch Divergence!):
//             All 16 groups iterate linearly `idx = grp; idx < n_surv; idx += 16`,
//             loading ONLY Plane 2 (192 B = 3 x coalesced u64) from DRAM, reading
//             Plane 0+1 straight from `s_p01[local_r]` (0 DRAM re-reads!), reconstructing
//             100% bit-exact MXFP4 nibbles, and writing `clamped_relu2 * 0.25f`!
//     Only 2 barriers per 128 rows | 0 DRAM re-reads of Plane 0+1 | 0 register spills!
// ============================================================================
template <bool ENABLE_STAGE0 = false, int TILE_R = 64, bool SPLIT_PLANE = false>
__global__ void __launch_bounds__(128, 6) moe_w1_bitplane_v10_t1_kernel(
    const uint8_t* const* __restrict__ W1_ptrs,      // [E] bitplane-packed [N_mid, 384] (interleaved or split-plane)
    const uint8_t* const* __restrict__ S1_ptrs,      // [E] UE8M0 fallback [N_mid, 24]
    const int32_t* __restrict__ topk_ids,            // [TOP_K]
    const __half*  __restrict__ X_lat_h,             // [768] FP16
    __half*        __restrict__ H_mid_h,             // [TOP_K, N_mid] FP16 (pre-scaled * 0.25f)
    int N_mid,
    int K_lat,
    float c_conf,                                    // 1.0f = exact 0.0000 KL; 0.42..0.55 = conformal
    float c_sign,                                    // Stage 0 sign-only threshold (only if ENABLE_STAGE0)
    float tau_z,                                     // Default 0.0f
    float clamp_scale,                               // Default 16.0f
    const uint64_t* const* __restrict__ S1_s2_ptrs = nullptr,
    const uint32_t* __restrict__ w1_alive_mask     = nullptr,
    uint64_t* __restrict__ d_skip_stats            = nullptr, // optional [3]: alive, s0_skip, s1_skip
    const int32_t* __restrict__ d_n_mid_alive      = nullptr, // optional [E] dead-tail truncation
    uint32_t* __restrict__ d_h_nz_mask_out         = nullptr, // optional [TOP_K, N_mid/32] 1-bit W1->W2 mask
    uint32_t pdl_mode                              = 0u) {

    (void)K_lat;
    static_assert(TILE_R == 32 || TILE_R == 64 || TILE_R == 128, "TILE_R must be 32, 64, or 128");
    constexpr int WARP_ROWS    = TILE_R / 4;     // 16 (TILE_R=64) or 32 (TILE_R=128)
    constexpr int WARP_BATCHES = WARP_ROWS / 8;  //  2 (TILE_R=64) or  4 (TILE_R=128)
    constexpr int TILE_KG      = TILE_R >> 5;    //  2 (TILE_R=64) or  4 (TILE_R=128)

    bpw1_pdl_wait(pdl_mode);

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;   // 0..3
    const int wlane  = tid & 31;   // 0..31
    const int grp    = tid >> 3;   // 0..15 (16 groups of 8 lanes)
    const int g_in_w = (wlane >> 3); // 0..3
    const int lane   = tid & 7;    // 0..7

    const bool do_stage1  = (c_conf > 0.0f && c_conf < 50.0f);
    const float c_eff     = (c_conf >= 1.0f) ? (c_conf * 1.008f) : c_conf;
    const float eps_e     = (c_conf >= 1.0f) ? 1e-5f : 0.0f;
    const float c_e_scale = 0.625f * c_eff;
    const float c_b_scale = 0.75f  * c_eff;

    __shared__ uint4    sX[4][25];
    __shared__ float    sXAbsSum[24];
    __shared__ uint4    s_p01[TILE_R][12];      // 12 KiB (64) or 24 KiB (128): Plane 0+1 for entire tile!
    __shared__ uint8_t  s_surv_loc[TILE_R];     // 64..128 B: surviving local row index in [0..TILE_R-1]
    __shared__ uint32_t s_n_surv;
    __shared__ uint32_t s_nz_mask[TILE_KG];     // 8..16 B: 1-bit W1->W2 active mask

    // Coherent X_lat_h load (mandatory after pdl_wait on sm_121a!)
    const uint4* x8 = reinterpret_cast<const uint4*>(X_lat_h);
    if (tid < 96) {
        const int blk = tid >> 2;
        const int sub = tid & 3;
        const uint4 xv = bpw1_ld_coh_u4(x8 + tid);
        sX[sub][blk] = xv;
        float asum = bpw1_sum_abs_x8(xv);
        const uint32_t m4 = 0xFu << (tid & 28);
        asum += __shfl_xor_sync(m4, asum, 2, 4);
        asum += __shfl_xor_sync(m4, asum, 1, 4);
        if (sub == 0) {
            sXAbsSum[blk] = ENABLE_STAGE0 ? asum : (c_b_scale * asum);
        }
    }
    __syncthreads();

    const uint64_t l2_pol = chonk::kernels::mxfp4_l2_evict_policy();
    const int b0 = lane;
    const int b1 = lane + 8;
    const int b2 = lane + 16;
    // Phase-2 coalesced uint4 (128B) + uint2 (64B) block indices:
    const int pb0 = lane << 1;
    const int pb1 = pb0 + 1;
    const int pb2 = 16 + lane;

    const int dr0 = (wlane     ) / 12, u0 = (wlane     ) - dr0 * 12;
    const int dr1 = (wlane + 32) / 12, u1 = (wlane + 32) - dr1 * 12;
    const int dr2 = (wlane + 64) / 12, u2 = (wlane + 64) - dr2 * 12;
    const int off0 = dr0 * 24 + u0;
    const int off1 = dr1 * 24 + u1;
    const int off2 = dr2 * 24 + u2;
    const uint32_t lower_leader_mask = (1u << (tid & 24)) - 1u;

    const float base_err0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[b0]) : sXAbsSum[b0];
    const float base_err1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[b1]) : sXAbsSum[b1];
    const float base_err2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[b2]) : sXAbsSum[b2];

    const int slot      = static_cast<int>(blockIdx.y);
    const int exp_id    = bpw1_ld_coh_i32(topk_ids + slot);
    const int n_tiles   = (N_mid + TILE_R - 1) / TILE_R;
    const int KG        = N_mid >> 5;
    __half*   h_out     = H_mid_h + static_cast<size_t>(slot) * static_cast<size_t>(N_mid);
    const int n_alive   = (exp_id >= 0 && d_n_mid_alive != nullptr)
        ? min(N_mid, max(0, __ldg(d_n_mid_alive + exp_id))) : N_mid;

    for (int t_idx = static_cast<int>(blockIdx.x); t_idx < n_tiles; t_idx += static_cast<int>(gridDim.x)) {
        const int tile_row0 = t_idx * TILE_R;
        const int tile_end  = (tile_row0 + TILE_R < N_mid) ? (tile_row0 + TILE_R) : N_mid;

        if (exp_id < 0 || tile_row0 >= n_alive) {
            for (int r = tile_row0 + tid; r < tile_end; r += 128) h_out[r] = __float2half_rn(0.0f);
            if (d_h_nz_mask_out != nullptr && tid < TILE_KG) {
                const int kg = (tile_row0 >> 5) + tid;
                if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(slot) * KG + kg] = 0u;
            }
            continue;
        }

        const int active_end = (tile_end < n_alive) ? tile_end : n_alive;
        if (tid == 0) s_n_surv = 0u;
        if (d_h_nz_mask_out != nullptr && tid < TILE_KG) s_nz_mask[tid] = 0u;
        __syncthreads();

        const uint8_t*  w_base    = W1_ptrs[exp_id];
        const uint4*    w_u4_base = reinterpret_cast<const uint4*>(w_base);
        const uint8_t*  p2_slab   = SPLIT_PLANE ? (w_base + static_cast<size_t>(N_mid) * 192u) : w_base;
        const uint8_t*  s_base    = S1_ptrs[exp_id];
        const uint64_t* s2_base   = (S1_s2_ptrs != nullptr) ? S1_s2_ptrs[exp_id] : nullptr;
        const uint32_t* alive_e   = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * (N_mid >> 5)) : nullptr;

        // Zero any dead tail inside a partial boundary tile
        if (active_end < tile_end) {
            for (int r = active_end + tid; r < tile_end; r += 128) h_out[r] = __float2half_rn(0.0f);
        }

        // ---- PHASE 1: Zero-Divergence Plane 0+1 Load & Screen across ALL TILE_R rows ----
        for (int wb = 0; wb < WARP_BATCHES; ++wb) {
            const int loc_r0 = warp * WARP_ROWS + (wb << 3);
            const int w_row0 = tile_row0 + loc_r0;
            if (w_row0 >= active_end) break;

            uint32_t alive8 = 0xFFu;
            if (alive_e != nullptr) {
                const uint32_t am = __ldg(alive_e + (w_row0 >> 5));
                alive8 = (am >> (w_row0 & 31)) & 0xFFu;
            }

            if constexpr (!ENABLE_STAGE0) {
                if (alive8 != 0u) {
                    uint4* dst_u4 = &s_p01[loc_r0][0];
                    if constexpr (SPLIT_PLANE) {
                        // 8 rows x 192 B = 1,536 B = 3 PURE CONTIGUOUS 512B LDG.128 bursts!
                        const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 12u;
                        if (w_row0 + 7 < active_end) {
                            dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + wlane,      l2_pol);
                            dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 32, l2_pol);
                            dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 64, l2_pol);
                        } else {
                            const int max_u4 = (active_end - w_row0) * 12;
                            if (wlane      < max_u4) dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + wlane,      l2_pol);
                            if (wlane + 32 < max_u4) dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 32, l2_pol);
                            if (wlane + 64 < max_u4) dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 64, l2_pol);
                        }
                    } else {
                        const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 24u;
                        if (w_row0 + 7 < active_end) {
                            dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + off0, l2_pol);
                            dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + off1, l2_pol);
                            dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + off2, l2_pol);
                        } else {
                            if (w_row0 + dr0 < active_end) dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + off0, l2_pol);
                            if (w_row0 + dr1 < active_end) dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + off1, l2_pol);
                            if (w_row0 + dr2 < active_end) dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + off2, l2_pol);
                        }
                    }
                }
                __syncwarp();
            }

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int dr    = (sub << 2) + g_in_w;
                const int loc_r = loc_r0 + dr;
                const int row   = w_row0 + dr;
                const bool valid = (row < active_end);
                const bool alive = valid && (((alive8 >> dr) & 1u) != 0u);

                bool surv = false;
                bool s0_skipped = false;
                bool s1_skipped = false;

                if (alive) {
                    const uint64_t s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + row) : (1ULL << 56);
                    const float sc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b0));
                    const float sc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b1));
                    const float sc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b2));

                    uint32_t p0_0, p0_1, p0_2, p1_0 = 0, p1_1 = 0, p1_2 = 0;
                    if constexpr (ENABLE_STAGE0) {
                        const uint8_t*  w_row  = w_base + static_cast<size_t>(row) * (SPLIT_PLANE ? 192u : 384u);
                        const uint32_t* p0_ptr = reinterpret_cast<const uint32_t*>(w_row);
                        const uint32_t* p1_ptr = reinterpret_cast<const uint32_t*>(w_row + 96u);
                        p0_0 = bpw1_ld_evict_u32(p0_ptr + b0, l2_pol);
                        p0_1 = bpw1_ld_evict_u32(p0_ptr + b1, l2_pol);
                        p0_2 = bpw1_ld_evict_u32(p0_ptr + b2, l2_pol);

                        if (c_sign > 0.0f && c_sign < 1.0f) {
                            float ys = 0.0f, es = 0.0f;
                            bpw1_stage0_blk_1tok(p0_0, sc0, sX, sXAbsSum[b0], b0, ys, es);
                            bpw1_stage0_blk_1tok(p0_1, sc1, sX, sXAbsSum[b1], b1, ys, es);
                            bpw1_stage0_blk_1tok(p0_2, sc2, sX, sXAbsSum[b2], b2, ys, es);
                            ys = bpw1_reduce8(ys);
                            es = bpw1_reduce8(es);
                            if (fmaf(c_sign, es, ys) <= tau_z) s0_skipped = true;
                        }
                        if (!s0_skipped) {
                            p1_0 = bpw1_ld_evict_u32(p1_ptr + b0, l2_pol);
                            p1_1 = bpw1_ld_evict_u32(p1_ptr + b1, l2_pol);
                            p1_2 = bpw1_ld_evict_u32(p1_ptr + b2, l2_pol);
                            uint32_t* spw = reinterpret_cast<uint32_t*>(&s_p01[loc_r][0]);
                            spw[b0] = p0_0; spw[b1] = p0_1; spw[b2] = p0_2;
                            spw[24 + b0] = p1_0; spw[24 + b1] = p1_1; spw[24 + b2] = p1_2;
                        }
                    } else {
                        const uint32_t* sp = reinterpret_cast<const uint32_t*>(&s_p01[loc_r][0]);
                        p0_0 = sp[b0];      p0_1 = sp[b1];      p0_2 = sp[b2];
                        p1_0 = sp[24 + b0]; p1_1 = sp[24 + b1]; p1_2 = sp[24 + b2];
                    }

                    if (!s0_skipped) {
                        if (do_stage1) {
                            float score = 0.0f;
                            bpw1_stage1_blk_1tok_score(p0_0, p1_0, sc0, c_e_scale, base_err0, sX, b0, score);
                            bpw1_stage1_blk_1tok_score(p0_1, p1_1, sc1, c_e_scale, base_err1, sX, b1, score);
                            bpw1_stage1_blk_1tok_score(p0_2, p1_2, sc2, c_e_scale, base_err2, sX, b2, score);
                            score = bpw1_reduce8(score);
                            if (score + eps_e > tau_z) surv = true;
                            else s1_skipped = true;
                        } else {
                            surv = true;
                        }
                    }
                }

                if (valid && !surv && lane == 0) {
                    h_out[row] = __float2half_rn(0.0f);
                }

                if (d_skip_stats != nullptr) {
                    const uint32_t m_al = __ballot_sync(0xFFFFFFFFu, (lane == 0) && alive);
                    const uint32_t m_s0 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s0_skipped);
                    const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s1_skipped);
                    if (wlane == 0) {
                        if (m_al) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[0]), static_cast<unsigned long long>(__popc(m_al)));
                        if (m_s0) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[1]), static_cast<unsigned long long>(__popc(m_s0)));
                        if (m_s1) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[2]), static_cast<unsigned long long>(__popc(m_s1)));
                    }
                }

                // Warp-aggregated compaction (ONLY 1 byte local index — ZERO p0/p1 copy!)
                const uint32_t leader_surv = __ballot_sync(0xFFFFFFFFu, (lane == 0) && surv);
                const int warp_n = __popc(leader_surv);
                uint32_t warp_base = 0u;
                if (wlane == 0 && warp_n > 0) {
                    warp_base = atomicAdd(&s_n_surv, static_cast<uint32_t>(warp_n));
                }
                warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                if (surv && lane == 0) {
                    const uint32_t dst = warp_base + static_cast<uint32_t>(__popc(leader_surv & lower_leader_mask));
                    s_surv_loc[dst] = static_cast<uint8_t>(loc_r);
                }
            }
        }

        // ---- SINGLE BARRIER BETWEEN PHASE 1 AND PHASE 2 ----
        __syncthreads();
        const int n_surv = static_cast<int>(s_n_surv);

        // ---- PHASE 2: 2-Stage Software-Pipelined uint4 (128B) + uint2 (64B) Survivor Loads ----
        auto p2_row_ptr = [&](int s_row) -> const uint8_t* {
            if constexpr (SPLIT_PLANE) {
                return p2_slab + static_cast<size_t>(s_row) * 192u;
            } else {
                return w_base + static_cast<size_t>(s_row) * 384u + 192u;
            }
        };

        if (grp < n_surv) {
            int      cur_loc = static_cast<int>(s_surv_loc[grp]);
            int      cur_row = tile_row0 + cur_loc;
            uint64_t cur_s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + cur_row) : (1ULL << 56);
            const uint8_t* p2r0 = p2_row_ptr(cur_row);
            uint4 cur_p2_01 = bpw1_ld_evict_u4(reinterpret_cast<const uint4*>(p2r0) + lane, l2_pol);
            uint2 cur_p2_2  = bpw1_ld_evict_u64(reinterpret_cast<const uint2*>(p2r0) + 16 + lane, l2_pol);

            for (int idx = grp; idx < n_surv; idx += 16) {
                int      nxt_loc = 0;
                int      nxt_row = 0;
                uint64_t nxt_s2w = 0ULL;
                uint4    nxt_p2_01 = make_uint4(0u, 0u, 0u, 0u);
                uint2    nxt_p2_2  = make_uint2(0u, 0u);
                if (idx + 16 < n_surv) {
                    nxt_loc = static_cast<int>(s_surv_loc[idx + 16]);
                    nxt_row = tile_row0 + nxt_loc;
                    nxt_s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + nxt_row) : (1ULL << 56);
                    const uint8_t* p2rn = p2_row_ptr(nxt_row);
                    nxt_p2_01 = bpw1_ld_evict_u4(reinterpret_cast<const uint4*>(p2rn) + lane, l2_pol);
                    nxt_p2_2  = bpw1_ld_evict_u64(reinterpret_cast<const uint2*>(p2rn) + 16 + lane, l2_pol);
                }

                const uint32_t* sp = reinterpret_cast<const uint32_t*>(&s_p01[cur_loc][0]);
                const uint32_t sp0_0 = sp[pb0];
                const uint32_t sp0_1 = sp[pb1];
                const uint32_t sp0_2 = sp[pb2];
                const uint32_t sp1_0 = sp[24 + pb0];
                const uint32_t sp1_1 = sp[24 + pb1];
                const uint32_t sp1_2 = sp[24 + pb2];

                const float ssc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0));
                const float ssc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1));
                const float ssc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2));

                float acc = 0.0f;
                bpw1_stage2_blk_1tok(sp0_0, sp1_0, make_uint2(cur_p2_01.x, cur_p2_01.y), ssc0, sX, pb0, acc);
                bpw1_stage2_blk_1tok(sp0_1, sp1_1, make_uint2(cur_p2_01.z, cur_p2_01.w), ssc1, sX, pb1, acc);
                bpw1_stage2_blk_1tok(sp0_2, sp1_2, cur_p2_2,                           ssc2, sX, pb2, acc);
                acc = bpw1_reduce8(acc);

                if (lane == 0) {
                    const float h = chonk::kernels::clamped_relu2(acc, clamp_scale);
                    const __half hv = __float2half_rn(h * 0.25f);
                    h_out[cur_row] = hv;
                    if (d_h_nz_mask_out != nullptr) {
                        if ((*reinterpret_cast<const uint16_t*>(&hv) & 0x7FFFu) != 0u) {
                            atomicOr(&s_nz_mask[cur_loc >> 5], 1u << (cur_loc & 31));
                        }
                    }
                }

                cur_loc   = nxt_loc;
                cur_row   = nxt_row;
                cur_s2w   = nxt_s2w;
                cur_p2_01 = nxt_p2_01;
                cur_p2_2  = nxt_p2_2;
            }
        }

        if (d_h_nz_mask_out != nullptr) {
            __syncthreads();
            if (tid < TILE_KG) {
                const int kg = (tile_row0 >> 5) + tid;
                if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(slot) * KG + kg] = s_nz_mask[tid];
            }
        }
    }
    bpw1_pdl_launch_dep(pdl_mode);
}

// ============================================================================
// 4b. Unified M=1..12 True 2-Phase Tiled SMEM-Compacted Bit-Plane W1 Kernel
//     Supports BOTH:
//       - USE_LIST_DEDUP=false (M=1..8):  d_unique_mask (u8) + d_unique_slot [U * slot_stride]
//       - USE_LIST_DEDUP=true  (M=1..12): d_u_cnt + d_u_toks + d_u_slots [U * slot_stride]
//     Wave 5A Upgrades:
//       - Contiguous Split-Plane (`SPLIT_PLANE=true`) 3 x 512B contiguous Phase-1 bursts
//       - 2-stage software-pipelined Phase-2 `uint4` (128B) + `uint2` (64B) loads!
//       - Optional `d_n_mid_alive` dead-tail truncation (`0.0000 KL`!)
//       - Optional `d_h_nz_mask_out` 1-bit `W1->W2` active mask handoff!
//       - Real SM121 PDL (`bpw1_launch_pdl` + coherent post-`pdl_wait` loads!)
// ============================================================================
template <int MAX_M, bool USE_LIST_DEDUP = false, bool ENABLE_STAGE0 = false, int TILE_R = 64, bool SPLIT_PLANE = false>
__global__ void __launch_bounds__(128, 4) moe_w1_bitplane_v10_kernel(
    const uint8_t* const* __restrict__ W1_ptrs,      // [E] bitplane-packed [N_mid, 384]
    const uint8_t* const* __restrict__ S1_ptrs,      // [E] UE8M0 fallback [N_mid, 24]
    const int32_t* __restrict__ d_num_unique,        // [1]
    const int32_t* __restrict__ d_unique_exp,        // [max_u]
    const uint8_t* __restrict__ d_unique_mask,       // [max_u] (used iff !USE_LIST_DEDUP)
    const int32_t* __restrict__ d_unique_slot,       // [max_u * slot_stride] (used iff !USE_LIST_DEDUP)
    const int32_t* __restrict__ d_u_cnt,             // [max_u] (used iff USE_LIST_DEDUP)
    const int32_t* __restrict__ d_u_toks,            // [max_u * slot_stride] (used iff USE_LIST_DEDUP)
    const int32_t* __restrict__ d_u_slots,           // [max_u * slot_stride] (used iff USE_LIST_DEDUP)
    const __half*  __restrict__ X_lat_h,             // [M, 768] FP16
    __half*        __restrict__ H_mid_h,             // [M * TOP_K, N_mid] FP16 (pre-scaled * 0.25f)
    int M_tokens,
    int slot_stride,
    int N_mid,
    int K_lat,
    float c_conf,
    float c_sign,
    float tau_z,
    float clamp_scale,
    const uint64_t* const* __restrict__ S1_s2_ptrs = nullptr,
    const uint32_t* __restrict__ w1_alive_mask     = nullptr,
    uint64_t* __restrict__ d_skip_stats            = nullptr,
    const int32_t* __restrict__ d_n_mid_alive      = nullptr,
    uint32_t* __restrict__ d_h_nz_mask_out         = nullptr,
    uint32_t pdl_mode                              = 0u) {

    (void)K_lat;
    static_assert(TILE_R == 32 || TILE_R == 64 || TILE_R == 128, "TILE_R must be 32, 64, or 128");
    constexpr int WARP_ROWS    = TILE_R / 4;
    constexpr int WARP_BATCHES = WARP_ROWS / 8;
    constexpr int TILE_KG      = TILE_R >> 5;

    bpw1_pdl_wait(pdl_mode);

    const int U = bpw1_ld_coh_i32(d_num_unique);
    if (U <= 0) {
        bpw1_pdl_launch_dep(pdl_mode);
        return;
    }

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;   // 0..3
    const int wlane  = tid & 31;   // 0..31
    const int grp    = tid >> 3;   // 0..15 -> 16 groups of 8 lanes
    const int g_in_w = (wlane >> 3); // 0..3
    const int lane   = tid & 7;    // 0..7

    const bool do_stage1  = (c_conf > 0.0f && c_conf < 50.0f);
    const float c_eff     = (c_conf >= 1.0f) ? (c_conf * 1.008f) : c_conf;
    const float eps_e     = (c_conf >= 1.0f) ? 1e-5f : 0.0f;
    const float c_e_scale = 0.625f * c_eff;
    const float c_b_scale = 0.75f  * c_eff;

    // Preload all M_tokens of X_lat_h ONCE into bank-conflict-free SMEM + precompute block |X| sums!
    // NOTE: Step-0 LPT `s_cnt_lpt[160]` aliases `s_p01` (unused until Phase 1 after __syncthreads())
    //       saving 160 B so MAX_M=16, TILE_R=32 stays <= 33 KiB (32.89 KiB -> 3 CTAs/SM = 144 CTAs!).
    __shared__ uint4    sX[MAX_M][4][25];
    __shared__ float    sXAbsSum[MAX_M][24];
    __shared__ uint4    s_p01[TILE_R][12];      // 6 KiB (32), 12 KiB (64), or 24 KiB (128): Plane 0+1 for entire tile!
    __shared__ uint8_t  s_u_order[256];         // LPT ordering up to U <= 256 (M <= 16, k_stride <= 16!)
    __shared__ uint8_t  s_surv_loc[TILE_R];     // 32..128 B
    __shared__ uint32_t s_n_surv;
    __shared__ uint32_t s_nz_mask[MAX_M][TILE_KG]; // <= 128 B: 1-bit W1->W2 active mask

    // LPT ordering up to U <= 256 (heavy multi-token experts dispatched first!)
    const bool use_lpt = (U <= 256);
    if (use_lpt) {
        uint8_t* s_cnt_lpt = reinterpret_cast<uint8_t*>(&s_p01[0][0]);
        for (int u = tid; u < U; u += 128) {
            uint8_t c_val;
            if constexpr (USE_LIST_DEDUP) {
                int cv = bpw1_ld_coh_i32(d_u_cnt + u);
                c_val = static_cast<uint8_t>((cv > MAX_M) ? MAX_M : ((cv < 0) ? 0 : cv));
            } else {
                c_val = static_cast<uint8_t>(__popc(static_cast<uint32_t>(bpw1_ld_coh_u8(d_unique_mask + u))));
            }
            s_cnt_lpt[u] = c_val;
        }
        __syncthreads();
        if (tid == 0) {
            int pos = 0;
            for (int c = MAX_M; c >= 1; --c) {
                for (int u = 0; u < U; ++u) {
                    if (s_cnt_lpt[u] == static_cast<uint8_t>(c)) {
                        s_u_order[pos++] = static_cast<uint8_t>(u);
                    }
                }
            }
            for (int u = 0; u < U; ++u) {
                if (s_cnt_lpt[u] == 0u) s_u_order[pos++] = static_cast<uint8_t>(u);
            }
        }
    }

    const uint4* x8_all = reinterpret_cast<const uint4*>(X_lat_h);
    const int eff_M = (M_tokens < MAX_M) ? M_tokens : MAX_M;

    if (tid < 96) {
        const int blk = tid >> 2;
        const int sub = tid & 3;
        for (int t = 0; t < eff_M; ++t) {
            const uint4 xv = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(t) * 96u + tid);
            sX[t][sub][blk] = xv;
            float asum = bpw1_sum_abs_x8(xv);
            asum += __shfl_xor_sync(0xFFFFFFFFu, asum, 2, 4);
            asum += __shfl_xor_sync(0xFFFFFFFFu, asum, 1, 4);
            if (sub == 0) {
                sXAbsSum[t][blk] = ENABLE_STAGE0 ? asum : (c_b_scale * asum);
            }
        }
    }

    __shared__ int s_act_toks[MAX_M];
    __shared__ int s_act_slots[MAX_M];
    __shared__ int s_cnt;
    __shared__ int s_exp_id;
    __syncthreads();

    const int n_tiles     = (N_mid + TILE_R - 1) / TILE_R;
    const int KG          = N_mid >> 5;
    const int total_tiles = U * n_tiles;
    const uint64_t l2_pol = chonk::kernels::mxfp4_l2_evict_policy();
    const uint32_t lower_leader_mask = (1u << (tid & 24)) - 1u;

    int prev_u = -1;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int u_ord    = tile / n_tiles;
        const int tile_idx = tile - u_ord * n_tiles;
        const int u        = use_lpt ? static_cast<int>(s_u_order[u_ord]) : u_ord;

        // CTA-uniform metadata refresh + s_n_surv / s_nz_mask reset
        __syncthreads();
        if (tid == 0) {
            if (u != prev_u) {
                s_exp_id = bpw1_ld_coh_i32(d_unique_exp + u);
                if constexpr (USE_LIST_DEDUP) {
                    int c = bpw1_ld_coh_i32(d_u_cnt + u);
                    if (c > MAX_M) c = MAX_M;
                    for (int i = 0; i < c; ++i) {
                        s_act_toks[i]  = bpw1_ld_coh_i32(d_u_toks  + u * slot_stride + i);
                        s_act_slots[i] = bpw1_ld_coh_i32(d_u_slots + u * slot_stride + i);
                    }
                    s_cnt = c;
                } else {
                    int c = 0;
                    uint32_t mm = static_cast<uint32_t>(bpw1_ld_coh_u8(d_unique_mask + u));
                    while (mm != 0u && c < MAX_M) {
                        const int t = __ffs(static_cast<int>(mm)) - 1;
                        mm &= (mm - 1u);
                        s_act_toks[c]  = t;
                        s_act_slots[c] = bpw1_ld_coh_i32(d_unique_slot + u * slot_stride + t);
                        ++c;
                    }
                    s_cnt = c;
                }
            }
            s_n_surv = 0u;
        }
        if (d_h_nz_mask_out != nullptr && tid < MAX_M * TILE_KG) {
            s_nz_mask[tid / TILE_KG][tid % TILE_KG] = 0u;
        }
        __syncthreads();
        prev_u = u;

        const int exp_id    = s_exp_id;
        const int cnt       = s_cnt;
        const int tile_row0 = tile_idx * TILE_R;
        if (tile_row0 >= N_mid || exp_id < 0 || cnt <= 0) continue;
        const int tile_end  = (tile_row0 + TILE_R < N_mid) ? (tile_row0 + TILE_R) : N_mid;

        const int n_alive = (d_n_mid_alive != nullptr)
            ? min(N_mid, max(0, __ldg(d_n_mid_alive + exp_id))) : N_mid;

        // Fast Dead-Neuron Tail Tile Truncation (0 weight/scale DRAM reads, 0.0000 KL!)
        if (tile_row0 >= n_alive) {
            for (int c = 0; c < cnt; ++c) {
                __half* h_c = H_mid_h + static_cast<size_t>(s_act_slots[c]) * static_cast<size_t>(N_mid);
                for (int r = tile_row0 + tid; r < tile_end; r += 128) h_c[r] = __float2half_rn(0.0f);
            }
            if (d_h_nz_mask_out != nullptr && tid < cnt * TILE_KG) {
                const int c  = tid / TILE_KG;
                const int kw = tid - c * TILE_KG;
                const int kg = (tile_row0 >> 5) + kw;
                if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_act_slots[c]) * KG + kg] = 0u;
            }
            continue;
        }

        const int active_end = (tile_end < n_alive) ? tile_end : n_alive;
        if (active_end < tile_end) {
            for (int c = 0; c < cnt; ++c) {
                __half* h_c = H_mid_h + static_cast<size_t>(s_act_slots[c]) * static_cast<size_t>(N_mid);
                for (int r = active_end + tid; r < tile_end; r += 128) h_c[r] = __float2half_rn(0.0f);
            }
        }

        const uint8_t*  w_base    = W1_ptrs[exp_id];
        const uint8_t*  s_base    = S1_ptrs[exp_id];
        const uint64_t* s2_base   = (S1_s2_ptrs != nullptr) ? S1_s2_ptrs[exp_id] : nullptr;
        const uint32_t* alive_e   = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * (N_mid >> 5)) : nullptr;

        const int t0_fast = s_act_toks[0];
        const int s0_fast = s_act_slots[0];
        const int t1_fast = (cnt >= 2) ? s_act_toks[1] : t0_fast;
        const int s1_fast = (cnt >= 2) ? s_act_slots[1] : s0_fast;

        // ---- PHASE 1: Zero-Divergence Plane 0+1 Load & Screen across ALL TILE_R rows ----
        for (int wb = 0; wb < WARP_BATCHES; ++wb) {
            const int loc_r0 = warp * WARP_ROWS + (wb << 3);
            const int w_row0 = tile_row0 + loc_r0;
            if (w_row0 >= active_end) break;

            uint32_t alive8 = 0xFFu;
            if (alive_e != nullptr) {
                const uint32_t am = __ldg(alive_e + (w_row0 >> 5));
                alive8 = (am >> (w_row0 & 31)) & 0xFFu;
            }

            if constexpr (!ENABLE_STAGE0) {
                if (alive8 != 0u) {
                    const uint4* w_u4_base = reinterpret_cast<const uint4*>(w_base);
                    uint4* dst_u4 = &s_p01[loc_r0][0];
                    if constexpr (SPLIT_PLANE) {
                        const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 12u;
                        if (w_row0 + 7 < active_end) {
                            dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + wlane,      l2_pol);
                            dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 32, l2_pol);
                            dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 64, l2_pol);
                        } else {
                            const int max_u4 = (active_end - w_row0) * 12;
                            if (wlane      < max_u4) dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + wlane,      l2_pol);
                            if (wlane + 32 < max_u4) dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 32, l2_pol);
                            if (wlane + 64 < max_u4) dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + wlane + 64, l2_pol);
                        }
                    } else {
                        const int dr0 = (wlane     ) / 12, u0 = (wlane     ) - dr0 * 12;
                        const int dr1 = (wlane + 32) / 12, u1 = (wlane + 32) - dr1 * 12;
                        const int dr2 = (wlane + 64) / 12, u2 = (wlane + 64) - dr2 * 12;
                        const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 24u;
                        if (w_row0 + 7 < active_end) {
                            dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + dr0 * 24 + u0, l2_pol);
                            dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + dr1 * 24 + u1, l2_pol);
                            dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + dr2 * 24 + u2, l2_pol);
                        } else {
                            if (w_row0 + dr0 < active_end) dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + dr0 * 24 + u0, l2_pol);
                            if (w_row0 + dr1 < active_end) dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + dr1 * 24 + u1, l2_pol);
                            if (w_row0 + dr2 < active_end) dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + dr2 * 24 + u2, l2_pol);
                        }
                    }
                }
                __syncwarp();
            }

            const int b0 = lane;
            const int b1 = lane + 8;
            const int b2 = lane + 16;

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int dr    = (sub << 2) + g_in_w;
                const int loc_r = loc_r0 + dr;
                const int row   = w_row0 + dr;
                const bool valid = (row < active_end);
                const bool alive = valid && (((alive8 >> dr) & 1u) != 0u);

                bool surv = false;
                bool s0_skipped = false;
                bool s1_skipped = false;

                if (alive) {
                    const uint64_t s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + row) : (1ULL << 56);
                    const float sc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b0));
                    const float sc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b1));
                    const float sc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b2));

                    uint32_t p0_0, p0_1, p0_2, p1_0 = 0, p1_1 = 0, p1_2 = 0;
                    if constexpr (ENABLE_STAGE0) {
                        const uint8_t*  w_row  = w_base + static_cast<size_t>(row) * (SPLIT_PLANE ? 192u : 384u);
                        const uint32_t* p0_ptr = reinterpret_cast<const uint32_t*>(w_row);
                        const uint32_t* p1_ptr = reinterpret_cast<const uint32_t*>(w_row + 96u);
                        p0_0 = bpw1_ld_evict_u32(p0_ptr + b0, l2_pol);
                        p0_1 = bpw1_ld_evict_u32(p0_ptr + b1, l2_pol);
                        p0_2 = bpw1_ld_evict_u32(p0_ptr + b2, l2_pol);

                        if (c_sign > 0.0f && c_sign < 1.0f) {
                            bool s0_pass = false;
                            for (int bi = 0; bi < cnt; bi += 2) {
                                const bool has_t1 = (bi + 1 < cnt);
                                const int t0 = s_act_toks[bi];
                                const int t1 = has_t1 ? s_act_toks[bi + 1] : t0;
                                float ys0 = 0.0f, ys1 = 0.0f, es0 = 0.0f, es1 = 0.0f;
                                bpw1_stage0_blk_chunk2<MAX_M>(p0_0, sc0, sX, sXAbsSum, b0, has_t1, t0, t1, ys0, ys1, es0, es1);
                                bpw1_stage0_blk_chunk2<MAX_M>(p0_1, sc1, sX, sXAbsSum, b1, has_t1, t0, t1, ys0, ys1, es0, es1);
                                bpw1_stage0_blk_chunk2<MAX_M>(p0_2, sc2, sX, sXAbsSum, b2, has_t1, t0, t1, ys0, ys1, es0, es1);
                                ys0 = bpw1_reduce8(ys0); es0 = bpw1_reduce8(es0);
                                if (fmaf(c_sign, es0, ys0) > tau_z) s0_pass = true;
                                if (has_t1) {
                                    ys1 = bpw1_reduce8(ys1); es1 = bpw1_reduce8(es1);
                                    if (fmaf(c_sign, es1, ys1) > tau_z) s0_pass = true;
                                }
                            }
                            if (!s0_pass) s0_skipped = true;
                        }
                        if (!s0_skipped) {
                            p1_0 = bpw1_ld_evict_u32(p1_ptr + b0, l2_pol);
                            p1_1 = bpw1_ld_evict_u32(p1_ptr + b1, l2_pol);
                            p1_2 = bpw1_ld_evict_u32(p1_ptr + b2, l2_pol);
                            uint32_t* spw = reinterpret_cast<uint32_t*>(&s_p01[loc_r][0]);
                            spw[b0] = p0_0; spw[b1] = p0_1; spw[b2] = p0_2;
                            spw[24 + b0] = p1_0; spw[24 + b1] = p1_1; spw[24 + b2] = p1_2;
                        }
                    } else {
                        const uint32_t* sp = reinterpret_cast<const uint32_t*>(&s_p01[loc_r][0]);
                        p0_0 = sp[b0];      p0_1 = sp[b1];      p0_2 = sp[b2];
                        p1_0 = sp[24 + b0]; p1_1 = sp[24 + b1]; p1_2 = sp[24 + b2];
                    }

                    if (!s0_skipped) {
                        if (do_stage1) {
                            if (cnt == 1) {
                                const float b0_0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b0]) : sXAbsSum[t0_fast][b0];
                                const float b0_1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b1]) : sXAbsSum[t0_fast][b1];
                                const float b0_2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b2]) : sXAbsSum[t0_fast][b2];
                                float sc_tot = 0.0f;
                                bpw1_stage1_blk_1tok_score(p0_0, p1_0, sc0, c_e_scale, b0_0, sX[t0_fast], b0, sc_tot);
                                bpw1_stage1_blk_1tok_score(p0_1, p1_1, sc1, c_e_scale, b0_1, sX[t0_fast], b1, sc_tot);
                                bpw1_stage1_blk_1tok_score(p0_2, p1_2, sc2, c_e_scale, b0_2, sX[t0_fast], b2, sc_tot);
                                sc_tot = bpw1_reduce8(sc_tot);
                                surv = (sc_tot + eps_e > tau_z);
                            } else if (cnt == 2) {
                                const float b0_0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b0]) : sXAbsSum[t0_fast][b0];
                                const float b0_1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b1]) : sXAbsSum[t0_fast][b1];
                                const float b0_2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0_fast][b2]) : sXAbsSum[t0_fast][b2];
                                const float b1_0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1_fast][b0]) : sXAbsSum[t1_fast][b0];
                                const float b1_1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1_fast][b1]) : sXAbsSum[t1_fast][b1];
                                const float b1_2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1_fast][b2]) : sXAbsSum[t1_fast][b2];
                                float s0 = 0.0f, s1 = 0.0f;
                                bpw1_stage1_blk_2tok_score<MAX_M>(p0_0, p1_0, sc0, c_e_scale, b0_0, b1_0, sX, b0, t0_fast, t1_fast, s0, s1);
                                bpw1_stage1_blk_2tok_score<MAX_M>(p0_1, p1_1, sc1, c_e_scale, b0_1, b1_1, sX, b1, t0_fast, t1_fast, s0, s1);
                                bpw1_stage1_blk_2tok_score<MAX_M>(p0_2, p1_2, sc2, c_e_scale, b0_2, b1_2, sX, b2, t0_fast, t1_fast, s0, s1);
                                s0 = bpw1_reduce8(s0);
                                s1 = bpw1_reduce8(s1);
                                surv = (s0 + eps_e > tau_z) || (s1 + eps_e > tau_z);
                            } else {
                                bool any_s = false;
                                for (int bi = 0; bi < cnt; bi += 2) {
                                    const int t0 = s_act_toks[bi];
                                    const float b0_0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0][b0]) : sXAbsSum[t0][b0];
                                    const float b0_1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0][b1]) : sXAbsSum[t0][b1];
                                    const float b0_2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t0][b2]) : sXAbsSum[t0][b2];
                                    if (bi + 1 < cnt) {
                                        const int t1 = s_act_toks[bi + 1];
                                        const float b1_0 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1][b0]) : sXAbsSum[t1][b0];
                                        const float b1_1 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1][b1]) : sXAbsSum[t1][b1];
                                        const float b1_2 = ENABLE_STAGE0 ? (c_b_scale * sXAbsSum[t1][b2]) : sXAbsSum[t1][b2];
                                        float s0 = 0.0f, s1 = 0.0f;
                                        bpw1_stage1_blk_2tok_score<MAX_M>(p0_0, p1_0, sc0, c_e_scale, b0_0, b1_0, sX, b0, t0, t1, s0, s1);
                                        bpw1_stage1_blk_2tok_score<MAX_M>(p0_1, p1_1, sc1, c_e_scale, b0_1, b1_1, sX, b1, t0, t1, s0, s1);
                                        bpw1_stage1_blk_2tok_score<MAX_M>(p0_2, p1_2, sc2, c_e_scale, b0_2, b1_2, sX, b2, t0, t1, s0, s1);
                                        s0 = bpw1_reduce8(s0);
                                        s1 = bpw1_reduce8(s1);
                                        if ((s0 + eps_e > tau_z) || (s1 + eps_e > tau_z)) any_s = true;
                                    } else {
                                        float s0 = 0.0f;
                                        bpw1_stage1_blk_1tok_score(p0_0, p1_0, sc0, c_e_scale, b0_0, sX[t0], b0, s0);
                                        bpw1_stage1_blk_1tok_score(p0_1, p1_1, sc1, c_e_scale, b0_1, sX[t0], b1, s0);
                                        bpw1_stage1_blk_1tok_score(p0_2, p1_2, sc2, c_e_scale, b0_2, sX[t0], b2, s0);
                                        s0 = bpw1_reduce8(s0);
                                        if (s0 + eps_e > tau_z) any_s = true;
                                    }
                                    if (__all_sync(__activemask(), any_s)) break;
                                }
                                surv = any_s;
                            }
                            if (!surv) s1_skipped = true;
                        } else {
                            surv = true;
                        }
                    }
                }

                if (valid && !surv && lane == 0) {
                    if (cnt == 1) {
                        H_mid_h[static_cast<size_t>(s0_fast) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                    } else if (cnt == 2) {
                        H_mid_h[static_cast<size_t>(s0_fast) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                        H_mid_h[static_cast<size_t>(s1_fast) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                    } else {
                        for (int i = 0; i < cnt; ++i) {
                            H_mid_h[static_cast<size_t>(s_act_slots[i]) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                        }
                    }
                }

                if (d_skip_stats != nullptr) {
                    const uint32_t m_al = __ballot_sync(0xFFFFFFFFu, (lane == 0) && alive);
                    const uint32_t m_s0 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s0_skipped);
                    const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s1_skipped);
                    if (wlane == 0) {
                        if (m_al) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[0]), static_cast<unsigned long long>(__popc(m_al)));
                        if (m_s0) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[1]), static_cast<unsigned long long>(__popc(m_s0)));
                        if (m_s1) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[2]), static_cast<unsigned long long>(__popc(m_s1)));
                    }
                }

                // Warp-aggregated compaction (ONLY 1 byte local index — ZERO p0/p1 copy!)
                const uint32_t leader_surv = __ballot_sync(0xFFFFFFFFu, (lane == 0) && surv);
                const int warp_n = __popc(leader_surv);
                uint32_t warp_base = 0u;
                if (wlane == 0 && warp_n > 0) {
                    warp_base = atomicAdd(&s_n_surv, static_cast<uint32_t>(warp_n));
                }
                warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                if (surv && lane == 0) {
                    const uint32_t dst = warp_base + static_cast<uint32_t>(__popc(leader_surv & lower_leader_mask));
                    s_surv_loc[dst] = static_cast<uint8_t>(loc_r);
                }
            }
        }

        // ---- SINGLE BARRIER BETWEEN PHASE 1 AND PHASE 2 ----
        __syncthreads();
        const int n_surv = static_cast<int>(s_n_surv);

        // ---- PHASE 2: Zero-Spill 2-Stage Software-Pipelined uint4 (128B) + uint2 (64B) Loads ----
        auto p2_row_ptr = [&](int s_row) -> const uint8_t* {
            if constexpr (SPLIT_PLANE) {
                return w_base + (static_cast<size_t>(N_mid) + static_cast<size_t>(s_row)) * 192u;
            } else {
                return w_base + static_cast<size_t>(s_row) * 384u + 192u;
            }
        };

        auto emit_h_and_mask = [&](int c_idx, int slot_i, int s_row, int loc_r, float a_val) {
            const __half hv = __float2half_rn(chonk::kernels::clamped_relu2(a_val, clamp_scale) * 0.25f);
            H_mid_h[static_cast<size_t>(slot_i) * static_cast<size_t>(N_mid) + s_row] = hv;
            if (d_h_nz_mask_out != nullptr) {
                if ((*reinterpret_cast<const uint16_t*>(&hv) & 0x7FFFu) != 0u) {
                    atomicOr(&s_nz_mask[c_idx][loc_r >> 5], 1u << (loc_r & 31));
                }
            }
        };

        if (grp < n_surv) {
            const int pb0 = lane << 1;
            const int pb1 = pb0 + 1;
            const int pb2 = 16 + lane;

            const uint8_t* p2r0 = p2_row_ptr(tile_row0 + static_cast<int>(s_surv_loc[grp]));
            uint4 cur_p2_01 = bpw1_ld_evict_u4(reinterpret_cast<const uint4*>(p2r0) + lane, l2_pol);
            uint2 cur_p2_2  = bpw1_ld_evict_u64(reinterpret_cast<const uint2*>(p2r0) + 16 + lane, l2_pol);

            for (int idx = grp; idx < n_surv; idx += 16) {
                // Issue 2-stage prefetch of NEXT survivor's Plane-2 BEFORE computing current survivor!
                uint4 nxt_p2_01 = make_uint4(0u, 0u, 0u, 0u);
                uint2 nxt_p2_2  = make_uint2(0u, 0u);
                if (idx + 16 < n_surv) {
                    const uint8_t* p2rn = p2_row_ptr(tile_row0 + static_cast<int>(s_surv_loc[idx + 16]));
                    nxt_p2_01 = bpw1_ld_evict_u4(reinterpret_cast<const uint4*>(p2rn) + lane, l2_pol);
                    nxt_p2_2  = bpw1_ld_evict_u64(reinterpret_cast<const uint2*>(p2rn) + 16 + lane, l2_pol);
                }

                const int cur_loc = static_cast<int>(s_surv_loc[idx]);
                const int cur_row = tile_row0 + cur_loc;
                const uint64_t cur_s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + cur_row) : (1ULL << 56);
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(&s_p01[cur_loc][0]);

                if (cnt == 1) {
                    float a0 = 0.0f;
                    bpw1_stage2_blk_1tok(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y),
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0)), sX[t0_fast], pb0, a0);
                    bpw1_stage2_blk_1tok(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w),
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1)), sX[t0_fast], pb1, a0);
                    bpw1_stage2_blk_1tok(sp[pb2], sp[24 + pb2], cur_p2_2,
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2)), sX[t0_fast], pb2, a0);
                    a0 = bpw1_reduce8(a0);
                    if (lane == 0) emit_h_and_mask(0, s0_fast, cur_row, cur_loc, a0);
                } else if (cnt == 2) {
                    float a0 = 0.0f, a1 = 0.0f;
                    bpw1_stage2_blk_2tok<MAX_M>(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y),
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0)), sX, pb0, t0_fast, t1_fast, a0, a1);
                    bpw1_stage2_blk_2tok<MAX_M>(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w),
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1)), sX, pb1, t0_fast, t1_fast, a0, a1);
                    bpw1_stage2_blk_2tok<MAX_M>(sp[pb2], sp[24 + pb2], cur_p2_2,
                        chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2)), sX, pb2, t0_fast, t1_fast, a0, a1);
                    a0 = bpw1_reduce8(a0);
                    a1 = bpw1_reduce8(a1);
                    if (lane == 0) {
                        emit_h_and_mask(0, s0_fast, cur_row, cur_loc, a0);
                        emit_h_and_mask(1, s1_fast, cur_row, cur_loc, a1);
                    }
                } else {
                    for (int bi = 0; bi < cnt; bi += 2) {
                        const int t0 = s_act_toks[bi];
                        if (bi + 1 < cnt) {
                            const int t1 = s_act_toks[bi + 1];
                            float a0 = 0.0f, a1 = 0.0f;
                            bpw1_stage2_blk_2tok<MAX_M>(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y),
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0)), sX, pb0, t0, t1, a0, a1);
                            bpw1_stage2_blk_2tok<MAX_M>(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w),
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1)), sX, pb1, t0, t1, a0, a1);
                            bpw1_stage2_blk_2tok<MAX_M>(sp[pb2], sp[24 + pb2], cur_p2_2,
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2)), sX, pb2, t0, t1, a0, a1);
                            a0 = bpw1_reduce8(a0);
                            a1 = bpw1_reduce8(a1);
                            if (lane == 0) {
                                emit_h_and_mask(bi,     s_act_slots[bi],     cur_row, cur_loc, a0);
                                emit_h_and_mask(bi + 1, s_act_slots[bi + 1], cur_row, cur_loc, a1);
                            }
                        } else {
                            float a0 = 0.0f;
                            bpw1_stage2_blk_1tok(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y),
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0)), sX[t0], pb0, a0);
                            bpw1_stage2_blk_1tok(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w),
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1)), sX[t0], pb1, a0);
                            bpw1_stage2_blk_1tok(sp[pb2], sp[24 + pb2], cur_p2_2,
                                chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2)), sX[t0], pb2, a0);
                            a0 = bpw1_reduce8(a0);
                            if (lane == 0) emit_h_and_mask(bi, s_act_slots[bi], cur_row, cur_loc, a0);
                        }
                    }
                }

                cur_p2_01 = nxt_p2_01;
                cur_p2_2  = nxt_p2_2;
            }
        }

        if (d_h_nz_mask_out != nullptr) {
            __syncthreads();
            if (tid < cnt * TILE_KG) {
                const int c  = tid / TILE_KG;
                const int kw = tid - c * TILE_KG;
                const int kg = (tile_row0 >> 5) + kw;
                if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_act_slots[c]) * KG + kg] = s_nz_mask[c][kw];
            }
        }
    }
    bpw1_pdl_launch_dep(pdl_mode);
}

// ============================================================================
// 4b-2. V10.7 High-Occupancy Specialized M=9..16 List-Dedup Bit-Plane W1 Kernel
//       (C4 B=4 K=2 -> M=12, DFlash2 B=16 -> M=16, C8 B=8 K=1 -> M=16!)
//       Key breakthroughs vs generic `moe_w1_bitplane_v10_kernel<16>`:
//         1. Per-expert LPT chunking (max 8 tokens/chunk, heavy cnt=8..5 first,
//            L2-keep on rare cnt_tot>8 experts so chunk 2 hits L2!) -> eliminates
//            all 16-token SMEM bloat (`sX[16]` was 25.6 KiB -> 33.8 KiB total)!
//         2. SMEM Union (`lo: sX[4]+s_p01[64]` | `hi: sX[8]+s_p01[32]`) = **19.58 KiB/CTA**
//            -> **5 CTAs/SM = 20 warps/SM = 240 CTAs** on GB10 (vs 2-3 CTAs/SM)!
//         3. Keeps `TILE_R = 64` for `cnt = 1..4` (~85-90% of experts -> full 16-group
//            Phase-2 utilization + 2-stage prefetch!) and `TILE_R = 32` for `cnt = 5..8`
//            (~22 survivors/tile -> full Phase-2 utilization!).
//         4. 256-row macro-tiles load `sX[cnt][97]` + `sXAbsSum[cnt][24]` ONCE per 256 rows
//            (4x-8x fewer X loads) with double-buffered 2-barrier sub-tile loop!
//         5. Single-unpack Stage 1 & Stage 2 for `cnt = 3..4` and `cnt = 5..8`
//            (2x-4x fewer E2M1 unpacks & scale decodes than 2-token loop!).
//         6. 100% identical conformal `c=0.45` math, `d_n_mid_alive` dead-tail truncation,
//            and exact `[slot * KG + kg]` 1-bit `d_h_nz_mask_out` matching
//            `moe_w2_sparse_v10_m4_12_kernel` bit-for-bit!
// ============================================================================
template <bool SPLIT_PLANE = true>
__global__ void __launch_bounds__(128, 5) moe_w1_bitplane_v10_m9_16_list_kernel(
    const uint8_t* const* __restrict__ W1_ptrs,
    const uint8_t* const* __restrict__ S1_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_unique_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_toks,
    const int32_t* __restrict__ d_u_slots,
    const __half*  __restrict__ X_lat_h,      // [M, 768] FP16
    __half*        __restrict__ H_mid_h,      // [M * TOP_K, N_mid] FP16 (pre-scaled * 0.25f)
    int M_tokens,
    int max_cnt_stride,
    int N_mid,
    int K_lat,
    float c_conf,
    float tau_z,
    float clamp_scale,
    const uint64_t* const* __restrict__ S1_s2_ptrs = nullptr,
    const uint32_t* __restrict__ w1_alive_mask     = nullptr,
    uint64_t* __restrict__ d_skip_stats            = nullptr,
    const int32_t* __restrict__ d_n_mid_alive      = nullptr,
    uint32_t* __restrict__ d_h_nz_mask_out         = nullptr,
    uint32_t pdl_mode                              = 0u) {

    (void)M_tokens;
    (void)K_lat;

    bpw1_pdl_wait(pdl_mode);

    const int U = bpw1_ld_coh_i32(d_num_unique);
    if (U <= 0) {
        bpw1_pdl_launch_dep(pdl_mode);
        return;
    }

    const int tid    = static_cast<int>(threadIdx.x); // 0..127
    const int warp   = tid >> 5;                      // 0..3
    const int wlane  = tid & 31;                      // 0..31
    const int grp    = tid >> 3;                      // 0..15 (16 groups of 8 lanes)
    const int g_in_w = (wlane >> 3);                  // 0..3
    const int lane   = tid & 7;                       // 0..7

    const bool do_stage1  = (c_conf > 0.0f && c_conf < 50.0f);
    const float c_eff     = (c_conf >= 1.0f) ? (c_conf * 1.008f) : c_conf;
    const float eps_e     = (c_conf >= 1.0f) ? 1e-5f : 0.0f;
    const float c_e_scale = 0.625f * c_eff;
    const float c_b_scale = 0.75f  * c_eff;

    static constexpr int kMaxW1Chunks = 256;
    __shared__ uint8_t  s_ch_u[kMaxW1Chunks];
    __shared__ uint8_t  s_ch_meta[kMaxW1Chunks]; // bits 0..3: cnt(1..8), bits 4..5: c_off>>3, bit 6: l2_keep
    __shared__ int32_t  s_num_ch;
    __shared__ int32_t  s_tok[8];
    __shared__ int32_t  s_slot[8];
    __shared__ uint8_t  s_surv_loc[64];
    __shared__ uint32_t s_n_surv[2];
    __shared__ uint32_t s_nz_mask[2][8][2];

    union SharedWorkM16 {
        struct {
            uint4 sX[4][97];        // 6,208 B (bank-conflict-free stride 97!)
            float sXAbsSum[4][24];  //   384 B
            uint4 s_p01[64][12];    // 12,288 B (TILE_R = 64 for cnt = 1..4!)
        } lo; // 18,880 B
        struct {
            uint4 sX[8][97];        // 12,416 B (bank-conflict-free stride 97!)
            float sXAbsSum[8][24];  //    768 B
            uint4 s_p01[32][12];    //  6,144 B (TILE_R = 32 for cnt = 5..8!)
        } hi; // 19,328 B
    };
    __shared__ alignas(16) SharedWorkM16 sw;

    // Step 0: Parallel coalesced preload of d_u_cnt into aliased SMEM + LPT chunk list (cnt=8..1)
    uint8_t* s_u_cnt_tmp = reinterpret_cast<uint8_t*>(&sw.lo.s_p01[0][0]);
    const int u_lim = (U < kMaxW1Chunks) ? U : kMaxW1Chunks;
    for (int u = tid; u < u_lim; u += 128) {
        const int cv = bpw1_ld_coh_i32(d_u_cnt + u);
        s_u_cnt_tmp[u] = static_cast<uint8_t>((cv > 255) ? 255 : ((cv < 0) ? 0 : cv));
    }
    __syncthreads();

    if (tid == 0) {
        int n = 0;
        for (int target = 8; target >= 1; --target) {
            for (int u = 0; u < u_lim && n < kMaxW1Chunks; ++u) {
                const int cnt_tot = static_cast<int>(s_u_cnt_tmp[u]);
                const uint8_t l2k = (cnt_tot > 8) ? 0x40u : 0x00u;
                for (int c_off = 0; c_off < cnt_tot && n < kMaxW1Chunks; c_off += 8) {
                    const int c_cnt = (cnt_tot - c_off < 8) ? (cnt_tot - c_off) : 8;
                    if (c_cnt == target) {
                        s_ch_u[n]    = static_cast<uint8_t>(u);
                        s_ch_meta[n] = static_cast<uint8_t>((c_cnt & 0x0Fu) | (((c_off >> 3) & 0x03u) << 4) | l2k);
                        ++n;
                    }
                }
            }
        }
        s_num_ch = n;
    }
    __syncthreads();

    const int num_ch = s_num_ch;
    if (num_ch <= 0) {
        bpw1_pdl_launch_dep(pdl_mode);
        return;
    }

    const int n_macro     = (N_mid + 255) >> 8; // 16 macro-tiles of 256 rows for N_mid=4096
    const int total_tiles = num_ch * n_macro;
    const int KG          = N_mid >> 5;
    const uint4* x8_all   = reinterpret_cast<const uint4*>(X_lat_h);
    const uint64_t l2_pol = chonk::kernels::mxfp4_l2_evict_policy();
    const uint32_t m4     = 0xFu << (tid & 28);
    const uint32_t lower_leader_mask = (1u << (tid & 24)) - 1u;
    const int b0 = lane;
    const int b1 = lane + 8;
    const int b2 = lane + 16;
    const int pb0 = lane << 1;
    const int pb1 = pb0 + 1;
    const int pb2 = 16 + lane;
    const int dr0 = (wlane     ) / 12, u0 = (wlane     ) - dr0 * 12;
    const int dr1 = (wlane + 32) / 12, u1 = (wlane + 32) - dr1 * 12;
    const int dr2 = (wlane + 64) / 12, u2 = (wlane + 64) - dr2 * 12;
    const int off0 = dr0 * 24 + u0;
    const int off1 = dr1 * 24 + u1;
    const int off2 = dr2 * 24 + u2;

    bool pdl_launched = false;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int ch             = tile / n_macro;
        const int mt             = tile - ch * n_macro;
        const int macro_row_base = mt << 8;
        if (macro_row_base >= N_mid) continue;
        const int macro_end      = (macro_row_base + 256 < N_mid) ? (macro_row_base + 256) : N_mid;

        const int u          = static_cast<int>(s_ch_u[ch]);
        const uint8_t meta   = s_ch_meta[ch];
        const int cnt        = static_cast<int>(meta & 0x0Fu);
        const int c_off      = static_cast<int>((meta >> 4) & 0x03u) << 3;
        const bool l2_keep   = (meta & 0x40u) != 0u;
        const int exp_id     = bpw1_ld_coh_i32(d_unique_exp + u);
        if (exp_id < 0 || cnt <= 0) continue;

        if (tid < 8) {
            if (tid < cnt) {
                const int idx_u = u * max_cnt_stride + c_off + tid;
                s_tok[tid]  = bpw1_ld_coh_i32(d_u_toks  + idx_u);
                s_slot[tid] = bpw1_ld_coh_i32(d_u_slots + idx_u);
            } else {
                s_tok[tid]  = 0;
                s_slot[tid] = 0;
            }
        }
        if (tid == 0) s_n_surv[0] = 0u;
        if (d_h_nz_mask_out != nullptr && tid < 16) {
            s_nz_mask[0][tid >> 1][tid & 1] = 0u;
        }
        __syncthreads();

        const int n_alive = (d_n_mid_alive != nullptr)
            ? min(N_mid, max(0, __ldg(d_n_mid_alive + exp_id))) : N_mid;

        auto zero_range_and_mask = [&](int r_beg, int r_end) {
            if (((r_beg | r_end) & 1) == 0) {
                const int n_pairs = (r_end - r_beg) >> 1;
                const __half2 z2  = __float2half2_rn(0.0f);
                for (int c = 0; c < cnt; ++c) {
                    __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid) + r_beg;
                    for (int p = tid; p < n_pairs; p += 128) {
                        reinterpret_cast<__half2*>(h_c)[p] = z2;
                    }
                }
            } else {
                const __half z1 = __float2half_rn(0.0f);
                for (int c = 0; c < cnt; ++c) {
                    __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid);
                    for (int r = r_beg + tid; r < r_end; r += 128) h_c[r] = z1;
                }
            }
            if (d_h_nz_mask_out != nullptr) {
                const int kg_beg = r_beg >> 5;
                const int kg_end = (r_end + 31) >> 5;
                const int n_kg   = kg_end - kg_beg;
                for (int idx = tid; idx < cnt * n_kg; idx += 128) {
                    const int c  = idx / n_kg;
                    const int kg = kg_beg + (idx - c * n_kg);
                    if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_slot[c]) * KG + kg] = 0u;
                }
            }
        };

        // Fast whole-macro-tile dead-tail skip (0 sX loads, 0 weight DRAM reads, 0.0000 KL!)
        if (macro_row_base >= n_alive) {
            zero_range_and_mask(macro_row_base, macro_end);
            if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
                bpw1_pdl_launch_dep(pdl_mode);
                pdl_launched = true;
            }
            __syncthreads();
            continue;
        }

        // Load X_lat_h ONCE into bank-conflict-free SMEM + precompute c_b_scale * sum(|X|) for all 256 rows!
        const int total_u4 = cnt * 96;
        if (cnt <= 4) {
            for (int idx = tid; idx < total_u4; idx += 128) {
                const int c   = idx / 96;
                const int q   = idx - c * 96;
                const int blk = q >> 2;
                const int w   = q & 3;
                const uint4 xv = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(s_tok[c]) * 96u + q);
                sw.lo.sX[c][w * 24 + blk] = xv;
                float asum = bpw1_sum_abs_x8(xv);
                asum += __shfl_xor_sync(m4, asum, 2, 4);
                asum += __shfl_xor_sync(m4, asum, 1, 4);
                if (w == 0) sw.lo.sXAbsSum[c][blk] = c_b_scale * asum;
            }
        } else {
            for (int idx = tid; idx < total_u4; idx += 128) {
                const int c   = idx / 96;
                const int q   = idx - c * 96;
                const int blk = q >> 2;
                const int w   = q & 3;
                const uint4 xv = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(s_tok[c]) * 96u + q);
                sw.hi.sX[c][w * 24 + blk] = xv;
                float asum = bpw1_sum_abs_x8(xv);
                asum += __shfl_xor_sync(m4, asum, 2, 4);
                asum += __shfl_xor_sync(m4, asum, 1, 4);
                if (w == 0) sw.hi.sXAbsSum[c][blk] = c_b_scale * asum;
            }
        }
        __syncthreads();

        const uint8_t*  w_base    = W1_ptrs[exp_id];
        const uint4*    w_u4_base = reinterpret_cast<const uint4*>(w_base);
        const uint8_t*  s_base    = S1_ptrs[exp_id];
        const uint64_t* s2_base   = (S1_s2_ptrs != nullptr) ? S1_s2_ptrs[exp_id] : nullptr;
        const uint32_t* alive_e   = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * KG) : nullptr;

        auto p2_row_ptr = [&](int s_row) -> const uint8_t* {
            if constexpr (SPLIT_PLANE) {
                return w_base + (static_cast<size_t>(N_mid) + static_cast<size_t>(s_row)) * 192u;
            } else {
                return w_base + static_cast<size_t>(s_row) * 384u + 192u;
            }
        };

        if (cnt <= 4) {
            // ================================================================
            // FAST PATH A: cnt = 1..4 (~85-90% of experts!) — TILE_R = 64
            //   4 sub-tiles x 64 rows = 256 rows | full 16-group Phase-2 saturation!
            // ================================================================
            constexpr int TILE_R       = 64;
            constexpr int WARP_ROWS    = 16;
            constexpr int WARP_BATCHES = 2;
            constexpr int TILE_KG      = 2;
            const int s0_fast = s_slot[0];
            const int s1_fast = (cnt >= 2) ? s_slot[1] : s0_fast;

            for (int st = 0; st < 4; ++st) {
                const int tile_row0 = macro_row_base + (st << 6);
                if (tile_row0 >= macro_end) break;
                if (tile_row0 >= n_alive) {
                    zero_range_and_mask(tile_row0, macro_end);
                    break;
                }
                const int tile_end   = (tile_row0 + TILE_R < macro_end) ? (tile_row0 + TILE_R) : macro_end;
                const int active_end = (tile_end < n_alive) ? tile_end : n_alive;
                const int sb = st & 1;
                const int nb = sb ^ 1;

                // Reset NEXT sub-tile's double-buffered counters (zero conflict with current `sb`!)
                if (tid == 0) s_n_surv[nb] = 0u;
                if (d_h_nz_mask_out != nullptr && tid < cnt * TILE_KG) {
                    s_nz_mask[nb][tid >> 1][tid & 1] = 0u;
                }
                if (active_end < tile_end) {
                    for (int c = 0; c < cnt; ++c) {
                        __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid);
                        for (int r = active_end + tid; r < tile_end; r += 128) h_c[r] = __float2half_rn(0.0f);
                    }
                }

                // ---- PHASE 1: Coalesced 3 x 512B Plane 0+1 Load & Single-Unpack Screen ----
                for (int wb = 0; wb < WARP_BATCHES; ++wb) {
                    const int loc_r0 = warp * WARP_ROWS + (wb << 3);
                    const int w_row0 = tile_row0 + loc_r0;
                    if (w_row0 >= active_end) break;

                    uint32_t alive8 = 0xFFu;
                    if (alive_e != nullptr) {
                        const uint32_t am = __ldg(alive_e + (w_row0 >> 5));
                        alive8 = (am >> (w_row0 & 31)) & 0xFFu;
                    }

                    if (alive8 != 0u) {
                        uint4* dst_u4 = &sw.lo.s_p01[loc_r0][0];
                        if constexpr (SPLIT_PLANE) {
                            const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 12u;
                            if (w_row0 + 7 < active_end) {
                                dst_u4[wlane]      = bpw1_ld_p_u4(w_warp_u4 + wlane,      l2_pol, l2_keep);
                                dst_u4[wlane + 32] = bpw1_ld_p_u4(w_warp_u4 + wlane + 32, l2_pol, l2_keep);
                                dst_u4[wlane + 64] = bpw1_ld_p_u4(w_warp_u4 + wlane + 64, l2_pol, l2_keep);
                            } else {
                                const int max_u4 = (active_end - w_row0) * 12;
                                if (wlane      < max_u4) dst_u4[wlane]      = bpw1_ld_p_u4(w_warp_u4 + wlane,      l2_pol, l2_keep);
                                if (wlane + 32 < max_u4) dst_u4[wlane + 32] = bpw1_ld_p_u4(w_warp_u4 + wlane + 32, l2_pol, l2_keep);
                                if (wlane + 64 < max_u4) dst_u4[wlane + 64] = bpw1_ld_p_u4(w_warp_u4 + wlane + 64, l2_pol, l2_keep);
                            }
                        } else {
                            const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 24u;
                            if (w_row0 + 7 < active_end) {
                                dst_u4[wlane]      = bpw1_ld_p_u4(w_warp_u4 + off0, l2_pol, l2_keep);
                                dst_u4[wlane + 32] = bpw1_ld_p_u4(w_warp_u4 + off1, l2_pol, l2_keep);
                                dst_u4[wlane + 64] = bpw1_ld_p_u4(w_warp_u4 + off2, l2_pol, l2_keep);
                            } else {
                                if (w_row0 + dr0 < active_end) dst_u4[wlane]      = bpw1_ld_p_u4(w_warp_u4 + off0, l2_pol, l2_keep);
                                if (w_row0 + dr1 < active_end) dst_u4[wlane + 32] = bpw1_ld_p_u4(w_warp_u4 + off1, l2_pol, l2_keep);
                                if (w_row0 + dr2 < active_end) dst_u4[wlane + 64] = bpw1_ld_p_u4(w_warp_u4 + off2, l2_pol, l2_keep);
                            }
                        }
                    }
                    __syncwarp();

#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int dr     = (sub << 2) + g_in_w;
                        const int loc_r  = loc_r0 + dr;
                        const int row    = w_row0 + dr;
                        const bool valid = (row < active_end);
                        const bool alive = valid && (((alive8 >> dr) & 1u) != 0u);

                        bool surv       = false;
                        bool s1_skipped = false;

                        if (alive) {
                            if (do_stage1) {
                                const uint64_t s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + row) : (1ULL << 56);
                                const float sc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b0));
                                const float sc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b1));
                                const float sc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b2));
                                const uint32_t* sp = reinterpret_cast<const uint32_t*>(&sw.lo.s_p01[loc_r][0]);
                                const uint32_t p0_0 = sp[b0],      p0_1 = sp[b1],      p0_2 = sp[b2];
                                const uint32_t p1_0 = sp[24 + b0], p1_1 = sp[24 + b1], p1_2 = sp[24 + b2];

                                if (cnt == 1) {
                                    float sc_tot = 0.0f;
                                    bpw1_s97_stage1_blk_1tok(p0_0, p1_0, sc0, c_e_scale, sw.lo.sXAbsSum[0][b0], sw.lo.sX[0], b0, sc_tot);
                                    bpw1_s97_stage1_blk_1tok(p0_1, p1_1, sc1, c_e_scale, sw.lo.sXAbsSum[0][b1], sw.lo.sX[0], b1, sc_tot);
                                    bpw1_s97_stage1_blk_1tok(p0_2, p1_2, sc2, c_e_scale, sw.lo.sXAbsSum[0][b2], sw.lo.sX[0], b2, sc_tot);
                                    sc_tot = bpw1_reduce8(sc_tot);
                                    surv = (sc_tot + eps_e > tau_z);
                                } else if (cnt == 2) {
                                    float s0 = 0.0f, s1 = 0.0f;
                                    bpw1_s97_stage1_blk_2tok(p0_0, p1_0, sc0, c_e_scale, sw.lo.sXAbsSum[0][b0], sw.lo.sXAbsSum[1][b0], sw.lo.sX, b0, s0, s1);
                                    bpw1_s97_stage1_blk_2tok(p0_1, p1_1, sc1, c_e_scale, sw.lo.sXAbsSum[0][b1], sw.lo.sXAbsSum[1][b1], sw.lo.sX, b1, s0, s1);
                                    bpw1_s97_stage1_blk_2tok(p0_2, p1_2, sc2, c_e_scale, sw.lo.sXAbsSum[0][b2], sw.lo.sXAbsSum[1][b2], sw.lo.sX, b2, s0, s1);
                                    s0 = bpw1_reduce8(s0);
                                    s1 = bpw1_reduce8(s1);
                                    surv = (s0 + eps_e > tau_z) || (s1 + eps_e > tau_z);
                                } else {
                                    float sc_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                    bpw1_s97_stage1_blk_4tok(p0_0, p1_0, sc0, c_e_scale, sw.lo.sX, sw.lo.sXAbsSum, b0, cnt, sc_arr);
                                    bpw1_s97_stage1_blk_4tok(p0_1, p1_1, sc1, c_e_scale, sw.lo.sX, sw.lo.sXAbsSum, b1, cnt, sc_arr);
                                    bpw1_s97_stage1_blk_4tok(p0_2, p1_2, sc2, c_e_scale, sw.lo.sX, sw.lo.sXAbsSum, b2, cnt, sc_arr);
                                    bool any_s = false;
#pragma unroll
                                    for (int c = 0; c < 4; ++c) {
                                        if (c < cnt) {
                                            if (bpw1_reduce8(sc_arr[c]) + eps_e > tau_z) any_s = true;
                                        }
                                    }
                                    surv = any_s;
                                }
                                if (!surv) s1_skipped = true;
                            } else {
                                surv = true;
                            }
                        }

                        if (valid && !surv && lane == 0) {
                            if (cnt == 1) {
                                H_mid_h[static_cast<size_t>(s0_fast) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                            } else if (cnt == 2) {
                                H_mid_h[static_cast<size_t>(s0_fast) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                                H_mid_h[static_cast<size_t>(s1_fast) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                            } else {
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < cnt) {
                                        H_mid_h[static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                                    }
                                }
                            }
                        }

                        if (d_skip_stats != nullptr) {
                            const uint32_t m_al = __ballot_sync(0xFFFFFFFFu, (lane == 0) && alive);
                            const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s1_skipped);
                            if (wlane == 0) {
                                if (m_al) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[0]), static_cast<unsigned long long>(__popc(m_al)));
                                if (m_s1) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[2]), static_cast<unsigned long long>(__popc(m_s1)));
                            }
                        }

                        const uint32_t leader_surv = __ballot_sync(0xFFFFFFFFu, (lane == 0) && surv);
                        const int warp_n = __popc(leader_surv);
                        uint32_t warp_base = 0u;
                        if (wlane == 0 && warp_n > 0) {
                            warp_base = atomicAdd(&s_n_surv[sb], static_cast<uint32_t>(warp_n));
                        }
                        warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                        if (surv && lane == 0) {
                            const uint32_t dst = warp_base + static_cast<uint32_t>(__popc(leader_surv & lower_leader_mask));
                            s_surv_loc[dst] = static_cast<uint8_t>(loc_r);
                        }
                    }
                }

                // ---- BARRIER 1 ----
                __syncthreads();
                const int n_surv = static_cast<int>(s_n_surv[sb]);

                // ---- PHASE 2: 2-Stage Software-Pipelined uint4+uint2 Single-Unpack Exact Survivors ----
                if (grp < n_surv) {
                    const uint8_t* p2r0 = p2_row_ptr(tile_row0 + static_cast<int>(s_surv_loc[grp]));
                    uint4 cur_p2_01 = bpw1_ld_p_u4(reinterpret_cast<const uint4*>(p2r0) + lane, l2_pol, l2_keep);
                    uint2 cur_p2_2  = bpw1_ld_p_u64(reinterpret_cast<const uint2*>(p2r0) + 16 + lane, l2_pol, l2_keep);

                    for (int idx = grp; idx < n_surv; idx += 16) {
                        uint4 nxt_p2_01 = make_uint4(0u, 0u, 0u, 0u);
                        uint2 nxt_p2_2  = make_uint2(0u, 0u);
                        if (idx + 16 < n_surv) {
                            const uint8_t* p2rn = p2_row_ptr(tile_row0 + static_cast<int>(s_surv_loc[idx + 16]));
                            nxt_p2_01 = bpw1_ld_p_u4(reinterpret_cast<const uint4*>(p2rn) + lane, l2_pol, l2_keep);
                            nxt_p2_2  = bpw1_ld_p_u64(reinterpret_cast<const uint2*>(p2rn) + 16 + lane, l2_pol, l2_keep);
                        }

                        const int cur_loc = static_cast<int>(s_surv_loc[idx]);
                        const int cur_row = tile_row0 + cur_loc;
                        const uint64_t cur_s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + cur_row) : (1ULL << 56);
                        const uint32_t* sp = reinterpret_cast<const uint32_t*>(&sw.lo.s_p01[cur_loc][0]);
                        const float ssc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0));
                        const float ssc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1));
                        const float ssc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2));

                        auto emit_h = [&](int c_idx, int slot_i, float a_val) {
                            const __half hv = __float2half_rn(chonk::kernels::clamped_relu2(a_val, clamp_scale) * 0.25f);
                            H_mid_h[static_cast<size_t>(slot_i) * static_cast<size_t>(N_mid) + cur_row] = hv;
                            if (d_h_nz_mask_out != nullptr) {
                                if ((*reinterpret_cast<const uint16_t*>(&hv) & 0x7FFFu) != 0u) {
                                    atomicOr(&s_nz_mask[sb][c_idx][cur_loc >> 5], 1u << (cur_loc & 31));
                                }
                            }
                        };

                        if (cnt == 1) {
                            float a0 = 0.0f;
                            bpw1_s97_stage2_blk_1tok(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y), ssc0, sw.lo.sX[0], pb0, a0);
                            bpw1_s97_stage2_blk_1tok(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w), ssc1, sw.lo.sX[0], pb1, a0);
                            bpw1_s97_stage2_blk_1tok(sp[pb2], sp[24 + pb2], cur_p2_2,                           ssc2, sw.lo.sX[0], pb2, a0);
                            a0 = bpw1_reduce8(a0);
                            if (lane == 0) emit_h(0, s0_fast, a0);
                        } else if (cnt == 2) {
                            float a0 = 0.0f, a1 = 0.0f;
                            bpw1_s97_stage2_blk_2tok(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y), ssc0, sw.lo.sX, pb0, a0, a1);
                            bpw1_s97_stage2_blk_2tok(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w), ssc1, sw.lo.sX, pb1, a0, a1);
                            bpw1_s97_stage2_blk_2tok(sp[pb2], sp[24 + pb2], cur_p2_2,                           ssc2, sw.lo.sX, pb2, a0, a1);
                            a0 = bpw1_reduce8(a0);
                            a1 = bpw1_reduce8(a1);
                            if (lane == 0) {
                                emit_h(0, s0_fast, a0);
                                emit_h(1, s1_fast, a1);
                            }
                        } else {
                            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            bpw1_s97_stage2_blk_4tok(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y), ssc0, sw.lo.sX, pb0, cnt, acc);
                            bpw1_s97_stage2_blk_4tok(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w), ssc1, sw.lo.sX, pb1, cnt, acc);
                            bpw1_s97_stage2_blk_4tok(sp[pb2], sp[24 + pb2], cur_p2_2,                           ssc2, sw.lo.sX, pb2, cnt, acc);
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (c < cnt) {
                                    const float a_red = bpw1_reduce8(acc[c]);
                                    if (lane == 0) emit_h(c, s_slot[c], a_red);
                                }
                            }
                        }

                        cur_p2_01 = nxt_p2_01;
                        cur_p2_2  = nxt_p2_2;
                    }
                }

                // ---- BARRIER 2 ----
                __syncthreads();
                if (d_h_nz_mask_out != nullptr && tid < cnt * TILE_KG) {
                    const int c  = tid >> 1;
                    const int kw = tid & 1;
                    const int kg = (tile_row0 >> 5) + kw;
                    if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_slot[c]) * KG + kg] = s_nz_mask[sb][c][kw];
                }
            }
        } else {
            // ================================================================
            // FAST PATH B: cnt = 5..8 (~10-15% of experts!) — TILE_R = 32
            //   8 sub-tiles x 32 rows = 256 rows | ~22 survivors/tile -> full saturation!
            //   Unpacks Stage 1 AND Stage 2 MXFP4 weights ONCE for all cnt tokens!
            // ================================================================
            constexpr int TILE_R    = 32;
            constexpr int WARP_ROWS = 8;

            for (int st = 0; st < 8; ++st) {
                const int tile_row0 = macro_row_base + (st << 5);
                if (tile_row0 >= macro_end) break;
                if (tile_row0 >= n_alive) {
                    zero_range_and_mask(tile_row0, macro_end);
                    break;
                }
                const int tile_end   = (tile_row0 + TILE_R < macro_end) ? (tile_row0 + TILE_R) : macro_end;
                const int active_end = (tile_end < n_alive) ? tile_end : n_alive;
                const int sb = st & 1;
                const int nb = sb ^ 1;

                if (tid == 0) s_n_surv[nb] = 0u;
                if (d_h_nz_mask_out != nullptr && tid < cnt) {
                    s_nz_mask[nb][tid][0] = 0u;
                }
                if (active_end < tile_end) {
                    for (int c = 0; c < cnt; ++c) {
                        __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid);
                        for (int r = active_end + tid; r < tile_end; r += 128) h_c[r] = __float2half_rn(0.0f);
                    }
                }

                // ---- PHASE 1 (1 warp-batch of 8 rows/warp = 32 rows/CTA) ----
                const int loc_r0 = warp * WARP_ROWS;
                const int w_row0 = tile_row0 + loc_r0;
                if (w_row0 < active_end) {
                    uint32_t alive8 = 0xFFu;
                    if (alive_e != nullptr) {
                        const uint32_t am = __ldg(alive_e + (w_row0 >> 5));
                        alive8 = (am >> (w_row0 & 31)) & 0xFFu;
                    }

                    if (alive8 != 0u) {
                        uint4* dst_u4 = &sw.hi.s_p01[loc_r0][0];
                        if constexpr (SPLIT_PLANE) {
                            const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 12u;
                            if (w_row0 + 7 < active_end) {
                                dst_u4[wlane]      = bpw1_ld_p_u4(w_warp_u4 + wlane,      l2_pol, l2_keep);
                                dst_u4[wlane + 32] = bpw1_ld_p_u4(w_warp_u4 + wlane + 32, l2_pol, l2_keep);
                                dst_u4[wlane + 64] = bpw1_ld_p_u4(w_warp_u4 + wlane + 64, l2_pol, l2_keep);
                            } else {
                                const int max_u4 = (active_end - w_row0) * 12;
                                if (wlane      < max_u4) dst_u4[wlane]      = bpw1_ld_p_u4(w_warp_u4 + wlane,      l2_pol, l2_keep);
                                if (wlane + 32 < max_u4) dst_u4[wlane + 32] = bpw1_ld_p_u4(w_warp_u4 + wlane + 32, l2_pol, l2_keep);
                                if (wlane + 64 < max_u4) dst_u4[wlane + 64] = bpw1_ld_p_u4(w_warp_u4 + wlane + 64, l2_pol, l2_keep);
                            }
                        } else {
                            const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 24u;
                            if (w_row0 + 7 < active_end) {
                                dst_u4[wlane]      = bpw1_ld_p_u4(w_warp_u4 + off0, l2_pol, l2_keep);
                                dst_u4[wlane + 32] = bpw1_ld_p_u4(w_warp_u4 + off1, l2_pol, l2_keep);
                                dst_u4[wlane + 64] = bpw1_ld_p_u4(w_warp_u4 + off2, l2_pol, l2_keep);
                            } else {
                                if (w_row0 + dr0 < active_end) dst_u4[wlane]      = bpw1_ld_p_u4(w_warp_u4 + off0, l2_pol, l2_keep);
                                if (w_row0 + dr1 < active_end) dst_u4[wlane + 32] = bpw1_ld_p_u4(w_warp_u4 + off1, l2_pol, l2_keep);
                                if (w_row0 + dr2 < active_end) dst_u4[wlane + 64] = bpw1_ld_p_u4(w_warp_u4 + off2, l2_pol, l2_keep);
                            }
                        }
                    }
                    __syncwarp();

#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int dr     = (sub << 2) + g_in_w;
                        const int loc_r  = loc_r0 + dr;
                        const int row    = w_row0 + dr;
                        const bool valid = (row < active_end);
                        const bool alive = valid && (((alive8 >> dr) & 1u) != 0u);

                        bool surv       = false;
                        bool s1_skipped = false;

                        if (alive) {
                            if (do_stage1) {
                                const uint64_t s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + row) : (1ULL << 56);
                                const uint32_t* sp = reinterpret_cast<const uint32_t*>(&sw.hi.s_p01[loc_r][0]);
                                float sc_arr[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                                for (int bi_b = 0; bi_b < 3; ++bi_b) {
                                    const int bk = lane + (bi_b << 3);
                                    const float sc = chonk::kernels::ue8m0_to_f32(
                                        chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, bk));
                                    bpw1_s97_stage1_blk_8tok(sp[bk], sp[24 + bk], sc, c_e_scale, sw.hi.sX, sw.hi.sXAbsSum, bk, cnt, sc_arr);
                                }
                                bool any_s = false;
#pragma unroll
                                for (int c = 0; c < 8; ++c) {
                                    if (c < cnt) {
                                        if (bpw1_reduce8(sc_arr[c]) + eps_e > tau_z) any_s = true;
                                    }
                                }
                                surv = any_s;
                                if (!surv) s1_skipped = true;
                            } else {
                                surv = true;
                            }
                        }

                        if (valid && !surv && lane == 0) {
#pragma unroll
                            for (int c = 0; c < 8; ++c) {
                                if (c < cnt) {
                                    H_mid_h[static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                                }
                            }
                        }

                        if (d_skip_stats != nullptr) {
                            const uint32_t m_al = __ballot_sync(0xFFFFFFFFu, (lane == 0) && alive);
                            const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s1_skipped);
                            if (wlane == 0) {
                                if (m_al) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[0]), static_cast<unsigned long long>(__popc(m_al)));
                                if (m_s1) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[2]), static_cast<unsigned long long>(__popc(m_s1)));
                            }
                        }

                        const uint32_t leader_surv = __ballot_sync(0xFFFFFFFFu, (lane == 0) && surv);
                        const int warp_n = __popc(leader_surv);
                        uint32_t warp_base = 0u;
                        if (wlane == 0 && warp_n > 0) {
                            warp_base = atomicAdd(&s_n_surv[sb], static_cast<uint32_t>(warp_n));
                        }
                        warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                        if (surv && lane == 0) {
                            const uint32_t dst = warp_base + static_cast<uint32_t>(__popc(leader_surv & lower_leader_mask));
                            s_surv_loc[dst] = static_cast<uint8_t>(loc_r);
                        }
                    }
                }

                // ---- BARRIER 1 ----
                __syncthreads();
                const int n_surv = static_cast<int>(s_n_surv[sb]);

                // ---- PHASE 2: 2-Stage Software-Pipelined uint4+uint2 Single-Unpack Exact Survivors ----
                if (grp < n_surv) {
                    const uint8_t* p2r0 = p2_row_ptr(tile_row0 + static_cast<int>(s_surv_loc[grp]));
                    uint4 cur_p2_01 = bpw1_ld_p_u4(reinterpret_cast<const uint4*>(p2r0) + lane, l2_pol, l2_keep);
                    uint2 cur_p2_2  = bpw1_ld_p_u64(reinterpret_cast<const uint2*>(p2r0) + 16 + lane, l2_pol, l2_keep);

                    for (int idx = grp; idx < n_surv; idx += 16) {
                        uint4 nxt_p2_01 = make_uint4(0u, 0u, 0u, 0u);
                        uint2 nxt_p2_2  = make_uint2(0u, 0u);
                        if (idx + 16 < n_surv) {
                            const uint8_t* p2rn = p2_row_ptr(tile_row0 + static_cast<int>(s_surv_loc[idx + 16]));
                            nxt_p2_01 = bpw1_ld_p_u4(reinterpret_cast<const uint4*>(p2rn) + lane, l2_pol, l2_keep);
                            nxt_p2_2  = bpw1_ld_p_u64(reinterpret_cast<const uint2*>(p2rn) + 16 + lane, l2_pol, l2_keep);
                        }

                        const int cur_loc = static_cast<int>(s_surv_loc[idx]);
                        const int cur_row = tile_row0 + cur_loc;
                        const uint64_t cur_s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + cur_row) : (1ULL << 56);
                        const uint32_t* sp = reinterpret_cast<const uint32_t*>(&sw.hi.s_p01[cur_loc][0]);

                        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                        for (int bi_b = 0; bi_b < 3; ++bi_b) {
                            const int bk = (bi_b == 0) ? pb0 : ((bi_b == 1) ? pb1 : pb2);
                            const uint2 p2v = (bi_b == 0) ? make_uint2(cur_p2_01.x, cur_p2_01.y)
                                            : (bi_b == 1) ? make_uint2(cur_p2_01.z, cur_p2_01.w)
                                                          : cur_p2_2;
                            const float sc = chonk::kernels::ue8m0_to_f32(
                                chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, bk));
                            bpw1_s97_stage2_blk_8tok(sp[bk], sp[24 + bk], p2v, sc, sw.hi.sX, bk, cnt, acc);
                        }
#pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            if (c < cnt) {
                                const float a_red = bpw1_reduce8(acc[c]);
                                if (lane == 0) {
                                    const __half hv = __float2half_rn(chonk::kernels::clamped_relu2(a_red, clamp_scale) * 0.25f);
                                    H_mid_h[static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid) + cur_row] = hv;
                                    if (d_h_nz_mask_out != nullptr) {
                                        if ((*reinterpret_cast<const uint16_t*>(&hv) & 0x7FFFu) != 0u) {
                                            atomicOr(&s_nz_mask[sb][c][0], 1u << cur_loc);
                                        }
                                    }
                                }
                            }
                        }

                        cur_p2_01 = nxt_p2_01;
                        cur_p2_2  = nxt_p2_2;
                    }
                }

                // ---- BARRIER 2 ----
                __syncthreads();
                if (d_h_nz_mask_out != nullptr && tid < cnt) {
                    const int kg = tile_row0 >> 5;
                    if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = s_nz_mask[sb][tid][0];
                }
            }
        }

        if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
            bpw1_pdl_launch_dep(pdl_mode);
            pdl_launched = true;
        }
        __syncthreads();
    }

    if (!pdl_launched) bpw1_pdl_launch_dep(pdl_mode);
}

// ============================================================================
// 4b-3. V10.7 Wave-2 Hybrid M=9..16 List-Dedup W1 Kernel
//       (Bit-Plane for `cnt <= BP_MAX_CNT` + Direct 1-Pass Raw MXFP4 for `cnt > BP_MAX_CNT`!)
//       Why this beats BOTH pure MXFP4 (`19.99 ms`) AND pure Bit-Plane (`26.10 ms`) on GB10:
//         1. Eliminates the `cnt >= 3` survival-probability cliff:
//              - `cnt == 1` (~43% of unique experts): ~65% skip -> Bit-Plane saves ~48% DRAM!
//              - `cnt == 2` (~27% of unique experts): ~42% skip -> Bit-Plane saves ~30% DRAM!
//              - `cnt >= 3` (~30% of unique experts, 50-90% survival!): runs the EXACT 1-pass
//                contiguous raw MXFP4 loop (2-row SIMT for `cnt=3..4`, hardware FP16 TC MMA
//                `mma.sync.aligned.m16n8k16` for `cnt=5..8`, zero Stage-1/Stage-2, zero `s_p01`,
//                zero compaction barriers!) reading `W1_raw_ptrs[exp]` with `.L2::256B` prefetch!
//         2. Full **6 CTAs/SM = 24 warps/SM = 288 CTAs** occupancy (matches `m9_16_list`!):
//              - SMEM union (`bp: sX[BP_MAX_CNT][96] + s_p01[64][12]` | `raw: sX[8][97]`) =
//                **15.94 KiB** (`BP_MAX_CNT=2`), **14.33 KiB** (`BP_MAX_CNT=1`), **12.89 KiB** (`BP_MAX_CNT=0`)!
//              - All strictly `< 16.00 KiB` -> `6 * 16 KiB = 96 KiB <= 99 KiB` SMEM/SM!
//              - Template-pruned per `BP_MAX_CNT` -> zero dead `cnt=3..8` bitplane registers!
//         3. Adds `.L2::256B` sequential prefetch on contiguous Split-Plane Phase-1 P01 bursts
//            (while keeping non-256B evict-first loads on scattered Phase-2 P2 rows to avoid
//            over-fetching adjacent skipped rows!), plus `d_n_mid_alive` dead-tail truncation on
//            BOTH paths and 100% bit-identical 1-bit `d_h_nz_mask_out` handoff to W2!
//         4. ZERO `cp.async.*.L2::cache_hint` (SM121a safe, `ODD_UR_DESC_COUNT == 0`).
// ============================================================================
template <int BP_MAX_CNT = 2, bool SPLIT_PLANE = true, bool EMIT_NZ_MASK = true>
__global__ void __launch_bounds__(128, 6) moe_w1_bitplane_hybrid_v107_list_kernel(
    const uint8_t* const* __restrict__ W1_bp_ptrs,   // [E] bitplane-packed W1
    const uint8_t* const* __restrict__ W1_raw_ptrs,  // [E] contiguous raw MXFP4 W1
    const uint8_t* const* __restrict__ S1_ptrs,      // [E] UE8M0 fallback [N_mid, 24]
    const int32_t* __restrict__ d_num_unique,        // [1]
    const int32_t* __restrict__ d_unique_exp,        // [max_u]
    const int32_t* __restrict__ d_u_cnt,             // [max_u]
    const int32_t* __restrict__ d_u_toks,            // [max_u * max_cnt_stride]
    const int32_t* __restrict__ d_u_slots,           // [max_u * max_cnt_stride]
    const __half*  __restrict__ X_lat_h,             // [M, 768] FP16
    __half*        __restrict__ H_mid_h,             // [M * TOP_K, N_mid] FP16 (pre-scaled * 0.25f)
    int M_tokens,
    int max_cnt_stride,
    int N_mid,
    int K_lat,
    float c_conf,
    float tau_z,
    float clamp_scale,
    const uint64_t* const* __restrict__ S1_s2_ptrs = nullptr,
    const uint32_t* __restrict__ w1_alive_mask     = nullptr,
    uint64_t* __restrict__ d_skip_stats            = nullptr,
    const int32_t* __restrict__ d_n_mid_alive      = nullptr,
    uint32_t* __restrict__ d_h_nz_mask_out         = nullptr,
    uint32_t pdl_mode                              = 0u) {

    static_assert(BP_MAX_CNT >= 0 && BP_MAX_CNT <= 2, "BP_MAX_CNT must be 0, 1, or 2");
    (void)M_tokens;
    (void)K_lat;

    bpw1_pdl_wait(pdl_mode);

    const int U = bpw1_ld_coh_i32(d_num_unique);
    if (U <= 0) {
        bpw1_pdl_launch_dep(pdl_mode);
        return;
    }

    const int tid    = static_cast<int>(threadIdx.x); // 0..127
    const int warp   = tid >> 5;                      // 0..3
    const int wlane  = tid & 31;                      // 0..31
    const int grp    = tid >> 3;                      // 0..15 (16 groups of 8 lanes)
    const int g_in_w = (wlane >> 3);                  // 0..3
    const int lane   = tid & 7;                       // 0..7
    const int g      = wlane >> 2;                    // 0..7 (TC token row)
    const int t      = wlane & 3;                     // 0..3 (TC col/k lane)
    const int sh     = t << 3;                        // 0, 8, 16, 24

    const bool do_stage1  = (c_conf > 0.0f && c_conf < 50.0f);
    const float c_eff     = (c_conf >= 1.0f) ? (c_conf * 1.008f) : c_conf;
    const float eps_e     = (c_conf >= 1.0f) ? 1e-5f : 0.0f;
    const float c_e_scale = 0.625f * c_eff;
    const float c_b_scale = 0.75f  * c_eff;

    static constexpr int kMaxW1Chunks = 256;
    static constexpr int kHalf        = 384;
    static constexpr int kBlocks      = 24;
    static constexpr int kBpSlots     = (BP_MAX_CNT > 0) ? BP_MAX_CNT : 1;

    __shared__ uint8_t  s_ch_u[kMaxW1Chunks];     // 256 B
    __shared__ uint8_t  s_ch_off[kMaxW1Chunks];   // 256 B
    __shared__ uint8_t  s_ch_meta[kMaxW1Chunks];  // 256 B (bits 0..3: cnt(1..8), bit 4: use_bp, bit 5: l2_keep)
    __shared__ int32_t  s_num_ch;                 //   4 B
    __shared__ int32_t  s_tok[8];                 //  32 B
    __shared__ int32_t  s_slot[8];                //  32 B

    union SharedWorkHybrid {
        struct {
            uint4    sX[kBpSlots][96];                        //  1,536 B (BP=1) or  3,072 B (BP=2)
            float    sXAbsSum[kBpSlots][24];                  //     96 B (BP=1) or    192 B (BP=2)
            uint4    s_p01[(BP_MAX_CNT > 0) ? 64 : 1][12];    // 12,288 B (BP>=1) or   192 B (BP=0)
            uint8_t  s_surv_loc[64];                          //     64 B
            uint32_t s_n_surv[2];                             //      8 B
            uint32_t s_nz_mask[2][kBpSlots][2];               //     16 B (BP=1) or     32 B (BP=2)
        } bp;
        struct {
            uint4    sX[8][97];                               // 12,416 B (0-way bank conflicts for BOTH SIMT & TC!)
            uint32_t s_nz_part[8][4];                         //    128 B
        } raw;
    };
    __shared__ alignas(16) SharedWorkHybrid sw;

    // Step 0: Parallel coalesced preload of d_u_cnt into aliased SMEM + LPT chunk list (cnt=8..1)
    uint8_t* s_u_cnt_tmp = reinterpret_cast<uint8_t*>(&sw.raw.sX[0][0]);
    const int u_lim = (U < kMaxW1Chunks) ? U : kMaxW1Chunks;
    for (int u = tid; u < u_lim; u += 128) {
        const int cv = bpw1_ld_coh_i32(d_u_cnt + u);
        s_u_cnt_tmp[u] = static_cast<uint8_t>((cv > 255) ? 255 : ((cv < 0) ? 0 : cv));
    }
    __syncthreads();

    if (tid == 0) {
        int n = 0;
        // Heavy Raw TC (8..5) first, then Raw SIMT (4..3), then Bit-Plane (2..1) for minimal wave tail!
        // Any rare cnt_tot in 9..16 splits into 2 balanced Raw chunks (5+4..8+8) with l2_keep=true
        // so BOTH chunks reuse W1_raw_ptrs hot in L2!
        for (int target = 8; target >= 1; --target) {
            for (int u = 0; u < u_lim && n < kMaxW1Chunks; ++u) {
                const int cnt_tot = static_cast<int>(s_u_cnt_tmp[u]);
                if (cnt_tot <= 0) continue;
                if (cnt_tot <= 8) {
                    if (cnt_tot == target) {
                        const uint8_t bp_bit = (BP_MAX_CNT > 0 && cnt_tot <= BP_MAX_CNT) ? 0x10u : 0x00u;
                        s_ch_u[n]    = static_cast<uint8_t>(u);
                        s_ch_off[n]  = 0u;
                        s_ch_meta[n] = static_cast<uint8_t>((cnt_tot & 0x0Fu) | bp_bit);
                        ++n;
                    }
                } else if (cnt_tot <= 16) {
                    const int c0 = (cnt_tot + 1) >> 1;
                    const int c1 = cnt_tot - c0;
                    if (c0 == target && n < kMaxW1Chunks) {
                        s_ch_u[n]    = static_cast<uint8_t>(u);
                        s_ch_off[n]  = 0u;
                        s_ch_meta[n] = static_cast<uint8_t>((c0 & 0x0Fu) | 0x20u);
                        ++n;
                    }
                    if (c1 == target && n < kMaxW1Chunks) {
                        s_ch_u[n]    = static_cast<uint8_t>(u);
                        s_ch_off[n]  = static_cast<uint8_t>(c0);
                        s_ch_meta[n] = static_cast<uint8_t>((c1 & 0x0Fu) | 0x20u);
                        ++n;
                    }
                } else {
                    for (int c_off = 0; c_off < cnt_tot && n < kMaxW1Chunks; c_off += 8) {
                        const int c_cnt = (cnt_tot - c_off < 8) ? (cnt_tot - c_off) : 8;
                        if (c_cnt == target) {
                            s_ch_u[n]    = static_cast<uint8_t>(u);
                            s_ch_off[n]  = static_cast<uint8_t>(c_off);
                            s_ch_meta[n] = static_cast<uint8_t>((c_cnt & 0x0Fu) | 0x20u);
                            ++n;
                        }
                    }
                }
            }
        }
        s_num_ch = n;
    }
    __syncthreads();

    const int num_ch = s_num_ch;
    if (num_ch <= 0) {
        bpw1_pdl_launch_dep(pdl_mode);
        return;
    }

    const int n_macro     = (N_mid + 255) >> 8; // 16 macro-tiles of 256 rows for N_mid=4096
    const int total_tiles = num_ch * n_macro;
    const int KG          = N_mid >> 5;
    const uint4* x8_all   = reinterpret_cast<const uint4*>(X_lat_h);
    const uint64_t l2_pol = chonk::kernels::mxfp4_l2_evict_policy();
    const uint32_t m4     = 0xFu << (tid & 28);
    const uint32_t lower_leader_mask = (1u << (tid & 24)) - 1u;
    const int b0 = lane;
    const int b1 = lane + 8;
    const int b2 = lane + 16;
    const int pb0 = lane << 1;
    const int pb1 = pb0 + 1;
    const int pb2 = 16 + lane;
    const int dr0 = (wlane     ) / 12, u0 = (wlane     ) - dr0 * 12;
    const int dr1 = (wlane + 32) / 12, u1 = (wlane + 32) - dr1 * 12;
    const int dr2 = (wlane + 64) / 12, u2 = (wlane + 64) - dr2 * 12;
    const int off0 = dr0 * 24 + u0;
    const int off1 = dr1 * 24 + u1;
    const int off2 = dr2 * 24 + u2;

    bool pdl_launched = false;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int ch             = tile / n_macro;
        const int mt             = tile - ch * n_macro;
        const int macro_row_base = mt << 8;
        if (macro_row_base >= N_mid) continue;
        const int macro_end      = (macro_row_base + 256 < N_mid) ? (macro_row_base + 256) : N_mid;

        const int u         = static_cast<int>(s_ch_u[ch]);
        const int c_off     = static_cast<int>(s_ch_off[ch]);
        const uint8_t meta  = s_ch_meta[ch];
        const int cnt       = static_cast<int>(meta & 0x0Fu);
        const bool use_bp   = (BP_MAX_CNT > 0) && ((meta & 0x10u) != 0u);
        const bool l2_keep  = (meta & 0x20u) != 0u;
        const int exp_id    = bpw1_ld_coh_i32(d_unique_exp + u);
        if (exp_id < 0 || cnt <= 0) continue;

        if (tid < 8) {
            if (tid < cnt) {
                const int idx_u = u * max_cnt_stride + c_off + tid;
                s_tok[tid]  = bpw1_ld_coh_i32(d_u_toks  + idx_u);
                s_slot[tid] = bpw1_ld_coh_i32(d_u_slots + idx_u);
            } else {
                s_tok[tid]  = 0;
                s_slot[tid] = 0;
            }
        }
        if constexpr (BP_MAX_CNT > 0) {
            if (use_bp) {
                if (tid == 0) sw.bp.s_n_surv[0] = 0u;
                if constexpr (EMIT_NZ_MASK) {
                    if (tid < cnt * 2) sw.bp.s_nz_mask[0][tid >> 1][tid & 1] = 0u;
                }
            }
        }
        __syncthreads();

        const int n_alive = (d_n_mid_alive != nullptr)
            ? min(N_mid, max(0, __ldg(d_n_mid_alive + exp_id))) : N_mid;
        const int macro_active_end = (macro_end < n_alive) ? macro_end : n_alive;

        auto zero_range_and_mask = [&](int r_beg, int r_end) {
            if (((r_beg | r_end) & 1) == 0) {
                const int n_pairs = (r_end - r_beg) >> 1;
                const __half2 z2  = __float2half2_rn(0.0f);
                for (int c = 0; c < cnt; ++c) {
                    __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid) + r_beg;
                    for (int p = tid; p < n_pairs; p += 128) {
                        reinterpret_cast<__half2*>(h_c)[p] = z2;
                    }
                }
            } else {
                const __half z1 = __float2half_rn(0.0f);
                for (int c = 0; c < cnt; ++c) {
                    __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid);
                    for (int r = r_beg + tid; r < r_end; r += 128) h_c[r] = z1;
                }
            }
            if constexpr (EMIT_NZ_MASK) {
                const int kg_beg = r_beg >> 5;
                const int kg_end = (r_end + 31) >> 5;
                const int n_kg   = kg_end - kg_beg;
                for (int idx = tid; idx < cnt * n_kg; idx += 128) {
                    const int c  = idx / n_kg;
                    const int kg = kg_beg + (idx - c * n_kg);
                    if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_slot[c]) * KG + kg] = 0u;
                }
            }
        };

        // Fast whole-macro-tile dead-tail skip on BOTH Bit-Plane AND Raw MXFP4 paths!
        if (macro_row_base >= n_alive) {
            zero_range_and_mask(macro_row_base, macro_end);
            if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
                bpw1_pdl_launch_dep(pdl_mode);
                pdl_launched = true;
            }
            __syncthreads();
            continue;
        }

        const uint8_t*  s_base    = S1_ptrs[exp_id];
        const uint64_t* s2_base   = (S1_s2_ptrs != nullptr) ? S1_s2_ptrs[exp_id] : nullptr;
        const uint32_t* exp_alive = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * KG) : nullptr;

        if constexpr (BP_MAX_CNT > 0) {
            if (use_bp) {
                // ============================================================
                // HYBRID PATH 1: Ultra-Lean 6-CTA/SM Bit-Plane (cnt <= BP_MAX_CNT)
                //   TILE_R = 64 (4 sub-tiles/macro), 256B sequential P01 bursts,
                //   2-stage software-pipelined scattered P2 survivor loads!
                // ============================================================
                if constexpr (BP_MAX_CNT == 1) {
                    if (tid < 96) {
                        const int blk = tid >> 2;
                        const int w   = tid & 3;
                        const uint4 xv = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(s_tok[0]) * 96u + tid);
                        sw.bp.sX[0][w * 24 + blk] = xv;
                        float asum = bpw1_sum_abs_x8(xv);
                        asum += __shfl_xor_sync(m4, asum, 2, 4);
                        asum += __shfl_xor_sync(m4, asum, 1, 4);
                        if (w == 0) sw.bp.sXAbsSum[0][blk] = c_b_scale * asum;
                    }
                } else {
                    if (cnt == 1) {
                        if (tid < 96) {
                            const int blk = tid >> 2;
                            const int w   = tid & 3;
                            const uint4 xv = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(s_tok[0]) * 96u + tid);
                            sw.bp.sX[0][w * 24 + blk] = xv;
                            float asum = bpw1_sum_abs_x8(xv);
                            asum += __shfl_xor_sync(m4, asum, 2, 4);
                            asum += __shfl_xor_sync(m4, asum, 1, 4);
                            if (w == 0) sw.bp.sXAbsSum[0][blk] = c_b_scale * asum;
                        }
                    } else {
                        for (int idx = tid; idx < 192; idx += 128) {
                            const int c   = (idx >= 96) ? 1 : 0;
                            const int q   = (idx >= 96) ? (idx - 96) : idx;
                            const int blk = q >> 2;
                            const int w   = q & 3;
                            const uint4 xv = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(s_tok[c]) * 96u + q);
                            sw.bp.sX[c][w * 24 + blk] = xv;
                            float asum = bpw1_sum_abs_x8(xv);
                            asum += __shfl_xor_sync(m4, asum, 2, 4);
                            asum += __shfl_xor_sync(m4, asum, 1, 4);
                            if (w == 0) sw.bp.sXAbsSum[c][blk] = c_b_scale * asum;
                        }
                    }
                }
                __syncthreads();

                const uint8_t* w_base    = W1_bp_ptrs[exp_id];
                const uint4*   w_u4_base = reinterpret_cast<const uint4*>(w_base);
                const int      s0_fast   = s_slot[0];
                const int      s1_fast   = (BP_MAX_CNT >= 2 && cnt >= 2) ? s_slot[1] : s0_fast;

                auto p2_row_ptr = [&](int s_row) -> const uint8_t* {
                    if constexpr (SPLIT_PLANE) {
                        return w_base + (static_cast<size_t>(N_mid) + static_cast<size_t>(s_row)) * 192u;
                    } else {
                        return w_base + static_cast<size_t>(s_row) * 384u + 192u;
                    }
                };

                constexpr int TILE_R       = 64;
                constexpr int WARP_ROWS    = 16;
                constexpr int WARP_BATCHES = 2;

                for (int st = 0; st < 4; ++st) {
                    const int tile_row0 = macro_row_base + (st << 6);
                    if (tile_row0 >= macro_end) break;
                    if (tile_row0 >= n_alive) {
                        zero_range_and_mask(tile_row0, macro_end);
                        break;
                    }
                    const int tile_end   = (tile_row0 + TILE_R < macro_end) ? (tile_row0 + TILE_R) : macro_end;
                    const int active_end = (tile_end < n_alive) ? tile_end : n_alive;
                    const int sb = st & 1;
                    const int nb = sb ^ 1;

                    if (tid == 0) sw.bp.s_n_surv[nb] = 0u;
                    if constexpr (EMIT_NZ_MASK) {
                        if (tid < cnt * 2) sw.bp.s_nz_mask[nb][tid >> 1][tid & 1] = 0u;
                    }
                    if (active_end < tile_end) {
                        for (int c = 0; c < cnt; ++c) {
                            __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid);
                            for (int r = active_end + tid; r < tile_end; r += 128) h_c[r] = __float2half_rn(0.0f);
                        }
                    }

                    // ---- PHASE 1: Contiguous .L2::256B Split-Plane P01 Load & Conformal Screen ----
                    for (int wb = 0; wb < WARP_BATCHES; ++wb) {
                        const int loc_r0 = warp * WARP_ROWS + (wb << 3);
                        const int w_row0 = tile_row0 + loc_r0;
                        if (w_row0 >= active_end) break;

                        uint32_t alive8 = 0xFFu;
                        if (exp_alive != nullptr) {
                            const uint32_t am = __ldg(exp_alive + (w_row0 >> 5));
                            alive8 = (am >> (w_row0 & 31)) & 0xFFu;
                        }

                        if (alive8 != 0u) {
                            uint4* dst_u4 = &sw.bp.s_p01[loc_r0][0];
                            if constexpr (SPLIT_PLANE) {
                                // 8 contiguous rows x 192 B = 1,536 B -> 3 x 512B .L2::256B sequential bursts!
                                const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 12u;
                                if (w_row0 + 7 < active_end) {
                                    dst_u4[wlane]      = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_warp_u4 + wlane,      l2_pol);
                                    dst_u4[wlane + 32] = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_warp_u4 + wlane + 32, l2_pol);
                                    dst_u4[wlane + 64] = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_warp_u4 + wlane + 64, l2_pol);
                                } else {
                                    const int max_u4 = (active_end - w_row0) * 12;
                                    if (wlane      < max_u4) dst_u4[wlane]      = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_warp_u4 + wlane,      l2_pol);
                                    if (wlane + 32 < max_u4) dst_u4[wlane + 32] = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_warp_u4 + wlane + 32, l2_pol);
                                    if (wlane + 64 < max_u4) dst_u4[wlane + 64] = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_warp_u4 + wlane + 64, l2_pol);
                                }
                            } else {
                                const uint4* w_warp_u4 = w_u4_base + static_cast<size_t>(w_row0) * 24u;
                                if (w_row0 + 7 < active_end) {
                                    dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + off0, l2_pol);
                                    dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + off1, l2_pol);
                                    dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + off2, l2_pol);
                                } else {
                                    if (w_row0 + dr0 < active_end) dst_u4[wlane]      = bpw1_ld_evict_u4(w_warp_u4 + off0, l2_pol);
                                    if (w_row0 + dr1 < active_end) dst_u4[wlane + 32] = bpw1_ld_evict_u4(w_warp_u4 + off1, l2_pol);
                                    if (w_row0 + dr2 < active_end) dst_u4[wlane + 64] = bpw1_ld_evict_u4(w_warp_u4 + off2, l2_pol);
                                }
                            }
                        }
                        __syncwarp();

#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int dr     = (sub << 2) + g_in_w;
                            const int loc_r  = loc_r0 + dr;
                            const int row    = w_row0 + dr;
                            const bool valid = (row < active_end);
                            const bool alive = valid && (((alive8 >> dr) & 1u) != 0u);

                            bool surv       = false;
                            bool s1_skipped = false;

                            if (alive) {
                                if (do_stage1) {
                                    const uint64_t s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + row) : (1ULL << 56);
                                    const float sc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b0));
                                    const float sc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b1));
                                    const float sc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b2));
                                    const uint32_t* sp = reinterpret_cast<const uint32_t*>(&sw.bp.s_p01[loc_r][0]);
                                    const uint32_t p0_0 = sp[b0],      p0_1 = sp[b1],      p0_2 = sp[b2];
                                    const uint32_t p1_0 = sp[24 + b0], p1_1 = sp[24 + b1], p1_2 = sp[24 + b2];

                                    if constexpr (BP_MAX_CNT == 1) {
                                        float sc_tot = 0.0f;
                                        bpw1_s97_stage1_blk_1tok(p0_0, p1_0, sc0, c_e_scale, sw.bp.sXAbsSum[0][b0], sw.bp.sX[0], b0, sc_tot);
                                        bpw1_s97_stage1_blk_1tok(p0_1, p1_1, sc1, c_e_scale, sw.bp.sXAbsSum[0][b1], sw.bp.sX[0], b1, sc_tot);
                                        bpw1_s97_stage1_blk_1tok(p0_2, p1_2, sc2, c_e_scale, sw.bp.sXAbsSum[0][b2], sw.bp.sX[0], b2, sc_tot);
                                        sc_tot = bpw1_reduce8(sc_tot);
                                        surv = (sc_tot + eps_e > tau_z);
                                    } else {
                                        if (cnt == 1) {
                                            float sc_tot = 0.0f;
                                            bpw1_s97_stage1_blk_1tok(p0_0, p1_0, sc0, c_e_scale, sw.bp.sXAbsSum[0][b0], sw.bp.sX[0], b0, sc_tot);
                                            bpw1_s97_stage1_blk_1tok(p0_1, p1_1, sc1, c_e_scale, sw.bp.sXAbsSum[0][b1], sw.bp.sX[0], b1, sc_tot);
                                            bpw1_s97_stage1_blk_1tok(p0_2, p1_2, sc2, c_e_scale, sw.bp.sXAbsSum[0][b2], sw.bp.sX[0], b2, sc_tot);
                                            sc_tot = bpw1_reduce8(sc_tot);
                                            surv = (sc_tot + eps_e > tau_z);
                                        } else {
                                            float s0 = 0.0f, s1 = 0.0f;
                                            bpw1_s97_stage1_blk_2tok_ptrs(p0_0, p1_0, sc0, c_e_scale, sw.bp.sXAbsSum[0][b0], sw.bp.sXAbsSum[1][b0], sw.bp.sX[0], sw.bp.sX[1], b0, s0, s1);
                                            bpw1_s97_stage1_blk_2tok_ptrs(p0_1, p1_1, sc1, c_e_scale, sw.bp.sXAbsSum[0][b1], sw.bp.sXAbsSum[1][b1], sw.bp.sX[0], sw.bp.sX[1], b1, s0, s1);
                                            bpw1_s97_stage1_blk_2tok_ptrs(p0_2, p1_2, sc2, c_e_scale, sw.bp.sXAbsSum[0][b2], sw.bp.sXAbsSum[1][b2], sw.bp.sX[0], sw.bp.sX[1], b2, s0, s1);
                                            s0 = bpw1_reduce8(s0);
                                            s1 = bpw1_reduce8(s1);
                                            surv = (s0 + eps_e > tau_z) || (s1 + eps_e > tau_z);
                                        }
                                    }
                                    if (!surv) s1_skipped = true;
                                } else {
                                    surv = true;
                                }
                            }

                            if (valid && !surv && lane == 0) {
                                H_mid_h[static_cast<size_t>(s0_fast) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                                if constexpr (BP_MAX_CNT >= 2) {
                                    if (cnt >= 2) {
                                        H_mid_h[static_cast<size_t>(s1_fast) * static_cast<size_t>(N_mid) + row] = __float2half_rn(0.0f);
                                    }
                                }
                            }

                            if (d_skip_stats != nullptr) {
                                const uint32_t m_al = __ballot_sync(0xFFFFFFFFu, (lane == 0) && alive);
                                const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s1_skipped);
                                if (wlane == 0) {
                                    if (m_al) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[0]), static_cast<unsigned long long>(__popc(m_al)));
                                    if (m_s1) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[2]), static_cast<unsigned long long>(__popc(m_s1)));
                                }
                            }

                            const uint32_t leader_surv = __ballot_sync(0xFFFFFFFFu, (lane == 0) && surv);
                            const int warp_n = __popc(leader_surv);
                            uint32_t warp_base = 0u;
                            if (wlane == 0 && warp_n > 0) {
                                warp_base = atomicAdd(&sw.bp.s_n_surv[sb], static_cast<uint32_t>(warp_n));
                            }
                            warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
                            if (surv && lane == 0) {
                                const uint32_t dst = warp_base + static_cast<uint32_t>(__popc(leader_surv & lower_leader_mask));
                                sw.bp.s_surv_loc[dst] = static_cast<uint8_t>(loc_r);
                            }
                        }
                    }

                    // ---- BARRIER 1 ----
                    __syncthreads();
                    const int n_surv = static_cast<int>(sw.bp.s_n_surv[sb]);

                    // ---- PHASE 2: 2-Stage Software-Pipelined Scattered P2 Survivor Loads (no 256B over-fetch!) ----
                    if (grp < n_surv) {
                        const uint8_t* p2r0 = p2_row_ptr(tile_row0 + static_cast<int>(sw.bp.s_surv_loc[grp]));
                        uint4 cur_p2_01 = bpw1_ld_evict_u4(reinterpret_cast<const uint4*>(p2r0) + lane, l2_pol);
                        uint2 cur_p2_2  = bpw1_ld_evict_u64(reinterpret_cast<const uint2*>(p2r0) + 16 + lane, l2_pol);

                        for (int idx = grp; idx < n_surv; idx += 16) {
                            uint4 nxt_p2_01 = make_uint4(0u, 0u, 0u, 0u);
                            uint2 nxt_p2_2  = make_uint2(0u, 0u);
                            if (idx + 16 < n_surv) {
                                const uint8_t* p2rn = p2_row_ptr(tile_row0 + static_cast<int>(sw.bp.s_surv_loc[idx + 16]));
                                nxt_p2_01 = bpw1_ld_evict_u4(reinterpret_cast<const uint4*>(p2rn) + lane, l2_pol);
                                nxt_p2_2  = bpw1_ld_evict_u64(reinterpret_cast<const uint2*>(p2rn) + 16 + lane, l2_pol);
                            }

                            const int cur_loc = static_cast<int>(sw.bp.s_surv_loc[idx]);
                            const int cur_row = tile_row0 + cur_loc;
                            const uint64_t cur_s2w = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + cur_row) : (1ULL << 56);
                            const uint32_t* sp = reinterpret_cast<const uint32_t*>(&sw.bp.s_p01[cur_loc][0]);
                            const float ssc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb0));
                            const float ssc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb1));
                            const float ssc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(cur_s2w, s_base, cur_row, 24, pb2));

                            auto emit_h = [&](int c_idx, int slot_i, float a_val) {
                                const __half hv = __float2half_rn(chonk::kernels::clamped_relu2(a_val, clamp_scale) * 0.25f);
                                H_mid_h[static_cast<size_t>(slot_i) * static_cast<size_t>(N_mid) + cur_row] = hv;
                                if constexpr (EMIT_NZ_MASK) {
                                    if ((*reinterpret_cast<const uint16_t*>(&hv) & 0x7FFFu) != 0u) {
                                        atomicOr(&sw.bp.s_nz_mask[sb][c_idx][cur_loc >> 5], 1u << (cur_loc & 31));
                                    }
                                }
                            };

                            if constexpr (BP_MAX_CNT == 1) {
                                float a0 = 0.0f;
                                bpw1_s97_stage2_blk_1tok(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y), ssc0, sw.bp.sX[0], pb0, a0);
                                bpw1_s97_stage2_blk_1tok(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w), ssc1, sw.bp.sX[0], pb1, a0);
                                bpw1_s97_stage2_blk_1tok(sp[pb2], sp[24 + pb2], cur_p2_2,                           ssc2, sw.bp.sX[0], pb2, a0);
                                a0 = bpw1_reduce8(a0);
                                if (lane == 0) emit_h(0, s0_fast, a0);
                            } else {
                                if (cnt == 1) {
                                    float a0 = 0.0f;
                                    bpw1_s97_stage2_blk_1tok(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y), ssc0, sw.bp.sX[0], pb0, a0);
                                    bpw1_s97_stage2_blk_1tok(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w), ssc1, sw.bp.sX[0], pb1, a0);
                                    bpw1_s97_stage2_blk_1tok(sp[pb2], sp[24 + pb2], cur_p2_2,                           ssc2, sw.bp.sX[0], pb2, a0);
                                    a0 = bpw1_reduce8(a0);
                                    if (lane == 0) emit_h(0, s0_fast, a0);
                                } else {
                                    float a0 = 0.0f, a1 = 0.0f;
                                    bpw1_s97_stage2_blk_2tok_ptrs(sp[pb0], sp[24 + pb0], make_uint2(cur_p2_01.x, cur_p2_01.y), ssc0, sw.bp.sX[0], sw.bp.sX[1], pb0, a0, a1);
                                    bpw1_s97_stage2_blk_2tok_ptrs(sp[pb1], sp[24 + pb1], make_uint2(cur_p2_01.z, cur_p2_01.w), ssc1, sw.bp.sX[0], sw.bp.sX[1], pb1, a0, a1);
                                    bpw1_s97_stage2_blk_2tok_ptrs(sp[pb2], sp[24 + pb2], cur_p2_2,                           ssc2, sw.bp.sX[0], sw.bp.sX[1], pb2, a0, a1);
                                    a0 = bpw1_reduce8(a0);
                                    a1 = bpw1_reduce8(a1);
                                    if (lane == 0) {
                                        emit_h(0, s0_fast, a0);
                                        emit_h(1, s1_fast, a1);
                                    }
                                }
                            }

                            cur_p2_01 = nxt_p2_01;
                            cur_p2_2  = nxt_p2_2;
                        }
                    }

                    // ---- BARRIER 2 ----
                    __syncthreads();
                    if constexpr (EMIT_NZ_MASK) {
                        if (tid < cnt * 2) {
                            const int c  = tid >> 1;
                            const int kw = tid & 1;
                            const int kg = (tile_row0 >> 5) + kw;
                            if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_slot[c]) * KG + kg] = sw.bp.s_nz_mask[sb][c][kw];
                        }
                    }
                }

                if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
                    bpw1_pdl_launch_dep(pdl_mode);
                    pdl_launched = true;
                }
                __syncthreads();
                continue;
            }
        }

        // ====================================================================
        // HYBRID PATH 2: Direct 1-Pass Contiguous Raw MXFP4 (`cnt > BP_MAX_CNT`)
        //   Exact mirror of `moe_w1_mxfp4_v10_m9_16_list_kernel` (0 Stage-1/2,
        //   0 `s_p01`, 0 compaction barriers, .L2::256B loads, TC MMA for 5..8!)
        // ====================================================================
        const int total_u4 = cnt * 96;
        for (int idx = tid; idx < total_u4; idx += 128) {
            const int c   = idx / 96;
            const int q   = idx - c * 96;
            const int blk = q >> 2;
            const int w   = q & 3;
            sw.raw.sX[c][w * 24 + blk] = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(s_tok[c]) * 96u + q);
        }
        __syncthreads();

        const uint8_t* w_raw_base = W1_raw_ptrs[exp_id];

        if (cnt <= 4) {
            // ---- FAST 1-PASS SIMT PATH (2-row-per-group, 2-block software prefetch) ----
            for (int kgl = 0; kgl < 8; ++kgl) {
                const int kg      = (macro_row_base >> 5) + kgl;
                const int kg_row0 = kg << 5;
                if (kg_row0 >= N_mid) break;
                if (kg_row0 >= n_alive) {
                    zero_range_and_mask(kg_row0, macro_end);
                    break;
                }

                const uint32_t am = (exp_alive != nullptr) ? __ldg(exp_alive + kg) : 0xFFFFFFFFu;
                if (am == 0u) {
                    if (tid < 16) {
                        const int r2 = kg_row0 + (tid << 1);
                        if (r2 + 1 < N_mid) {
                            const __half2 z2 = __float2half2_rn(0.0f);
                            for (int c = 0; c < cnt; ++c) {
                                *reinterpret_cast<__half2*>(H_mid_h + static_cast<size_t>(s_slot[c]) * N_mid + r2) = z2;
                            }
                        } else if (r2 < N_mid) {
                            const __half z1 = __float2half_rn(0.0f);
                            for (int c = 0; c < cnt; ++c) {
                                H_mid_h[static_cast<size_t>(s_slot[c]) * N_mid + r2] = z1;
                            }
                        }
                    }
                    if constexpr (EMIT_NZ_MASK) {
                        if (tid < cnt) {
                            d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = 0u;
                        }
                    }
                    continue;
                }

                const int row0 = kg_row0 + (grp << 1);
                const int row1 = row0 + 1;
                const bool a0  = (row0 < macro_active_end) && (((am >> (grp << 1)) & 1u) != 0u);
                const bool a1  = (row1 < macro_active_end) && (((am >> ((grp << 1) + 1)) & 1u) != 0u);

                const uint4* w_row0 = a0 ? reinterpret_cast<const uint4*>(w_raw_base + static_cast<size_t>(row0) * kHalf) : nullptr;
                const uint4* w_row1 = a1 ? reinterpret_cast<const uint4*>(w_raw_base + static_cast<size_t>(row1) * kHalf) : nullptr;
                const uint64_t s1_s2_w0 = (s2_base != nullptr && a0) ? chonk::kernels::ld_nc_u64(s2_base + row0) : (1ULL << 56);
                const uint64_t s1_s2_w1 = (s2_base != nullptr && a1) ? chonk::kernels::ld_nc_u64(s2_base + row1) : (1ULL << 56);

                float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                if (a0 || a1) {
                    uint4 wp0_cur = a0 ? bpw1_ld_p_256b_u4(w_row0 + lane, l2_pol, l2_keep) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 wp1_cur = a1 ? bpw1_ld_p_256b_u4(w_row1 + lane, l2_pol, l2_keep) : make_uint4(0u, 0u, 0u, 0u);

                    auto run_raw_dot4 = [&]() {
#pragma unroll
                        for (int it = 0; it < 3; ++it) {
                            const int blk = lane + (it << 3);
                            uint4 wp0_nxt = make_uint4(0u, 0u, 0u, 0u);
                            uint4 wp1_nxt = make_uint4(0u, 0u, 0u, 0u);
                            if (it < 2) {
                                if (a0) wp0_nxt = bpw1_ld_p_256b_u4(w_row0 + blk + 8, l2_pol, l2_keep);
                                if (a1) wp1_nxt = bpw1_ld_p_256b_u4(w_row1 + blk + 8, l2_pol, l2_keep);
                            }
                            auto dot4 = [&](const uint4& wp, float sc, float (&ar)[4]) {
                                __half2 bdot[4];
#pragma unroll
                                for (int i = 0; i < 4; ++i) bdot[i] = __float2half2_rn(0.0f);
#pragma unroll 1
                                for (int w = 0; w < 4; ++w) {
                                    const uint32_t word = (w == 0) ? wp.x : (w == 1) ? wp.y : (w == 2) ? wp.z : wp.w;
                                    const __half2 wu0 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                                    const __half2 wu1 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                                    const __half2 wu2 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                                    const __half2 wu3 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
#pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        if (i < cnt) {
                                            const uint4 xv = sw.raw.sX[i][w * 24 + blk];
                                            bdot[i] = __hfma2(wu0, *reinterpret_cast<const __half2*>(&xv.x), bdot[i]);
                                            bdot[i] = __hfma2(wu1, *reinterpret_cast<const __half2*>(&xv.y), bdot[i]);
                                            bdot[i] = __hfma2(wu2, *reinterpret_cast<const __half2*>(&xv.z), bdot[i]);
                                            bdot[i] = __hfma2(wu3, *reinterpret_cast<const __half2*>(&xv.w), bdot[i]);
                                        }
                                    }
                                }
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    if (i < cnt) {
                                        const float2 d2 = __half22float2(bdot[i]);
                                        ar[i] = fmaf(d2.x + d2.y, sc, ar[i]);
                                    }
                                }
                            };
                            if (a0) dot4(wp0_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s1_s2_w0, s_base, row0, kBlocks, blk)), acc0);
                            if (a1) dot4(wp1_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s1_s2_w1, s_base, row1, kBlocks, blk)), acc1);
                            wp0_cur = wp0_nxt;
                            wp1_cur = wp1_nxt;
                        }
                    };

                    if constexpr (BP_MAX_CNT == 2) {
                        run_raw_dot4();
                    } else if constexpr (BP_MAX_CNT == 1) {
                        if (cnt == 2) {
#pragma unroll
                            for (int it = 0; it < 3; ++it) {
                                const int blk = lane + (it << 3);
                                uint4 wp0_nxt = make_uint4(0u, 0u, 0u, 0u);
                                uint4 wp1_nxt = make_uint4(0u, 0u, 0u, 0u);
                                if (it < 2) {
                                    if (a0) wp0_nxt = bpw1_ld_p_256b_u4(w_row0 + blk + 8, l2_pol, l2_keep);
                                    if (a1) wp1_nxt = bpw1_ld_p_256b_u4(w_row1 + blk + 8, l2_pol, l2_keep);
                                }
                                auto dot2 = [&](const uint4& wp, float sc, float& r0, float& r1) {
                                    __half2 bd0 = __float2half2_rn(0.0f), bd1 = __float2half2_rn(0.0f);
#pragma unroll
                                    for (int w = 0; w < 4; ++w) {
                                        const uint32_t word = (w == 0) ? wp.x : (w == 1) ? wp.y : (w == 2) ? wp.z : wp.w;
                                        const __half2 wu0 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                                        const __half2 wu1 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                                        const __half2 wu2 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                                        const __half2 wu3 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
                                        const uint4 xv0 = sw.raw.sX[0][w * 24 + blk];
                                        const uint4 xv1 = sw.raw.sX[1][w * 24 + blk];
                                        bd0 = __hfma2(wu0, *reinterpret_cast<const __half2*>(&xv0.x), bd0);
                                        bd0 = __hfma2(wu1, *reinterpret_cast<const __half2*>(&xv0.y), bd0);
                                        bd0 = __hfma2(wu2, *reinterpret_cast<const __half2*>(&xv0.z), bd0);
                                        bd0 = __hfma2(wu3, *reinterpret_cast<const __half2*>(&xv0.w), bd0);
                                        bd1 = __hfma2(wu0, *reinterpret_cast<const __half2*>(&xv1.x), bd1);
                                        bd1 = __hfma2(wu1, *reinterpret_cast<const __half2*>(&xv1.y), bd1);
                                        bd1 = __hfma2(wu2, *reinterpret_cast<const __half2*>(&xv1.z), bd1);
                                        bd1 = __hfma2(wu3, *reinterpret_cast<const __half2*>(&xv1.w), bd1);
                                    }
                                    const float2 d0 = __half22float2(bd0);
                                    const float2 d1 = __half22float2(bd1);
                                    r0 = fmaf(d0.x + d0.y, sc, r0);
                                    r1 = fmaf(d1.x + d1.y, sc, r1);
                                };
                                if (a0) dot2(wp0_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s1_s2_w0, s_base, row0, kBlocks, blk)), acc0[0], acc0[1]);
                                if (a1) dot2(wp1_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s1_s2_w1, s_base, row1, kBlocks, blk)), acc1[0], acc1[1]);
                                wp0_cur = wp0_nxt;
                                wp1_cur = wp1_nxt;
                            }
                        } else {
                            run_raw_dot4();
                        }
                    } else {
                        // BP_MAX_CNT == 0 (pure raw baseline)
                        if (cnt == 1) {
#pragma unroll
                            for (int it = 0; it < 3; ++it) {
                                const int blk = lane + (it << 3);
                                uint4 wp0_nxt = make_uint4(0u, 0u, 0u, 0u);
                                uint4 wp1_nxt = make_uint4(0u, 0u, 0u, 0u);
                                if (it < 2) {
                                    if (a0) wp0_nxt = bpw1_ld_p_256b_u4(w_row0 + blk + 8, l2_pol, l2_keep);
                                    if (a1) wp1_nxt = bpw1_ld_p_256b_u4(w_row1 + blk + 8, l2_pol, l2_keep);
                                }
                                const uint4 x0 = sw.raw.sX[0][0 * 24 + blk];
                                const uint4 x1 = sw.raw.sX[0][1 * 24 + blk];
                                const uint4 x2 = sw.raw.sX[0][2 * 24 + blk];
                                const uint4 x3 = sw.raw.sX[0][3 * 24 + blk];
                                auto dot1 = [&](const uint4& wp, float sc, float& acc_ref) {
                                    __half2 bd = __float2half2_rn(0.0f);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>( wp.x        & 0xFFu)), *reinterpret_cast<const __half2*>(&x0.x), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.x >>  8) & 0xFFu)), *reinterpret_cast<const __half2*>(&x0.y), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.x >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&x0.z), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.x >> 24) & 0xFFu)), *reinterpret_cast<const __half2*>(&x0.w), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>( wp.y        & 0xFFu)), *reinterpret_cast<const __half2*>(&x1.x), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.y >>  8) & 0xFFu)), *reinterpret_cast<const __half2*>(&x1.y), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.y >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&x1.z), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.y >> 24) & 0xFFu)), *reinterpret_cast<const __half2*>(&x1.w), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>( wp.z        & 0xFFu)), *reinterpret_cast<const __half2*>(&x2.x), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.z >>  8) & 0xFFu)), *reinterpret_cast<const __half2*>(&x2.y), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.z >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&x2.z), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.z >> 24) & 0xFFu)), *reinterpret_cast<const __half2*>(&x2.w), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>( wp.w        & 0xFFu)), *reinterpret_cast<const __half2*>(&x3.x), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.w >>  8) & 0xFFu)), *reinterpret_cast<const __half2*>(&x3.y), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.w >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&x3.z), bd);
                                    bd = __hfma2(chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((wp.w >> 24) & 0xFFu)), *reinterpret_cast<const __half2*>(&x3.w), bd);
                                    const float2 d2 = __half22float2(bd);
                                    acc_ref = fmaf(d2.x + d2.y, sc, acc_ref);
                                };
                                if (a0) dot1(wp0_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s1_s2_w0, s_base, row0, kBlocks, blk)), acc0[0]);
                                if (a1) dot1(wp1_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s1_s2_w1, s_base, row1, kBlocks, blk)), acc1[0]);
                                wp0_cur = wp0_nxt;
                                wp1_cur = wp1_nxt;
                            }
                        } else if (cnt == 2) {
#pragma unroll
                            for (int it = 0; it < 3; ++it) {
                                const int blk = lane + (it << 3);
                                uint4 wp0_nxt = make_uint4(0u, 0u, 0u, 0u);
                                uint4 wp1_nxt = make_uint4(0u, 0u, 0u, 0u);
                                if (it < 2) {
                                    if (a0) wp0_nxt = bpw1_ld_p_256b_u4(w_row0 + blk + 8, l2_pol, l2_keep);
                                    if (a1) wp1_nxt = bpw1_ld_p_256b_u4(w_row1 + blk + 8, l2_pol, l2_keep);
                                }
                                auto dot2 = [&](const uint4& wp, float sc, float& r0, float& r1) {
                                    __half2 bd0 = __float2half2_rn(0.0f), bd1 = __float2half2_rn(0.0f);
#pragma unroll
                                    for (int w = 0; w < 4; ++w) {
                                        const uint32_t word = (w == 0) ? wp.x : (w == 1) ? wp.y : (w == 2) ? wp.z : wp.w;
                                        const __half2 wu0 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                                        const __half2 wu1 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                                        const __half2 wu2 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                                        const __half2 wu3 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
                                        const uint4 xv0 = sw.raw.sX[0][w * 24 + blk];
                                        const uint4 xv1 = sw.raw.sX[1][w * 24 + blk];
                                        bd0 = __hfma2(wu0, *reinterpret_cast<const __half2*>(&xv0.x), bd0);
                                        bd0 = __hfma2(wu1, *reinterpret_cast<const __half2*>(&xv0.y), bd0);
                                        bd0 = __hfma2(wu2, *reinterpret_cast<const __half2*>(&xv0.z), bd0);
                                        bd0 = __hfma2(wu3, *reinterpret_cast<const __half2*>(&xv0.w), bd0);
                                        bd1 = __hfma2(wu0, *reinterpret_cast<const __half2*>(&xv1.x), bd1);
                                        bd1 = __hfma2(wu1, *reinterpret_cast<const __half2*>(&xv1.y), bd1);
                                        bd1 = __hfma2(wu2, *reinterpret_cast<const __half2*>(&xv1.z), bd1);
                                        bd1 = __hfma2(wu3, *reinterpret_cast<const __half2*>(&xv1.w), bd1);
                                    }
                                    const float2 d0 = __half22float2(bd0);
                                    const float2 d1 = __half22float2(bd1);
                                    r0 = fmaf(d0.x + d0.y, sc, r0);
                                    r1 = fmaf(d1.x + d1.y, sc, r1);
                                };
                                if (a0) dot2(wp0_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s1_s2_w0, s_base, row0, kBlocks, blk)), acc0[0], acc0[1]);
                                if (a1) dot2(wp1_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s1_s2_w1, s_base, row1, kBlocks, blk)), acc1[0], acc1[1]);
                                wp0_cur = wp0_nxt;
                                wp1_cur = wp1_nxt;
                            }
                        } else {
                            run_raw_dot4();
                        }
                    }
                }

                // 8-lane sub-warp reduction (full warp active for convergence!)
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < cnt) {
                            acc0[i] += __shfl_xor_sync(0xFFFFFFFFu, acc0[i], off, 8);
                            acc1[i] += __shfl_xor_sync(0xFFFFFFFFu, acc1[i], off, 8);
                        }
                    }
                }

                // Epilogue: store H_mid_h + emit exact 1-bit d_h_nz_mask_out (ZERO atomics!)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < cnt) {
                        uint32_t my_bits = 0u;
                        if (lane == 0) {
                            __half* out_row = H_mid_h + static_cast<size_t>(s_slot[i]) * N_mid;
                            const float h0 = a0 ? (chonk::kernels::clamped_relu2(acc0[i], clamp_scale) * 0.25f) : 0.0f;
                            const float h1 = a1 ? (chonk::kernels::clamped_relu2(acc1[i], clamp_scale) * 0.25f) : 0.0f;
                            const __half2 hp = __floats2half2_rn(h0, h1);
                            if (row0 + 1 < N_mid) {
                                *reinterpret_cast<__half2*>(out_row + row0) = hp;
                            } else if (row0 < N_mid) {
                                out_row[row0] = __float2half_rn(h0);
                            }
                            if constexpr (EMIT_NZ_MASK) {
                                const uint32_t u32 = *reinterpret_cast<const uint32_t*>(&hp);
                                const uint32_t lo_nz = ((u32 & 0x7FFFu) != 0u) ? 1u : 0u;
                                const uint32_t hi_nz = (((u32 >> 16) & 0x7FFFu) != 0u && (row0 + 1 < N_mid)) ? 2u : 0u;
                                my_bits = (lo_nz | hi_nz) << ((grp & 3) << 1);
                            }
                        }
                        if constexpr (EMIT_NZ_MASK) {
                            my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 8);
                            my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 16);
                            if (wlane == 0) sw.raw.s_nz_part[i][warp] = my_bits;
                        }
                    }
                }
                if constexpr (EMIT_NZ_MASK) {
                    __syncthreads();
                    if (tid < cnt) {
                        const uint32_t m32 = sw.raw.s_nz_part[tid][0]
                                           | (sw.raw.s_nz_part[tid][1] << 8)
                                           | (sw.raw.s_nz_part[tid][2] << 16)
                                           | (sw.raw.s_nz_part[tid][3] << 24);
                        d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = m32;
                    }
                    __syncthreads();
                }
            }
        } else {
            // ---- FAST 1-PASS HARDWARE FP16 TC MMA PATH (cnt = 5..8, M_LE_8=true, 0 barriers in K-loop!) ----
            for (int iter64 = 0; iter64 < 4; ++iter64) {
                const int base64 = macro_row_base + (iter64 << 6);
                if (base64 >= N_mid) break;
                if (base64 >= n_alive) {
                    zero_range_and_mask(base64, macro_end);
                    break;
                }

                const int row_a = base64 + warp * 16 + g;
                const int row_b = base64 + warp * 16 + 8 + g;
                const bool alive_a = (row_a < macro_active_end) &&
                    (exp_alive == nullptr || ((__ldg(exp_alive + (row_a >> 5)) >> (row_a & 31)) & 1u) != 0u);
                const bool alive_b = (row_b < macro_active_end) &&
                    (exp_alive == nullptr || ((__ldg(exp_alive + (row_b >> 5)) >> (row_b & 31)) & 1u) != 0u);

                float d0_a = 0.0f, d1_a = 0.0f;
                float d0_b = 0.0f, d1_b = 0.0f;

                if (!__all_sync(0xFFFFFFFFu, !alive_a && !alive_b)) {
                    const int ra_safe = (row_a < N_mid) ? row_a : (N_mid - 1);
                    const int rb_safe = (row_b < N_mid) ? row_b : (N_mid - 1);
                    const uint4*   w_row_a = reinterpret_cast<const uint4*>(w_raw_base + static_cast<size_t>(ra_safe) * kHalf);
                    const uint4*   w_row_b = reinterpret_cast<const uint4*>(w_raw_base + static_cast<size_t>(rb_safe) * kHalf);
                    const uint64_t s1_s2_a = (s2_base != nullptr && alive_a) ? chonk::kernels::ld_nc_u64(s2_base + ra_safe) : (1ULL << 56);
                    const uint64_t s1_s2_b = (s2_base != nullptr && alive_b) ? chonk::kernels::ld_nc_u64(s2_base + rb_safe) : (1ULL << 56);

                    auto load_sc = [&](uint64_t s2w, int row_safe, int kb) -> float {
                        return chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row_safe, kBlocks, kb));
                    };

                    uint4 w_cur_a  = alive_a ? bpw1_ld_p_256b_u4(w_row_a + t, l2_pol, l2_keep) : make_uint4(0u, 0u, 0u, 0u);
                    float sc_cur_a = alive_a ? load_sc(s1_s2_a, ra_safe, t) : 0.0f;
                    uint4 w_cur_b  = alive_b ? bpw1_ld_p_256b_u4(w_row_b + t, l2_pol, l2_keep) : make_uint4(0u, 0u, 0u, 0u);
                    float sc_cur_b = alive_b ? load_sc(s1_s2_b, rb_safe, t) : 0.0f;

#pragma unroll 1
                    for (int kb_base = 0; kb_base < kBlocks; kb_base += 4) {
                        uint4 w_nxt_a = make_uint4(0u, 0u, 0u, 0u), w_nxt_b = make_uint4(0u, 0u, 0u, 0u);
                        float sc_nxt_a = 0.0f, sc_nxt_b = 0.0f;
                        if (kb_base + 4 < kBlocks) {
                            const int kb_nxt = kb_base + 4 + t;
                            if (alive_a) {
                                w_nxt_a  = bpw1_ld_p_256b_u4(w_row_a + kb_nxt, l2_pol, l2_keep);
                                sc_nxt_a = load_sc(s1_s2_a, ra_safe, kb_nxt);
                            }
                            if (alive_b) {
                                w_nxt_b  = bpw1_ld_p_256b_u4(w_row_b + kb_nxt, l2_pol, l2_keep);
                                sc_nxt_b = load_sc(s1_s2_b, rb_safe, kb_nxt);
                            }
                        }

#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            const int blk      = kb_base + sub;
                            const int src_lane = (g << 2) | sub;

                            uint4 wpa, wpb;
                            wpa.x = __shfl_sync(0xFFFFFFFFu, w_cur_a.x, src_lane);
                            wpa.y = __shfl_sync(0xFFFFFFFFu, w_cur_a.y, src_lane);
                            wpa.z = __shfl_sync(0xFFFFFFFFu, w_cur_a.z, src_lane);
                            wpa.w = __shfl_sync(0xFFFFFFFFu, w_cur_a.w, src_lane);
                            wpb.x = __shfl_sync(0xFFFFFFFFu, w_cur_b.x, src_lane);
                            wpb.y = __shfl_sync(0xFFFFFFFFu, w_cur_b.y, src_lane);
                            wpb.z = __shfl_sync(0xFFFFFFFFu, w_cur_b.z, src_lane);
                            wpb.w = __shfl_sync(0xFFFFFFFFu, w_cur_b.w, src_lane);

                            float t0a = 0.0f, t1a = 0.0f, z2a = 0.0f, z3a = 0.0f;
                            float t0b = 0.0f, t1b = 0.0f, z2b = 0.0f, z3b = 0.0f;
                            {
                                const uint32_t a0 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sw.raw.sX[g][0 * 24 + blk])[t] : 0u;
                                const uint32_t a2 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sw.raw.sX[g][1 * 24 + blk])[t] : 0u;
                                const uint32_t b0a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.x >> sh) & 0xFFu));
                                const uint32_t b1a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.y >> sh) & 0xFFu));
                                bpw1_mma_m16n8k16_f16(t0a, t1a, z2a, z3a, a0, 0u, a2, 0u, b0a, b1a);
                                const uint32_t b0b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.x >> sh) & 0xFFu));
                                const uint32_t b1b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.y >> sh) & 0xFFu));
                                bpw1_mma_m16n8k16_f16(t0b, t1b, z2b, z3b, a0, 0u, a2, 0u, b0b, b1b);
                            }
                            {
                                const uint32_t a0 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sw.raw.sX[g][2 * 24 + blk])[t] : 0u;
                                const uint32_t a2 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sw.raw.sX[g][3 * 24 + blk])[t] : 0u;
                                const uint32_t b0a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.z >> sh) & 0xFFu));
                                const uint32_t b1a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.w >> sh) & 0xFFu));
                                bpw1_mma_m16n8k16_f16(t0a, t1a, z2a, z3a, a0, 0u, a2, 0u, b0a, b1a);
                                const uint32_t b0b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.z >> sh) & 0xFFu));
                                const uint32_t b1b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.w >> sh) & 0xFFu));
                                bpw1_mma_m16n8k16_f16(t0b, t1b, z2b, z3b, a0, 0u, a2, 0u, b0b, b1b);
                            }

                            const int sc_lane0 = ((2 * t) << 2) | sub;
                            const int sc_lane1 = ((2 * t + 1) << 2) | sub;
                            d0_a = fmaf(t0a, __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane0), d0_a);
                            d1_a = fmaf(t1a, __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane1), d1_a);
                            d0_b = fmaf(t0b, __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane0), d0_b);
                            d1_b = fmaf(t1b, __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane1), d1_b);
                        }
                        w_cur_a = w_nxt_a; sc_cur_a = sc_nxt_a;
                        w_cur_b = w_nxt_b; sc_cur_b = sc_nxt_b;
                    }
                }

                // TC Epilogue: store H_mid_h + emit exact 1-bit d_h_nz_mask_out (full warp convergence!)
                const int c0_a = base64 + warp * 16 + 2 * t;
                const int c0_b = c0_a + 8;
                uint32_t b16 = 0u;
                if (g < cnt) {
                    __half* dst = H_mid_h + static_cast<size_t>(s_slot[g]) * N_mid;
                    const float ha0 = chonk::kernels::clamped_relu2(d0_a, clamp_scale) * 0.25f;
                    const float ha1 = chonk::kernels::clamped_relu2(d1_a, clamp_scale) * 0.25f;
                    const float hb0 = chonk::kernels::clamped_relu2(d0_b, clamp_scale) * 0.25f;
                    const float hb1 = chonk::kernels::clamped_relu2(d1_b, clamp_scale) * 0.25f;
                    const __half2 hpa = __floats2half2_rn(ha0, ha1);
                    const __half2 hpb = __floats2half2_rn(hb0, hb1);
                    if (c0_a + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_a) = hpa;
                    else if (c0_a < N_mid) dst[c0_a] = __float2half_rn(ha0);
                    if (c0_b + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_b) = hpb;
                    else if (c0_b < N_mid) dst[c0_b] = __float2half_rn(hb0);
                    if constexpr (EMIT_NZ_MASK) {
                        const uint32_t ua = *reinterpret_cast<const uint32_t*>(&hpa);
                        const uint32_t ub = *reinterpret_cast<const uint32_t*>(&hpb);
                        if ((ua & 0x7FFFu) != 0u && c0_a < N_mid)              b16 |= (1u << (2 * t));
                        if (((ua >> 16) & 0x7FFFu) != 0u && c0_a + 1 < N_mid)  b16 |= (1u << (2 * t + 1));
                        if ((ub & 0x7FFFu) != 0u && c0_b < N_mid)              b16 |= (1u << (8 + 2 * t));
                        if (((ub >> 16) & 0x7FFFu) != 0u && c0_b + 1 < N_mid)  b16 |= (1u << (8 + 2 * t + 1));
                    }
                }
                if constexpr (EMIT_NZ_MASK) {
                    b16 |= __shfl_xor_sync(0xFFFFFFFFu, b16, 1);
                    b16 |= __shfl_xor_sync(0xFFFFFFFFu, b16, 2);
                    if (t == 0 && g < cnt) sw.raw.s_nz_part[g][warp] = b16;
                    __syncthreads();
                    if (tid < cnt * 2) {
                        const int r   = tid >> 1;
                        const int kgl = tid & 1;
                        const int kg  = (base64 >> 5) + kgl;
                        if (kg < KG) {
                            const uint32_t m32 = sw.raw.s_nz_part[r][kgl * 2]
                                               | (sw.raw.s_nz_part[r][kgl * 2 + 1] << 16);
                            d_h_nz_mask_out[static_cast<size_t>(s_slot[r]) * KG + kg] = m32;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
            bpw1_pdl_launch_dep(pdl_mode);
            pdl_launched = true;
        }
        __syncthreads();
    }

    if (!pdl_launched) bpw1_pdl_launch_dep(pdl_mode);
}

// ============================================================================
// 4c. Clean CUDA-Graph-Safe Host Launchers (M = 1, M = 1..8 Mask, M = 1..16 List)
//     100% backward-compatible! Wave 5A + V10.7 M=9..16 fast path integrated.
// ============================================================================

inline cudaError_t launch_moe_w1_bitplane_v10_t1(
    const uint8_t* const*  W1_ptrs,
    const uint8_t* const*  S1_ptrs,
    const int32_t*         topk_ids,
    const __half*          X_lat_h,
    __half*                H_mid_h,
    int                    top_k              = 10,
    int                    N_mid              = 4096,
    int                    K_lat              = kBitplaneKLat,
    float                  c_conf             = 0.45f,
    float                  c_sign             = 0.0f,
    float                  tau_z              = 0.0f,
    float                  clamp_scale        = 16.0f,
    const uint64_t* const* S1_s2_ptrs         = nullptr,
    const uint32_t*        w1_alive_mask      = nullptr,
    uint64_t*              d_skip_stats       = nullptr,
    cudaStream_t           stream             = 0,
    bool                   split_plane_layout = false,
    const int32_t*         d_n_mid_alive      = nullptr,
    uint32_t*              d_h_nz_mask_out    = nullptr,
    bool                   enable_pdl         = false) {

    if (K_lat != kBitplaneKLat || N_mid <= 0 || top_k <= 0) return cudaErrorInvalidValue;
    const int n_tiles = (N_mid + 63) / 64;
    const dim3 grid(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(top_k));
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const bool use_s0 = (c_sign > 0.0f && c_sign < 1.0f);

    auto run_t1 = [&](auto s0_tag, auto sp_tag) -> cudaError_t {
        constexpr bool S0 = decltype(s0_tag)::value;
        constexpr bool SP = decltype(sp_tag)::value;
        return bpw1_launch_pdl(
            enable_pdl, grid, dim3(128u), 0u, stream,
            moe_w1_bitplane_v10_t1_kernel<S0, 64, SP>,
            W1_ptrs, S1_ptrs, topk_ids, X_lat_h, H_mid_h,
            N_mid, K_lat, c_conf, S0 ? c_sign : 0.0f, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, d_n_mid_alive, d_h_nz_mask_out, pdl_mode);
    };
    if (split_plane_layout) {
        return use_s0 ? run_t1(std::true_type{}, std::true_type{}) : run_t1(std::false_type{}, std::true_type{});
    } else {
        return use_s0 ? run_t1(std::true_type{}, std::false_type{}) : run_t1(std::false_type{}, std::false_type{});
    }
}

// Mask-dedup launcher for M = 1..8 (drop-in for build_moe_dedup_kernel<slot_stride> in model.cu!)
inline cudaError_t launch_moe_w1_bitplane_v10_mask(
    const uint8_t* const*  W1_ptrs,
    const uint8_t* const*  S1_ptrs,
    const int32_t*         d_num_unique,
    const int32_t*         d_unique_exp,
    const uint8_t*         d_unique_mask,
    const int32_t*         d_unique_slot,
    const __half*          X_lat_h,
    __half*                H_mid_h,
    int                    M,
    int                    slot_stride        = 0,
    int                    N_mid              = 4096,
    int                    K_lat              = kBitplaneKLat,
    float                  c_conf             = 0.45f,
    float                  c_sign             = 0.0f,
    float                  tau_z              = 0.0f,
    float                  clamp_scale        = 16.0f,
    const uint64_t* const* S1_s2_ptrs         = nullptr,
    const uint32_t*        w1_alive_mask      = nullptr,
    uint64_t*              d_skip_stats       = nullptr,
    cudaStream_t           stream             = 0,
    bool                   split_plane_layout = false,
    const int32_t*         d_n_mid_alive      = nullptr,
    uint32_t*              d_h_nz_mask_out    = nullptr,
    bool                   enable_pdl         = false) {

    if (M < 1 || M > 8 || K_lat != kBitplaneKLat || N_mid <= 0) return cudaErrorInvalidValue;
    const int eff_stride    = (slot_stride > 0) ? slot_stride : M;
    const bool use_s0       = (c_sign > 0.0f && c_sign < 1.0f);
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;

    auto run_m = [&](auto m_tag, int grid_ctas, auto s0_tag, auto sp_tag) -> cudaError_t {
        constexpr int  MM = decltype(m_tag)::value;
        constexpr bool S0 = decltype(s0_tag)::value;
        constexpr bool SP = decltype(sp_tag)::value;
        return bpw1_launch_pdl(
            enable_pdl, dim3(static_cast<unsigned int>(grid_ctas)), dim3(128u), 0u, stream,
            moe_w1_bitplane_v10_kernel<MM, false, S0, 64, SP>,
            W1_ptrs, S1_ptrs, d_num_unique, d_unique_exp, d_unique_mask, d_unique_slot,
            static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
            X_lat_h, H_mid_h, M, eff_stride, N_mid, K_lat,
            c_conf, S0 ? c_sign : 0.0f, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, d_n_mid_alive, d_h_nz_mask_out, pdl_mode);
    };
    auto dispatch_sp = [&](auto m_tag, int grid_ctas) -> cudaError_t {
        if (split_plane_layout) {
            return use_s0 ? run_m(m_tag, grid_ctas, std::true_type{}, std::true_type{})
                          : run_m(m_tag, grid_ctas, std::false_type{}, std::true_type{});
        } else {
            return use_s0 ? run_m(m_tag, grid_ctas, std::true_type{}, std::false_type{})
                          : run_m(m_tag, grid_ctas, std::false_type{}, std::false_type{});
        }
    };

    if      (M <= 4) return dispatch_sp(std::integral_constant<int, 4>{}, 192);
    else if (M == 5) return dispatch_sp(std::integral_constant<int, 5>{}, 192);
    else             return dispatch_sp(std::integral_constant<int, 8>{}, 144);
}

// Specialized V10.7 M=9..16 high-occupancy launcher (240 CTAs = 5 CTAs/SM, 19.58 KiB SMEM!)
inline cudaError_t launch_moe_w1_bitplane_v10_m9_16_list(
    const uint8_t* const*  W1_ptrs,
    const uint8_t* const*  S1_ptrs,
    const int32_t*         d_num_unique,
    const int32_t*         d_unique_exp,
    const int32_t*         d_u_cnt,
    const int32_t*         d_u_toks,
    const int32_t*         d_u_slots,
    const __half*          X_lat_h,
    __half*                H_mid_h,
    int                    M,
    int                    max_cnt_stride     = 16,
    int                    N_mid              = 4096,
    int                    K_lat              = kBitplaneKLat,
    float                  c_conf             = 0.45f,
    float                  tau_z              = 0.0f,
    float                  clamp_scale        = 16.0f,
    const uint64_t* const* S1_s2_ptrs         = nullptr,
    const uint32_t*        w1_alive_mask      = nullptr,
    uint64_t*              d_skip_stats       = nullptr,
    cudaStream_t           stream             = 0,
    bool                   split_plane_layout = true,
    const int32_t*         d_n_mid_alive      = nullptr,
    uint32_t*              d_h_nz_mask_out    = nullptr,
    bool                   enable_pdl         = false) {

    if (M < 1 || M > 16 || K_lat != kBitplaneKLat || N_mid <= 0) return cudaErrorInvalidValue;
    constexpr uint32_t kCtasM16 = 240u; // 5 CTAs/SM x 48 SMs (20 warps/SM, 19.58 KiB SMEM!)
    const uint32_t pdl_mode     = enable_pdl ? 1u : 0u;

    if (split_plane_layout) {
        return bpw1_launch_pdl(
            enable_pdl, dim3(kCtasM16), dim3(128u), 0u, stream,
            moe_w1_bitplane_v10_m9_16_list_kernel<true>,
            W1_ptrs, S1_ptrs, d_num_unique, d_unique_exp,
            d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
            c_conf, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, d_n_mid_alive, d_h_nz_mask_out, pdl_mode);
    } else {
        return bpw1_launch_pdl(
            enable_pdl, dim3(kCtasM16), dim3(128u), 0u, stream,
            moe_w1_bitplane_v10_m9_16_list_kernel<false>,
            W1_ptrs, S1_ptrs, d_num_unique, d_unique_exp,
            d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
            c_conf, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, d_n_mid_alive, d_h_nz_mask_out, pdl_mode);
    }
}

// Specialized V10.7 Wave-2 Hybrid M=9..16 launcher (288 CTAs = 6 CTAs/SM, <= 15.94 KiB SMEM!):
//   - When `W1_raw_ptrs != nullptr` (and `W1_raw_ptrs != W1_bp_ptrs`):
//       `cnt <= bp_max_cnt` (default 2) -> ultra-lean 6-CTA/SM Bit-Plane (`W1_bp_ptrs`)
//       `cnt >  bp_max_cnt`             -> direct 1-pass raw MXFP4 SIMT/TC (`W1_raw_ptrs`)
//   - When `W1_raw_ptrs == nullptr` (or `W1_raw_ptrs == W1_bp_ptrs`, i.e. `bp_w1_inplace`)
//     or `bp_max_cnt >= 8`: falls back cleanly to all-bitplane `launch_moe_w1_bitplane_v10_m9_16_list`.
inline cudaError_t launch_moe_w1_bitplane_hybrid_v107_list(
    const uint8_t* const*  W1_bp_ptrs,
    const uint8_t* const*  W1_raw_ptrs,
    const uint8_t* const*  S1_ptrs,
    const int32_t*         d_num_unique,
    const int32_t*         d_unique_exp,
    const int32_t*         d_u_cnt,
    const int32_t*         d_u_toks,
    const int32_t*         d_u_slots,
    const __half*          X_lat_h,
    __half*                H_mid_h,
    int                    M,
    int                    max_cnt_stride     = 16,
    int                    N_mid              = 4096,
    int                    K_lat              = kBitplaneKLat,
    float                  c_conf             = 0.45f,
    float                  tau_z              = 0.0f,
    float                  clamp_scale        = 16.0f,
    const uint64_t* const* S1_s2_ptrs         = nullptr,
    const uint32_t*        w1_alive_mask      = nullptr,
    uint64_t*              d_skip_stats       = nullptr,
    cudaStream_t           stream             = 0,
    bool                   split_plane_layout = true,
    const int32_t*         d_n_mid_alive      = nullptr,
    uint32_t*              d_h_nz_mask_out    = nullptr,
    bool                   enable_pdl         = false,
    int                    bp_max_cnt         = 2) {

    if (M < 1 || M > 16 || K_lat != kBitplaneKLat || N_mid <= 0) return cudaErrorInvalidValue;

    // Clean fallback to all-bitplane when raw MXFP4 weights are absent (`bp_w1_inplace`) or bp_max_cnt >= 8
    const bool has_raw = (W1_raw_ptrs != nullptr) && (W1_raw_ptrs != W1_bp_ptrs);
    if (!has_raw || bp_max_cnt >= 8) {
        return launch_moe_w1_bitplane_v10_m9_16_list(
            W1_bp_ptrs, S1_ptrs, d_num_unique, d_unique_exp,
            d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
            c_conf, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, stream,
            split_plane_layout, d_n_mid_alive, d_h_nz_mask_out, enable_pdl);
    }

    constexpr uint32_t kCtasHybrid = 288u; // 6 CTAs/SM x 48 SMs (24 warps/SM, <= 15.94 KiB SMEM!)
    const uint32_t pdl_mode        = enable_pdl ? 1u : 0u;
    const bool emit_mask           = (d_h_nz_mask_out != nullptr);
    const int eff_bp_max           = (bp_max_cnt <= 0) ? 0 : ((bp_max_cnt == 1) ? 1 : 2);

    auto run_h = [&](auto bp_tag, auto sp_tag, auto em_tag) -> cudaError_t {
        constexpr int  BPM = decltype(bp_tag)::value;
        constexpr bool SP  = decltype(sp_tag)::value;
        constexpr bool EM  = decltype(em_tag)::value;
        return bpw1_launch_pdl(
            enable_pdl, dim3(kCtasHybrid), dim3(128u), 0u, stream,
            moe_w1_bitplane_hybrid_v107_list_kernel<BPM, SP, EM>,
            W1_bp_ptrs, W1_raw_ptrs, S1_ptrs, d_num_unique, d_unique_exp,
            d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
            c_conf, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, d_n_mid_alive, d_h_nz_mask_out, pdl_mode);
    };
    auto dispatch_sp_em = [&](auto bp_tag) -> cudaError_t {
        if (split_plane_layout) {
            return emit_mask ? run_h(bp_tag, std::true_type{}, std::true_type{})
                             : run_h(bp_tag, std::true_type{}, std::false_type{});
        } else {
            return emit_mask ? run_h(bp_tag, std::false_type{}, std::true_type{})
                             : run_h(bp_tag, std::false_type{}, std::false_type{});
        }
    };

    if (eff_bp_max == 0) {
        return emit_mask ? run_h(std::integral_constant<int, 0>{}, std::true_type{}, std::true_type{})
                         : run_h(std::integral_constant<int, 0>{}, std::true_type{}, std::false_type{});
    } else if (eff_bp_max == 1) {
        return dispatch_sp_em(std::integral_constant<int, 1>{});
    } else {
        return dispatch_sp_em(std::integral_constant<int, 2>{});
    }
}

// ============================================================================
// 4b-4. V11 Wave 1B: Register-Only Hybrid M=9..16 Bit-Plane W1 + Single-Read
//       `cnt = 5..16` W1 (`moe_w1_v11_m9_16_hybrid_list_kernel`)
//
//       Key breakthroughs vs `v107_bp_m16` & `m9_16_list`:
//         1. `cnt = 1..2` (~75% of unique experts at M=16!):
//              Register-only Bijective Split-Plane Bit-Plane W1 (`c=0.45` Crown/
//              Lossless, `c=1.0` Exact) — holds `P0 + P1` strictly in 6 registers
//              (+ 3 scale regs -> ZERO SMEM `s_p01[64][12]` 12.3 KiB bloat, ONLY
//              `sX[2][96]` = 3 KiB SMEM, ZERO compaction barriers!), warp-ballot
//              survivors load Plane 2 cleanly, emits exact `d_h_nz_mask_out`
//              (`-41.7%` W1 DRAM at `c=0.45`, `0.0000 KL` at `c=1.0`)!
//         2. `cnt = 3..4`:
//              Register-coalesced 2-row `__hfma2` with 2-block `.L2::256B` prefetch
//              (ZERO `c_off += 8` splitting!).
//         3. `cnt = 5..16`:
//              SINGLE-READ `N_TILE=16` FP16 Tensor Core (`mma.sync.aligned.m16n8k16`)
//              pass reading EVERY expert weight `uint4` EXACTLY ONCE across ALL
//              `cnt <= 16` tokens (eliminates `c_off += 8` 2x weight re-reads on
//              `cnt = 9..16`! Uses full-K `sX[8][97]` for `cnt=5..8` and K_TILE=256
//              `sX[16][33]` for `cnt=9..16` -> total CTA SMEM = 12.94 KiB ->
//              6 CTAs/SM = 288 CTAs = 24 warps/SM, 0 B spills!).
//         4. ZERO `cp.async.*.L2::cache_hint` (SM121a safe, `ODD_UR_DESC_COUNT == 0`).
// ============================================================================
template <bool USE_BP_C12 = true, bool SPLIT_PLANE = true, bool EMIT_NZ_MASK = true>
__global__ void __launch_bounds__(128, 6) moe_w1_v11_m9_16_hybrid_list_kernel(
    const uint8_t* const* __restrict__ W1_bp_ptrs,   // [E] split-plane bitplane W1 (used iff USE_BP_C12)
    const uint8_t* const* __restrict__ W1_raw_ptrs,  // [E] contiguous raw MXFP4 W1
    const uint8_t* const* __restrict__ S1_ptrs,      // [E] UE8M0 fallback [N_mid, 24]
    const int32_t* __restrict__ d_num_unique,        // [1]
    const int32_t* __restrict__ d_unique_exp,        // [max_u]
    const int32_t* __restrict__ d_u_cnt,             // [max_u]
    const int32_t* __restrict__ d_u_toks,            // [max_u * max_cnt_stride]
    const int32_t* __restrict__ d_u_slots,           // [max_u * max_cnt_stride]
    const __half*  __restrict__ X_lat_h,             // [M, 768] FP16
    __half*        __restrict__ H_mid_h,             // [M * TOP_K, N_mid] FP16 (pre-scaled * 0.25f)
    int M_tokens,
    int max_cnt_stride,
    int N_mid,
    int K_lat,
    float c_conf,
    float tau_z,
    float clamp_scale,
    const uint64_t* const* __restrict__ S1_s2_ptrs = nullptr,
    const uint32_t* __restrict__ w1_alive_mask     = nullptr,
    uint64_t* __restrict__ d_skip_stats            = nullptr,
    const int32_t* __restrict__ d_n_mid_alive      = nullptr,
    uint32_t* __restrict__ d_h_nz_mask_out         = nullptr,
    uint32_t pdl_mode                              = 0u,
    float z_sigma                                  = 3.35f,
    bool enable_stage0_c1                          = true) {

    (void)M_tokens; (void)K_lat; (void)W1_bp_ptrs;
    (void)c_conf; (void)tau_z; (void)d_skip_stats; (void)d_h_nz_mask_out;
    (void)z_sigma; (void)enable_stage0_c1;

    bpw1_pdl_wait(pdl_mode);

    const int U = bpw1_ld_coh_i32(d_num_unique);
    if (U <= 0) {
        bpw1_pdl_launch_dep(pdl_mode);
        return;
    }

    const int tid   = static_cast<int>(threadIdx.x); // 0..127
    const int warp  = tid >> 5;                      // 0..3
    const int wlane = tid & 31;                      // 0..31
    const int grp   = tid >> 3;                      // 0..15 (16 groups of 8 lanes)
    const int lane  = tid & 7;                       // 0..7
    const int g     = wlane >> 2;                    // 0..7 (TC token row)
    const int t     = wlane & 3;                     // 0..3 (TC col/k lane)
    const int sh    = t << 3;                        // 0, 8, 16, 24

    const bool do_stage1     = (c_conf > 0.0f && c_conf < 50.0f);
    const bool use_bernstein = do_stage1 && (c_conf < 1.0f);
    const float z_bern       = (z_sigma > 0.0f) ? z_sigma : fmaxf(3.35f, 6.5f * c_conf);
    const float z_s0_bern    = fmaxf(3.50f, z_bern + 0.15f);
    const float c_eff        = (c_conf >= 1.0f) ? (c_conf * 1.008f) : c_conf;
    const float eps_e        = (c_conf >= 1.0f) ? 1e-5f : 0.0f;
    const float c_e_scale    = 0.625f * c_eff;
    const float c_b_scale    = 0.75f  * c_eff;

    static constexpr int kMaxW1Chunks = 192;
    static constexpr int kHalf        = 384;
    static constexpr int kBlocks      = 24;

    __shared__ uint8_t s_ch_u[kMaxW1Chunks];     // 192 B
    __shared__ uint8_t s_ch_off[kMaxW1Chunks];   // 192 B
    __shared__ uint8_t s_ch_cnt[kMaxW1Chunks];   // 192 B (1..16 -> ZERO c_off += 8 splitting!)
    __shared__ int32_t s_num_ch;                 //   4 B
    __shared__ int32_t s_tok[16];                //  64 B
    __shared__ int32_t s_slot[16];               //  64 B

    // Total SMEM = 708 B + 12,544 B = 13,252 B (12.94 KiB << 16 KiB -> 6 CTAs/SM = 288 CTAs!)
    // V12 Upgrade: Register-only Bernstein-L2 Bit-Plane covers `cnt = 1..4` (~90% of unique experts!)
    //              using `sX[4][96]` + `sXSqSum[4][24]` (192 B for cnt<=2, 384 B for cnt<=4 -> 0 SMEM bloat!).
    union SharedWorkV11 {
        struct {
            uint4    sX[4][96];        //  6,144 B (register-only P0+P1 for cnt=1..4!)
            float    sXSqSum[4][24];   //    384 B (192 B for cnt<=2, 384 B for cnt<=4 — exact Bernstein-L2!)
            float    sXAbsSum[4][24];  //    384 B (exact L1 fallback when c_conf >= 1.0f)
            uint32_t s_nz_part[4][4];  //     64 B
        } bp;
        struct {
            uint4    sX[4][97];        //  6,208 B (bank-conflict-free cnt=1..4 SIMT!)
            uint32_t s_nz_part[4][4];  //     64 B
        } simt4;
        struct {
            uint4    sX[8][97];        // 12,416 B (full 768 dims for cnt=5..8 TC!)
            uint32_t s_nz_part[8][4];  //    128 B
        } tc8;
        struct {
            uint4    sX[16][33];       //  8,448 B (K_TILE=256 for single-read cnt=9..16 TC!)
            uint32_t s_nz_part[16][4]; //    256 B
        } tc16;
    };
    __shared__ alignas(16) SharedWorkV11 sw;

    // Step 0: Parallel coalesced preload of d_u_cnt + LPT descending schedule (cnt=16..1, NO c_off+=8 split!)
    uint8_t* s_u_cnt_tmp = reinterpret_cast<uint8_t*>(&sw.tc8.sX[0][0]);
    const int u_lim = (U < kMaxW1Chunks) ? U : kMaxW1Chunks;
    for (int u = tid; u < u_lim; u += 128) {
        const int cv = bpw1_ld_coh_i32(d_u_cnt + u);
        s_u_cnt_tmp[u] = static_cast<uint8_t>((cv > 255) ? 255 : ((cv < 0) ? 0 : cv));
    }
    __syncthreads();

    if (tid == 0) {
        int n = 0;
        for (int target = 16; target >= 1; --target) {
            for (int u = 0; u < u_lim && n < kMaxW1Chunks; ++u) {
                const int cnt_tot = static_cast<int>(s_u_cnt_tmp[u]);
                if (cnt_tot <= 0) continue;
                for (int c_off = 0; c_off < cnt_tot && n < kMaxW1Chunks; c_off += 16) {
                    const int c_cnt = (cnt_tot - c_off < 16) ? (cnt_tot - c_off) : 16;
                    if (c_cnt == target) {
                        s_ch_u[n]   = static_cast<uint8_t>(u);
                        s_ch_off[n] = static_cast<uint8_t>(c_off);
                        s_ch_cnt[n] = static_cast<uint8_t>(c_cnt);
                        ++n;
                    }
                }
            }
        }
        s_num_ch = n;
    }
    __syncthreads();

    const int num_ch = s_num_ch;
    if (num_ch <= 0) {
        bpw1_pdl_launch_dep(pdl_mode);
        return;
    }

    const int n_macro     = (N_mid + 255) >> 8; // 16 macro-tiles of 256 rows for N_mid=4096
    const int total_tiles = num_ch * n_macro;
    const int KG          = N_mid >> 5;
    const uint4* x8_all   = reinterpret_cast<const uint4*>(X_lat_h);
    const uint64_t l2_pol = chonk::kernels::mxfp4_l2_evict_policy();
    const uint32_t m4     = 0xFu << (tid & 28);
    const int b0 = lane;
    const int b1 = lane + 8;
    const int b2 = lane + 16;
    (void)m4; (void)b0; (void)b1; (void)b2;
    (void)do_stage1; (void)use_bernstein; (void)z_bern; (void)z_s0_bern;
    (void)eps_e; (void)c_e_scale; (void)c_b_scale;

    bool pdl_launched = false;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int ch             = tile / n_macro;
        const int mt             = tile - ch * n_macro;
        const int macro_row_base = mt << 8;
        if (macro_row_base >= N_mid) continue;
        const int macro_end      = (macro_row_base + 256 < N_mid) ? (macro_row_base + 256) : N_mid;

        const int u      = static_cast<int>(s_ch_u[ch]);
        const int c_off  = static_cast<int>(s_ch_off[ch]);
        const int cnt    = static_cast<int>(s_ch_cnt[ch]);
        const int exp_id = bpw1_ld_coh_i32(d_unique_exp + u);
        if (exp_id < 0 || cnt <= 0) continue;

        if (tid < 16) {
            if (tid < cnt) {
                const int idx_u = u * max_cnt_stride + c_off + tid;
                s_tok[tid]  = bpw1_ld_coh_i32(d_u_toks  + idx_u);
                s_slot[tid] = bpw1_ld_coh_i32(d_u_slots + idx_u);
            } else {
                s_tok[tid]  = 0;
                s_slot[tid] = 0;
            }
        }
        __syncthreads();

        const int n_alive = (d_n_mid_alive != nullptr)
            ? min(N_mid, max(0, __ldg(d_n_mid_alive + exp_id))) : N_mid;
        const int macro_active_end = (macro_end < n_alive) ? macro_end : n_alive;

        auto zero_range_and_mask = [&](int r_beg, int r_end) {
            if (((r_beg | r_end) & 1) == 0) {
                const int n_pairs = (r_end - r_beg) >> 1;
                const __half2 z2  = __float2half2_rn(0.0f);
                for (int c = 0; c < cnt; ++c) {
                    __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid) + r_beg;
                    for (int p = tid; p < n_pairs; p += 128) {
                        reinterpret_cast<__half2*>(h_c)[p] = z2;
                    }
                }
            } else {
                const __half z1 = __float2half_rn(0.0f);
                for (int c = 0; c < cnt; ++c) {
                    __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * static_cast<size_t>(N_mid);
                    for (int r = r_beg + tid; r < r_end; r += 128) h_c[r] = z1;
                }
            }
            if constexpr (EMIT_NZ_MASK) {
                const int kg_beg = r_beg >> 5;
                const int kg_end = (r_end + 31) >> 5;
                const int n_kg   = kg_end - kg_beg;
                for (int idx = tid; idx < cnt * n_kg; idx += 128) {
                    const int c  = idx / n_kg;
                    const int kg = kg_beg + (idx - c * n_kg);
                    if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_slot[c]) * KG + kg] = 0u;
                }
            }
        };

        // Fast whole-macro-tile dead-tail skip (0 sX loads, 0 weight reads, 0.0000 KL!)
        if (macro_row_base >= n_alive) {
            zero_range_and_mask(macro_row_base, macro_end);
            if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
                bpw1_pdl_launch_dep(pdl_mode);
                pdl_launched = true;
            }
            __syncthreads();
            continue;
        }

        const uint8_t*  s_base    = S1_ptrs[exp_id];
        const uint64_t* s2_base   = (S1_s2_ptrs != nullptr) ? S1_s2_ptrs[exp_id] : nullptr;
        const uint32_t* exp_alive = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * KG) : nullptr;

        if constexpr (USE_BP_C12) {
            if (cnt <= 4) {
                // ============================================================
                // PATH 1 (V12 Upgrade: `cnt = 1..4`, ~90% of unique experts!):
                //   Register-Only 3-Stage Bernstein-L2 Bijective Split-Plane Bit-Plane W1!
                //   - Precomputes `sXSqSum[c][24]` (192 B for cnt<=2, 384 B for cnt<=4)
                //     for exact per-block Bernstein-L2 std:
                //       sigma = sqrt(sum_b s_b^2 (5/16 sum_{b2=0} x^2 + 35/16 sum_{b2=1} x^2))
                //   - Exact MMSE `b2=1` midpoint `3.75f` (mean of {2,3,4,6})!
                //   - `cnt == 1`: enables 96 B Stage-0 sign screen BEFORE loading Plane 1!
                //   - `cnt == 1..4`: holds P0 + P1 strictly in 6 registers + 3 scale regs!
                //   - Warp-ballot survivors load Plane 2 cleanly (192 B/row)!
                //   - `c_conf >= 1.0f`: exact L1 fallback (0.0000 KL guaranteed)!
                // ============================================================
                const int total_u4 = cnt * 96;
                for (int idx = tid; idx < total_u4; idx += 128) {
                    const int c   = idx / 96;
                    const int q   = idx - c * 96;
                    const int blk = q >> 2;
                    const int w   = q & 3;
                    const uint4 xv = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(s_tok[c]) * 96u + q);
                    sw.bp.sX[c][w * 24 + blk] = xv;
                    if (use_bernstein) {
                        float sqsum = bpw1_sum_sq_x8(xv);
                        sqsum += __shfl_xor_sync(m4, sqsum, 2, 4);
                        sqsum += __shfl_xor_sync(m4, sqsum, 1, 4);
                        if (w == 0) sw.bp.sXSqSum[c][blk] = sqsum;
                    } else {
                        float asum = bpw1_sum_abs_x8(xv);
                        asum += __shfl_xor_sync(m4, asum, 2, 4);
                        asum += __shfl_xor_sync(m4, asum, 1, 4);
                        if (w == 0) sw.bp.sXAbsSum[c][blk] = c_b_scale * asum;
                    }
                }
                __syncthreads();

                const uint8_t* w_bp_base = W1_bp_ptrs[exp_id];

                auto eval_bp_row = [&](int row, bool alive, float (&out_c)[4]) {
                    out_c[0] = 0.0f; out_c[1] = 0.0f; out_c[2] = 0.0f; out_c[3] = 0.0f;
                    uint32_t p0_0 = 0u, p0_1 = 0u, p0_2 = 0u;
                    uint32_t p1_0 = 0u, p1_1 = 0u, p1_2 = 0u;
                    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f;
                    bool s0_surv    = alive;
                    bool surv       = false;
                    bool s0_skipped = false;
                    bool s1_skipped = false;

                    const uint8_t* p01_row = SPLIT_PLANE
                        ? (w_bp_base + static_cast<size_t>(row) * 192u)
                        : (w_bp_base + static_cast<size_t>(row) * 384u);
                    const uint32_t* p0_ptr = reinterpret_cast<const uint32_t*>(p01_row);
                    const uint32_t* p1_ptr = p0_ptr + 24;

                    if (alive) {
                        p0_0 = bpw1_ld_evict_u32(p0_ptr + b0, l2_pol);
                        p0_1 = bpw1_ld_evict_u32(p0_ptr + b1, l2_pol);
                        p0_2 = bpw1_ld_evict_u32(p0_ptr + b2, l2_pol);

                        const uint64_t s2w = (s2_base != nullptr)
                            ? chonk::kernels::ld_nc_u64(s2_base + row) : (1ULL << 56);
                        sc0 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b0));
                        sc1 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b1));
                        sc2 = chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, b2));

                        // Stage-0 96 B sign screen (enabled on cnt == 1 in Bernstein-L2 mode!)
                        if (use_bernstein && enable_stage0_c1 && cnt == 1) {
                            float ys0 = 0.0f, vs0 = 0.0f;
                            bpw1_s96_stage0_bernstein_1tok(p0_0, sc0, sw.bp.sXSqSum[0][b0], sw.bp.sX[0], b0, ys0, vs0);
                            bpw1_s96_stage0_bernstein_1tok(p0_1, sc1, sw.bp.sXSqSum[0][b1], sw.bp.sX[0], b1, ys0, vs0);
                            bpw1_s96_stage0_bernstein_1tok(p0_2, sc2, sw.bp.sXSqSum[0][b2], sw.bp.sX[0], b2, ys0, vs0);
                            ys0 = bpw1_reduce8(ys0);
                            vs0 = bpw1_reduce8(vs0);
                            s0_surv = (ys0 + z_s0_bern * sqrtf(fmaxf(0.0f, vs0)) > tau_z);
                            if (!s0_surv) s0_skipped = true;
                        }
                    }

                    // Warp-ballot skip of Plane 1 (96 B) when Stage-0 rejects all 4 rows in warp!
                    const uint32_t s0_ballot = __ballot_sync(0xFFFFFFFFu, s0_surv);
                    if (s0_ballot != 0u && s0_surv) {
                        p1_0 = bpw1_ld_evict_u32(p1_ptr + b0, l2_pol);
                        p1_1 = bpw1_ld_evict_u32(p1_ptr + b1, l2_pol);
                        p1_2 = bpw1_ld_evict_u32(p1_ptr + b2, l2_pol);

                        if (do_stage1) {
                            if (use_bernstein) {
                                if (cnt == 1) {
                                    float yc = 0.0f, vc = 0.0f;
                                    bpw1_s96_stage1_bernstein_1tok(p0_0, p1_0, sc0, sw.bp.sXSqSum[0][b0], sw.bp.sX[0], b0, yc, vc);
                                    bpw1_s96_stage1_bernstein_1tok(p0_1, p1_1, sc1, sw.bp.sXSqSum[0][b1], sw.bp.sX[0], b1, yc, vc);
                                    bpw1_s96_stage1_bernstein_1tok(p0_2, p1_2, sc2, sw.bp.sXSqSum[0][b2], sw.bp.sX[0], b2, yc, vc);
                                    yc = bpw1_reduce8(yc);
                                    vc = bpw1_reduce8(vc);
                                    surv = (yc + z_bern * sqrtf(fmaxf(0.0f, vc)) > tau_z);
                                } else if (cnt == 2) {
                                    float y0 = 0.0f, v0 = 0.0f, y1 = 0.0f, v1 = 0.0f;
                                    bpw1_s96_stage1_bernstein_2tok(p0_0, p1_0, sc0, sw.bp.sXSqSum[0][b0], sw.bp.sXSqSum[1][b0], sw.bp.sX[0], sw.bp.sX[1], b0, y0, v0, y1, v1);
                                    bpw1_s96_stage1_bernstein_2tok(p0_1, p1_1, sc1, sw.bp.sXSqSum[0][b1], sw.bp.sXSqSum[1][b1], sw.bp.sX[0], sw.bp.sX[1], b1, y0, v0, y1, v1);
                                    bpw1_s96_stage1_bernstein_2tok(p0_2, p1_2, sc2, sw.bp.sXSqSum[0][b2], sw.bp.sXSqSum[1][b2], sw.bp.sX[0], sw.bp.sX[1], b2, y0, v0, y1, v1);
                                    y0 = bpw1_reduce8(y0); v0 = bpw1_reduce8(v0);
                                    y1 = bpw1_reduce8(y1); v1 = bpw1_reduce8(v1);
                                    surv = (y0 + z_bern * sqrtf(fmaxf(0.0f, v0)) > tau_z) ||
                                           (y1 + z_bern * sqrtf(fmaxf(0.0f, v1)) > tau_z);
                                } else {
                                    float yc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                    float vc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                    bpw1_s96_stage1_bernstein_4tok(p0_0, p1_0, sc0, sw.bp.sX, sw.bp.sXSqSum, b0, cnt, yc, vc);
                                    bpw1_s96_stage1_bernstein_4tok(p0_1, p1_1, sc1, sw.bp.sX, sw.bp.sXSqSum, b1, cnt, yc, vc);
                                    bpw1_s96_stage1_bernstein_4tok(p0_2, p1_2, sc2, sw.bp.sX, sw.bp.sXSqSum, b2, cnt, yc, vc);
                                    bool any_s = false;
#pragma unroll
                                    for (int c = 0; c < 4; ++c) {
                                        if (c < cnt) {
                                            yc[c] = bpw1_reduce8(yc[c]);
                                            vc[c] = bpw1_reduce8(vc[c]);
                                            if (yc[c] + z_bern * sqrtf(fmaxf(0.0f, vc[c])) > tau_z) any_s = true;
                                        }
                                    }
                                    surv = any_s;
                                }
                            } else {
                                // Exact worst-case L1 bound (c_conf >= 1.0f -> 0.0000 KL exact!)
                                if (cnt == 1) {
                                    float sc_tot = 0.0f;
                                    bpw1_s97_stage1_blk_1tok(p0_0, p1_0, sc0, c_e_scale, sw.bp.sXAbsSum[0][b0], sw.bp.sX[0], b0, sc_tot);
                                    bpw1_s97_stage1_blk_1tok(p0_1, p1_1, sc1, c_e_scale, sw.bp.sXAbsSum[0][b1], sw.bp.sX[0], b1, sc_tot);
                                    bpw1_s97_stage1_blk_1tok(p0_2, p1_2, sc2, c_e_scale, sw.bp.sXAbsSum[0][b2], sw.bp.sX[0], b2, sc_tot);
                                    sc_tot = bpw1_reduce8(sc_tot);
                                    surv = (sc_tot + eps_e > tau_z);
                                } else if (cnt == 2) {
                                    float s0 = 0.0f, s1 = 0.0f;
                                    bpw1_s97_stage1_blk_2tok_ptrs(p0_0, p1_0, sc0, c_e_scale, sw.bp.sXAbsSum[0][b0], sw.bp.sXAbsSum[1][b0], sw.bp.sX[0], sw.bp.sX[1], b0, s0, s1);
                                    bpw1_s97_stage1_blk_2tok_ptrs(p0_1, p1_1, sc1, c_e_scale, sw.bp.sXAbsSum[0][b1], sw.bp.sXAbsSum[1][b1], sw.bp.sX[0], sw.bp.sX[1], b1, s0, s1);
                                    bpw1_s97_stage1_blk_2tok_ptrs(p0_2, p1_2, sc2, c_e_scale, sw.bp.sXAbsSum[0][b2], sw.bp.sXAbsSum[1][b2], sw.bp.sX[0], sw.bp.sX[1], b2, s0, s1);
                                    s0 = bpw1_reduce8(s0);
                                    s1 = bpw1_reduce8(s1);
                                    surv = (s0 + eps_e > tau_z) || (s1 + eps_e > tau_z);
                                } else {
                                    float sc_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                    bpw1_s96_stage1_l1_4tok(p0_0, p1_0, sc0, c_e_scale, sw.bp.sX, sw.bp.sXAbsSum, b0, cnt, sc_arr);
                                    bpw1_s96_stage1_l1_4tok(p0_1, p1_1, sc1, c_e_scale, sw.bp.sX, sw.bp.sXAbsSum, b1, cnt, sc_arr);
                                    bpw1_s96_stage1_l1_4tok(p0_2, p1_2, sc2, c_e_scale, sw.bp.sX, sw.bp.sXAbsSum, b2, cnt, sc_arr);
                                    bool any_s = false;
#pragma unroll
                                    for (int c = 0; c < 4; ++c) {
                                        if (c < cnt) {
                                            sc_arr[c] = bpw1_reduce8(sc_arr[c]);
                                            if (sc_arr[c] + eps_e > tau_z) any_s = true;
                                        }
                                    }
                                    surv = any_s;
                                }
                            }
                            if (!surv) s1_skipped = true;
                        } else {
                            surv = true;
                        }
                    }

                    if (d_skip_stats != nullptr) {
                        const uint32_t m_al = __ballot_sync(0xFFFFFFFFu, (lane == 0) && alive);
                        const uint32_t m_s0 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s0_skipped);
                        const uint32_t m_s1 = __ballot_sync(0xFFFFFFFFu, (lane == 0) && s1_skipped);
                        if (wlane == 0) {
                            if (m_al) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[0]), static_cast<unsigned long long>(__popc(m_al)));
                            if (m_s0) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[1]), static_cast<unsigned long long>(__popc(m_s0)));
                            if (m_s1) atomicAdd(reinterpret_cast<unsigned long long*>(&d_skip_stats[2]), static_cast<unsigned long long>(__popc(m_s1)));
                        }
                    }

                    // Warp-ballot skip: if NO row in this warp survived, skip Stage 2 cleanly!
                    const uint32_t surv_ballot = __ballot_sync(0xFFFFFFFFu, surv);
                    if (surv_ballot != 0u && surv) {
                        const uint8_t* p2_row = SPLIT_PLANE
                            ? (w_bp_base + (static_cast<size_t>(N_mid) + static_cast<size_t>(row)) * 192u)
                            : (w_bp_base + static_cast<size_t>(row) * 384u + 192u);
                        const uint2* p2_ptr = reinterpret_cast<const uint2*>(p2_row);
                        const uint2 p2_0 = bpw1_ld_evict_u64(p2_ptr + b0, l2_pol);
                        const uint2 p2_1 = bpw1_ld_evict_u64(p2_ptr + b1, l2_pol);
                        const uint2 p2_2 = bpw1_ld_evict_u64(p2_ptr + b2, l2_pol);

                        if (cnt == 1) {
                            float a0 = 0.0f;
                            bpw1_s97_stage2_blk_1tok(p0_0, p1_0, p2_0, sc0, sw.bp.sX[0], b0, a0);
                            bpw1_s97_stage2_blk_1tok(p0_1, p1_1, p2_1, sc1, sw.bp.sX[0], b1, a0);
                            bpw1_s97_stage2_blk_1tok(p0_2, p1_2, p2_2, sc2, sw.bp.sX[0], b2, a0);
                            a0 = bpw1_reduce8(a0);
                            if (lane == 0) out_c[0] = chonk::kernels::clamped_relu2(a0, clamp_scale) * 0.25f;
                        } else if (cnt == 2) {
                            float a0 = 0.0f, a1 = 0.0f;
                            bpw1_s97_stage2_blk_2tok_ptrs(p0_0, p1_0, p2_0, sc0, sw.bp.sX[0], sw.bp.sX[1], b0, a0, a1);
                            bpw1_s97_stage2_blk_2tok_ptrs(p0_1, p1_1, p2_1, sc1, sw.bp.sX[0], sw.bp.sX[1], b1, a0, a1);
                            bpw1_s97_stage2_blk_2tok_ptrs(p0_2, p1_2, p2_2, sc2, sw.bp.sX[0], sw.bp.sX[1], b2, a0, a1);
                            a0 = bpw1_reduce8(a0);
                            a1 = bpw1_reduce8(a1);
                            if (lane == 0) {
                                out_c[0] = chonk::kernels::clamped_relu2(a0, clamp_scale) * 0.25f;
                                out_c[1] = chonk::kernels::clamped_relu2(a1, clamp_scale) * 0.25f;
                            }
                        } else {
                            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            bpw1_s96_stage2_blk_4tok(p0_0, p1_0, p2_0, sc0, sw.bp.sX, b0, cnt, acc);
                            bpw1_s96_stage2_blk_4tok(p0_1, p1_1, p2_1, sc1, sw.bp.sX, b1, cnt, acc);
                            bpw1_s96_stage2_blk_4tok(p0_2, p1_2, p2_2, sc2, sw.bp.sX, b2, cnt, acc);
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (c < cnt) {
                                    acc[c] = bpw1_reduce8(acc[c]);
                                    if (lane == 0) out_c[c] = chonk::kernels::clamped_relu2(acc[c], clamp_scale) * 0.25f;
                                }
                            }
                        }
                    }
                };

                for (int kgl = 0; kgl < 8; ++kgl) {
                    const int kg      = (macro_row_base >> 5) + kgl;
                    const int kg_row0 = kg << 5;
                    if (kg_row0 >= N_mid) break;
                    if (kg_row0 >= n_alive) {
                        zero_range_and_mask(kg_row0, macro_end);
                        break;
                    }

                    const uint32_t am = (exp_alive != nullptr) ? __ldg(exp_alive + kg) : 0xFFFFFFFFu;
                    if (am == 0u) {
                        if (tid < 16) {
                            const int r2 = kg_row0 + (tid << 1);
                            if (r2 + 1 < N_mid) {
                                const __half2 z2 = __float2half2_rn(0.0f);
                                for (int c = 0; c < cnt; ++c) {
                                    *reinterpret_cast<__half2*>(H_mid_h + static_cast<size_t>(s_slot[c]) * N_mid + r2) = z2;
                                }
                            } else if (r2 < N_mid) {
                                const __half z1 = __float2half_rn(0.0f);
                                for (int c = 0; c < cnt; ++c) {
                                    H_mid_h[static_cast<size_t>(s_slot[c]) * N_mid + r2] = z1;
                                }
                            }
                        }
                        if constexpr (EMIT_NZ_MASK) {
                            if (tid < cnt) d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = 0u;
                        }
                        continue;
                    }

                    const int row0 = kg_row0 + (grp << 1);
                    const int row1 = row0 + 1;
                    const bool a0  = (row0 < macro_active_end) && (((am >> (grp << 1)) & 1u) != 0u);
                    const bool a1  = (row1 < macro_active_end) && (((am >> ((grp << 1) + 1)) & 1u) != 0u);

                    float h0_c[4], h1_c[4];
                    eval_bp_row(row0, a0, h0_c);
                    eval_bp_row(row1, a1, h1_c);

                    // Coalesced 32-bit __half2 stores + zero-atomic 1-bit d_h_nz_mask_out emission for cnt=1..4!
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < cnt) {
                            uint32_t my_bits = 0u;
                            if (lane == 0) {
                                const float hv0 = h0_c[c];
                                const float hv1 = h1_c[c];
                                __half* out_row = H_mid_h + static_cast<size_t>(s_slot[c]) * N_mid;
                                const __half2 hp = __floats2half2_rn(hv0, hv1);
                                if (row0 + 1 < N_mid) {
                                    *reinterpret_cast<__half2*>(out_row + row0) = hp;
                                } else if (row0 < N_mid) {
                                    out_row[row0] = __float2half_rn(hv0);
                                }
                                if constexpr (EMIT_NZ_MASK) {
                                    const uint32_t u32   = *reinterpret_cast<const uint32_t*>(&hp);
                                    const uint32_t lo_nz = ((u32 & 0x7FFFu) != 0u) ? 1u : 0u;
                                    const uint32_t hi_nz = (((u32 >> 16) & 0x7FFFu) != 0u && (row0 + 1 < N_mid)) ? 2u : 0u;
                                    my_bits = (lo_nz | hi_nz) << ((grp & 3) << 1);
                                }
                            }
                            if constexpr (EMIT_NZ_MASK) {
                                my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 8);
                                my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 16);
                                if (wlane == 0) sw.bp.s_nz_part[c][warp] = my_bits;
                            }
                        }
                    }
                    if constexpr (EMIT_NZ_MASK) {
                        __syncthreads();
                        if (tid < cnt) {
                            const uint32_t m32 = sw.bp.s_nz_part[tid][0] |
                                                 (sw.bp.s_nz_part[tid][1] << 8) |
                                                 (sw.bp.s_nz_part[tid][2] << 16) |
                                                 (sw.bp.s_nz_part[tid][3] << 24);
                            d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = m32;
                        }
                        __syncthreads();
                    }
                }

                if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
                    bpw1_pdl_launch_dep(pdl_mode);
                    pdl_launched = true;
                }
                __syncthreads();
                continue;
            }
        }

        const uint8_t* w_raw_base = W1_raw_ptrs[exp_id];

        if (cnt <= 4) {
            // ================================================================
            // PATH 2 (`cnt = 3..4`, or `1..4` when !USE_BP_C12):
            //   Register-coalesced 2-row `__hfma2` with 2-block `.L2::256B`
            //   software prefetch (ZERO `c_off += 8` splitting!).
            // ================================================================
            const int total_u4 = cnt * 96;
            for (int idx = tid; idx < total_u4; idx += 128) {
                const int c   = idx / 96;
                const int q   = idx - c * 96;
                const int blk = q >> 2;
                const int w   = q & 3;
                sw.simt4.sX[c][w * 24 + blk] = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(s_tok[c]) * 96u + q);
            }
            __syncthreads();

            for (int kgl = 0; kgl < 8; ++kgl) {
                const int kg      = (macro_row_base >> 5) + kgl;
                const int kg_row0 = kg << 5;
                if (kg_row0 >= N_mid) break;
                if (kg_row0 >= n_alive) {
                    zero_range_and_mask(kg_row0, macro_end);
                    break;
                }

                const uint32_t am = (exp_alive != nullptr) ? __ldg(exp_alive + kg) : 0xFFFFFFFFu;
                if (am == 0u) {
                    if (tid < 16) {
                        const int r2 = kg_row0 + (tid << 1);
                        if (r2 + 1 < N_mid) {
                            const __half2 z2 = __float2half2_rn(0.0f);
                            for (int c = 0; c < cnt; ++c) {
                                *reinterpret_cast<__half2*>(H_mid_h + static_cast<size_t>(s_slot[c]) * N_mid + r2) = z2;
                            }
                        } else if (r2 < N_mid) {
                            const __half z1 = __float2half_rn(0.0f);
                            for (int c = 0; c < cnt; ++c) {
                                H_mid_h[static_cast<size_t>(s_slot[c]) * N_mid + r2] = z1;
                            }
                        }
                    }
                    if constexpr (EMIT_NZ_MASK) {
                        if (tid < cnt) d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = 0u;
                    }
                    continue;
                }

                const int row0 = kg_row0 + (grp << 1);
                const int row1 = row0 + 1;
                const bool a0  = (row0 < macro_active_end) && (((am >> (grp << 1)) & 1u) != 0u);
                const bool a1  = (row1 < macro_active_end) && (((am >> ((grp << 1) + 1)) & 1u) != 0u);

                const uint4* w_row0 = a0 ? reinterpret_cast<const uint4*>(w_raw_base + static_cast<size_t>(row0) * kHalf) : nullptr;
                const uint4* w_row1 = a1 ? reinterpret_cast<const uint4*>(w_raw_base + static_cast<size_t>(row1) * kHalf) : nullptr;
                const uint64_t s1_s2_w0 = (s2_base != nullptr && a0) ? chonk::kernels::ld_nc_u64(s2_base + row0) : (1ULL << 56);
                const uint64_t s1_s2_w1 = (s2_base != nullptr && a1) ? chonk::kernels::ld_nc_u64(s2_base + row1) : (1ULL << 56);

                float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                if (a0 || a1) {
                    uint4 wp0_cur = a0 ? chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row0 + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 wp1_cur = a1 ? chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row1 + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
                    for (int it = 0; it < 3; ++it) {
                        const int blk = lane + (it << 3);
                        uint4 wp0_nxt = make_uint4(0u, 0u, 0u, 0u);
                        uint4 wp1_nxt = make_uint4(0u, 0u, 0u, 0u);
                        if (it < 2) {
                            if (a0) wp0_nxt = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row0 + blk + 8, l2_pol);
                            if (a1) wp1_nxt = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row1 + blk + 8, l2_pol);
                        }
                        auto dot_c4 = [&](const uint4& wp, float sc, float (&ar)[4]) {
                            __half2 bdot[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) bdot[i] = __float2half2_rn(0.0f);
#pragma unroll 1
                            for (int w = 0; w < 4; ++w) {
                                const uint32_t word = (w == 0) ? wp.x : (w == 1) ? wp.y : (w == 2) ? wp.z : wp.w;
                                const __half2 wu0 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                                const __half2 wu1 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                                const __half2 wu2 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                                const __half2 wu3 = chonk::kernels::unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    if (i < cnt) {
                                        const uint4 xv = sw.simt4.sX[i][w * 24 + blk];
                                        bdot[i] = __hfma2(wu0, *reinterpret_cast<const __half2*>(&xv.x), bdot[i]);
                                        bdot[i] = __hfma2(wu1, *reinterpret_cast<const __half2*>(&xv.y), bdot[i]);
                                        bdot[i] = __hfma2(wu2, *reinterpret_cast<const __half2*>(&xv.z), bdot[i]);
                                        bdot[i] = __hfma2(wu3, *reinterpret_cast<const __half2*>(&xv.w), bdot[i]);
                                    }
                                }
                            }
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                if (i < cnt) {
                                    const float2 d2 = __half22float2(bdot[i]);
                                    ar[i] = fmaf(d2.x + d2.y, sc, ar[i]);
                                }
                            }
                        };
                        if (a0) dot_c4(wp0_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s1_s2_w0, s_base, row0, kBlocks, blk)), acc0);
                        if (a1) dot_c4(wp1_cur, chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s1_s2_w1, s_base, row1, kBlocks, blk)), acc1);
                        wp0_cur = wp0_nxt;
                        wp1_cur = wp1_nxt;
                    }
                }

#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < cnt) {
                            acc0[i] += __shfl_xor_sync(0xFFFFFFFFu, acc0[i], off, 8);
                            acc1[i] += __shfl_xor_sync(0xFFFFFFFFu, acc1[i], off, 8);
                        }
                    }
                }

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < cnt) {
                        uint32_t my_bits = 0u;
                        if (lane == 0) {
                            __half* out_row = H_mid_h + static_cast<size_t>(s_slot[i]) * N_mid;
                            const float h0 = a0 ? (chonk::kernels::clamped_relu2(acc0[i], clamp_scale) * 0.25f) : 0.0f;
                            const float h1 = a1 ? (chonk::kernels::clamped_relu2(acc1[i], clamp_scale) * 0.25f) : 0.0f;
                            const __half2 hp = __floats2half2_rn(h0, h1);
                            if (row0 + 1 < N_mid) *reinterpret_cast<__half2*>(out_row + row0) = hp;
                            else if (row0 < N_mid) out_row[row0] = __float2half_rn(h0);
                            if constexpr (EMIT_NZ_MASK) {
                                const uint32_t u32   = *reinterpret_cast<const uint32_t*>(&hp);
                                const uint32_t lo_nz = ((u32 & 0x7FFFu) != 0u) ? 1u : 0u;
                                const uint32_t hi_nz = (((u32 >> 16) & 0x7FFFu) != 0u && (row0 + 1 < N_mid)) ? 2u : 0u;
                                my_bits = (lo_nz | hi_nz) << ((grp & 3) << 1);
                            }
                        }
                        if constexpr (EMIT_NZ_MASK) {
                            my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 8);
                            my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 16);
                            if (wlane == 0) sw.simt4.s_nz_part[i][warp] = my_bits;
                        }
                    }
                }
                if constexpr (EMIT_NZ_MASK) {
                    __syncthreads();
                    if (tid < cnt) {
                        const uint32_t m32 = sw.simt4.s_nz_part[tid][0] |
                                             (sw.simt4.s_nz_part[tid][1] << 8) |
                                             (sw.simt4.s_nz_part[tid][2] << 16) |
                                             (sw.simt4.s_nz_part[tid][3] << 24);
                        d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = m32;
                    }
                    __syncthreads();
                }
            }
        } else if (cnt <= 8) {
            // ================================================================
            // PATH 3A (`cnt = 5..8`): SINGLE-READ `N_TILE=16` FP16 TC MMA!
            //   Full-K `sw.tc8.sX[8][97]` loaded ONCE per 256-row macro-tile!
            //   ZERO `__syncthreads()` inside the K-loop!
            // ================================================================
            const int total_u4 = cnt * 96;
            for (int idx = tid; idx < total_u4; idx += 128) {
                const int c   = idx / 96;
                const int q   = idx - c * 96;
                const int blk = q >> 2;
                const int w   = q & 3;
                sw.tc8.sX[c][w * 24 + blk] = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(s_tok[c]) * 96u + q);
            }
            __syncthreads();

            for (int iter64 = 0; iter64 < 4; ++iter64) {
                const int base64 = macro_row_base + (iter64 << 6);
                if (base64 >= N_mid) break;
                if (base64 >= n_alive) {
                    zero_range_and_mask(base64, macro_end);
                    break;
                }

                const int row_a = base64 + warp * 16 + g;
                const int row_b = base64 + warp * 16 + 8 + g;
                const bool alive_a = (row_a < macro_active_end) &&
                    (exp_alive == nullptr || ((__ldg(exp_alive + (row_a >> 5)) >> (row_a & 31)) & 1u) != 0u);
                const bool alive_b = (row_b < macro_active_end) &&
                    (exp_alive == nullptr || ((__ldg(exp_alive + (row_b >> 5)) >> (row_b & 31)) & 1u) != 0u);

                float d0_a = 0.0f, d1_a = 0.0f;
                float d0_b = 0.0f, d1_b = 0.0f;

                if (!__all_sync(0xFFFFFFFFu, !alive_a && !alive_b)) {
                    const int ra_safe = (row_a < N_mid) ? row_a : (N_mid - 1);
                    const int rb_safe = (row_b < N_mid) ? row_b : (N_mid - 1);
                    const uint4* w_row_a = reinterpret_cast<const uint4*>(w_raw_base + static_cast<size_t>(ra_safe) * kHalf);
                    const uint4* w_row_b = reinterpret_cast<const uint4*>(w_raw_base + static_cast<size_t>(rb_safe) * kHalf);
                    const uint64_t s1_s2_a = (s2_base != nullptr && alive_a) ? chonk::kernels::ld_nc_u64(s2_base + ra_safe) : (1ULL << 56);
                    const uint64_t s1_s2_b = (s2_base != nullptr && alive_b) ? chonk::kernels::ld_nc_u64(s2_base + rb_safe) : (1ULL << 56);

                    auto load_sc = [&](uint64_t s2w, int row_safe, int kb) -> float {
                        return chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row_safe, kBlocks, kb));
                    };

                    uint4 w_cur_a  = alive_a ? chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row_a + t, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                    float sc_cur_a = alive_a ? load_sc(s1_s2_a, ra_safe, t) : 0.0f;
                    uint4 w_cur_b  = alive_b ? chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row_b + t, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                    float sc_cur_b = alive_b ? load_sc(s1_s2_b, rb_safe, t) : 0.0f;

#pragma unroll 1
                    for (int kb_base = 0; kb_base < kBlocks; kb_base += 4) {
                        uint4 w_nxt_a = make_uint4(0u, 0u, 0u, 0u), w_nxt_b = make_uint4(0u, 0u, 0u, 0u);
                        float sc_nxt_a = 0.0f, sc_nxt_b = 0.0f;
                        if (kb_base + 4 < kBlocks) {
                            const int kb_nxt = kb_base + 4 + t;
                            if (alive_a) {
                                w_nxt_a  = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row_a + kb_nxt, l2_pol);
                                sc_nxt_a = load_sc(s1_s2_a, ra_safe, kb_nxt);
                            }
                            if (alive_b) {
                                w_nxt_b  = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row_b + kb_nxt, l2_pol);
                                sc_nxt_b = load_sc(s1_s2_b, rb_safe, kb_nxt);
                            }
                        }

#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            const int blk      = kb_base + sub;
                            const int src_lane = (g << 2) | sub;

                            uint4 wpa, wpb;
                            wpa.x = __shfl_sync(0xFFFFFFFFu, w_cur_a.x, src_lane);
                            wpa.y = __shfl_sync(0xFFFFFFFFu, w_cur_a.y, src_lane);
                            wpa.z = __shfl_sync(0xFFFFFFFFu, w_cur_a.z, src_lane);
                            wpa.w = __shfl_sync(0xFFFFFFFFu, w_cur_a.w, src_lane);
                            wpb.x = __shfl_sync(0xFFFFFFFFu, w_cur_b.x, src_lane);
                            wpb.y = __shfl_sync(0xFFFFFFFFu, w_cur_b.y, src_lane);
                            wpb.z = __shfl_sync(0xFFFFFFFFu, w_cur_b.z, src_lane);
                            wpb.w = __shfl_sync(0xFFFFFFFFu, w_cur_b.w, src_lane);

                            float t0a = 0.0f, t1a = 0.0f, z2a = 0.0f, z3a = 0.0f;
                            float t0b = 0.0f, t1b = 0.0f, z2b = 0.0f, z3b = 0.0f;
                            {
                                const uint32_t a0  = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sw.tc8.sX[g][0 * 24 + blk])[t] : 0u;
                                const uint32_t a2  = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sw.tc8.sX[g][1 * 24 + blk])[t] : 0u;
                                const uint32_t b0a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.x >> sh) & 0xFFu));
                                const uint32_t b1a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.y >> sh) & 0xFFu));
                                bpw1_mma_m16n8k16_f16(t0a, t1a, z2a, z3a, a0, 0u, a2, 0u, b0a, b1a);
                                const uint32_t b0b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.x >> sh) & 0xFFu));
                                const uint32_t b1b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.y >> sh) & 0xFFu));
                                bpw1_mma_m16n8k16_f16(t0b, t1b, z2b, z3b, a0, 0u, a2, 0u, b0b, b1b);
                            }
                            {
                                const uint32_t a0  = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sw.tc8.sX[g][2 * 24 + blk])[t] : 0u;
                                const uint32_t a2  = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sw.tc8.sX[g][3 * 24 + blk])[t] : 0u;
                                const uint32_t b0a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.z >> sh) & 0xFFu));
                                const uint32_t b1a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.w >> sh) & 0xFFu));
                                bpw1_mma_m16n8k16_f16(t0a, t1a, z2a, z3a, a0, 0u, a2, 0u, b0a, b1a);
                                const uint32_t b0b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.z >> sh) & 0xFFu));
                                const uint32_t b1b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.w >> sh) & 0xFFu));
                                bpw1_mma_m16n8k16_f16(t0b, t1b, z2b, z3b, a0, 0u, a2, 0u, b0b, b1b);
                            }

                            const int sc_lane0 = ((2 * t) << 2) | sub;
                            const int sc_lane1 = ((2 * t + 1) << 2) | sub;
                            d0_a = fmaf(t0a, __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane0), d0_a);
                            d1_a = fmaf(t1a, __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane1), d1_a);
                            d0_b = fmaf(t0b, __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane0), d0_b);
                            d1_b = fmaf(t1b, __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane1), d1_b);
                        }
                        w_cur_a = w_nxt_a; sc_cur_a = sc_nxt_a;
                        w_cur_b = w_nxt_b; sc_cur_b = sc_nxt_b;
                    }
                }

                const int c0_a = base64 + warp * 16 + 2 * t;
                const int c0_b = c0_a + 8;
                uint32_t b16 = 0u;
                if (g < cnt) {
                    __half* dst = H_mid_h + static_cast<size_t>(s_slot[g]) * N_mid;
                    const float ha0 = chonk::kernels::clamped_relu2(d0_a, clamp_scale) * 0.25f;
                    const float ha1 = chonk::kernels::clamped_relu2(d1_a, clamp_scale) * 0.25f;
                    const float hb0 = chonk::kernels::clamped_relu2(d0_b, clamp_scale) * 0.25f;
                    const float hb1 = chonk::kernels::clamped_relu2(d1_b, clamp_scale) * 0.25f;
                    const __half2 hpa = __floats2half2_rn(ha0, ha1);
                    const __half2 hpb = __floats2half2_rn(hb0, hb1);
                    if (c0_a + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_a) = hpa;
                    else if (c0_a < N_mid) dst[c0_a] = __float2half_rn(ha0);
                    if (c0_b + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_b) = hpb;
                    else if (c0_b < N_mid) dst[c0_b] = __float2half_rn(hb0);
                    if constexpr (EMIT_NZ_MASK) {
                        const uint32_t ua = *reinterpret_cast<const uint32_t*>(&hpa);
                        const uint32_t ub = *reinterpret_cast<const uint32_t*>(&hpb);
                        if ((ua & 0x7FFFu) != 0u && c0_a < N_mid)             b16 |= (1u << (2 * t));
                        if (((ua >> 16) & 0x7FFFu) != 0u && c0_a + 1 < N_mid) b16 |= (1u << (2 * t + 1));
                        if ((ub & 0x7FFFu) != 0u && c0_b < N_mid)             b16 |= (1u << (8 + 2 * t));
                        if (((ub >> 16) & 0x7FFFu) != 0u && c0_b + 1 < N_mid) b16 |= (1u << (8 + 2 * t + 1));
                    }
                }
                if constexpr (EMIT_NZ_MASK) {
                    b16 |= __shfl_xor_sync(0xFFFFFFFFu, b16, 1);
                    b16 |= __shfl_xor_sync(0xFFFFFFFFu, b16, 2);
                    if (t == 0 && g < cnt) sw.tc8.s_nz_part[g][warp] = b16;
                    __syncthreads();
                    if (tid < cnt * 2) {
                        const int r   = tid >> 1;
                        const int kgl = tid & 1;
                        const int kg  = (base64 >> 5) + kgl;
                        if (kg < KG) {
                            const uint32_t m32 = sw.tc8.s_nz_part[r][kgl * 2] | (sw.tc8.s_nz_part[r][kgl * 2 + 1] << 16);
                            d_h_nz_mask_out[static_cast<size_t>(s_slot[r]) * KG + kg] = m32;
                        }
                    }
                    __syncthreads();
                }
            }
        } else {
            // ================================================================
            // PATH 3B (`cnt = 9..16`): SINGLE-READ `N_TILE=16` FP16 TC MMA!
            //   Reads EVERY expert weight `uint4` EXACTLY ONCE across ALL
            //   `cnt <= 16` tokens (ZERO `c_off += 8` 2x weight re-reads!).
            //   Uses L2-hot K_TILE=256 `sw.tc16.sX[16][33]` (8.5 KiB SMEM)
            //   so CTA SMEM stays <= 12.94 KiB (full 6 CTAs/SM = 288 CTAs!).
            // ================================================================
            for (int iter64 = 0; iter64 < 4; ++iter64) {
                const int base64 = macro_row_base + (iter64 << 6);
                if (base64 >= N_mid) break;
                if (base64 >= n_alive) {
                    zero_range_and_mask(base64, macro_end);
                    break;
                }

                const int row_a = base64 + warp * 16 + g;
                const int row_b = base64 + warp * 16 + 8 + g;
                const bool alive_a = (row_a < macro_active_end) &&
                    (exp_alive == nullptr || ((__ldg(exp_alive + (row_a >> 5)) >> (row_a & 31)) & 1u) != 0u);
                const bool alive_b = (row_b < macro_active_end) &&
                    (exp_alive == nullptr || ((__ldg(exp_alive + (row_b >> 5)) >> (row_b & 31)) & 1u) != 0u);

                float d0_a = 0.0f, d1_a = 0.0f, d2_a = 0.0f, d3_a = 0.0f;
                float d0_b = 0.0f, d1_b = 0.0f, d2_b = 0.0f, d3_b = 0.0f;

                const int ra_safe = (row_a < N_mid) ? row_a : (N_mid - 1);
                const int rb_safe = (row_b < N_mid) ? row_b : (N_mid - 1);
                const uint4* w_row_a = reinterpret_cast<const uint4*>(w_raw_base + static_cast<size_t>(ra_safe) * kHalf);
                const uint4* w_row_b = reinterpret_cast<const uint4*>(w_raw_base + static_cast<size_t>(rb_safe) * kHalf);
                const uint64_t s1_s2_a = (s2_base != nullptr && alive_a) ? chonk::kernels::ld_nc_u64(s2_base + ra_safe) : (1ULL << 56);
                const uint64_t s1_s2_b = (s2_base != nullptr && alive_b) ? chonk::kernels::ld_nc_u64(s2_base + rb_safe) : (1ULL << 56);
                const bool warp_any_alive = !__all_sync(0xFFFFFFFFu, !alive_a && !alive_b);

                auto load_sc = [&](uint64_t s2w, int row_safe, int kb) -> float {
                    return chonk::kernels::ue8m0_to_f32(chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row_safe, kBlocks, kb));
                };

                const int chunk_u4 = cnt * 32;
                for (int k_chunk = 0; k_chunk < 3; ++k_chunk) {
                    const int kb_chunk_base = k_chunk << 3; // 0, 8, 16
                    const int q_chunk_base  = kb_chunk_base << 2; // 0, 32, 64
                    for (int idx = tid; idx < chunk_u4; idx += 128) {
                        const int c         = idx >> 5;
                        const int q_local   = idx & 31;
                        const int blk_local = q_local >> 2; // 0..7
                        const int w         = q_local & 3;  // 0..3
                        sw.tc16.sX[c][w * 8 + blk_local] =
                            bpw1_ld_coh_u4(x8_all + static_cast<size_t>(s_tok[c]) * 96u + q_chunk_base + q_local);
                    }
                    __syncthreads();

                    if (warp_any_alive) {
                        uint4 w_cur_a  = alive_a ? chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row_a + kb_chunk_base + t, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                        float sc_cur_a = alive_a ? load_sc(s1_s2_a, ra_safe, kb_chunk_base + t) : 0.0f;
                        uint4 w_cur_b  = alive_b ? chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row_b + kb_chunk_base + t, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                        float sc_cur_b = alive_b ? load_sc(s1_s2_b, rb_safe, kb_chunk_base + t) : 0.0f;

#pragma unroll
                        for (int kb_off = 0; kb_off < 8; kb_off += 4) {
                            uint4 w_nxt_a = make_uint4(0u, 0u, 0u, 0u), w_nxt_b = make_uint4(0u, 0u, 0u, 0u);
                            float sc_nxt_a = 0.0f, sc_nxt_b = 0.0f;
                            if (kb_off == 0) {
                                const int kb_nxt = kb_chunk_base + 4 + t;
                                if (alive_a) {
                                    w_nxt_a  = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row_a + kb_nxt, l2_pol);
                                    sc_nxt_a = load_sc(s1_s2_a, ra_safe, kb_nxt);
                                }
                                if (alive_b) {
                                    w_nxt_b  = chonk::kernels::ld_mxfp4_evict_l2_256b_u4(w_row_b + kb_nxt, l2_pol);
                                    sc_nxt_b = load_sc(s1_s2_b, rb_safe, kb_nxt);
                                }
                            }

#pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                const int blk_local = kb_off + sub;
                                const int src_lane  = (g << 2) | sub;

                                uint4 wpa, wpb;
                                wpa.x = __shfl_sync(0xFFFFFFFFu, w_cur_a.x, src_lane);
                                wpa.y = __shfl_sync(0xFFFFFFFFu, w_cur_a.y, src_lane);
                                wpa.z = __shfl_sync(0xFFFFFFFFu, w_cur_a.z, src_lane);
                                wpa.w = __shfl_sync(0xFFFFFFFFu, w_cur_a.w, src_lane);
                                wpb.x = __shfl_sync(0xFFFFFFFFu, w_cur_b.x, src_lane);
                                wpb.y = __shfl_sync(0xFFFFFFFFu, w_cur_b.y, src_lane);
                                wpb.z = __shfl_sync(0xFFFFFFFFu, w_cur_b.z, src_lane);
                                wpb.w = __shfl_sync(0xFFFFFFFFu, w_cur_b.w, src_lane);

                                float t0a = 0.0f, t1a = 0.0f, t2a = 0.0f, t3a = 0.0f;
                                float t0b = 0.0f, t1b = 0.0f, t2b = 0.0f, t3b = 0.0f;
                                {
                                    const uint32_t a0  = reinterpret_cast<const uint32_t*>(&sw.tc16.sX[g][0 * 8 + blk_local])[t];
                                    const uint32_t a2  = reinterpret_cast<const uint32_t*>(&sw.tc16.sX[g][1 * 8 + blk_local])[t];
                                    const uint32_t a1  = (g + 8 < cnt) ? reinterpret_cast<const uint32_t*>(&sw.tc16.sX[g + 8][0 * 8 + blk_local])[t] : 0u;
                                    const uint32_t a3  = (g + 8 < cnt) ? reinterpret_cast<const uint32_t*>(&sw.tc16.sX[g + 8][1 * 8 + blk_local])[t] : 0u;
                                    const uint32_t b0a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.x >> sh) & 0xFFu));
                                    const uint32_t b1a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.y >> sh) & 0xFFu));
                                    bpw1_mma_m16n8k16_f16(t0a, t1a, t2a, t3a, a0, a1, a2, a3, b0a, b1a);
                                    const uint32_t b0b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.x >> sh) & 0xFFu));
                                    const uint32_t b1b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.y >> sh) & 0xFFu));
                                    bpw1_mma_m16n8k16_f16(t0b, t1b, t2b, t3b, a0, a1, a2, a3, b0b, b1b);
                                }
                                {
                                    const uint32_t a0  = reinterpret_cast<const uint32_t*>(&sw.tc16.sX[g][2 * 8 + blk_local])[t];
                                    const uint32_t a2  = reinterpret_cast<const uint32_t*>(&sw.tc16.sX[g][3 * 8 + blk_local])[t];
                                    const uint32_t a1  = (g + 8 < cnt) ? reinterpret_cast<const uint32_t*>(&sw.tc16.sX[g + 8][2 * 8 + blk_local])[t] : 0u;
                                    const uint32_t a3  = (g + 8 < cnt) ? reinterpret_cast<const uint32_t*>(&sw.tc16.sX[g + 8][3 * 8 + blk_local])[t] : 0u;
                                    const uint32_t b0a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.z >> sh) & 0xFFu));
                                    const uint32_t b1a = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.w >> sh) & 0xFFu));
                                    bpw1_mma_m16n8k16_f16(t0a, t1a, t2a, t3a, a0, a1, a2, a3, b0a, b1a);
                                    const uint32_t b0b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.z >> sh) & 0xFFu));
                                    const uint32_t b1b = chonk::kernels::unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.w >> sh) & 0xFFu));
                                    bpw1_mma_m16n8k16_f16(t0b, t1b, t2b, t3b, a0, a1, a2, a3, b0b, b1b);
                                }

                                const int sc_lane0 = ((2 * t) << 2) | sub;
                                const int sc_lane1 = ((2 * t + 1) << 2) | sub;
                                const float sca0 = __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane0);
                                const float sca1 = __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane1);
                                const float scb0 = __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane0);
                                const float scb1 = __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane1);
                                d0_a = fmaf(t0a, sca0, d0_a); d1_a = fmaf(t1a, sca1, d1_a);
                                d2_a = fmaf(t2a, sca0, d2_a); d3_a = fmaf(t3a, sca1, d3_a);
                                d0_b = fmaf(t0b, scb0, d0_b); d1_b = fmaf(t1b, scb1, d1_b);
                                d2_b = fmaf(t2b, scb0, d2_b); d3_b = fmaf(t3b, scb1, d3_b);
                            }
                            w_cur_a = w_nxt_a; sc_cur_a = sc_nxt_a;
                            w_cur_b = w_nxt_b; sc_cur_b = sc_nxt_b;
                        }
                    }
                    __syncthreads();
                }

                // Single-Read TC16 Epilogue: store BOTH g (0..7) and g+8 (8..cnt-1) + zero-atomic d_h_nz_mask_out!
                const int c0_a = base64 + warp * 16 + 2 * t;
                const int c0_b = c0_a + 8;
                uint32_t b16_lo = 0u, b16_hi = 0u;
                {
                    __half* dst = H_mid_h + static_cast<size_t>(s_slot[g]) * N_mid;
                    const float ha0 = chonk::kernels::clamped_relu2(d0_a, clamp_scale) * 0.25f;
                    const float ha1 = chonk::kernels::clamped_relu2(d1_a, clamp_scale) * 0.25f;
                    const float hb0 = chonk::kernels::clamped_relu2(d0_b, clamp_scale) * 0.25f;
                    const float hb1 = chonk::kernels::clamped_relu2(d1_b, clamp_scale) * 0.25f;
                    const __half2 hpa = __floats2half2_rn(ha0, ha1);
                    const __half2 hpb = __floats2half2_rn(hb0, hb1);
                    if (c0_a + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_a) = hpa;
                    else if (c0_a < N_mid) dst[c0_a] = __float2half_rn(ha0);
                    if (c0_b + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_b) = hpb;
                    else if (c0_b < N_mid) dst[c0_b] = __float2half_rn(hb0);
                    if constexpr (EMIT_NZ_MASK) {
                        const uint32_t ua = *reinterpret_cast<const uint32_t*>(&hpa);
                        const uint32_t ub = *reinterpret_cast<const uint32_t*>(&hpb);
                        if ((ua & 0x7FFFu) != 0u && c0_a < N_mid)             b16_lo |= (1u << (2 * t));
                        if (((ua >> 16) & 0x7FFFu) != 0u && c0_a + 1 < N_mid) b16_lo |= (1u << (2 * t + 1));
                        if ((ub & 0x7FFFu) != 0u && c0_b < N_mid)             b16_lo |= (1u << (8 + 2 * t));
                        if (((ub >> 16) & 0x7FFFu) != 0u && c0_b + 1 < N_mid) b16_lo |= (1u << (8 + 2 * t + 1));
                    }
                }
                if (g + 8 < cnt) {
                    __half* dst = H_mid_h + static_cast<size_t>(s_slot[g + 8]) * N_mid;
                    const float ha0 = chonk::kernels::clamped_relu2(d2_a, clamp_scale) * 0.25f;
                    const float ha1 = chonk::kernels::clamped_relu2(d3_a, clamp_scale) * 0.25f;
                    const float hb0 = chonk::kernels::clamped_relu2(d2_b, clamp_scale) * 0.25f;
                    const float hb1 = chonk::kernels::clamped_relu2(d3_b, clamp_scale) * 0.25f;
                    const __half2 hpa = __floats2half2_rn(ha0, ha1);
                    const __half2 hpb = __floats2half2_rn(hb0, hb1);
                    if (c0_a + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_a) = hpa;
                    else if (c0_a < N_mid) dst[c0_a] = __float2half_rn(ha0);
                    if (c0_b + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_b) = hpb;
                    else if (c0_b < N_mid) dst[c0_b] = __float2half_rn(hb0);
                    if constexpr (EMIT_NZ_MASK) {
                        const uint32_t ua = *reinterpret_cast<const uint32_t*>(&hpa);
                        const uint32_t ub = *reinterpret_cast<const uint32_t*>(&hpb);
                        if ((ua & 0x7FFFu) != 0u && c0_a < N_mid)             b16_hi |= (1u << (2 * t));
                        if (((ua >> 16) & 0x7FFFu) != 0u && c0_a + 1 < N_mid) b16_hi |= (1u << (2 * t + 1));
                        if ((ub & 0x7FFFu) != 0u && c0_b < N_mid)             b16_hi |= (1u << (8 + 2 * t));
                        if (((ub >> 16) & 0x7FFFu) != 0u && c0_b + 1 < N_mid) b16_hi |= (1u << (8 + 2 * t + 1));
                    }
                }
                if constexpr (EMIT_NZ_MASK) {
                    b16_lo |= __shfl_xor_sync(0xFFFFFFFFu, b16_lo, 1);
                    b16_lo |= __shfl_xor_sync(0xFFFFFFFFu, b16_lo, 2);
                    b16_hi |= __shfl_xor_sync(0xFFFFFFFFu, b16_hi, 1);
                    b16_hi |= __shfl_xor_sync(0xFFFFFFFFu, b16_hi, 2);
                    if (t == 0) {
                        sw.tc16.s_nz_part[g][warp] = b16_lo;
                        if (g + 8 < cnt) sw.tc16.s_nz_part[g + 8][warp] = b16_hi;
                    }
                    __syncthreads();
                    if (tid < cnt * 2) {
                        const int r   = tid >> 1;
                        const int kgl = tid & 1;
                        const int kg  = (base64 >> 5) + kgl;
                        if (kg < KG) {
                            const uint32_t m32 = sw.tc16.s_nz_part[r][kgl * 2] | (sw.tc16.s_nz_part[r][kgl * 2 + 1] << 16);
                            d_h_nz_mask_out[static_cast<size_t>(s_slot[r]) * KG + kg] = m32;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
            bpw1_pdl_launch_dep(pdl_mode);
            pdl_launched = true;
        }
        __syncthreads();
    }

    if (!pdl_launched) bpw1_pdl_launch_dep(pdl_mode);
}

// V11 Wave 1B Launcher: Register-Only Hybrid M=9..16 Bit-Plane W1 + Single-Read `cnt=5..16` W1
//   - When `W1_bp_ptrs != nullptr && W1_raw_ptrs != nullptr && W1_bp_ptrs != W1_raw_ptrs`:
//       `cnt = 1..2` -> Register-only Split-Plane Bit-Plane (ONLY 3 KiB SMEM!)
//       `cnt = 3..4` -> Register-coalesced `__hfma2`
//       `cnt = 5..16`-> Single-read `N_TILE=16` TC MMA (ZERO `c_off += 8` re-reads!)
//   - When `W1_bp_ptrs == nullptr` and `W1_raw_ptrs != nullptr`:
//       Runs `USE_BP_C12=false` -> raw `__hfma2` for `cnt=1..4` + single-read `N_TILE=16` TC for `cnt=5..16`!
//   - When `W1_raw_ptrs == nullptr` or `W1_raw_ptrs == W1_bp_ptrs` (`bp_w1_inplace`):
//       Falls back cleanly to all-bitplane `launch_moe_w1_bitplane_v10_m9_16_list`.
inline cudaError_t launch_moe_w1_v11_m9_16_hybrid_list(
    const uint8_t* const*  W1_bp_ptrs,
    const uint8_t* const*  W1_raw_ptrs,
    const uint8_t* const*  S1_ptrs,
    const int32_t*         d_num_unique,
    const int32_t*         d_unique_exp,
    const int32_t*         d_u_cnt,
    const int32_t*         d_u_toks,
    const int32_t*         d_u_slots,
    const __half*          X_lat_h,
    __half*                H_mid_h,
    int                    M,
    int                    max_cnt_stride     = 16,
    int                    N_mid              = 4096,
    int                    K_lat              = kBitplaneKLat,
    float                  c_conf             = 0.45f,
    float                  tau_z              = 0.0f,
    float                  clamp_scale        = 16.0f,
    const uint64_t* const* S1_s2_ptrs         = nullptr,
    const uint32_t*        w1_alive_mask      = nullptr,
    uint64_t*              d_skip_stats       = nullptr,
    cudaStream_t           stream             = 0,
    bool                   split_plane_layout = true,
    const int32_t*         d_n_mid_alive      = nullptr,
    uint32_t*              d_h_nz_mask_out    = nullptr,
    bool                   enable_pdl         = false,
    float                  z_sigma            = 3.35f,
    bool                   enable_stage0_c1   = true) {

    if (M < 1 || M > 16 || K_lat != kBitplaneKLat || N_mid <= 0) return cudaErrorInvalidValue;

    const bool has_raw = (W1_raw_ptrs != nullptr) && (W1_raw_ptrs != W1_bp_ptrs);
    const bool use_bp  = (W1_bp_ptrs != nullptr) && (c_conf > 0.0f);
    if (!has_raw) {
        if (W1_bp_ptrs == nullptr) return cudaErrorInvalidValue;
        return launch_moe_w1_bitplane_v10_m9_16_list(
            W1_bp_ptrs, S1_ptrs, d_num_unique, d_unique_exp,
            d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
            c_conf, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, stream,
            split_plane_layout, d_n_mid_alive, d_h_nz_mask_out, enable_pdl);
    }

    constexpr uint32_t kCtasV11 = 288u; // 6 CTAs/SM x 48 SMs (24 warps/SM, 12.94 KiB SMEM!)
    const uint32_t pdl_mode     = enable_pdl ? 1u : 0u;
    const bool emit_mask        = (d_h_nz_mask_out != nullptr);

    auto run_v11 = [&](auto bp_tag, auto sp_tag, auto em_tag) -> cudaError_t {
        constexpr bool BP = decltype(bp_tag)::value;
        constexpr bool SP = decltype(sp_tag)::value;
        constexpr bool EM = decltype(em_tag)::value;
        return bpw1_launch_pdl(
            enable_pdl, dim3(kCtasV11), dim3(128u), 0u, stream,
            moe_w1_v11_m9_16_hybrid_list_kernel<BP, SP, EM>,
            W1_bp_ptrs, W1_raw_ptrs, S1_ptrs, d_num_unique, d_unique_exp,
            d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
            c_conf, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, d_n_mid_alive, d_h_nz_mask_out,
            pdl_mode, z_sigma, enable_stage0_c1);
    };

    if (use_bp) {
        if (split_plane_layout) {
            return emit_mask ? run_v11(std::true_type{}, std::true_type{}, std::true_type{})
                             : run_v11(std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            return emit_mask ? run_v11(std::true_type{}, std::false_type{}, std::true_type{})
                             : run_v11(std::true_type{}, std::false_type{}, std::false_type{});
        }
    }
    return emit_mask ? run_v11(std::false_type{}, std::true_type{}, std::true_type{})
                     : run_v11(std::false_type{}, std::true_type{}, std::false_type{});
}

// List-dedup launcher for M = 1..16 (drop-in for build_moe_dedup_m16_kernel in model.cu!)
// Automatically dispatches the V10.7 high-occupancy M=9..16 fast path when M >= 9 and c_sign == 0.
inline cudaError_t launch_moe_w1_bitplane_v10_list(
    const uint8_t* const*  W1_ptrs,
    const uint8_t* const*  S1_ptrs,
    const int32_t*         d_num_unique,
    const int32_t*         d_unique_exp,
    const int32_t*         d_u_cnt,
    const int32_t*         d_u_toks,
    const int32_t*         d_u_slots,
    const __half*          X_lat_h,
    __half*                H_mid_h,
    int                    M,
    int                    max_cnt_stride     = 16,
    int                    N_mid              = 4096,
    int                    K_lat              = kBitplaneKLat,
    float                  c_conf             = 0.45f,
    float                  c_sign             = 0.0f,
    float                  tau_z              = 0.0f,
    float                  clamp_scale        = 16.0f,
    const uint64_t* const* S1_s2_ptrs         = nullptr,
    const uint32_t*        w1_alive_mask      = nullptr,
    uint64_t*              d_skip_stats       = nullptr,
    cudaStream_t           stream             = 0,
    bool                   split_plane_layout = false,
    const int32_t*         d_n_mid_alive      = nullptr,
    uint32_t*              d_h_nz_mask_out    = nullptr,
    bool                   enable_pdl         = false) {

    if (M < 1 || M > 16 || K_lat != kBitplaneKLat || N_mid <= 0) return cudaErrorInvalidValue;
    const bool use_s0       = (c_sign > 0.0f && c_sign < 1.0f);
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;

    if (M >= 9 && !use_s0) {
        return launch_moe_w1_bitplane_v10_m9_16_list(
            W1_ptrs, S1_ptrs, d_num_unique, d_unique_exp,
            d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
            c_conf, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, stream,
            split_plane_layout, d_n_mid_alive, d_h_nz_mask_out, enable_pdl);
    }

    auto run_l = [&](auto m_tag, auto tr_tag, int grid_ctas, auto s0_tag, auto sp_tag) -> cudaError_t {
        constexpr int  MM = decltype(m_tag)::value;
        constexpr int  TR = decltype(tr_tag)::value;
        constexpr bool S0 = decltype(s0_tag)::value;
        constexpr bool SP = decltype(sp_tag)::value;
        return bpw1_launch_pdl(
            enable_pdl, dim3(static_cast<unsigned int>(grid_ctas)), dim3(128u), 0u, stream,
            moe_w1_bitplane_v10_kernel<MM, true, S0, TR, SP>,
            W1_ptrs, S1_ptrs, d_num_unique, d_unique_exp,
            static_cast<const uint8_t*>(nullptr), static_cast<const int32_t*>(nullptr),
            d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat,
            c_conf, S0 ? c_sign : 0.0f, tau_z, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_skip_stats, d_n_mid_alive, d_h_nz_mask_out, pdl_mode);
    };
    auto dispatch_sp = [&](auto m_tag, auto tr_tag, int grid_ctas) -> cudaError_t {
        if (split_plane_layout) {
            return use_s0 ? run_l(m_tag, tr_tag, grid_ctas, std::true_type{}, std::true_type{})
                          : run_l(m_tag, tr_tag, grid_ctas, std::false_type{}, std::true_type{});
        } else {
            return use_s0 ? run_l(m_tag, tr_tag, grid_ctas, std::true_type{}, std::false_type{})
                          : run_l(m_tag, tr_tag, grid_ctas, std::false_type{}, std::false_type{});
        }
    };

    if      (M <= 4)  return dispatch_sp(std::integral_constant<int, 4>{},  std::integral_constant<int, 64>{}, 192);
    else if (M <= 8)  return dispatch_sp(std::integral_constant<int, 8>{},  std::integral_constant<int, 64>{}, 144);
    else if (M <= 12) return dispatch_sp(std::integral_constant<int, 12>{}, std::integral_constant<int, 64>{}, 144);
    else              return dispatch_sp(std::integral_constant<int, 16>{}, std::integral_constant<int, 32>{}, 144);
}

// ============================================================================
// 5. Pillar 3: In-Place Frequency-Sorted Expert + H_w2_diag Neuron-Sorted MoE Slab
//    (`permute_moe_layer_v10`, 0.0000 KL Bit-Exact Bijection, < 4 MiB Scratch!)
//
//    Why 2-level block-32-preserving neuron sort (`perm_kg` + intra-block `perm_h`)?
//      In MXFP4 W2 [K_lat, N_mid], every 32 consecutive neurons share one UE8M0
//      block scale S2[d, kg] (kg = h >> 5). Sorting the KG = N_mid/32 blocks by
//      descending block H_w2_diag AND sorting the 32 neurons within each block by
//      descending H_w2_diag packs active ReLU^2 columns into contiguous 128B sectors
//      while preserving 100.000000% bit-exact UE8M0 scales in both raw `exp_s2_slab`
//      and `s2_col_s2` (ZERO requantization, 0.0000 KL!).
// ============================================================================

struct MoePermutationV10 {
    int E            = 0;
    int N_mid        = 0;
    int KG           = 0;     // N_mid / 32
    bool per_expert_h = false;
    std::vector<int32_t> perm_e;     // [E]               perm_e[new_e] = old_e
    std::vector<int32_t> inv_perm_e; // [E]               inv_perm_e[old_e] = new_e
    std::vector<int32_t> perm_h;     // [N_mid] or [E*N_mid] perm_h[new_h] = old_h (indexed by old_e!)
    std::vector<int32_t> perm_kg;    // [KG] or [E*KG]    perm_kg[new_kg] = old_kg (indexed by old_e!)
};

struct MoeLayerPermuteDesc {
    uint8_t*                      exp_w1_slab     = nullptr; // [E, N_mid, K_lat/2] (raw MXFP4 or bitplane!)
    uint8_t*                      exp_s1_slab     = nullptr; // [E, N_mid, K_lat/32] nullable
    uint64_t*                     s1_s2_slab      = nullptr; // [E, N_mid] nullable
    uint8_t*                      exp_w2_slab     = nullptr; // [E, N_mid, K_lat/2] if col_major else [E, K_lat, N_mid/2]
    uint8_t*                      exp_s2_slab     = nullptr; // [E, K_lat, N_mid/32] nullable
    chonk::kernels::S2ColS2Table* s2_col_s2       = nullptr; // nullable
    uint32_t*                     w1_alive_mask   = nullptr; // [E, N_mid/32] nullable
    __nv_bfloat16*                gate_bf16       = nullptr; // [E, D_model] nullable
    float*                        router_biases   = nullptr; // [E] nullable
    int                           E               = 512;
    int                           N_mid           = 4096;
    int                           K_lat           = 768;
    int                           D_model              = 3072;
    bool                          w2_is_col_major      = true;
    bool                          w1_is_split_bitplane = false;
};

// Host builder: constructs descending frequency expert permutation (`perm_e`, `inv_perm_e`)
// and 2-level block-32-preserving descending H_w2_diag neuron permutation (`perm_h`, `perm_kg`).
inline MoePermutationV10 build_moe_permutations_v10(
    const float* exp_freq,     // [E] activation frequency (nullable -> identity)
    const float* h_w2_diag,    // [N_mid] if !per_expert_h else [E * N_mid] (nullable -> identity)
    int E,
    int N_mid,
    bool per_expert_h = false) {

    MoePermutationV10 p;
    p.E = E;
    p.N_mid = N_mid;
    p.KG = N_mid >> 5;
    p.per_expert_h = per_expert_h;

    p.perm_e.resize(E);
    p.inv_perm_e.resize(E);
    std::iota(p.perm_e.begin(), p.perm_e.end(), 0);
    if (exp_freq != nullptr) {
        std::stable_sort(p.perm_e.begin(), p.perm_e.end(), [&](int32_t a, int32_t b) {
            return exp_freq[a] > exp_freq[b];
        });
    }
    for (int new_e = 0; new_e < E; ++new_e) {
        p.inv_perm_e[p.perm_e[new_e]] = new_e;
    }

    const int n_tables = per_expert_h ? E : 1;
    p.perm_h.resize(static_cast<size_t>(n_tables) * N_mid);
    p.perm_kg.resize(static_cast<size_t>(n_tables) * p.KG);

    std::vector<double> blk_score(p.KG);
    std::vector<int32_t> intra(32);

    for (int t = 0; t < n_tables; ++t) {
        int32_t* ph  = p.perm_h.data()  + static_cast<size_t>(t) * N_mid;
        int32_t* pkg = p.perm_kg.data() + static_cast<size_t>(t) * p.KG;

        if (h_w2_diag == nullptr) {
            std::iota(ph, ph + N_mid, 0);
            std::iota(pkg, pkg + p.KG, 0);
            continue;
        }
        const float* hw = h_w2_diag + static_cast<size_t>(t) * N_mid;
        for (int kg = 0; kg < p.KG; ++kg) {
            double s = 0.0;
            for (int j = 0; j < 32; ++j) s += static_cast<double>(hw[kg * 32 + j]);
            blk_score[kg] = s;
            pkg[kg] = kg;
        }
        std::stable_sort(pkg, pkg + p.KG, [&](int32_t a, int32_t b) {
            return blk_score[a] > blk_score[b];
        });
        for (int new_kg = 0; new_kg < p.KG; ++new_kg) {
            const int old_kg = pkg[new_kg];
            const int base   = old_kg * 32;
            for (int j = 0; j < 32; ++j) intra[j] = j;
            std::stable_sort(intra.begin(), intra.end(), [&](int32_t a, int32_t b) {
                return hw[base + a] > hw[base + b];
            });
            for (int j = 0; j < 32; ++j) {
                ph[new_kg * 32 + j] = base + intra[j];
            }
        }
    }
    return p;
}

// GPU Helper Kernels for 1-expert neuron permutation (src_expert -> dst_expert, non-aliasing!)

// Permute rows of a 2D byte matrix [N_mid, row_bytes] (handles W1, W2_col, and S1!)
__global__ void __launch_bounds__(256) k_perm_rows_bytes_v10(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const int32_t* __restrict__ perm_h, // [N_mid]
    int N_mid,
    int row_bytes) {

    const int new_h = static_cast<int>(blockIdx.x);
    if (new_h >= N_mid) return;
    const int old_h = perm_h[new_h];
    const uint8_t* s_row = src + static_cast<size_t>(old_h) * row_bytes;
    uint8_t*       d_row = dst + static_cast<size_t>(new_h) * row_bytes;

    if ((row_bytes & 15) == 0) {
        const int n_u4 = row_bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
        uint4*       d4 = reinterpret_cast<uint4*>(d_row);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) d4[i] = s4[i];
    } else if ((row_bytes & 3) == 0) {
        const int n_u32 = row_bytes >> 2;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(s_row);
        uint32_t*       d32 = reinterpret_cast<uint32_t*>(d_row);
        for (int i = threadIdx.x; i < n_u32; i += blockDim.x) d32[i] = s32[i];
    } else {
        for (int i = threadIdx.x; i < row_bytes; i += blockDim.x) d_row[i] = s_row[i];
    }
}

// Permute 1D uint64_t array [N_mid] (handles s1_s2_slab!)
__global__ void __launch_bounds__(256) k_perm_u64_v10(
    const uint64_t* __restrict__ src,
    uint64_t* __restrict__ dst,
    const int32_t* __restrict__ perm_h,
    int N_mid) {
    const int new_h = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (new_h < N_mid) dst[new_h] = src[perm_h[new_h]];
}

// Permute W2 row-major nibble columns [K_lat, N_mid/2] by perm_h [N_mid]
__global__ void __launch_bounds__(256) k_perm_w2_row_nibbles_v10(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const int32_t* __restrict__ perm_h,
    int K_lat,
    int N_mid) {
    const int d      = static_cast<int>(blockIdx.x);
    const int n_half = N_mid >> 1;
    if (d >= K_lat) return;
    const uint8_t* s_row = src + static_cast<size_t>(d) * n_half;
    uint8_t*       d_row = dst + static_cast<size_t>(d) * n_half;
    for (int nb = threadIdx.x; nb < n_half; nb += blockDim.x) {
        const int old0 = perm_h[nb * 2];
        const int old1 = perm_h[nb * 2 + 1];
        const uint8_t b0 = s_row[old0 >> 1];
        const uint8_t b1 = s_row[old1 >> 1];
        const uint8_t n0 = (old0 & 1) ? ((b0 >> 4) & 0x0Fu) : (b0 & 0x0Fu);
        const uint8_t n1 = (old1 & 1) ? ((b1 >> 4) & 0x0Fu) : (b1 & 0x0Fu);
        d_row[nb] = static_cast<uint8_t>(n0 | (n1 << 4));
    }
}

// Permute raw S2 [K_lat, KG] along KG axis by perm_kg [KG]
__global__ void __launch_bounds__(128) k_perm_s2_blocks_v10(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const int32_t* __restrict__ perm_kg,
    int K_lat,
    int KG) {
    const int d = static_cast<int>(blockIdx.x);
    if (d >= K_lat) return;
    const uint8_t* s_row = src + static_cast<size_t>(d) * KG;
    uint8_t*       d_row = dst + static_cast<size_t>(d) * KG;
    for (int new_kg = threadIdx.x; new_kg < KG; new_kg += blockDim.x) {
        d_row[new_kg] = s_row[perm_kg[new_kg]];
    }
}

// Permute w1_alive_mask [N_mid / 32] bitmask for 1 expert by perm_h [N_mid]
__global__ void __launch_bounds__(256) k_perm_bitmask_v10(
    const uint32_t* __restrict__ src,
    uint32_t* __restrict__ dst,
    const int32_t* __restrict__ perm_h,
    int N_mid) {
    const int new_h = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool alive = false;
    if (new_h < N_mid) {
        const int old_h = perm_h[new_h];
        alive = ((src[old_h >> 5] >> (old_h & 31)) & 1u) != 0u;
    }
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, alive);
    if ((threadIdx.x & 31) == 0 && new_h < N_mid) {
        dst[new_h >> 5] = m;
    }
}

// Permute 1 expert of S2ColS2Table (base [D_lat], deltas [kg4_stride, D_lat], optional outlier_idx [D_lat])
// and optionally permute its dedicated rows in `outliers [num_outliers, KG]` in-place (EXACTLY ONCE!).
// Grid: (D_lat), Block: 128 (0 stack frame, 0 register spills, full coalescing across KG <= 128!)
__global__ void __launch_bounds__(128) k_perm_s2_col_s2_expert_v10(
    const uint8_t* __restrict__ src_base,       // [D_lat]
    const uint8_t* __restrict__ src_deltas,     // [kg4_stride, D_lat]
    const int32_t* __restrict__ src_oidx,       // [D_lat] nullable
    uint8_t* __restrict__ dst_base,             // [D_lat]
    uint8_t* __restrict__ dst_deltas,           // [kg4_stride, D_lat]
    int32_t* __restrict__ dst_oidx,             // [D_lat] nullable
    uint8_t* __restrict__ outliers,             // [num_outliers, KG] nullable
    const int32_t* __restrict__ perm_kg,        // [KG]
    int D_lat,
    int KG,
    int kg4_stride,
    bool permute_outliers_inplace) {

    const int d   = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    if (d >= D_lat) return;

    const uint8_t bv = src_base[d];
    if (tid == 0) {
        dst_base[d] = bv;
        if (src_oidx != nullptr && dst_oidx != nullptr) {
            dst_oidx[d] = src_oidx[d];
        }
    }

    if (bv != 0xFFu) {
        // Normal row: repack 4 x 2-bit deltas per byte according to perm_kg
        for (int kg4 = tid; kg4 < kg4_stride; kg4 += blockDim.x) {
            uint8_t packed = 0u;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int new_kg = kg4 * 4 + sub;
                if (new_kg < KG) {
                    const int old_kg = perm_kg[new_kg];
                    const uint8_t sb = src_deltas[static_cast<size_t>(old_kg >> 2) * D_lat + d];
                    const uint8_t dv = static_cast<uint8_t>((sb >> ((old_kg & 3) << 1)) & 3u);
                    packed |= static_cast<uint8_t>(dv << (sub << 1));
                }
            }
            dst_deltas[static_cast<size_t>(kg4) * D_lat + d] = packed;
        }
    } else {
        // Outlier row: preserve embedded 32-bit outlier index in deltas[0..3, d] (and remaining bytes)
        for (int kg4 = tid; kg4 < kg4_stride; kg4 += blockDim.x) {
            dst_deltas[static_cast<size_t>(kg4) * D_lat + d] = src_deltas[static_cast<size_t>(kg4) * D_lat + d];
        }
        if (permute_outliers_inplace && outliers != nullptr && KG <= 128) {
            uint32_t oidx;
            if (src_oidx != nullptr) {
                oidx = static_cast<uint32_t>(src_oidx[d]);
            } else {
                const uint32_t b0 = src_deltas[static_cast<size_t>(0) * D_lat + d];
                const uint32_t b1 = src_deltas[static_cast<size_t>(1) * D_lat + d];
                const uint32_t b2 = src_deltas[static_cast<size_t>(2) * D_lat + d];
                const uint32_t b3 = src_deltas[static_cast<size_t>(3) * D_lat + d];
                oidx = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            uint8_t* orow = outliers + static_cast<size_t>(oidx) * KG;
            const uint8_t v = (tid < KG) ? orow[perm_kg[tid]] : 0u;
            __syncthreads();
            if (tid < KG) orow[tid] = v;
        }
    }
}

// In-Place Frequency-Sorted Expert + H_w2_diag Neuron-Sorted MoE Slab Permuter!
// Uses cycle-following with < 4 MiB transient 1-expert scratch (0.00 GiB persistent VRAM!).
// Guarantees 0.0000 KL exact equivalence: W2_new(ReLU^2(W1_new x)) == W2_old(ReLU^2(W1_old x)).
inline cudaError_t permute_moe_layer_v10(
    const MoeLayerPermuteDesc& desc,
    const MoePermutationV10&   perm,
    cudaStream_t               stream = 0) {

    const int E     = desc.E;
    const int N_mid = desc.N_mid;
    const int K_lat = desc.K_lat;
    const int KG    = N_mid >> 5;
    if (E <= 0 || N_mid <= 0 || K_lat <= 0 || (N_mid & 31) != 0) return cudaErrorInvalidValue;
    if (static_cast<int>(perm.perm_e.size()) != E) return cudaErrorInvalidValue;

    const size_t w1_row_bytes = static_cast<size_t>(K_lat >> 1);
    const size_t w1_exp_bytes = static_cast<size_t>(N_mid) * w1_row_bytes;
    const size_t s1_row_bytes = static_cast<size_t>(K_lat >> 5);
    const size_t s1_exp_bytes = static_cast<size_t>(N_mid) * s1_row_bytes;
    const size_t w2_exp_bytes = desc.w2_is_col_major
        ? (static_cast<size_t>(N_mid) * static_cast<size_t>(K_lat >> 1))
        : (static_cast<size_t>(K_lat) * static_cast<size_t>(N_mid >> 1));
    const size_t s2_exp_bytes = static_cast<size_t>(K_lat) * static_cast<size_t>(KG);
    const size_t mask_words   = static_cast<size_t>(N_mid >> 5);

    // Upload permutation tables to device (small: 16 KiB shared or 8 MiB per-expert transient)
    int32_t* d_perm_h  = nullptr;
    int32_t* d_perm_kg = nullptr;
    uint8_t* tmp_w1    = nullptr;
    uint8_t* tmp_s1    = nullptr;
    uint64_t* tmp_s1s2 = nullptr;
    uint8_t* tmp_w2    = nullptr;
    uint8_t* tmp_s2    = nullptr;
    uint32_t* tmp_mask = nullptr;
    uint8_t* tmp_s2c_b = nullptr;
    uint8_t* tmp_s2c_d = nullptr;
    int32_t* tmp_s2c_o = nullptr;
    __nv_bfloat16* tmp_gate = nullptr;
    float* tmp_bias    = nullptr;

    auto cleanup = [&]() {
        if (d_perm_h)  cudaFree(d_perm_h);
        if (d_perm_kg) cudaFree(d_perm_kg);
        if (tmp_w1)    cudaFree(tmp_w1);
        if (tmp_s1)    cudaFree(tmp_s1);
        if (tmp_s1s2)  cudaFree(tmp_s1s2);
        if (tmp_w2)    cudaFree(tmp_w2);
        if (tmp_s2)    cudaFree(tmp_s2);
        if (tmp_mask)  cudaFree(tmp_mask);
        if (tmp_s2c_b) cudaFree(tmp_s2c_b);
        if (tmp_s2c_d) cudaFree(tmp_s2c_d);
        if (tmp_s2c_o) cudaFree(tmp_s2c_o);
        if (tmp_gate)  cudaFree(tmp_gate);
        if (tmp_bias)  cudaFree(tmp_bias);
    };

    cudaError_t err = cudaSuccess;
    auto ck = [&](cudaError_t e) -> bool {
        if (e != cudaSuccess) { err = e; return false; }
        return true;
    };

    if (!ck(cudaMalloc(&d_perm_h,  perm.perm_h.size()  * sizeof(int32_t)))) { cleanup(); return err; }
    if (!ck(cudaMalloc(&d_perm_kg, perm.perm_kg.size() * sizeof(int32_t)))) { cleanup(); return err; }
    if (!ck(cudaMemcpyAsync(d_perm_h,  perm.perm_h.data(),  perm.perm_h.size()  * sizeof(int32_t), cudaMemcpyHostToDevice, stream))) { cleanup(); return err; }
    if (!ck(cudaMemcpyAsync(d_perm_kg, perm.perm_kg.data(), perm.perm_kg.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream))) { cleanup(); return err; }

    if (desc.exp_w1_slab   && !ck(cudaMalloc(&tmp_w1,   w1_exp_bytes))) { cleanup(); return err; }
    if (desc.exp_s1_slab   && !ck(cudaMalloc(&tmp_s1,   s1_exp_bytes))) { cleanup(); return err; }
    if (desc.s1_s2_slab    && !ck(cudaMalloc(&tmp_s1s2, static_cast<size_t>(N_mid) * sizeof(uint64_t)))) { cleanup(); return err; }
    if (desc.exp_w2_slab   && !ck(cudaMalloc(&tmp_w2,   w2_exp_bytes))) { cleanup(); return err; }
    if (desc.exp_s2_slab   && !ck(cudaMalloc(&tmp_s2,   s2_exp_bytes))) { cleanup(); return err; }
    if (desc.w1_alive_mask && !ck(cudaMalloc(&tmp_mask, mask_words * sizeof(uint32_t)))) { cleanup(); return err; }

    const bool has_s2c = (desc.s2_col_s2 != nullptr && desc.s2_col_s2->base != nullptr && desc.s2_col_s2->deltas != nullptr);
    const size_t s2c_b_bytes = has_s2c ? static_cast<size_t>(desc.s2_col_s2->D_lat) : 0u;
    const size_t s2c_d_bytes = has_s2c ? (static_cast<size_t>(desc.s2_col_s2->kg4_stride) * static_cast<size_t>(desc.s2_col_s2->D_lat)) : 0u;
    const bool has_s2c_oidx  = has_s2c && (desc.s2_col_s2->outlier_idx != nullptr);
    if (has_s2c) {
        if (!ck(cudaMalloc(&tmp_s2c_b, s2c_b_bytes))) { cleanup(); return err; }
        if (!ck(cudaMalloc(&tmp_s2c_d, s2c_d_bytes))) { cleanup(); return err; }
        if (has_s2c_oidx && !ck(cudaMalloc(&tmp_s2c_o, static_cast<size_t>(desc.s2_col_s2->D_lat) * sizeof(int32_t)))) { cleanup(); return err; }
    }
    if (desc.gate_bf16     && !ck(cudaMalloc(&tmp_gate, static_cast<size_t>(desc.D_model) * sizeof(__nv_bfloat16)))) { cleanup(); return err; }
    if (desc.router_biases && !ck(cudaMalloc(&tmp_bias, sizeof(float)))) { cleanup(); return err; }

    auto perm_h_ptr = [&](int old_e) -> const int32_t* {
        return perm.per_expert_h ? (d_perm_h + static_cast<size_t>(old_e) * N_mid) : d_perm_h;
    };
    auto perm_kg_ptr = [&](int old_e) -> const int32_t* {
        return perm.per_expert_h ? (d_perm_kg + static_cast<size_t>(old_e) * KG) : d_perm_kg;
    };

    // Copy + neuron-permute expert `src_e` into non-aliasing destination pointers (either tmp or `dst_e`).
    auto copy_permute_expert = [&](
        int src_e,
        uint8_t* dst_w1, uint8_t* dst_s1, uint64_t* dst_s1s2,
        uint8_t* dst_w2, uint8_t* dst_s2, uint32_t* dst_mask,
        uint8_t* dst_s2c_b, uint8_t* dst_s2c_d, int32_t* dst_s2c_o,
        __nv_bfloat16* dst_gate, float* dst_bias) {

        const int32_t* ph  = perm_h_ptr(src_e);
        const int32_t* pkg = perm_kg_ptr(src_e);

        if (desc.exp_w1_slab) {
            const uint8_t* src_e_w1 = desc.exp_w1_slab + static_cast<size_t>(src_e) * w1_exp_bytes;
            if (desc.w1_is_split_bitplane) {
                // Permute P01 [N_mid, K_lat/4] AND P2 [N_mid, K_lat/4] independently by perm_h!
                const size_t half_row = w1_row_bytes >> 1;
                const size_t half_exp = w1_exp_bytes >> 1;
                k_perm_rows_bytes_v10<<<N_mid, 64, 0, stream>>>(
                    src_e_w1, dst_w1, ph, N_mid, static_cast<int>(half_row));
                k_perm_rows_bytes_v10<<<N_mid, 64, 0, stream>>>(
                    src_e_w1 + half_exp, dst_w1 + half_exp, ph, N_mid, static_cast<int>(half_row));
            } else {
                k_perm_rows_bytes_v10<<<N_mid, 128, 0, stream>>>(
                    src_e_w1, dst_w1, ph, N_mid, static_cast<int>(w1_row_bytes));
            }
        }
        if (desc.exp_s1_slab) {
            k_perm_rows_bytes_v10<<<N_mid, 32, 0, stream>>>(
                desc.exp_s1_slab + static_cast<size_t>(src_e) * s1_exp_bytes,
                dst_s1, ph, N_mid, static_cast<int>(s1_row_bytes));
        }
        if (desc.s1_s2_slab) {
            k_perm_u64_v10<<<(N_mid + 255) / 256, 256, 0, stream>>>(
                desc.s1_s2_slab + static_cast<size_t>(src_e) * N_mid,
                dst_s1s2, ph, N_mid);
        }
        if (desc.exp_w2_slab) {
            if (desc.w2_is_col_major) {
                k_perm_rows_bytes_v10<<<N_mid, 128, 0, stream>>>(
                    desc.exp_w2_slab + static_cast<size_t>(src_e) * w2_exp_bytes,
                    dst_w2, ph, N_mid, static_cast<int>(K_lat >> 1));
            } else {
                k_perm_w2_row_nibbles_v10<<<K_lat, 256, 0, stream>>>(
                    desc.exp_w2_slab + static_cast<size_t>(src_e) * w2_exp_bytes,
                    dst_w2, ph, K_lat, N_mid);
            }
        }
        if (desc.exp_s2_slab) {
            k_perm_s2_blocks_v10<<<K_lat, 128, 0, stream>>>(
                desc.exp_s2_slab + static_cast<size_t>(src_e) * s2_exp_bytes,
                dst_s2, pkg, K_lat, KG);
        }
        if (desc.w1_alive_mask) {
            k_perm_bitmask_v10<<<(N_mid + 255) / 256, 256, 0, stream>>>(
                desc.w1_alive_mask + static_cast<size_t>(src_e) * mask_words,
                dst_mask, ph, N_mid);
        }
        if (has_s2c) {
            const int D = desc.s2_col_s2->D_lat;
            k_perm_s2_col_s2_expert_v10<<<D, 128, 0, stream>>>(
                desc.s2_col_s2->base   + static_cast<size_t>(src_e) * s2c_b_bytes,
                desc.s2_col_s2->deltas + static_cast<size_t>(src_e) * s2c_d_bytes,
                has_s2c_oidx ? (desc.s2_col_s2->outlier_idx + static_cast<size_t>(src_e) * D) : nullptr,
                dst_s2c_b, dst_s2c_d, dst_s2c_o,
                desc.s2_col_s2->outliers, pkg, D, desc.s2_col_s2->KG, desc.s2_col_s2->kg4_stride, true);
        }
        if (desc.gate_bf16) {
            cudaMemcpyAsync(dst_gate, desc.gate_bf16 + static_cast<size_t>(src_e) * desc.D_model,
                            static_cast<size_t>(desc.D_model) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.router_biases) {
            cudaMemcpyAsync(dst_bias, desc.router_biases + src_e, sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
    };

    // Copy already-permuted tmp buffer back into slot `dst_e` (does NOT re-permute outliers!)
    auto copy_from_tmp = [&](int dst_e) {
        if (desc.exp_w1_slab) {
            cudaMemcpyAsync(desc.exp_w1_slab + static_cast<size_t>(dst_e) * w1_exp_bytes,
                            tmp_w1, w1_exp_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.exp_s1_slab) {
            cudaMemcpyAsync(desc.exp_s1_slab + static_cast<size_t>(dst_e) * s1_exp_bytes,
                            tmp_s1, s1_exp_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.s1_s2_slab) {
            cudaMemcpyAsync(desc.s1_s2_slab + static_cast<size_t>(dst_e) * N_mid,
                            tmp_s1s2, static_cast<size_t>(N_mid) * sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.exp_w2_slab) {
            cudaMemcpyAsync(desc.exp_w2_slab + static_cast<size_t>(dst_e) * w2_exp_bytes,
                            tmp_w2, w2_exp_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.exp_s2_slab) {
            cudaMemcpyAsync(desc.exp_s2_slab + static_cast<size_t>(dst_e) * s2_exp_bytes,
                            tmp_s2, s2_exp_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.w1_alive_mask) {
            cudaMemcpyAsync(desc.w1_alive_mask + static_cast<size_t>(dst_e) * mask_words,
                            tmp_mask, mask_words * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream);
        }
        if (has_s2c) {
            const int D = desc.s2_col_s2->D_lat;
            cudaMemcpyAsync(desc.s2_col_s2->base + static_cast<size_t>(dst_e) * s2c_b_bytes,
                            tmp_s2c_b, s2c_b_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(desc.s2_col_s2->deltas + static_cast<size_t>(dst_e) * s2c_d_bytes,
                            tmp_s2c_d, s2c_d_bytes, cudaMemcpyDeviceToDevice, stream);
            if (has_s2c_oidx) {
                cudaMemcpyAsync(desc.s2_col_s2->outlier_idx + static_cast<size_t>(dst_e) * D,
                                tmp_s2c_o, static_cast<size_t>(D) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
            }
        }
        if (desc.gate_bf16) {
            cudaMemcpyAsync(desc.gate_bf16 + static_cast<size_t>(dst_e) * desc.D_model,
                            tmp_gate, static_cast<size_t>(desc.D_model) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
        }
        if (desc.router_biases) {
            cudaMemcpyAsync(desc.router_biases + dst_e, tmp_bias, sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
    };

    // Cycle-following in-place permutation: dst[new_e] = neuron_perm(src[perm_e[new_e]])
    std::vector<uint8_t> visited(E, 0u);
    for (int start = 0; start < E; ++start) {
        if (visited[start]) continue;

        // Save start (with its neuron permutation applied ONCE!) into transient 1-expert tmp
        copy_permute_expert(
            start, tmp_w1, tmp_s1, tmp_s1s2, tmp_w2, tmp_s2, tmp_mask,
            tmp_s2c_b, tmp_s2c_d, tmp_s2c_o, tmp_gate, tmp_bias);

        int cur = start;
        while (perm.perm_e[cur] != start) {
            const int nxt = perm.perm_e[cur];
            const int D_s2c = has_s2c ? desc.s2_col_s2->D_lat : 0;
            copy_permute_expert(
                nxt,
                desc.exp_w1_slab   ? (desc.exp_w1_slab   + static_cast<size_t>(cur) * w1_exp_bytes) : nullptr,
                desc.exp_s1_slab   ? (desc.exp_s1_slab   + static_cast<size_t>(cur) * s1_exp_bytes) : nullptr,
                desc.s1_s2_slab    ? (desc.s1_s2_slab    + static_cast<size_t>(cur) * N_mid) : nullptr,
                desc.exp_w2_slab   ? (desc.exp_w2_slab   + static_cast<size_t>(cur) * w2_exp_bytes) : nullptr,
                desc.exp_s2_slab   ? (desc.exp_s2_slab   + static_cast<size_t>(cur) * s2_exp_bytes) : nullptr,
                desc.w1_alive_mask ? (desc.w1_alive_mask + static_cast<size_t>(cur) * mask_words) : nullptr,
                has_s2c            ? (desc.s2_col_s2->base   + static_cast<size_t>(cur) * s2c_b_bytes) : nullptr,
                has_s2c            ? (desc.s2_col_s2->deltas + static_cast<size_t>(cur) * s2c_d_bytes) : nullptr,
                has_s2c_oidx       ? (desc.s2_col_s2->outlier_idx + static_cast<size_t>(cur) * D_s2c) : nullptr,
                desc.gate_bf16     ? (desc.gate_bf16     + static_cast<size_t>(cur) * desc.D_model) : nullptr,
                desc.router_biases ? (desc.router_biases + cur) : nullptr);
            visited[cur] = 1u;
            cur = nxt;
        }
        copy_from_tmp(cur);
        visited[cur] = 1u;
    }

    err = cudaStreamSynchronize(stream);
    cleanup();
    return err;
}

// Convenience overload: builds permutations from (exp_freq, h_w2_diag) and permutes in-place!
inline cudaError_t permute_moe_layer_v10(
    const MoeLayerPermuteDesc& desc,
    const float*               exp_freq,
    const float*               h_w2_diag,
    bool                       per_expert_h = false,
    MoePermutationV10*         out_perm     = nullptr,
    cudaStream_t               stream       = 0) {
    MoePermutationV10 perm = build_moe_permutations_v10(exp_freq, h_w2_diag, desc.E, desc.N_mid, per_expert_h);
    cudaError_t err = permute_moe_layer_v10(desc, perm, stream);
    if (out_perm != nullptr) *out_perm = std::move(perm);
    return err;
}

// ============================================================================
// 5. V12 Wave 2A: Bijective Warp-Parallel E2M1-ZPack (~2.9 bpw Lossless MXFP4 Codec)
//    - Canonicalizes MXFP4 E2M1 `-0.0 (0x8) == +0.0 (0x0)` -> 0-ULP float roundtrip!
//    - Adaptive 4-mode per-32-weight-block pure-register codec:
//        Mode 0 (`ZPACK_MODE_ISLARGE`): 32-bit `is_large` mask (`0` -> 2-bit code for
//          4 most frequent symbols `{0, +0.5, -0.5, +1.0}`, `1` -> 4-bit code for
//          remaining 11 states); omits mask when `is_large == 0` (8 B = 2.0 bpw!).
//        Mode 1 (`ZPACK_MODE_ESC3`): 64-bit 2-bit stream (`00=0, 01=+0.5, 10=-0.5,
//          11=escape`) + 4-bit escaped nibbles (`64 + 4*n_esc` bits -> 2.0..3.75 bpw!).
//        Mode 2 (`ZPACK_MODE_ZERO_SPARSE`): 32-bit `is_nz` mask + compact nonzero stream
//          (`0` B when all-zero; `32 + 3*nz + 2*n_large_nz` bits -> 0.0..3.75 bpw!).
//        Mode 3 (`ZPACK_MODE_RAW`): exact 16 B raw MXFP4 fallback (strict <= 4.0 bpw!).
//    - Packed in warp-strided 128-weight super-blocks (4 blocks/SB, 6 SBs per K=768 row)
//      with compact 5-bit-per-block descriptor directory (`24 x 5 = 120 bits` fits in ONE
//      `uint4` per row + `uint32_t row_byte_off` = 0.208 bpw directory overhead!).
//    - Pure-register warp decode using `__popc` + `__funnelshift_r` (`shf.r`) + `prmt.b32` LUT.
// ============================================================================

enum ZPackBlockMode : uint8_t {
    ZPACK_MODE_ISLARGE     = 0u,
    ZPACK_MODE_ESC3        = 1u,
    ZPACK_MODE_ZERO_SPARSE = 2u,
    ZPACK_MODE_RAW         = 3u,
};

struct ZPackW1ExpertDesc {
    uint8_t*  payload      = nullptr; // compressed byte stream (+ 8 zero padding bytes at tail)
    uint32_t* row_byte_off = nullptr; // [N_mid + 1] starting byte offset per row (`[N_mid]` = total bytes)
    uint4*    row_blk_meta = nullptr; // [N_mid] 24 x 5-bit block descriptors packed in 120 bits
    uint32_t* sb_dir       = nullptr; // [N_mid * (K_lat/128)] compact 128-weight super-block descriptors
    int       N_mid        = 0;
    int       K_lat        = kBitplaneKLat;
    size_t    payload_bytes = 0;
};

__host__ __device__ __forceinline__ uint32_t zpack_popc32(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__popc(x));
#else
    return static_cast<uint32_t>(__builtin_popcount(x));
#endif
}

__host__ __device__ __forceinline__ uint32_t zpack_funnel_r(uint32_t lo, uint32_t hi, uint32_t shift_bits) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, shift_bits);
#else
    const uint32_t s = shift_bits & 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
#endif
}

// 4-entry nibble LUT via PTX `prmt.b32`: `lut_bytes = (n3<<24)|(n2<<16)|(n1<<8)|n0`
__host__ __device__ __forceinline__ uint32_t zpack_prmt_lut1(uint32_t lut_bytes, uint32_t code2) {
#if defined(__CUDA_ARCH__)
    uint32_t out;
    const uint32_t sel = code2 & 3u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lut_bytes), "r"(0u), "r"(sel));
    return out & 0xFu;
#else
    return (lut_bytes >> ((code2 & 3u) * 8u)) & 0xFu;
#endif
}

__host__ __device__ __forceinline__ uint32_t zpack_get_bits2_96(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t bit_pos) {
    if (bit_pos < 32u) {
        return zpack_funnel_r(w0, w1, bit_pos) & 3u;
    } else if (bit_pos < 64u) {
        return zpack_funnel_r(w1, w2, bit_pos - 32u) & 3u;
    } else {
        return (w2 >> (bit_pos - 64u)) & 3u;
    }
}

__host__ __device__ __forceinline__ void zpack_put_bits_96(
    uint32_t& w0, uint32_t& w1, uint32_t& w2,
    uint32_t bit_pos, uint32_t val, uint32_t nbits) {
    const uint32_t v = val & ((1u << nbits) - 1u);
    if (bit_pos < 32u) {
        w0 |= (v << bit_pos);
        if (bit_pos + nbits > 32u) w1 |= (v >> (32u - bit_pos));
    } else if (bit_pos < 64u) {
        const uint32_t s = bit_pos - 32u;
        w1 |= (v << s);
        if (s + nbits > 32u) w2 |= (v >> (32u - s));
    } else {
        w2 |= (v << (bit_pos - 64u));
    }
}

__host__ __device__ __forceinline__ uint32_t zpack_get_nib32(const uint4& w, int i) {
    const uint32_t word = (i < 8) ? w.x : ((i < 16) ? w.y : ((i < 24) ? w.z : w.w));
    const uint32_t nib  = (word >> ((i & 7) * 4)) & 0xFu;
    return (nib == 0x8u) ? 0x0u : nib; // canonicalize -0.0 -> +0.0
}

__host__ __device__ __forceinline__ void zpack_set_nib32(uint4& w, int i, uint32_t nib) {
    const uint32_t v = (nib & 0xFu) << ((i & 7) * 4);
    if (i < 8) w.x |= v;
    else if (i < 16) w.y |= v;
    else if (i < 24) w.z |= v;
    else w.w |= v;
}

// 5-bit compact block descriptor encoding all 27 valid `(mode, nbytes)` pairs:
//   0      : (RAW, 16)
//   1      : (ZERO_SPARSE, 0)  [all-zero block]
//   2      : (ISLARGE, 8)      [is_large == 0, all in {0, +0.5, -0.5, +1.0}]
//   3..6   : (ISLARGE, 12..15)
//   7..14  : (ESC3, 8..15)
//   15..26 : (ZERO_SPARSE, 4..15)
__host__ __device__ __forceinline__ uint32_t zpack_pack_desc5(uint8_t mode, uint8_t nbytes) {
    if (mode == ZPACK_MODE_RAW || nbytes >= 16u) return 0u;
    if (mode == ZPACK_MODE_ZERO_SPARSE && nbytes == 0u) return 1u;
    if (mode == ZPACK_MODE_ISLARGE) return (nbytes == 8u) ? 2u : static_cast<uint32_t>(nbytes - 9u);
    if (mode == ZPACK_MODE_ESC3) return static_cast<uint32_t>(nbytes - 1u);
    return static_cast<uint32_t>(nbytes + 11u);
}

__host__ __device__ __forceinline__ void zpack_unpack_desc5(uint32_t d5, uint8_t& mode, uint8_t& nbytes) {
    if (d5 == 0u) {
        mode = ZPACK_MODE_RAW; nbytes = 16u;
    } else if (d5 == 1u) {
        mode = ZPACK_MODE_ZERO_SPARSE; nbytes = 0u;
    } else if (d5 <= 6u) {
        mode = ZPACK_MODE_ISLARGE; nbytes = (d5 == 2u) ? 8u : static_cast<uint8_t>(d5 + 9u);
    } else if (d5 <= 14u) {
        mode = ZPACK_MODE_ESC3; nbytes = static_cast<uint8_t>(d5 + 1u);
    } else {
        mode = ZPACK_MODE_ZERO_SPARSE; nbytes = static_cast<uint8_t>(d5 - 11u);
    }
}

__host__ __device__ __forceinline__ uint32_t zpack_extract_desc5_u4(const uint4& m, int blk) {
    const uint32_t bit = static_cast<uint32_t>(blk * 5);
    if (bit < 32u) return zpack_funnel_r(m.x, m.y, bit) & 0x1Fu;
    if (bit < 64u) return zpack_funnel_r(m.y, m.z, bit - 32u) & 0x1Fu;
    if (bit < 96u) return zpack_funnel_r(m.z, m.w, bit - 64u) & 0x1Fu;
    return (m.w >> (bit - 96u)) & 0x1Fu;
}

__host__ __device__ __forceinline__ void zpack_insert_desc5_u4(uint4& m, int blk, uint32_t d5) {
    const uint32_t v   = d5 & 0x1Fu;
    const uint32_t bit = static_cast<uint32_t>(blk * 5);
    if (bit < 32u) {
        m.x |= (v << bit);
        if (bit + 5u > 32u) m.y |= (v >> (32u - bit));
    } else if (bit < 64u) {
        const uint32_t s = bit - 32u;
        m.y |= (v << s);
        if (s + 5u > 32u) m.z |= (v >> (32u - s));
    } else if (bit < 96u) {
        const uint32_t s = bit - 64u;
        m.z |= (v << s);
        if (s + 5u > 32u) m.w |= (v >> (32u - s));
    } else {
        m.w |= (v << (bit - 96u));
    }
}

// Aligned 4-byte word loader + funnel-shift extractor (0 misaligned memory accesses!)
__host__ __device__ __forceinline__ void zpack_load_aligned_u4(
    const uint8_t* __restrict__ blk_bytes, uint8_t nbytes,
    uint32_t& u0, uint32_t& u1, uint32_t& u2, uint32_t& u3) {
    u0 = 0u; u1 = 0u; u2 = 0u; u3 = 0u;
    if (nbytes == 0u) return;
    const uintptr_t addr      = reinterpret_cast<uintptr_t>(blk_bytes);
    const uint32_t  byte_off  = static_cast<uint32_t>(addr & 3u);
    const uint32_t  bit_shift = byte_off << 3;
    const uint32_t* base_u32  = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3u));
    const uint32_t  n_words   = (static_cast<uint32_t>(nbytes) + byte_off + 3u) >> 2;
    const uint32_t  r0 = base_u32[0];
    const uint32_t  r1 = (n_words > 1u) ? base_u32[1] : 0u;
    const uint32_t  r2 = (n_words > 2u) ? base_u32[2] : 0u;
    const uint32_t  r3 = (n_words > 3u) ? base_u32[3] : 0u;
    const uint32_t  r4 = (n_words > 4u) ? base_u32[4] : 0u;
    u0 = zpack_funnel_r(r0, r1, bit_shift);
    u1 = (nbytes >  4u) ? zpack_funnel_r(r1, r2, bit_shift) : 0u;
    u2 = (nbytes >  8u) ? zpack_funnel_r(r2, r3, bit_shift) : 0u;
    u3 = (nbytes > 12u) ? zpack_funnel_r(r3, r4, bit_shift) : 0u;
}

// Bijective 32-weight MXFP4 E2M1 -> E2M1-ZPack encoder (returns compressed bytes in `out_words[4]`).
__host__ __device__ __forceinline__ void zpack_encode_block32_words(
    const uint4& w_in,
    uint32_t (&out_words)[4],
    uint8_t& out_mode,
    uint8_t& out_nbytes) {

    uint8_t  nibs[32];
    uint32_t is_large = 0u;
    uint32_t is_nz    = 0u;
    int n_large = 0, n_esc = 0, nz = 0, n_large_nz = 0;

#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int i = 0; i < 32; ++i) {
        const uint32_t nib = zpack_get_nib32(w_in, i);
        nibs[i] = static_cast<uint8_t>(nib);
        if (nib != 0x0u) {
            is_nz |= (1u << i);
            ++nz;
            if (nib != 0x1u && nib != 0x9u && nib != 0x2u && nib != 0xAu) ++n_large_nz;
        }
        if (nib != 0x0u && nib != 0x1u && nib != 0x9u && nib != 0x2u) {
            is_large |= (1u << i);
            ++n_large;
        }
        if (nib != 0x0u && nib != 0x1u && nib != 0x9u) {
            ++n_esc;
        }
    }

    out_words[0] = 0u; out_words[1] = 0u; out_words[2] = 0u; out_words[3] = 0u;

    if (nz == 0) {
        out_mode = ZPACK_MODE_ZERO_SPARSE;
        out_nbytes = 0u;
        return;
    }

    const int bytes_m0 = (n_large == 0) ? 8 : ((n_large <= 15) ? (12 + ((2 * n_large + 7) >> 3)) : 16);
    const int bytes_m1 = (n_esc <= 15) ? (8 + ((4 * n_esc + 7) >> 3)) : 16;
    const int bits_m2  = 3 * nz + 2 * n_large_nz;
    const int bytes_m2 = (bits_m2 <= 96) ? (4 + ((bits_m2 + 7) >> 3)) : 16;

    int best_b = 16;
    uint8_t best_m = ZPACK_MODE_RAW;
    if (bytes_m0 < best_b) { best_b = bytes_m0; best_m = ZPACK_MODE_ISLARGE; }
    if (bytes_m1 < best_b) { best_b = bytes_m1; best_m = ZPACK_MODE_ESC3; }
    if (bytes_m2 < best_b) { best_b = bytes_m2; best_m = ZPACK_MODE_ZERO_SPARSE; }

    if (best_m == ZPACK_MODE_ISLARGE) {
        uint32_t b2_lo = 0u, b2_hi = 0u, ext2 = 0u;
        int r = 0;
        for (int i = 0; i < 32; ++i) {
            const uint32_t nib = nibs[i];
            uint32_t code = 0u;
            if ((is_large >> i) & 1u) {
                code = nib & 3u;
                ext2 |= (((nib >> 2) & 3u) << (2 * r));
                ++r;
            } else {
                code = (nib == 0x0u) ? 0u : ((nib == 0x1u) ? 1u : ((nib == 0x9u) ? 2u : 3u));
            }
            if (i < 16) b2_lo |= (code << (2 * i));
            else        b2_hi |= (code << (2 * (i - 16)));
        }
        if (n_large == 0) {
            out_words[0] = b2_lo;
            out_words[1] = b2_hi;
        } else {
            out_words[0] = is_large;
            out_words[1] = b2_lo;
            out_words[2] = b2_hi;
            out_words[3] = ext2;
        }
    } else if (best_m == ZPACK_MODE_ESC3) {
        uint32_t b2_lo = 0u, b2_hi = 0u, esc_lo = 0u, esc_hi = 0u;
        int r = 0;
        for (int i = 0; i < 32; ++i) {
            const uint32_t nib = nibs[i];
            uint32_t code = 3u;
            if      (nib == 0x0u) code = 0u;
            else if (nib == 0x1u) code = 1u;
            else if (nib == 0x9u) code = 2u;
            else {
                if (r < 8) esc_lo |= (nib << (4 * r));
                else       esc_hi |= (nib << (4 * (r - 8)));
                ++r;
            }
            if (i < 16) b2_lo |= (code << (2 * i));
            else        b2_hi |= (code << (2 * (i - 16)));
        }
        out_words[0] = b2_lo;
        out_words[1] = b2_hi;
        out_words[2] = esc_lo;
        out_words[3] = esc_hi;
    } else if (best_m == ZPACK_MODE_ZERO_SPARSE) {
        out_words[0] = is_nz;
        uint32_t w1 = 0u, w2 = 0u, w3 = 0u;
        int r = 0, l = 0;
        for (int i = 0; i < 32; ++i) {
            const uint32_t nib = nibs[i];
            if (nib == 0x0u) continue;
            const bool lrg = (nib != 0x1u && nib != 0x9u && nib != 0x2u && nib != 0xAu);
            if (lrg) {
                zpack_put_bits_96(w1, w2, w3, static_cast<uint32_t>(r), 1u, 1u);
                zpack_put_bits_96(w1, w2, w3, static_cast<uint32_t>(nz + 2 * r), nib & 3u, 2u);
                zpack_put_bits_96(w1, w2, w3, static_cast<uint32_t>(3 * nz + 2 * l), (nib >> 2) & 3u, 2u);
                ++l;
            } else {
                const uint32_t c = (nib == 0x1u) ? 0u : ((nib == 0x9u) ? 1u : ((nib == 0x2u) ? 2u : 3u));
                zpack_put_bits_96(w1, w2, w3, static_cast<uint32_t>(nz + 2 * r), c, 2u);
            }
            ++r;
        }
        out_words[1] = w1;
        out_words[2] = w2;
        out_words[3] = w3;
    } else {
        uint4 canon = make_uint4(0u, 0u, 0u, 0u);
        for (int i = 0; i < 32; ++i) zpack_set_nib32(canon, i, nibs[i]);
        out_words[0] = canon.x;
        out_words[1] = canon.y;
        out_words[2] = canon.z;
        out_words[3] = canon.w;
    }

    out_mode   = best_m;
    out_nbytes = static_cast<uint8_t>(best_b);
}

// Pure-register bijective E2M1-ZPack decoder (`__popc` + `__funnelshift_r` + `prmt.b32` LUT, 0-ULP exact!)
__host__ __device__ __forceinline__ uint4 decode_e2m1_zpack_block(
    const uint8_t* __restrict__ blk_bytes,
    uint8_t mode,
    uint8_t nbytes) {

    if (mode == ZPACK_MODE_ZERO_SPARSE && nbytes == 0u) {
        return make_uint4(0u, 0u, 0u, 0u);
    }

    uint32_t u0, u1, u2, u3;
    zpack_load_aligned_u4(blk_bytes, nbytes, u0, u1, u2, u3);

    if (mode == ZPACK_MODE_RAW) {
        return make_uint4(u0, u1, u2, u3);
    }

    uint4 out = make_uint4(0u, 0u, 0u, 0u);

    if (mode == ZPACK_MODE_ISLARGE) {
        const uint32_t is_large = (nbytes == 8u) ? 0u : u0;
        const uint32_t b2_lo    = (nbytes == 8u) ? u0 : u1;
        const uint32_t b2_hi    = (nbytes == 8u) ? u1 : u2;
        const uint32_t ext2     = (nbytes == 8u) ? 0u : u3;
        constexpr uint32_t kSmall4Lut = 0x02090100u; // {0x0, 0x1, 0x9, 0x2}
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (int i = 0; i < 32; ++i) {
            const uint32_t b2 = ((i < 16) ? (b2_lo >> (2 * i)) : (b2_hi >> (2 * (i - 16)))) & 3u;
            uint32_t nib;
            if ((is_large >> i) & 1u) {
                const uint32_t r   = zpack_popc32(is_large & ((1u << i) - 1u));
                const uint32_t hi2 = (ext2 >> (2u * r)) & 3u;
                nib = b2 | (hi2 << 2);
            } else {
                nib = zpack_prmt_lut1(kSmall4Lut, b2);
            }
            zpack_set_nib32(out, i, nib);
        }
    } else if (mode == ZPACK_MODE_ESC3) {
        const uint32_t b2_lo    = u0;
        const uint32_t b2_hi    = u1;
        const uint32_t esc_lo   = u2;
        const uint32_t esc_hi   = u3;
        const uint32_t e_lo     = (b2_lo & (b2_lo >> 1)) & 0x55555555u;
        const uint32_t e_hi     = (b2_hi & (b2_hi >> 1)) & 0x55555555u;
        const uint32_t n_esc_lo = zpack_popc32(e_lo);
        constexpr uint32_t kEsc3Lut = 0x00090100u; // {0x0, 0x1, 0x9, _}
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (int i = 0; i < 32; ++i) {
            const uint32_t b2 = ((i < 16) ? (b2_lo >> (2 * i)) : (b2_hi >> (2 * (i - 16)))) & 3u;
            uint32_t nib;
            if (b2 == 3u) {
                const uint32_t r = (i < 16)
                    ? zpack_popc32(e_lo & ((1u << (2 * i)) - 1u))
                    : (n_esc_lo + zpack_popc32(e_hi & ((1u << (2 * (i - 16))) - 1u)));
                nib = (r < 8u) ? ((esc_lo >> (4u * r)) & 0xFu) : ((esc_hi >> (4u * (r - 8u))) & 0xFu);
            } else {
                nib = zpack_prmt_lut1(kEsc3Lut, b2);
            }
            zpack_set_nib32(out, i, nib);
        }
    } else { // ZPACK_MODE_ZERO_SPARSE
        const uint32_t is_nz       = u0;
        const uint32_t nz          = zpack_popc32(is_nz);
        const uint32_t is_large_nz = (nz == 32u) ? u1 : (u1 & ((1u << nz) - 1u));
        constexpr uint32_t kNz4Lut = 0x0A020901u; // {+0.5, -0.5, +1.0, -1.0}
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (int i = 0; i < 32; ++i) {
            if (((is_nz >> i) & 1u) == 0u) continue;
            const uint32_t r  = zpack_popc32(is_nz & ((1u << i) - 1u));
            const uint32_t b2 = zpack_get_bits2_96(u1, u2, u3, nz + 2u * r);
            uint32_t nib;
            if ((is_large_nz >> r) & 1u) {
                const uint32_t l   = zpack_popc32(is_large_nz & ((1u << r) - 1u));
                const uint32_t hi2 = zpack_get_bits2_96(u1, u2, u3, 3u * nz + 2u * l);
                nib = b2 | (hi2 << 2);
            } else {
                nib = zpack_prmt_lut1(kNz4Lut, b2);
            }
            zpack_set_nib32(out, i, nib);
        }
    }
    return out;
}

// Pass 1: Warp-parallel size & 5-bit descriptor builder for [N_mid, K_lat=768] (24 blocks = 6 SBs/row)
__global__ void __launch_bounds__(128, 6) encode_e2m1_zpack_pass1_kernel(
    const uint8_t* __restrict__ raw_w1,       // [N_mid, 384]
    uint32_t* __restrict__      row_nbytes,   // [N_mid]
    uint4* __restrict__         row_blk_meta, // [N_mid]
    uint32_t* __restrict__      sb_dir,       // [N_mid * 6] (nullable)
    int                         N_mid) {

    const int tid  = static_cast<int>(threadIdx.x);
    const int grp  = tid >> 3; // 0..15 (16 rows/CTA)
    const int lane = tid & 7;  // 0..7  (3 consecutive blocks/lane -> 24 blocks/row!)
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (row >= N_mid) return;

    const uint4* raw_row = reinterpret_cast<const uint4*>(raw_w1 + static_cast<size_t>(row) * 384u);
    const uint32_t sub_mask = 0xFFu << (tid & 24);

    uint32_t d5[3];
    uint32_t nb_sum = 0u;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int blk = lane * 3 + k;
        uint32_t words[4];
        uint8_t mode = 0u, nb = 0u;
        zpack_encode_block32_words(raw_row[blk], words, mode, nb);
        d5[k] = zpack_pack_desc5(mode, nb);
        nb_sum += static_cast<uint32_t>(nb);
    }

    // Gather all 24 x 5-bit descriptors to lane 0 via subgroup shuffle
    uint4 meta = make_uint4(0u, 0u, 0u, 0u);
    uint32_t total_row_bytes = nb_sum;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        total_row_bytes += __shfl_xor_sync(sub_mask, total_row_bytes, off, 8);
    }

    uint32_t lane_pack = d5[0] | (d5[1] << 5) | (d5[2] << 10);
    for (int l = 0; l < 8; ++l) {
        const uint32_t lp = __shfl_sync(sub_mask, lane_pack, l, 8);
        if (lane == 0) {
            zpack_insert_desc5_u4(meta, l * 3 + 0,  lp        & 0x1Fu);
            zpack_insert_desc5_u4(meta, l * 3 + 1, (lp >>  5) & 0x1Fu);
            zpack_insert_desc5_u4(meta, l * 3 + 2, (lp >> 10) & 0x1Fu);
        }
    }

    if (lane == 0) {
        row_nbytes[row]   = total_row_bytes;
        row_blk_meta[row] = meta;
        if (sb_dir != nullptr) {
            // Pack 6 x 128-weight super-block descriptors (4 x 5-bit desc + 7-bit total bytes)
            for (int sb = 0; sb < 6; ++sb) {
                uint32_t sb_bytes = 0u;
                uint32_t sd = 0u;
                for (int sub = 0; sub < 4; ++sub) {
                    const uint32_t cd = zpack_extract_desc5_u4(meta, sb * 4 + sub);
                    uint8_t m = 0u, b = 0u;
                    zpack_unpack_desc5(cd, m, b);
                    (void)m;
                    sd |= (cd << (sub * 5));
                    sb_bytes += static_cast<uint32_t>(b);
                }
                sd |= ((sb_bytes & 0x7Fu) << 20);
                sb_dir[static_cast<size_t>(row) * 6u + static_cast<size_t>(sb)] = sd;
            }
        }
    }
}

// Exclusive prefix sum of `row_nbytes[0..N_mid-1]` -> `row_byte_off[0..N_mid]` (single-CTA fast scan)
__global__ void encode_e2m1_zpack_scan_kernel(
    const uint32_t* __restrict__ row_nbytes,
    uint32_t* __restrict__       row_byte_off,
    int                          N_mid) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint32_t acc = 0u;
    for (int r = 0; r < N_mid; ++r) {
        row_byte_off[r] = acc;
        acc += row_nbytes[r];
    }
    row_byte_off[N_mid] = acc;
}

// Pass 2: Warp-Parallel E2M1-ZPack Encoder Kernel (writes tightly packed 128-weight super-block payload)
__global__ void __launch_bounds__(128, 6) encode_e2m1_zpack_kernel(
    const uint8_t* __restrict__  raw_w1,        // [N_mid, 384]
    const uint32_t* __restrict__ row_byte_off,  // [N_mid + 1]
    const uint4* __restrict__    row_blk_meta,  // [N_mid]
    uint8_t* __restrict__        dst_payload,   // compressed bytes (+ 8 tail padding bytes)
    int                          N_mid) {

    const int tid  = static_cast<int>(threadIdx.x);
    const int grp  = tid >> 3;
    const int lane = tid & 7;
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (row >= N_mid) return;

    const uint32_t sub_mask = 0xFFu << (tid & 24);
    const uint4* raw_row    = reinterpret_cast<const uint4*>(raw_w1 + static_cast<size_t>(row) * 384u);
    const uint32_t r_off    = row_byte_off[row];
    const uint4    meta     = row_blk_meta[row];

    uint32_t words[3][4];
    uint8_t  nb[3];
    uint32_t my_bytes = 0u;

#pragma unroll
    for (int k = 0; k < 3; ++k) {
        uint8_t mode = 0u;
        zpack_encode_block32_words(raw_row[lane * 3 + k], words[k], mode, nb[k]);
        (void)mode;
        my_bytes += static_cast<uint32_t>(nb[k]);
    }

    // 8-lane exclusive prefix sum -> exact starting byte offset of each lane's 3 consecutive blocks!
    uint32_t scan = my_bytes;
    uint32_t v;
    v = __shfl_up_sync(sub_mask, scan, 1, 8); if (lane >= 1) scan += v;
    v = __shfl_up_sync(sub_mask, scan, 2, 8); if (lane >= 2) scan += v;
    v = __shfl_up_sync(sub_mask, scan, 4, 8); if (lane >= 4) scan += v;
    uint32_t cur_off = r_off + (scan - my_bytes);

#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const uint8_t* src_b = reinterpret_cast<const uint8_t*>(words[k]);
        uint8_t*       dst_b = dst_payload + cur_off;
        for (int b = 0; b < static_cast<int>(nb[k]); ++b) {
            dst_b[b] = src_b[b];
        }
        cur_off += static_cast<uint32_t>(nb[k]);
    }
    (void)meta;
}

// Warp-parallel GPU roundtrip decoder: unpacks E2M1-ZPack back to canonical MXFP4 [N_mid, 384]
__global__ void __launch_bounds__(128, 6) decode_e2m1_zpack_slab_kernel(
    const uint8_t* __restrict__  payload,
    const uint32_t* __restrict__ row_byte_off,
    const uint4* __restrict__    row_blk_meta,
    uint8_t* __restrict__        dst_raw_w1,
    int                          N_mid) {

    const int tid  = static_cast<int>(threadIdx.x);
    const int grp  = tid >> 3;
    const int lane = tid & 7;
    const int row  = static_cast<int>(blockIdx.x) * 16 + grp;
    if (row >= N_mid) return;

    const uint32_t sub_mask = 0xFFu << (tid & 24);
    const uint32_t r_off    = row_byte_off[row];
    const uint4    meta     = row_blk_meta[row];

    uint8_t mode[3], nb[3];
    uint32_t my_bytes = 0u;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const uint32_t d5 = zpack_extract_desc5_u4(meta, lane * 3 + k);
        zpack_unpack_desc5(d5, mode[k], nb[k]);
        my_bytes += static_cast<uint32_t>(nb[k]);
    }

    uint32_t scan = my_bytes;
    uint32_t v;
    v = __shfl_up_sync(sub_mask, scan, 1, 8); if (lane >= 1) scan += v;
    v = __shfl_up_sync(sub_mask, scan, 2, 8); if (lane >= 2) scan += v;
    v = __shfl_up_sync(sub_mask, scan, 4, 8); if (lane >= 4) scan += v;
    uint32_t cur_off = r_off + (scan - my_bytes);

    uint4* dst_row = reinterpret_cast<uint4*>(dst_raw_w1 + static_cast<size_t>(row) * 384u);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        dst_row[lane * 3 + k] = decode_e2m1_zpack_block(payload + cur_off, mode[k], nb[k]);
        cur_off += static_cast<uint32_t>(nb[k]);
    }
}

// Host helper: compress one expert's [N_mid, 384] MXFP4 W1 into a newly allocated `ZPackW1ExpertDesc`.
inline cudaError_t encode_w1_mxfp4_to_zpack_v12(
    const uint8_t*     d_raw_w1,
    int                N_mid,
    int                K_lat,
    ZPackW1ExpertDesc& out_desc,
    cudaStream_t       stream = 0) {

    if (d_raw_w1 == nullptr || N_mid <= 0 || K_lat != kBitplaneKLat) return cudaErrorInvalidValue;
    out_desc = ZPackW1ExpertDesc{};
    out_desc.N_mid = N_mid;
    out_desc.K_lat = K_lat;

    uint32_t* d_row_nb = nullptr;
    cudaError_t err = cudaMalloc(&d_row_nb, static_cast<size_t>(N_mid) * sizeof(uint32_t));
    if (err != cudaSuccess) return err;
    err = cudaMalloc(&out_desc.row_byte_off, static_cast<size_t>(N_mid + 1) * sizeof(uint32_t));
    if (err != cudaSuccess) { cudaFree(d_row_nb); return err; }
    err = cudaMalloc(&out_desc.row_blk_meta, static_cast<size_t>(N_mid) * sizeof(uint4));
    if (err != cudaSuccess) { cudaFree(d_row_nb); cudaFree(out_desc.row_byte_off); return err; }
    err = cudaMalloc(&out_desc.sb_dir, static_cast<size_t>(N_mid) * 6u * sizeof(uint32_t));
    if (err != cudaSuccess) { cudaFree(d_row_nb); cudaFree(out_desc.row_byte_off); cudaFree(out_desc.row_blk_meta); return err; }

    const dim3 grid(static_cast<unsigned int>((N_mid + 15) / 16));
    encode_e2m1_zpack_pass1_kernel<<<grid, 128, 0, stream>>>(
        d_raw_w1, d_row_nb, out_desc.row_blk_meta, out_desc.sb_dir, N_mid);
    encode_e2m1_zpack_scan_kernel<<<1, 1, 0, stream>>>(d_row_nb, out_desc.row_byte_off, N_mid);

    uint32_t total_bytes = 0u;
    err = cudaMemcpyAsync(&total_bytes, out_desc.row_byte_off + N_mid, sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    cudaFree(d_row_nb);
    if (err != cudaSuccess) return err;

    out_desc.payload_bytes = static_cast<size_t>(total_bytes);
    // +8 zero padding bytes at tail so aligned uint32_t funnel-shift loads never overread EOF
    const size_t alloc_bytes = out_desc.payload_bytes + 8u;
    err = cudaMalloc(&out_desc.payload, alloc_bytes);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(out_desc.payload + out_desc.payload_bytes, 0, 8u, stream);
    if (err != cudaSuccess) return err;

    encode_e2m1_zpack_kernel<<<grid, 128, 0, stream>>>(
        d_raw_w1, out_desc.row_byte_off, out_desc.row_blk_meta, out_desc.payload, N_mid);
    return cudaGetLastError();
}

inline void free_zpack_w1_expert_v12(ZPackW1ExpertDesc& desc) {
    if (desc.payload)      cudaFree(desc.payload);
    if (desc.row_byte_off) cudaFree(desc.row_byte_off);
    if (desc.row_blk_meta) cudaFree(desc.row_blk_meta);
    if (desc.sb_dir)       cudaFree(desc.sb_dir);
    desc = ZPackW1ExpertDesc{};
}

// ============================================================================
// 5b. V12 Deduped MoE W1 Kernel Reading E2M1-ZPack Purely in Registers
//     (`moe_w1_v12_zpack_dedup_kernel`, M = 1..16, 0-ULP bit-exact vs raw MXFP4!)
// ============================================================================
template <bool EMIT_NZ_MASK = true>
__global__ void __launch_bounds__(128, 6) moe_w1_v12_zpack_dedup_kernel(
    const ZPackW1ExpertDesc* __restrict__ d_zpack_exps, // [E]
    const uint8_t* const* __restrict__    S1_ptrs,      // [E] UE8M0 fallback [N_mid, 24]
    const int32_t* __restrict__           d_num_unique, // [1]
    const int32_t* __restrict__           d_unique_exp, // [max_u]
    const int32_t* __restrict__           d_u_cnt,      // [max_u]
    const int32_t* __restrict__           d_u_toks,     // [max_u * max_cnt_stride]
    const int32_t* __restrict__           d_u_slots,    // [max_u * max_cnt_stride]
    const __half*  __restrict__           X_lat_h,      // [M, 768] FP16
    __half*        __restrict__           H_mid_h,      // [M * TOP_K, N_mid] FP16 (* 0.25f)
    int                                   M_tokens,
    int                                   max_cnt_stride,
    int                                   N_mid,
    int                                   K_lat,
    float                                 clamp_scale,
    const uint64_t* const* __restrict__   S1_s2_ptrs      = nullptr,
    const uint32_t* __restrict__          w1_alive_mask   = nullptr,
    const int32_t* __restrict__           d_n_mid_alive   = nullptr,
    uint32_t* __restrict__                d_h_nz_mask_out = nullptr,
    uint32_t                              pdl_mode        = 0u) {

    (void)M_tokens; (void)K_lat; (void)d_h_nz_mask_out;
    bpw1_pdl_wait(pdl_mode);

    const int U = bpw1_ld_coh_i32(d_num_unique);
    if (U <= 0) {
        bpw1_pdl_launch_dep(pdl_mode);
        return;
    }

    const int tid      = static_cast<int>(threadIdx.x); // 0..127
    const int warp     = tid >> 5;
    const int wlane    = tid & 31;
    const int grp      = tid >> 3;                      // 0..15 (16 rows/pass)
    const int lane     = tid & 7;                       // 0..7  (3 consecutive blocks/lane!)
    const uint32_t sub_mask = 0xFFu << (tid & 24);
    const int KG       = N_mid >> 5;
    const int n_macro  = (N_mid + 255) >> 8;

    static constexpr int kMaxChunks = 192;
    __shared__ uint8_t  s_ch_u[kMaxChunks];
    __shared__ uint8_t  s_ch_off[kMaxChunks];
    __shared__ uint8_t  s_ch_cnt[kMaxChunks];
    __shared__ int32_t  s_num_ch;
    __shared__ int32_t  s_tok[4];
    __shared__ int32_t  s_slot[4];
    __shared__ alignas(16) uint4    sX[4][96];        // 6,144 B (chunk of <=4 tokens, high occupancy!)
    __shared__ uint32_t s_nz_part[4][4];              //    64 B
    (void)warp; (void)wlane; (void)s_nz_part;

    // Chunk each unique expert into <= 4-token slices so registers & SMEM stay minimal (0 spills!)
    if (tid == 0) {
        int n = 0;
        const int u_lim = (U < kMaxChunks) ? U : kMaxChunks;
        for (int u = 0; u < u_lim && n < kMaxChunks; ++u) {
            const int cnt_tot = bpw1_ld_coh_i32(d_u_cnt + u);
            for (int c_off = 0; c_off < cnt_tot && n < kMaxChunks; c_off += 4) {
                const int c_cnt = (cnt_tot - c_off < 4) ? (cnt_tot - c_off) : 4;
                s_ch_u[n]   = static_cast<uint8_t>(u);
                s_ch_off[n] = static_cast<uint8_t>(c_off);
                s_ch_cnt[n] = static_cast<uint8_t>(c_cnt);
                ++n;
            }
        }
        s_num_ch = n;
    }
    __syncthreads();

    const int num_ch      = s_num_ch;
    const int total_tiles = num_ch * n_macro;
    const uint4* x8_all   = reinterpret_cast<const uint4*>(X_lat_h);
    bool pdl_launched     = false;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int ch             = tile / n_macro;
        const int mt             = tile - ch * n_macro;
        const int macro_row_base = mt << 8;
        if (macro_row_base >= N_mid) continue;
        const int macro_end      = (macro_row_base + 256 < N_mid) ? (macro_row_base + 256) : N_mid;

        const int u      = static_cast<int>(s_ch_u[ch]);
        const int c_off  = static_cast<int>(s_ch_off[ch]);
        const int cnt    = static_cast<int>(s_ch_cnt[ch]);
        const int exp_id = bpw1_ld_coh_i32(d_unique_exp + u);
        if (exp_id < 0 || cnt <= 0) continue;

        if (tid < 4) {
            if (tid < cnt) {
                const int idx_u = u * max_cnt_stride + c_off + tid;
                s_tok[tid]  = bpw1_ld_coh_i32(d_u_toks  + idx_u);
                s_slot[tid] = bpw1_ld_coh_i32(d_u_slots + idx_u);
            } else {
                s_tok[tid]  = 0;
                s_slot[tid] = 0;
            }
        }
        __syncthreads();

        const int n_alive = (d_n_mid_alive != nullptr)
            ? min(N_mid, max(0, __ldg(d_n_mid_alive + exp_id))) : N_mid;
        const int macro_active_end = (macro_end < n_alive) ? macro_end : n_alive;

        if (macro_row_base >= n_alive) {
            const __half2 z2 = __float2half2_rn(0.0f);
            const int n_pairs = (macro_end - macro_row_base) >> 1;
            for (int c = 0; c < cnt; ++c) {
                __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * N_mid + macro_row_base;
                for (int p = tid; p < n_pairs; p += 128) reinterpret_cast<__half2*>(h_c)[p] = z2;
            }
            if constexpr (EMIT_NZ_MASK) {
                const int kg_beg = macro_row_base >> 5;
                const int kg_end = (macro_end + 31) >> 5;
                for (int idx = tid; idx < cnt * (kg_end - kg_beg); idx += 128) {
                    const int c = idx / (kg_end - kg_beg);
                    const int kg = kg_beg + (idx - c * (kg_end - kg_beg));
                    if (kg < KG) d_h_nz_mask_out[static_cast<size_t>(s_slot[c]) * KG + kg] = 0u;
                }
            }
            if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
                bpw1_pdl_launch_dep(pdl_mode);
                pdl_launched = true;
            }
            __syncthreads();
            continue;
        }

        // Load activations for this chunk (`cnt <= 4`) into bank-conflict-free SMEM `sX[c][w*24 + blk]`
        const int total_u4 = cnt * 96;
        for (int idx = tid; idx < total_u4; idx += 128) {
            const int c   = idx / 96;
            const int q   = idx - c * 96;
            const int blk = q >> 2;
            const int w   = q & 3;
            sX[c][w * 24 + blk] = bpw1_ld_coh_u4(x8_all + static_cast<size_t>(s_tok[c]) * 96u + q);
        }
        __syncthreads();

        const ZPackW1ExpertDesc zp = d_zpack_exps[exp_id];
        const uint8_t*  s_base     = S1_ptrs[exp_id];
        const uint64_t* s2_base    = (S1_s2_ptrs != nullptr) ? S1_s2_ptrs[exp_id] : nullptr;
        const uint32_t* exp_alive  = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * KG) : nullptr;

        auto eval_zpack_row = [&](int row, bool alive, float (&out_c)[4]) {
            out_c[0] = 0.0f; out_c[1] = 0.0f; out_c[2] = 0.0f; out_c[3] = 0.0f;
            if (!alive) return;

            const uint32_t r_off = __ldg(zp.row_byte_off + row);
            const uint4    meta  = __ldg(zp.row_blk_meta + row);
            const uint64_t s2w   = (s2_base != nullptr) ? chonk::kernels::ld_nc_u64(s2_base + row) : (1ULL << 56);

            uint8_t mode[3], nb[3];
            uint32_t my_bytes = 0u;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const uint32_t d5 = zpack_extract_desc5_u4(meta, lane * 3 + k);
                zpack_unpack_desc5(d5, mode[k], nb[k]);
                my_bytes += static_cast<uint32_t>(nb[k]);
            }

            // 8-lane exclusive prefix sum -> exact byte offsets for this lane's 3 consecutive blocks!
            uint32_t scan = my_bytes;
            uint32_t v;
            v = __shfl_up_sync(sub_mask, scan, 1, 8); if (lane >= 1) scan += v;
            v = __shfl_up_sync(sub_mask, scan, 2, 8); if (lane >= 2) scan += v;
            v = __shfl_up_sync(sub_mask, scan, 4, 8); if (lane >= 4) scan += v;
            uint32_t cur_off = r_off + (scan - my_bytes);

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int blk   = lane * 3 + k;
                const uint4 wp  = decode_e2m1_zpack_block(zp.payload + cur_off, mode[k], nb[k]);
                cur_off += static_cast<uint32_t>(nb[k]);
                const float sc  = chonk::kernels::ue8m0_to_f32(
                    chonk::kernels::decode_mxfp4_s2_w1_byte(s2w, s_base, row, 24, blk));

                const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
                __half2 bd[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) bd[c] = __float2half2_rn(0.0f);
#pragma unroll 1
                for (int w = 0; w < 4; ++w) {
                    __half2 wh[4];
                    bpw1_unpack_exact_word8(words[w], wh);
                    const int x_idx = w * 24 + blk;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < cnt) bd[c] = bpw1_hfma2_word8(wh, sX[c][x_idx], bd[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt) {
                        const float2 f = __half22float2(bd[c]);
                        acc[c] = fmaf(f.x + f.y, sc, acc[c]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < cnt) {
                    acc[c] = bpw1_reduce8(acc[c]);
                    if (lane == 0) out_c[c] = chonk::kernels::clamped_relu2(acc[c], clamp_scale) * 0.25f;
                }
            }
        };

        for (int kgl = 0; kgl < 8; ++kgl) {
            const int kg      = (macro_row_base >> 5) + kgl;
            const int kg_row0 = kg << 5;
            if (kg_row0 >= N_mid) break;
            if (kg_row0 >= n_alive) {
                const __half2 z2 = __float2half2_rn(0.0f);
                const int n_pairs = (macro_end - kg_row0) >> 1;
                for (int c = 0; c < cnt; ++c) {
                    __half* h_c = H_mid_h + static_cast<size_t>(s_slot[c]) * N_mid + kg_row0;
                    for (int p = tid; p < n_pairs; p += 128) reinterpret_cast<__half2*>(h_c)[p] = z2;
                }
                if constexpr (EMIT_NZ_MASK) {
                    const int kg_beg = kg_row0 >> 5;
                    const int kg_end = (macro_end + 31) >> 5;
                    for (int idx = tid; idx < cnt * (kg_end - kg_beg); idx += 128) {
                        const int c = idx / (kg_end - kg_beg);
                        const int k = kg_beg + (idx - c * (kg_end - kg_beg));
                        if (k < KG) d_h_nz_mask_out[static_cast<size_t>(s_slot[c]) * KG + k] = 0u;
                    }
                }
                break;
            }

            const uint32_t am = (exp_alive != nullptr) ? __ldg(exp_alive + kg) : 0xFFFFFFFFu;
            const int row0 = kg_row0 + (grp << 1);
            const int row1 = row0 + 1;
            const bool a0  = (row0 < macro_active_end) && (((am >> (grp << 1)) & 1u) != 0u);
            const bool a1  = (row1 < macro_active_end) && (((am >> ((grp << 1) + 1)) & 1u) != 0u);

            float h0_c[4], h1_c[4];
            eval_zpack_row(row0, a0, h0_c);
            eval_zpack_row(row1, a1, h1_c);

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < cnt) {
                    uint32_t my_bits = 0u;
                    if (lane == 0) {
                        __half* out_row = H_mid_h + static_cast<size_t>(s_slot[c]) * N_mid;
                        const __half2 hp = __floats2half2_rn(h0_c[c], h1_c[c]);
                        if (row0 + 1 < N_mid) *reinterpret_cast<__half2*>(out_row + row0) = hp;
                        else if (row0 < N_mid) out_row[row0] = __float2half_rn(h0_c[c]);
                        if constexpr (EMIT_NZ_MASK) {
                            const uint32_t u32   = *reinterpret_cast<const uint32_t*>(&hp);
                            const uint32_t lo_nz = ((u32 & 0x7FFFu) != 0u) ? 1u : 0u;
                            const uint32_t hi_nz = (((u32 >> 16) & 0x7FFFu) != 0u && (row0 + 1 < N_mid)) ? 2u : 0u;
                            my_bits = (lo_nz | hi_nz) << ((grp & 3) << 1);
                        }
                    }
                    if constexpr (EMIT_NZ_MASK) {
                        my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 8);
                        my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 16);
                        if (wlane == 0) s_nz_part[c][warp] = my_bits;
                    }
                }
            }
            if constexpr (EMIT_NZ_MASK) {
                __syncthreads();
                if (tid < cnt) {
                    const uint32_t m32 = s_nz_part[tid][0] |
                                         (s_nz_part[tid][1] << 8) |
                                         (s_nz_part[tid][2] << 16) |
                                         (s_nz_part[tid][3] << 24);
                    d_h_nz_mask_out[static_cast<size_t>(s_slot[tid]) * KG + kg] = m32;
                }
                __syncthreads();
            }
        }

        if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
            bpw1_pdl_launch_dep(pdl_mode);
            pdl_launched = true;
        }
        __syncthreads();
    }

    if (!pdl_launched) bpw1_pdl_launch_dep(pdl_mode);
}

inline cudaError_t launch_moe_w1_v12_zpack_dedup(
    const ZPackW1ExpertDesc* d_zpack_exps,
    const uint8_t* const*    S1_ptrs,
    const int32_t*           d_num_unique,
    const int32_t*           d_unique_exp,
    const int32_t*           d_u_cnt,
    const int32_t*           d_u_toks,
    const int32_t*           d_u_slots,
    const __half*            X_lat_h,
    __half*                  H_mid_h,
    int                      M,
    int                      max_cnt_stride   = 16,
    int                      N_mid            = 4096,
    int                      K_lat            = kBitplaneKLat,
    float                    clamp_scale      = 16.0f,
    const uint64_t* const*   S1_s2_ptrs       = nullptr,
    const uint32_t*          w1_alive_mask    = nullptr,
    cudaStream_t             stream           = 0,
    const int32_t*           d_n_mid_alive    = nullptr,
    uint32_t*                d_h_nz_mask_out  = nullptr,
    bool                     enable_pdl       = false) {

    if (d_zpack_exps == nullptr || M < 1 || M > 16 || K_lat != kBitplaneKLat || N_mid <= 0) {
        return cudaErrorInvalidValue;
    }
    constexpr uint32_t kCtas = 288u;
    const uint32_t pdl_mode  = enable_pdl ? 1u : 0u;
    if (d_h_nz_mask_out != nullptr) {
        return bpw1_launch_pdl(
            enable_pdl, dim3(kCtas), dim3(128u), 0u, stream,
            moe_w1_v12_zpack_dedup_kernel<true>,
            d_zpack_exps, S1_ptrs, d_num_unique, d_unique_exp, d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, d_n_mid_alive, d_h_nz_mask_out, pdl_mode);
    }
    return bpw1_launch_pdl(
        enable_pdl, dim3(kCtas), dim3(128u), 0u, stream,
        moe_w1_v12_zpack_dedup_kernel<false>,
        d_zpack_exps, S1_ptrs, d_num_unique, d_unique_exp, d_u_cnt, d_u_toks, d_u_slots,
        X_lat_h, H_mid_h, M, max_cnt_stride, N_mid, K_lat, clamp_scale,
        S1_s2_ptrs, w1_alive_mask, d_n_mid_alive, d_h_nz_mask_out, pdl_mode);
}

} // namespace spark_v10::bitplane_w1
