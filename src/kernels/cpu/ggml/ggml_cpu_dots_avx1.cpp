// src/kernels/cpu/ggml/ggml_cpu_dots_avx1.cpp - the AVX1 (SSE4.2 + AVX, no AVX2/FMA/F16C) ggml CPU traits
// table for an AVX-only CPU.
//
// The AVX2 / AVX-512 tables (ggml_cpu_dots.c) are built only for CPUs with those features; without a table here
// ggml_get_type_traits_cpu returns nullptr and native_fmt refuses every native expert.  This mirrors Strata,
// where ggml-cpu is built at the ISA floor: the i-quant rows `iq_avx1` covers use those kernels, the rest use the
// reference dequantizers or the plain-C block-scaled dots; the from_float entries use the scalar reference
// quantizers in ggml_quants.c.
//
// Compiled without AVX (the wrappers only forward), so this TU is safe anywhere; callers reach it only behind
// cpu_avx1_ok().
#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include "basalt/kernels/cpu/iq_avx1.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {
// The scalar reference activation quantizers (ggml_quants.c): the same bytes the AVX2 table uses.
void quantize_row_q8_0_ref(const float* GGML_RESTRICT x, void* GGML_RESTRICT y, int64_t k);
void quantize_row_q8_K_ref(const float* GGML_RESTRICT x, void* GGML_RESTRICT y, int64_t k);
// The plain-C NVFP4 x Q8_0 dot (ggml_quants.c): the AVX2 and AVX-512 tables carry a SIMD one.
void ggml_vec_dot_nvfp4_q8_0_ref(int n, float* GGML_RESTRICT s, const void* GGML_RESTRICT vx,
                                 const void* GGML_RESTRICT vy);
// The reference dequantizers and the Q8_1 activation quantizer (ggml_quants.c): the AVX1 table has no
// SIMD K-quant dot, so these rows go through their tested scalar (de)quantizers.
void dequantize_row_q4_K(const block_q4_K* GGML_RESTRICT x, float* GGML_RESTRICT y, int64_t k);
void dequantize_row_q5_K(const block_q5_K* GGML_RESTRICT x, float* GGML_RESTRICT y, int64_t k);
void dequantize_row_q5_1(const block_q5_1* GGML_RESTRICT x, float* GGML_RESTRICT y, int64_t k);
void dequantize_row_iq2_xxs(const block_iq2_xxs* GGML_RESTRICT x, float* GGML_RESTRICT y, int64_t k);
void dequantize_row_iq2_xs(const block_iq2_xs* GGML_RESTRICT x, float* GGML_RESTRICT y, int64_t k);
void dequantize_row_iq1_m(const block_iq1_m* GGML_RESTRICT x, float* GGML_RESTRICT y, int64_t k);
void dequantize_row_q5_0(const block_q5_0* GGML_RESTRICT x, float* GGML_RESTRICT y, int64_t k);
void dequantize_row_q6_K(const block_q6_K* GGML_RESTRICT x, float* GGML_RESTRICT y, int64_t k);
void dequantize_row_q2_K(const block_q2_K* GGML_RESTRICT x, float* GGML_RESTRICT y, int64_t k);
void dequantize_row_q3_K(const block_q3_K* GGML_RESTRICT x, float* GGML_RESTRICT y, int64_t k);
void quantize_row_q8_1_ref(const float* GGML_RESTRICT x, void* GGML_RESTRICT y, int64_t k);
}

namespace basalt::kernels::cpu {
namespace {

// ggml's vec_dot shape over the iq_avx1 rows: one weight row (or nrc rows, stride bx) against the activation.
template <int TY, bool DOWN>
void vec_dot_iq(int n, float* GGML_RESTRICT s, size_t /*bs*/, const void* GGML_RESTRICT x, size_t bx,
                const void* GGML_RESTRICT y, size_t /*by*/, int nrc) {
    const size_t row_bytes = ggml_row_size((ggml_type) TY, n);
    const size_t stride = bx != 0 ? bx : row_bytes;
    const uint8_t* w = (const uint8_t*) x;
    for (int r = 0; r < nrc; ++r) {
        const void* act[1] = { y };
        float* out[1] = { s + r };
        if constexpr (DOWN) iq128_down_rows(TY, w + (size_t) r * stride, row_bytes, n, act, 1, out, 0, 1);
        else iq128_rows(TY, w + (size_t) r * stride, row_bytes, n, act, 1, out, 0, 1);
    }
}

// Q8_0 rows through the plain-C reference: one weight row (or nrc rows, stride bx) against the activation.
void vec_dot_q8_0_ref(int n, float* GGML_RESTRICT s, size_t /*bs*/, const void* GGML_RESTRICT x, size_t bx,
                      const void* GGML_RESTRICT y, size_t /*by*/, int nrc) {
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, n);
    const size_t stride = bx != 0 ? bx : row_bytes;
    const int nb = n / QK8_0;
    const block_q8_0* yy = (const block_q8_0*) y;
    for (int r = 0; r < nrc; ++r) {
        const block_q8_0* xr = (const block_q8_0*) ((const uint8_t*) x + (size_t) r * stride);
        float sumf = 0.0f;
        for (int i = 0; i < nb; ++i) {
            int sumi = 0;
            for (int j = 0; j < QK8_0; ++j) sumi += (int) xr[i].qs[j] * (int) yy[i].qs[j];
            sumf += ggml_fp16_to_fp32(xr[i].d) * ggml_fp16_to_fp32(yy[i].d) * (float) sumi;
        }
        s[r] = sumf;
    }
}

// NVFP4 rows through the plain-C reference: one weight row (or nrc rows, stride bx) against the activation.
void vec_dot_nvfp4_ref(int n, float* GGML_RESTRICT s, size_t /*bs*/, const void* GGML_RESTRICT x, size_t bx,
                       const void* GGML_RESTRICT y, size_t /*by*/, int nrc) {
    const size_t row_bytes = ggml_row_size(GGML_TYPE_NVFP4, n);
    const size_t stride = bx != 0 ? bx : row_bytes;
    for (int r = 0; r < nrc; ++r)
        ggml_vec_dot_nvfp4_q8_0_ref(n, s + r, (const uint8_t*) x + (size_t) r * stride, y);
}

// K-quant and Q5_1 rows through the plain-C dequantizers: one weight row (or nrc rows, stride bx) against the
// activation.  A SIMD dot is the AVX2 table's; this is the tested reference shape at the AVX1 floor.
enum { ACT_Q8K, ACT_Q8_1, ACT_Q8_0 };

template <int TY, class WBlock, void (*Deq)(const WBlock*, float*, int64_t), int ACT>
void vec_dot_dequant(int n, float* GGML_RESTRICT s, size_t /*bs*/, const void* GGML_RESTRICT x, size_t bx,
                     const void* GGML_RESTRICT y, size_t /*by*/, int nrc) {
    const size_t row_bytes = ggml_row_size((ggml_type) TY, n);
    const size_t stride = bx != 0 ? bx : row_bytes;
    thread_local std::vector<float> wf, yf;
    wf.resize((size_t) n);
    yf.resize((size_t) n);
    for (int r = 0; r < nrc; ++r) {
        Deq((const WBlock*) ((const uint8_t*) x + (size_t) r * stride), wf.data(), n);
        if constexpr (ACT == ACT_Q8K) {
            const block_q8_K* yy = (const block_q8_K*) y;
            for (int b = 0; b < n / QK_K; ++b)
                for (int j = 0; j < QK_K; ++j) yf[(size_t) b * QK_K + j] = yy[b].d * (float) yy[b].qs[j];
        } else if constexpr (ACT == ACT_Q8_1) {
            const uint8_t* yy = (const uint8_t*) y;
            const int nb = n / QK8_1;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = yy + (size_t) b * 36;   // block_q8_1: half d, half s, 32 x int8
                uint16_t h;
                std::memcpy(&h, blk, sizeof h);
                const float d = ggml_fp16_to_fp32((ggml_fp16_t) h);
                for (int j = 0; j < QK8_1; ++j) yf[(size_t) b * QK8_1 + j] = d * (float) (int8_t) blk[4 + j];
            }
        } else {
            const block_q8_0* yy = (const block_q8_0*) y;
            for (int b = 0; b < n / QK8_0; ++b) {
                const float d = ggml_fp16_to_fp32(yy[b].d);
                for (int j = 0; j < QK8_0; ++j) yf[(size_t) b * QK8_0 + j] = d * (float) yy[b].qs[j];
            }
        }
        float sumf = 0.0f;
        for (int i = 0; i < n; ++i) sumf += wf[(size_t) i] * yf[(size_t) i];
        s[r] = sumf;
    }
}

void vec_dot_q4_K_ref(int n, float* GGML_RESTRICT s, size_t bs, const void* GGML_RESTRICT x, size_t bx,
                      const void* GGML_RESTRICT y, size_t by, int nrc) {
    vec_dot_dequant<GGML_TYPE_Q4_K, block_q4_K, dequantize_row_q4_K, ACT_Q8K>(n, s, bs, x, bx, y, by, nrc);
}

void vec_dot_q5_K_ref(int n, float* GGML_RESTRICT s, size_t bs, const void* GGML_RESTRICT x, size_t bx,
                      const void* GGML_RESTRICT y, size_t by, int nrc) {
    vec_dot_dequant<GGML_TYPE_Q5_K, block_q5_K, dequantize_row_q5_K, ACT_Q8K>(n, s, bs, x, bx, y, by, nrc);
}

void vec_dot_q5_1_ref(int n, float* GGML_RESTRICT s, size_t bs, const void* GGML_RESTRICT x, size_t bx,
                      const void* GGML_RESTRICT y, size_t by, int nrc) {
    vec_dot_dequant<GGML_TYPE_Q5_1, block_q5_1, dequantize_row_q5_1, ACT_Q8_1>(n, s, bs, x, bx, y, by, nrc);
}

void vec_dot_iq2_xxs_ref(int n, float* GGML_RESTRICT s, size_t bs, const void* GGML_RESTRICT x, size_t bx,
                         const void* GGML_RESTRICT y, size_t by, int nrc) {
    vec_dot_dequant<GGML_TYPE_IQ2_XXS, block_iq2_xxs, dequantize_row_iq2_xxs, ACT_Q8K>(n, s, bs, x, bx, y, by, nrc);
}

void vec_dot_iq2_xs_ref(int n, float* GGML_RESTRICT s, size_t bs, const void* GGML_RESTRICT x, size_t bx,
                        const void* GGML_RESTRICT y, size_t by, int nrc) {
    vec_dot_dequant<GGML_TYPE_IQ2_XS, block_iq2_xs, dequantize_row_iq2_xs, ACT_Q8K>(n, s, bs, x, bx, y, by, nrc);
}

void vec_dot_iq1_m_ref(int n, float* GGML_RESTRICT s, size_t bs, const void* GGML_RESTRICT x, size_t bx,
                       const void* GGML_RESTRICT y, size_t by, int nrc) {
    vec_dot_dequant<GGML_TYPE_IQ1_M, block_iq1_m, dequantize_row_iq1_m, ACT_Q8K>(n, s, bs, x, bx, y, by, nrc);
}

void vec_dot_q5_0_ref(int n, float* GGML_RESTRICT s, size_t bs, const void* GGML_RESTRICT x, size_t bx,
                      const void* GGML_RESTRICT y, size_t by, int nrc) {
    vec_dot_dequant<GGML_TYPE_Q5_0, block_q5_0, dequantize_row_q5_0, ACT_Q8_0>(n, s, bs, x, bx, y, by, nrc);
}

void vec_dot_q6_K_ref(int n, float* GGML_RESTRICT s, size_t bs, const void* GGML_RESTRICT x, size_t bx,
                      const void* GGML_RESTRICT y, size_t by, int nrc) {
    vec_dot_dequant<GGML_TYPE_Q6_K, block_q6_K, dequantize_row_q6_K, ACT_Q8K>(n, s, bs, x, bx, y, by, nrc);
}

void vec_dot_q2_K_ref(int n, float* GGML_RESTRICT s, size_t bs, const void* GGML_RESTRICT x, size_t bx,
                      const void* GGML_RESTRICT y, size_t by, int nrc) {
    vec_dot_dequant<GGML_TYPE_Q2_K, block_q2_K, dequantize_row_q2_K, ACT_Q8K>(n, s, bs, x, bx, y, by, nrc);
}

void vec_dot_q3_K_ref(int n, float* GGML_RESTRICT s, size_t bs, const void* GGML_RESTRICT x, size_t bx,
                      const void* GGML_RESTRICT y, size_t by, int nrc) {
    vec_dot_dequant<GGML_TYPE_Q3_K, block_q3_K, dequantize_row_q3_K, ACT_Q8K>(n, s, bs, x, bx, y, by, nrc);
}

void vec_dot_mxfp4_ref(int n, float* GGML_RESTRICT s, size_t /*bs*/, const void* GGML_RESTRICT x, size_t bx,
                       const void* GGML_RESTRICT y, size_t /*by*/, int nrc) {
    const size_t row_bytes = ggml_row_size(GGML_TYPE_MXFP4, n);
    const size_t stride = bx != 0 ? bx : row_bytes;
    for (int r = 0; r < nrc; ++r)
        ggml_vec_dot_mxfp4_q8_0_ref(n, s + r, (const uint8_t*) x + (size_t) r * stride, y);
}

void vec_dot_mxfp8_ref(int n, float* GGML_RESTRICT s, size_t /*bs*/, const void* GGML_RESTRICT x, size_t bx,
                       const void* GGML_RESTRICT y, size_t /*by*/, int nrc) {
    const size_t row_bytes = ggml_row_size(GGML_TYPE_MXFP8, n);
    const size_t stride = bx != 0 ? bx : row_bytes;
    for (int r = 0; r < nrc; ++r)
        ggml_vec_dot_mxfp8_q8_0_ref(n, s + r, (const uint8_t*) x + (size_t) r * stride, y);
}

}  // namespace
}  // namespace basalt::kernels::cpu

extern "C" const struct ggml_type_traits_cpu* ggml_get_type_traits_cpu_avx1(enum ggml_type type) {
    using namespace basalt::kernels::cpu;
    static struct ggml_type_traits_cpu t[GGML_TYPE_COUNT];
    static const bool init = [] {
        t[GGML_TYPE_Q8_0]    = { quantize_row_q8_0_ref, vec_dot_q8_0_ref, GGML_TYPE_Q8_0, 1 };
        t[GGML_TYPE_Q8_K]    = { quantize_row_q8_K_ref, nullptr, GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ3_XXS] = { nullptr, vec_dot_iq<18, false>, GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ3_S]   = { nullptr, vec_dot_iq<21, false>, GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ2_S]   = { nullptr, vec_dot_iq<22, false>, GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ4_XS]  = { nullptr, vec_dot_iq<23, false>, GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ4_NL]  = { nullptr, vec_dot_iq<20, true>,  GGML_TYPE_Q8_0, 1 };
        t[GGML_TYPE_Q2_0]    = { nullptr, vec_dot_iq<42, true>,  GGML_TYPE_Q8_0, 1 };
        t[GGML_TYPE_NVFP4]   = { nullptr, vec_dot_nvfp4_ref,     GGML_TYPE_Q8_0, 1 };
        t[GGML_TYPE_Q4_K]    = { nullptr, vec_dot_q4_K_ref,      GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_Q5_K]    = { nullptr, vec_dot_q5_K_ref,      GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_Q5_1]    = { nullptr, vec_dot_q5_1_ref,      GGML_TYPE_Q8_1, 1 };
        t[GGML_TYPE_Q8_1]    = { quantize_row_q8_1_ref, nullptr, GGML_TYPE_Q8_1, 1 };
        t[GGML_TYPE_IQ2_XXS] = { nullptr, vec_dot_iq2_xxs_ref,   GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ2_XS]  = { nullptr, vec_dot_iq2_xs_ref,    GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ1_M]   = { nullptr, vec_dot_iq1_m_ref,     GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_Q5_0]    = { nullptr, vec_dot_q5_0_ref,       GGML_TYPE_Q8_0, 1 };
        t[GGML_TYPE_Q6_K]    = { nullptr, vec_dot_q6_K_ref,       GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_Q2_K]    = { nullptr, vec_dot_q2_K_ref,       GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_Q3_K]    = { nullptr, vec_dot_q3_K_ref,       GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_MXFP4]   = { nullptr, vec_dot_mxfp4_ref,      GGML_TYPE_Q8_0, 1 };
        t[GGML_TYPE_MXFP8]   = { nullptr, vec_dot_mxfp8_ref,      GGML_TYPE_Q8_0, 1 };
        return true;
    }();
    (void) init;
    const int i = (int) type;
    if (i < 0 || i >= (int) GGML_TYPE_COUNT) return nullptr;
    const ggml_type_traits_cpu* e = &t[i];
    return (e->from_float != nullptr || e->vec_dot != nullptr) ? e : nullptr;
}
