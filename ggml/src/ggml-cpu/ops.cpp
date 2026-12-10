#include "ops.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-topology.h"
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#    include <x86intrin.h>
#endif
#include "binary-ops.h"
#include "simd-gemm.h"
#include "ggml.h"
#include "unary-ops.h"
#include "vec.h"
#include "wukong-gdn-orion.h"
#include "wukong-louver.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) || defined(_M_AMD64) || defined(__i386__) || defined(_M_IX86)
extern "C" void ggml_cpu_dequantize_row_iq4_nl_x86(const void * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
#endif

// ggml_compute_forward_dup

static void ggml_compute_forward_dup_same_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));
    GGML_ASSERT(src0->type == dst->type);

    const size_t nb0 = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by blocks
    const int nk = ggml_nelements(src0)/ggml_blck_size(src0->type);
    const int dr = (nk + nth - 1) / nth;
    const int k0 = dr * ith;
    const int k1 = MIN(k0 + dr, nk);

    if (k0 < k1) {
        memcpy(
            ((char *)  dst->data + k0*nb0),
            ((char *) src0->data + k0*nb0),
            (k1 - k0) * nb0);
    }
}

template<typename src_t, typename dst_t>
static void ggml_compute_forward_dup_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type) && !ggml_is_quantized(dst->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // case: type & row size equal
    if (src0->type == dst->type &&
        ne00 == ne0 &&
        nb00 == ggml_type_size(src0->type) && nb0 == ggml_type_size(dst->type)) {
        // copy by rows
        const size_t rs = ne00*nb00;
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    memcpy(
                        ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03),
                        rs);
                }
            }
        }
        return;
    }

    // case: dst tensor is contiguous
    if (ggml_is_contiguous(dst)) {
        if (nb00 == sizeof(src_t)) {
            if constexpr (std::is_same_v<dst_t, src_t>) {
                // same type
                size_t id = 0;
                const size_t rs = ne00 * nb00;
                char * dst_ptr = (char *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += rs * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const char * src0_ptr = (char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                            memcpy(dst_ptr + id, src0_ptr, rs);
                            id += rs;
                        }
                        id += rs * (ne01 - ir1);
                    }
                }
            } else {
                // casting between non-quantized types
                size_t id = 0;
                dst_t * dst_ptr = (dst_t *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += ne00 * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                            for (int i00 = 0; i00 < ne00; i00++) {
                                float tmp = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                                dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                                id++;
                            }
                        }
                        id += ne00 * (ne01 - ir1);
                    }
                }
            }
        } else {
            //printf("%s: this is not optimal - fix me\n", __func__);

            size_t id = 0;
            dst_t * dst_ptr = (dst_t *) dst->data;

            for (int i03 = 0; i03 < ne03; i03++) {
                for (int i02 = 0; i02 < ne02; i02++) {
                    id += ne00 * ir0;
                    for (int i01 = ir0; i01 < ir1; i01++) {
                        for (int i00 = 0; i00 < ne00; i00++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);

                            float tmp = type_conversion_table<src_t>::to_f32(*src0_ptr);
                            dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                            id++;
                        }
                    }
                    id += ne00 * (ne01 - ir1);
                }
            }
        }
        return;
    }

    // dst counters
    int64_t i10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    if constexpr (std::is_same_v<dst_t, src_t>) {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        memcpy(dst_ptr, src0_ptr, sizeof(dst_t));

                        if (++i10 == ne00) {
                            i10 = 0;
                            if (++i11 == ne01) {
                                i11 = 0;
                                if (++i12 == ne02) {
                                    i12 = 0;
                                    if (++i13 == ne03) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }

    } else {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        float tmp = type_conversion_table<src_t>::to_f32(*(const src_t *) src0_ptr);
                        *(dst_t *) dst_ptr = type_conversion_table<dst_t>::from_f32(tmp);

                        if (++i10 == ne0) {
                            i10 = 0;
                            if (++i11 == ne1) {
                                i11 = 0;
                                if (++i12 == ne2) {
                                    i12 = 0;
                                    if (++i13 == ne3) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }
    }
}


template<typename src_t>
static void ggml_compute_forward_dup_to_q(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (ggml_is_contiguous(dst) &&
            nb00 == sizeof(src_t) &&
            ggml_get_type_traits_cpu(dst->type)->from_float) {
        // casting non-quantized types --> intermediate f32 --> quantized
        ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dst->type)->from_float;
        float * src0_f32 = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

        size_t id = 0;
        size_t rs = nb0 * (ne00 / ggml_blck_size(dst->type));
        char * dst_ptr = (char *) dst->data;

        for (int i03 = 0; i03 < ne03; i03++) {
            for (int i02 = 0; i02 < ne02; i02++) {
                id += rs * ir0;
                for (int i01 = ir0; i01 < ir1; i01++) {
                    const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

                    for (int i00 = 0; i00 < ne00; i00++) {
                        src0_f32[i00] = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                    }

                    quantize_row_q(src0_f32, dst_ptr + id, ne00);
                    id += rs;
                }
                id += rs * (ne01 - ir1);
            }
        }
    } else {
        // printf("%s %s\n", ggml_type_name(src0->type), ggml_type_name(dst->type));
        GGML_ABORT("not implemented");
    }
}

// A simplified version of ggml_compute_forward_dup that doesn't do float upcasting, and just plain old memcpy.
static void ggml_compute_forward_dup_bytes(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(src0->type == dst->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        ggml_compute_forward_dup_same_cont(params, dst);
        return;
    }

    const size_t type_size = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (src0->type == dst->type &&
        ggml_are_same_shape(src0, dst) &&
        nb00 == type_size && nb0 == type_size) {
        // copy by rows
        const size_t rs = ggml_row_size(src0->type, ne00);
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    memcpy(
                        ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03),
                        rs);
                }
            }
        }
        return;
    }

    if (ggml_is_contiguous(dst)) {
        size_t id = 0;
        char * dst_ptr = (char *) dst->data;
        const size_t rs = ne00 * type_size;

        if (nb00 == type_size) {
            // src0 is contiguous on first dimension, copy by rows
            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    id += rs * ir0;
                    for (int64_t i01 = ir0; i01 < ir1; i01++) {
                        const char * src0_ptr = (char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                        memcpy(dst_ptr + id, src0_ptr, rs);
                        id += rs;
                    }
                    id += rs * (ne01 - ir1);
                }
            }
        } else {
            //printf("%s: this is not optimal - fix me\n", __func__);

            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    id += rs * ir0;
                    for (int64_t i01 = ir0; i01 < ir1; i01++) {
                        for (int64_t i00 = 0; i00 < ne00; i00++) {
                            const char * src0_ptr = (char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03;
                            memcpy(dst_ptr + id, src0_ptr, type_size);

                            id += type_size;
                        }
                    }
                    id += rs * (ne01 - ir1);
                }
            }
        }

        return;
    }

    // dst counters
    int64_t k10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    // number of blocks in a row
    const int64_t nk00 = ne00 / ggml_blck_size(src0->type);
    const int64_t nk0  = ne0  / ggml_blck_size(dst->type);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            k10 += nk00 * ir0;
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
            for (int64_t i01 = ir0; i01 < ir1; i01++) {
                for (int64_t k00 = 0; k00 < nk00; k00++) {
                    const char * src0_ptr = ((char *) src0->data + k00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                          char * dst_ptr  = ((char *)  dst->data + k10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                    memcpy(dst_ptr, src0_ptr, type_size);

                    if (++k10 == nk0) {
                        k10 = 0;
                        if (++i11 == ne1) {
                            i11 = 0;
                            if (++i12 == ne2) {
                                i12 = 0;
                                if (++i13 == ne3) {
                                    i13 = 0;
                                }
                            }
                        }
                    }
                }
            }
            k10 += nk00 * (ne01 - ir1);
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
        }
    }
}

static void ggml_compute_forward_dup_from_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q =
#if defined(__x86_64__) || defined(_M_AMD64) || defined(__i386__) || defined(_M_IX86)
        type == GGML_TYPE_IQ4_NL ? (ggml_to_float_t) ggml_cpu_dequantize_row_iq4_nl_x86 :
#endif
        ggml_get_type_traits(type)->to_float;

    size_t qk = ggml_blck_size(type);
    const int64_t nr = ggml_nelements(src1) / qk;

    // destination must be contiguous in the first dimension
    GGML_ASSERT(nb10 == ggml_type_size(dst->type));
    // must either have first dimension large enough to hold a row, or fully contiguous
    GGML_ASSERT((ne10 % qk) == 0 || ggml_is_contiguous(dst));

    const int ith = params->ith;
    const int nth = params->nth;

    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {

        uint32_t i = ir * qk;

        const int64_t i03 = i/(ne00 * ne01 * ne02);
        const int64_t i02 = (i - i03*ne00*ne01*ne02 )/ (ne00*ne01);
        const int64_t i01 = (i - i03*ne00*ne01*ne02  -  i02*ne01*ne00) / ne00;
        const int64_t i00 = i - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
        const int64_t x_offset = (i00/qk)*nb00 + i01*nb01 + i02*nb02 + i03 * nb03;

        const int64_t i13 = i/(ne10 * ne11 * ne12);
        const int64_t i12 = (i - i13*ne10*ne11*ne12) / (ne10*ne11);
        const int64_t i11 = (i - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
        const int64_t i10 = i - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
        const int64_t dst_offset = i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13;

        dequantize_row_q(
                (const void *) ((char *) src0->data + x_offset),
                     (float *) ((char *)  dst->data + dst_offset), qk);
    }
}

void ggml_compute_forward_dup(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (src0->type == dst->type) {
        ggml_compute_forward_dup_bytes(params, dst);
        return;
    }

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<ggml_fp16_t, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_fp8_e4m3_t>(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<ggml_bf16_t, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_fp8_e4m3_t>(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_bf16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<float, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<float, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<float, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<float, ggml_fp8_e4m3_t>(params, dst);
                else if (dst->type == GGML_TYPE_I32)     ggml_compute_forward_dup_flt<float, int32_t    >(params, dst);
                else ggml_compute_forward_dup_to_q<float>(params, dst);
            } break;
        case GGML_TYPE_F8_E4M3:
            {
                /**/ if (dst->type == GGML_TYPE_F16)  ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16) ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)  ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, float      >(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        case GGML_TYPE_I32:
            {
                if (dst->type == GGML_TYPE_F32) ggml_compute_forward_dup_flt<int32_t, float>(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        default:
            {
                if (ggml_is_quantized(src0->type) && dst->type == GGML_TYPE_F32) {
                    ggml_compute_forward_dup_from_q(params, dst);
                    break;
                }
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add

static void ggml_compute_forward_add_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, src1) && ggml_are_same_shape(src0, dst));

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    const ggml_type dtype = dst->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dtype)->from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ne00 % ggml_blck_size(type) == 0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i03 = ir/(ne02*ne01);
        const int i02 = (ir - i03*ne02*ne01)/ne01;
        const int i01 = (ir - i03*ne02*ne01 - i02*ne01);

        // src1 and dst are same shape as src0 => same indices
        const int i13 = i03;
        const int i12 = i02;
        const int i11 = i01;

        const int i3 = i03;
        const int i2 = i02;
        const int i1 = i01;

        void  * src0_row = (void *) ((char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
        float * src1_row = (float *)((char *) src1->data + (i11*nb11 + i12*nb12 + i13*nb13));
        void  * dst_row  = (void *) ((char *)  dst->data + ( i1*nb1  +  i2*nb2  +  i3*nb3));

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne00);
        // add src1
        ggml_vec_acc_f32(ne00, wdata, src1_row);
        // quantize row to dst
        if (quantize_row_q != NULL) {
            quantize_row_q(wdata, dst_row, ne00);
        } else {
            memcpy(dst_row, wdata, ne0*nb0);
        }
    }
}

void ggml_compute_forward_add(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_add_non_quantized(params, dst);
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_add_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_id

static void ggml_compute_forward_add_id_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src2->type == GGML_TYPE_I32);

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_TERNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        // src1 indices
        const int i11 = *(int32_t *) ((char *) src2->data + i1*nb20 + i2*nb21);

        GGML_ASSERT(i11 == -1 || (i11 >= 0 && i11 < ne11));

        float       * dst_row  = (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        const float * src0_row = (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);

        if (i11 == -1) {
            memcpy(dst_row, src0_row, ne0*sizeof(float));
            continue;
        }

        ggml_vec_add_f32(ne0, dst_row, src0_row, (float *) ((char *) src1->data + i11*nb11));
    }
}

void ggml_compute_forward_add_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_id_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_add_id: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_add1

static void ggml_compute_forward_add1_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

#ifdef GGML_USE_ACCELERATE
        GGML_UNUSED(ggml_vec_add1_f32);

        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01), 1,
                (float *) ((char *) src1->data), 0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ), 1,
                ne0);
#else
        ggml_vec_add1_f32(ne0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01),
               *(float *) src1->data);
#endif
    }
}

static void ggml_compute_forward_add1_f16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_f16_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_CPU_FP16_TO_FP32(*(ggml_fp16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(type)->from_float;

    // we don't support permuted src0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type));
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        void  * src0_row = (void *) ((char *) src0->data + (i1*nb01 + i2*nb02 + i3*nb03));
        void  * dst_row  = (void *) ((char *)  dst->data + (i1*nb1  + i2*nb2  + i3*nb0 ));

        assert(ne0 % 32 == 0);

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne0);
        // add src1
        ggml_vec_acc1_f32(ne0, wdata, v);
        // quantize row to dst
        quantize_row_q(wdata, dst_row, ne0);
    }
}

static void ggml_compute_forward_add1_bf16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_bf16_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_BF16_TO_FP32(*(ggml_bf16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

void ggml_compute_forward_add1(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add1_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_F16) {
                    ggml_compute_forward_add1_f16_f16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_f16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_BF16:
            {
                if (src1->type == GGML_TYPE_BF16) {
                    ggml_compute_forward_add1_bf16_bf16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_bf16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_add1_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_acc

static void ggml_compute_forward_acc_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during acc
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during acc
    const size_t nb0 = ggml_element_size(src0);

    const size_t nb00 = nb0;
    const size_t nb01 = nb1;
    const size_t nb02 = nb2;
    const size_t nb03 = nb3;

    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb0  + (ne11 == 0 ? 0 : ne11-1)*nb1  + (ne12 == 0 ? 0 : ne12-1)*nb2  + (ne13 == 0 ? 0 : ne13-1)*nb3  < ggml_nbytes(dst));
    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb00 + (ne11 == 0 ? 0 : ne11-1)*nb01 + (ne12 == 0 ? 0 : ne12-1)*nb02 + (ne13 == 0 ? 0 : ne13-1)*nb03 < ggml_nbytes(src0));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

#ifdef GGML_USE_ACCELERATE
        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset), 1,
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11), 1,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1  + offset), 1, nc);
#else
        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
#endif
    }
}

void ggml_compute_forward_acc(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_acc_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum

static void ggml_compute_forward_sum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    ggml_float sum = 0;

    if (nb00 == sizeof(float)) {
        ggml_float row_sum = 0;
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    ggml_vec_sum_f32_ggf(ne00,
                            &row_sum,
                            (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03));
                    sum += row_sum;
                }
            }
        }
    } else {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const char * row = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sum += (ggml_float) *(const float *) (row + i00*nb00);
                    }
                }
            }
        }
    }

    ((float *) dst->data)[0] = sum;
}

static void ggml_compute_forward_sum_f16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_fp16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f16_ggf(ne00,
                    &row_sum,
                    (ggml_fp16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_fp16_t *) dst->data)[0] = GGML_CPU_FP32_TO_FP16(sum);
}

static void ggml_compute_forward_sum_bf16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_bf16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_bf16_ggf(ne00,
                    &row_sum,
                    (ggml_bf16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_bf16_t *) dst->data)[0] = GGML_FP32_TO_BF16(sum);
}

void ggml_compute_forward_sum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_sum_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_sum_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cumsum

static void ggml_compute_forward_cumsum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    const auto [ir0, ir1] = get_thread_range(params, src0);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        float * src_row = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
        float * dst_row = (float *) ((char *) dst->data  + i01*nb1  + i02*nb2  + i03*nb3);

        ggml_vec_cumsum_f32(ne00, dst_row, src_row);
    }
}

void ggml_compute_forward_cumsum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cumsum_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum_rows

static void ggml_compute_forward_sum_rows_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == 1);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    for (int64_t i3 = 0; i3 < ne03; i3++) {
        for (int64_t i2 = 0; i2 < ne02; i2++) {
            for (int64_t i1 = 0; i1 < ne01; i1++) {
                float * src_row = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
                float * dst_row = (float *) ((char *) dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
                float row_sum = 0;
                ggml_vec_sum_f32(ne00, &row_sum, src_row);
                dst_row[0] = row_sum;
            }
        }
    }
}

void ggml_compute_forward_sum_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_rows_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_mean

static void ggml_compute_forward_mean_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(src0->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    assert(ne0 == 1);
    assert(ne1 == ne01);
    assert(ne2 == ne02);
    assert(ne3 == ne03);

    GGML_UNUSED(ne0);
    GGML_UNUSED(ne1);
    GGML_UNUSED(ne2);
    GGML_UNUSED(ne3);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f32(ne00,
                        (float *) ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03));

                *(float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3) /= (float) ne00;
            }
        }
    }
}

void ggml_compute_forward_mean(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_mean_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argmax

static void ggml_compute_forward_argmax_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(src0->nb[0] == sizeof(float));
    assert(dst->nb[0] == sizeof(float));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];

    const size_t nb01 = src0->nb[1];
    const size_t nb0 = dst->nb[0];

    for (int64_t i1 = 0; i1 < ne01; i1++) {
        float * src = (float *) ((char *) src0->data + i1*nb01);
        int32_t * dst_ = (int32_t *) ((char *)  dst->data + i1*nb0);
        int v = 0;
        ggml_vec_argmax_f32(ne00, &v, src);
        dst_[0] = v;
    }
}

void ggml_compute_forward_argmax(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argmax_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_count_equal

static void ggml_compute_forward_count_equal_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_I32);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_I64);

    const int64_t nr = ggml_nrows(src0);

    const int ith = params->ith;
    const int nth = params->nth;

    int64_t * sums = (int64_t *) params->wdata;
    int64_t sum_thread = 0;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 =  ir                        / (ne02*ne01);
        const int64_t i02 = (ir - i03*ne03)            /       ne01;
        const int64_t i01 =  ir - i03*ne03 - i02*ne02;

        const char * data0 = (const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01;
        const char * data1 = (const char *) src1->data + i03*nb13 + i02*nb12 + i01*nb11;

        for (int64_t i00 = 0; i00 < ne00; ++i00) {
            const int32_t val0 = *((const int32_t *) (data0 + i00*nb00));
            const int32_t val1 = *((const int32_t *) (data1 + i00*nb10));

            sum_thread += val0 == val1;
        }
    }
    if (ith != 0) {
        sums[ith] = sum_thread;
    }
    ggml_barrier(params->threadpool);

    if (ith != 0) {
        return;
    }

    for (int ith_other = 1; ith_other < nth; ++ith_other) {
        sum_thread += sums[ith_other];
    }
    *((int64_t *) dst->data) = sum_thread;
}

void ggml_compute_forward_count_equal(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_count_equal_i32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat

static void ggml_compute_forward_repeat_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);
    const int nr1 = (int)(ne1/ne01);
    const int nr2 = (int)(ne2/ne02);
    const int nr3 = (int)(ne3/ne03);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3;  i3++) {
        for                     (int k3 = 0; k3 < ne03; k3++) {
            for                 (int i2 = 0; i2 < nr2;  i2++) {
                for             (int k2 = 0; k2 < ne02; k2++) {
                    for         (int i1 = 0; i1 < nr1;  i1++) {
                        for     (int k1 = 0; k1 < ne01; k1++) {
                            for (int i0 = 0; i0 < nr0;  i0++) {
                                ggml_vec_cpy_f32(ne00,
                                        (float *) ((char *)  dst->data + (i3*ne03 + k3)*nb3  + (i2*ne02 + k2)*nb2  + (i1*ne01 + k1)*nb1  + (i0*ne00)*nb0),
                                        (float *) ((char *) src0->data + (          k3)*nb03 + (          k2)*nb02 + (          k1)*nb01));
                            }
                        }
                    }
                }
            }
        }
    }
}

static void ggml_compute_forward_repeat_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);
    const int nr1 = (int)(ne1/ne01);
    const int nr2 = (int)(ne2/ne02);
    const int nr3 = (int)(ne3/ne03);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3;  i3++) {
        for                     (int k3 = 0; k3 < ne03; k3++) {
            for                 (int i2 = 0; i2 < nr2;  i2++) {
                for             (int k2 = 0; k2 < ne02; k2++) {
                    for         (int i1 = 0; i1 < nr1;  i1++) {
                        for     (int k1 = 0; k1 < ne01; k1++) {
                            for (int i0 = 0; i0 < nr0;  i0++) {
                                ggml_fp16_t * y = (ggml_fp16_t *) ((char *)  dst->data + (i3*ne03 + k3)*nb3  + (i2*ne02 + k2)*nb2  + (i1*ne01 + k1)*nb1  + (i0*ne00)*nb0);
                                ggml_fp16_t * x = (ggml_fp16_t *) ((char *) src0->data + (          k3)*nb03 + (          k2)*nb02 + (          k1)*nb01);
                                // ggml_vec_cpy_f16(ne00, y, x)
                                for (int i = 0; i < ne00; ++i) {
                                    y[i]  = x[i];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_repeat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I16:
            {
                ggml_compute_forward_repeat_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_repeat_f32(params, dst);
            } break;
        // TODO: templateify the implementation and support for I64
        //       ref https://github.com/ggml-org/llama.cpp/pull/14274#discussion_r2169492225
        //case GGML_TYPE_I64:
        //    {
        //        ggml_compute_forward_repeat_i64(params, dst);
        //    } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat_back

static void ggml_compute_forward_repeat_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(dst, src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne00/ne0);
    const int nr1 = (int)(ne01/ne1);
    const int nr2 = (int)(ne02/ne2);
    const int nr3 = (int)(ne03/ne3);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    if (ggml_is_contiguous(dst)) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    } else {
        for         (int k3 = 0; k3 < ne3; k3++) {
            for     (int k2 = 0; k2 < ne2; k2++) {
                for (int k1 = 0; k1 < ne1; k1++) {
                    ggml_vec_set_f32(ne0,
                        (float *) ((char *) dst->data + k1*nb1 + k2*nb2 + k3*nb3),
                        0);
                }
            }
        }
    }

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3; i3++) {
        for                     (int k3 = 0; k3 < ne3; k3++) {
            for                 (int i2 = 0; i2 < nr2; i2++) {
                for             (int k2 = 0; k2 < ne2; k2++) {
                    for         (int i1 = 0; i1 < nr1; i1++) {
                        for     (int k1 = 0; k1 < ne1; k1++) {
                            for (int i0 = 0; i0 < nr0; i0++) {
                                ggml_vec_acc_f32(ne0,
                                        (float *) ((char *)  dst->data + (         k3)*nb3  + (         k2)*nb2  + (         k1)*nb1),
                                        (float *) ((char *) src0->data + (i3*ne3 + k3)*nb03 + (i2*ne2 + k2)*nb02 + (i1*ne1 + k1)*nb01 + (i0*ne0)*nb00));
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_repeat_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_repeat_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_concat

// rows of dst copied together, so that a strided source is read along neighboring rows
static constexpr int64_t GGML_CONCAT_TILE = 32;

// copy n_rows rows of n elements of es bytes from a source with element stride nb0, element by element
template <size_t es>
static void ggml_concat_copy_strided(char * y, size_t nby, const char * x, size_t nbx, size_t nb0, int64_t n, int64_t n_rows) {
    for (int64_t i0 = 0; i0 < n; i0++) {
        for (int64_t r = 0; r < n_rows; r++) {
            memcpy(y + r*nby + i0*es, x + r*nbx + i0*nb0, es);
        }
    }
}

// copy n_rows rows of n elements of src into dst, rows are nbx bytes apart in src and nby bytes apart in dst
static void ggml_concat_copy_rows(char * y, size_t nby, const ggml_tensor * src, const char * x, size_t nbx, int64_t n, int64_t n_rows) {
    const size_t es = ggml_type_size(src->type);

    if (src->nb[0] == es) {
        const size_t row_size = ggml_row_size(src->type, n);
        for (int64_t r = 0; r < n_rows; r++) {
            memcpy(y + r*nby, x + r*nbx, row_size);
        }
        return;
    }

    switch (es) {
        case 1: ggml_concat_copy_strided<1>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 2: ggml_concat_copy_strided<2>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 4: ggml_concat_copy_strided<4>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 8: ggml_concat_copy_strided<8>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        default: GGML_ABORT("unsupported element size");
    }
}

// each dst row comes from src0 or src1, or for dim 0 from the row of src0 followed by the row of src1
void ggml_compute_forward_concat(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t dim = ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(dim >= 0 && dim < 4);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(!ggml_is_quantized(dst->type) || (nb00 == nb0 && nb10 == nb0));
    GGML_ASSERT(dim != 0 || (ne00 % ggml_blck_size(dst->type) == 0 && ne10 % ggml_blck_size(dst->type) == 0));

    const size_t y1 = dim == 0 ? ggml_row_size(dst->type, ne00) : 0;

    const int64_t nr = ne1*ne2*ne3;
    const int64_t dr = (nr + params->nth - 1)/params->nth;

    const int64_t ir0 = dr*params->ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ) {
        int64_t i[4] = { 0, ir % ne1, (ir/ne1) % ne2, ir/(ne1*ne2) };

        // a tile of consecutive rows sharing i2, i3 and their source
        int64_t nt = MIN(MIN(ir1 - ir, ne1 - i[1]), GGML_CONCAT_TILE);
        if (dim == 1 && i[1] < ne01) {
            nt = MIN(nt, ne01 - i[1]);
        }

        char * y = (char *) dst->data + i[1]*nb1 + i[2]*nb2 + i[3]*nb3;

        if (dim == 0 || i[dim] < src0->ne[dim]) {
            ggml_concat_copy_rows(y, nb1, src0, (const char *) src0->data + i[1]*nb01 + i[2]*nb02 + i[3]*nb03, nb01, ne00, nt);
        }

        if (dim == 0 || i[dim] >= src0->ne[dim]) {
            i[dim] -= src0->ne[dim]; // i[0] does not address rows
            ggml_concat_copy_rows(y + y1, nb1, src1, (const char *) src1->data + i[1]*nb11 + i[2]*nb12 + i[3]*nb13, nb11, ne10, nt);
        }

        ir += nt;
    }
}

// row loop shared by the BF16 unary ops
template <void (*vec_op)(const int, ggml_bf16_t *, const ggml_bf16_t *)>
static void ggml_compute_forward_unary_bf16_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        vec_op(nc,
                (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));
    }
}

// ggml_compute_forward_gelu

static void ggml_compute_forward_gelu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_bf16>(params, dst);
}

static void ggml_compute_forward_gelu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_fill

static void ggml_compute_forward_fill_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const float c = ggml_get_op_params_f32(dst, 0);

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        float * dst_ptr  = (float *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f32(ne0, dst_ptr, c);
    }
}

static void ggml_compute_forward_fill_f16(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_fp16_t c = GGML_CPU_FP32_TO_FP16(ggml_get_op_params_f32(dst, 0));

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f16(ne0, dst_ptr, c);
    }
}

void ggml_compute_forward_fill(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fill_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_fill_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_fill: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_sleep

void ggml_compute_forward_sleep(const ggml_compute_params * params, ggml_tensor * dst) {
    if (params->ith != 0) {
        return;
    }

    // same clock as ggml_time_us() callers; on macOS steady_clock is CLOCK_MONOTONIC_RAW, which can run faster
    const int64_t t_end = ggml_time_us() + ggml_get_op_params_i32(dst, 0);

    while (ggml_time_us() < t_end) {}
}

// ggml_compute_tri

template <typename T>
static void ggml_compute_forward_tri_t(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    const ggml_tri_type ttype = (ggml_tri_type) ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    const auto [ir0, ir1] = get_thread_range(params, src0);

    bool (*bipred)(int, int);

    switch (ttype) {
        case GGML_TRI_TYPE_LOWER:      bipred = [](int i, int r) { return i <  r; }; break;
        case GGML_TRI_TYPE_LOWER_DIAG: bipred = [](int i, int r) { return i <= r; }; break;
        case GGML_TRI_TYPE_UPPER:      bipred = [](int i, int r) { return i >  r; }; break;
        case GGML_TRI_TYPE_UPPER_DIAG: bipred = [](int i, int r) { return i >= r; }; break;
        default: GGML_ABORT("invalid tri type");
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const T * src_ptr = (const T *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);
              T * dst_ptr = (      T *) ((      char *) dst->data  + i03*nb3  + i02*nb2  + i01*nb1);

        for (int i0 = 0; i0 < ne0; ++i0) {
            dst_ptr[i0] = bipred(i0, i01) ? src_ptr[i0] : T(0);
        }
    }
}

void ggml_compute_forward_tri(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_tri_t<uint32_t>(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_tri_t<uint16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_erf

static void ggml_compute_forward_gelu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_erf_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_erf_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_erf_bf16>(params, dst);
}

static void ggml_compute_forward_gelu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_erf_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_erf_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_quick

static void ggml_compute_forward_gelu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_quick_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_quick_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_quick_bf16>(params, dst);
}

static void ggml_compute_forward_gelu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_quick_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_quick_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu

static void ggml_compute_forward_silu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_silu_bf16>(params, dst);
}

static void ggml_compute_forward_silu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_silu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}
// ggml_compute_forward_leaky_relu

static void ggml_compute_forward_leaky_relu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(float));
    assert(src0->nb[0] == sizeof(float));

    for (int i = 0; i < n; i++) {
        ggml_vec_leaky_relu_f32(nc,
                (float *) ((char *) dst->data  + i*( dst->nb[1])),
                (float *) ((char *) src0->data + i*(src0->nb[1])), negative_slope);
    }
}

template <typename T>
static void ggml_compute_forward_leaky_relu_half(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(T));
    assert(src0->nb[0] == sizeof(T));

    for (int i = 0; i < n; i++) {
        T       * y = (T *)       ((char *)       dst->data  + i*( dst->nb[1]));
        const T * x = (const T *) ((const char *) src0->data + i*(src0->nb[1]));
        for (int k = 0; k < nc; k++) {
            const float v = type_conversion_table<T>::to_f32(x[k]);
            y[k] = type_conversion_table<T>::from_f32(((v > 0.f) ? v : 0.f) + negative_slope * ((v < 0.0f) ? v : 0.f));
        }
    }
}

void ggml_compute_forward_leaky_relu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_leaky_relu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_leaky_relu_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_leaky_relu_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu_back

static void ggml_compute_forward_silu_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_silu_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_sigmoid_back

static void ggml_compute_forward_sigmoid_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous_1(grad));
    GGML_ASSERT(ggml_is_contiguous_1(src1));
    GGML_ASSERT(ggml_is_contiguous_1(dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_sigmoid_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_sigmoid_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous_1(grad));
    GGML_ASSERT(ggml_is_contiguous_1(src1));
    GGML_ASSERT(ggml_is_contiguous_1(dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_sigmoid_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_sigmoid_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sigmoid_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_sigmoid_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_reglu

// row loop shared by the BF16 GLU ops
template <void (*vec_op)(const int, ggml_bf16_t *, const ggml_bf16_t *, const ggml_bf16_t *)>
static void ggml_compute_forward_glu_bf16_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        const ggml_bf16_t * src0_p = (const ggml_bf16_t *) (src0_d + i1*src0_o);
        const ggml_bf16_t * src1_p = (const ggml_bf16_t *) (src1_d + i1*src1_o);
        ggml_bf16_t       * dst_p  = (ggml_bf16_t *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        vec_op(nc, dst_p, src0_p, src1_p);
    }
}

static void ggml_compute_forward_reglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_reglu_bf16>(params, dst);
}

static void ggml_compute_forward_reglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_reglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_reglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_reglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu

static void ggml_compute_forward_geglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_bf16>(params, dst);
}

static void ggml_compute_forward_geglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu

static void ggml_compute_forward_swiglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    if (nr == 1 && !params->use_ref && nc >= nth * 16) {
        const int dc  = (nc + nth - 1) / nth;
        const int ic0 = dc * ith;
        const int ic1 = MIN(ic0 + dc, nc);
        if (ic0 < ic1) {
            float * src0_p = (float *) src0_d;
            float * src1_p = (float *) src1_d;
            if (!src1) {
                src0_p += swapped ? nc : 0;
                src1_p += swapped ? 0 : nc;
            }
            ggml_vec_swiglu_f32(ic1 - ic0, (float *) dst->data + ic0, src0_p + ic0, src1_p + ic0);
        }
        return;
    }

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_swiglu_bf16>(params, dst);
}

static void ggml_compute_forward_swiglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_swiglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_swiglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu_oai

static void ggml_compute_forward_swiglu_oai_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);
        float * dst_p  = (float *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float x = std::min(src0_p[k], limit);
            const float y = std::clamp(src1_p[k], -limit, limit);
            const float out_glu = x / (1.f + expf(alpha * (-x)));
            dst_p[k] = out_glu * (y + 1.f);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = dst_p[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

template <typename T>
static void ggml_compute_forward_swiglu_oai_half(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        T * src0_p = (T *) (src0_d + i1*src0_o);
        T * src1_p = (T *) (src1_d + i1*src1_o);
        T * dst_p  = (T *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float x = std::min(type_conversion_table<T>::to_f32(src0_p[k]), limit);
            const float y = std::clamp(type_conversion_table<T>::to_f32(src1_p[k]), -limit, limit);
            const float out_glu = x / (1.f + expf(alpha * (-x)));
            dst_p[k] = type_conversion_table<T>::from_f32(out_glu * (y + 1.f));
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = type_conversion_table<T>::to_f32(dst_p[k]);
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_oai(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_oai_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_swiglu_oai_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_swiglu_oai_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu_clamp

static void ggml_compute_forward_swiglu_clamp_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    char *              src0_d = (char *) src0->data;
    char *              src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t        src0_o = src0->nb[1];
    const size_t        src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    const int dr  = (nr + nth - 1) / nth;
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1 * src0_o);
        float * src1_p = (float *) (src1_d + i1 * src1_o);
        float * dst_p  = (float *) ((char *) dst->data + i1 * (dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float gate = std::min(src0_p[k], limit);
            const float up   = std::clamp(src1_p[k], -limit, limit);
            dst_p[k]         = gate / (1.f + expf(-gate)) * up;
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = dst_p[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif  // NDEBUG
    }
}

template <typename T>
static void ggml_compute_forward_swiglu_clamp_half(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    char *              src0_d = (char *) src0->data;
    char *              src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t        src0_o = src0->nb[1];
    const size_t        src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    const int dr  = (nr + nth - 1) / nth;
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        T * src0_p = (T *) (src0_d + i1 * src0_o);
        T * src1_p = (T *) (src1_d + i1 * src1_o);
        T * dst_p  = (T *) ((char *) dst->data + i1 * (dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float gate = std::min(type_conversion_table<T>::to_f32(src0_p[k]), limit);
            const float up   = std::clamp(type_conversion_table<T>::to_f32(src1_p[k]), -limit, limit);
            dst_p[k]         = type_conversion_table<T>::from_f32(gate / (1.f + expf(-gate)) * up);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = type_conversion_table<T>::to_f32(dst_p[k]);
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif  // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_clamp(const ggml_compute_params * params, ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_compute_forward_swiglu_clamp_f32(params, dst);
            break;
        case GGML_TYPE_F16:
            ggml_compute_forward_swiglu_clamp_half<ggml_fp16_t>(params, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_compute_forward_swiglu_clamp_half<ggml_bf16_t>(params, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// ggml_compute_forward_geglu_erf

static void ggml_compute_forward_geglu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_erf_bf16>(params, dst);
}

static void ggml_compute_forward_geglu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_erf_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_erf_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu_quick

static void ggml_compute_forward_geglu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_quick_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_quick_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_quick_bf16>(params, dst);
}

static void ggml_compute_forward_geglu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_quick_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_quick_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_norm

static void ggml_compute_forward_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    const float * xf = (const float *) x;

                    float sum = 0.0;
                    ggml_vec_sum_f32(ne00, &sum, xf);
                    float mean = sum/ne00;

                    float * yf = (float *) y;
                    float variance = 0;

#ifdef GGML_USE_ACCELERATE
                    mean = -mean;
                    vDSP_vsadd(xf, 1, &mean, yf, 1, ne00);
                    vDSP_measqv(yf, 1, &variance, ne00);
#else
                    variance = ggml_vec_cvar_f32(ne00, yf, xf, mean);
#endif //GGML_USE_ACCELERATE

                    const float scale = 1.0f/sqrtf(variance + eps);
                    ggml_vec_scale_f32(ne00, yf, scale);
                } else {
                    float sum = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sum += *(const float *) (x + i00*nb00);
                    }
                    const float mean = sum/ne00;

                    float variance = 0.0f;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float v = *(const float *) (x + i00*nb00) - mean;
                        *(float *) (y + i00*nb0) = v;
                        variance += v * v;
                    }
                    variance /= ne00;

                    const float scale = 1.0f/sqrtf(variance + eps);
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        *(float *) (y + i00*nb0) *= scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_rms_norm

// fusion kinds that can be combined with the rms_norm computation in a single pass.
// extend this enum when adding new fused variants (e.g. FUSE_ADD, FUSE_MUL_ADD, ...).
enum ggml_rms_norm_fuse_op {
    GGML_RMS_NORM_FUSE_OP_NONE,
    GGML_RMS_NORM_FUSE_OP_MUL,
};

template <ggml_rms_norm_fuse_op FUSE_OP>
static void ggml_compute_forward_rms_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_fused = nullptr) {

    const ggml_tensor * src0 = dst_rms_norm->src[0];
    const ggml_tensor * src1 = nullptr;
    ggml_tensor       * dst  = dst_rms_norm;

    if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
        src1 = (dst_fused->src[0] == dst_rms_norm) ? dst_fused->src[1] : dst_fused->src[0];
        dst  = dst_fused;
    }

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst_rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const bool numa_tp_block = !params->use_ref && ne02 == 1 && ne03 == 1 &&
        ne01 >= nth && (ne01 % nth == 0) &&
        ((ggml_threadpool_cur_node_plan(params->threadpool, ith) & GGML_NODE_PLAN_NUMA_TP_OP) != 0);
    const int64_t i01_start = numa_tp_block ? (ne01 / nth) * ith : ith;
    const int64_t i01_end   = numa_tp_block ? i01_start + (ne01 / nth) : ne01;
    const int64_t i01_step  = numa_tp_block ? 1 : nth;

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = i01_start; i01 < i01_end; i01 += i01_step) {
                const float * x = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

                ggml_float sum = 0.0;
                int64_t i00 = 0;
#if defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64)
                {
                    __m128d vd0 = _mm_setzero_pd();
                    __m128d vd1 = _mm_setzero_pd();
                    __m128d vd2 = _mm_setzero_pd();
                    __m128d vd3 = _mm_setzero_pd();
                    for (; i00 + 7 < ne00; i00 += 8) {
                        const __m128 vx0 = _mm_loadu_ps(x + i00 + 0);
                        const __m128 vx1 = _mm_loadu_ps(x + i00 + 4);
                        const __m128d p0 = _mm_cvtps_pd(vx0);
                        const __m128d p1 = _mm_cvtps_pd(_mm_movehl_ps(vx0, vx0));
                        const __m128d p2 = _mm_cvtps_pd(vx1);
                        const __m128d p3 = _mm_cvtps_pd(_mm_movehl_ps(vx1, vx1));
                        vd0 = _mm_add_pd(vd0, _mm_mul_pd(p0, p0));
                        vd1 = _mm_add_pd(vd1, _mm_mul_pd(p1, p1));
                        vd2 = _mm_add_pd(vd2, _mm_mul_pd(p2, p2));
                        vd3 = _mm_add_pd(vd3, _mm_mul_pd(p3, p3));
                    }
                    vd0 = _mm_add_pd(_mm_add_pd(vd0, vd1), _mm_add_pd(vd2, vd3));
                    vd0 = _mm_add_sd(vd0, _mm_unpackhi_pd(vd0, vd0));
                    sum = (ggml_float) _mm_cvtsd_f64(vd0);
                }
#endif
                for (; i00 < ne00; i00++) {
                    sum += (ggml_float)(x[i00] * x[i00]);
                }

                const float mean  = sum/ne00;
                const float scale = 1.0f/sqrtf(mean + eps);

                // if you hit this, likely you got an inf somewhere earlier
                assert(scale > 0.0f);

                float * y = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
                    const int64_t i11 = i01 % ne11;
                    const int64_t i12 = i02 % ne12;
                    const int64_t i13 = i03 % ne13;
                    const float * w = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                    int64_t j = 0;
#if defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64)
                    const __m128 v_scale = _mm_set1_ps(scale);
                    for (; j + 7 < ne00; j += 8) {
                        const __m128 vx0 = _mm_loadu_ps(x + j + 0);
                        const __m128 vw0 = _mm_loadu_ps(w + j + 0);
                        const __m128 vx1 = _mm_loadu_ps(x + j + 4);
                        const __m128 vw1 = _mm_loadu_ps(w + j + 4);
                        _mm_storeu_ps(y + j + 0, _mm_mul_ps(_mm_mul_ps(vx0, vw0), v_scale));
                        _mm_storeu_ps(y + j + 4, _mm_mul_ps(_mm_mul_ps(vx1, vw1), v_scale));
                    }
#endif
                    for (; j < ne00; j++) {
                        y[j] = x[j] * scale * w[j];
                    }
                } else {
                    int64_t j = 0;
#if defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64)
                    const __m128 v_scale = _mm_set1_ps(scale);
                    for (; j + 7 < ne00; j += 8) {
                        const __m128 vx0 = _mm_loadu_ps(x + j + 0);
                        const __m128 vx1 = _mm_loadu_ps(x + j + 4);
                        _mm_storeu_ps(y + j + 0, _mm_mul_ps(vx0, v_scale));
                        _mm_storeu_ps(y + j + 4, _mm_mul_ps(vx1, v_scale));
                    }
#endif
                    for (; j < ne00; j++) {
                        y[j] = x[j] * scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_rms_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_NONE>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Fused RMS_NORM + MUL: computes dst = rms_norm(src0) * src1 in a single pass.
// This avoids materializing the intermediate rms_norm result in memory.
void ggml_compute_forward_rms_norm_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul) {

    GGML_ASSERT(dst_mul != nullptr);
    GGML_ASSERT(dst_mul->src[0] == dst_rms_norm || dst_mul->src[1] == dst_rms_norm);

    const ggml_tensor * src0 = dst_rms_norm->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL>(params, dst_rms_norm, dst_mul);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_rms_norm_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients from forward pass output
    const ggml_tensor * src1 = dst->src[1]; // src1 from forward pass

    GGML_ASSERT(ggml_are_same_shape(src0, dst) && ggml_are_same_shape(src0, src1));

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                // src1 is same shape as src0 => same indices
                const int64_t i11 = i01;
                const int64_t i12 = i02;
                const int64_t i13 = i03;

                const float * dz = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                const float * x  = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                ggml_float sum_xx  = 0.0;
                ggml_float sum_xdz = 0.0;

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum_xx  += (ggml_float)(x[i00] * x[i00]);
                    sum_xdz += (ggml_float)(x[i00] * dz[i00]);
                }

                //const float mean     = (float)(sum_xx)/ne00;
                const float mean_eps = (float)(sum_xx)/ne00 + eps;
                const float sum_eps  = (float)(sum_xx) + eps*ne00;
                //const float mean_xdz = (float)(sum_xdz)/ne00;
                // we could cache rms from forward pass to improve performance.
                // to do this implement ggml_rms and compose ggml_rms_norm using ggml_rms.
                //const float rms      = sqrtf(mean_eps);
                const float rrms     = 1.0f / sqrtf(mean_eps);
                //const float scale    = -rrms/(ne00 * mean_eps); // -1/(n*rms**3)

                {
                    // z = rms_norm(x)
                    //
                    // rms_norm(src1) =
                    //     scale(
                    //         src1,
                    //         div(
                    //             1,
                    //             sqrt(
                    //                 add(
                    //                     scale(
                    //                         sum(
                    //                             sqr(
                    //                                 src1)),
                    //                         (1.0/N)),
                    //                     eps))));

                    // postorder:
                    // ## op    args         grad
                    // 00 param src1         grad[#00]
                    // 01 const 1
                    // 02 sqr   (#00)        grad[#02]
                    // 03 sum   (#02)        grad[#03]
                    // 04 const 1/N
                    // 05 scale (#03, #04)   grad[#05]
                    // 06 const eps
                    // 07 add   (#05, #06)   grad[#07]
                    // 08 sqrt  (#07)        grad[#08]
                    // 09 div   (#01,#08)    grad[#09]
                    // 10 scale (#00,#09)    grad[#10]
                    //
                    // backward pass, given grad[#10]
                    // #10: scale
                    // grad[#00] += scale(grad[#10],#09)
                    // grad[#09] += sum(mul(grad[#10],#00))
                    // #09: div
                    // grad[#08] += neg(mul(grad[#09], div(#09,#08)))
                    // #08: sqrt
                    // grad[#07] += mul(grad[#08], div(0.5, #08))
                    // #07: add
                    // grad[#05] += grad[#07]
                    // #05: scale
                    // grad[#03] += scale(grad[#05],#04)
                    // #03: sum
                    // grad[#02] += repeat(grad[#03], #02)
                    // #02:
                    // grad[#00] += scale(mul(#00, grad[#02]), 2.0)
                    //
                    // substitute and simplify:
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#02] = repeat(grad[#03], #02)
                    // grad[#02] = repeat(scale(grad[#05],#04), #02)
                    // grad[#02] = repeat(scale(grad[#07],#04), #02)
                    // grad[#02] = repeat(scale(mul(grad[#08], div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(grad[#09], div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(sum(mul(grad[#10],#00)), div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(#09,#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(div(#01,#08),#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#08*#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N))), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(1,#08) * (1/N)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,mean_eps*rms) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*(sum_xx/N+eps)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*sum_xx+rms*N*eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum(mul(dz,x)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum_xdz * div(-1,rms*N*mean_eps))
                    // a = b*c + d*e
                    // a = b*c*f/f + d*e*f/f
                    // a = (b*c*f + d*e*f)*(1/f)
                    // a = (b*c*(1/c) + d*e*(1/c))*(1/(1/c))
                    // a = (b + d*e/c)*c
                    // b = dz, c = rrms, d = x, e = sum_xdz * div(-1,rms*N*mean_eps)
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)/rrms)*rrms
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)*rms)*rrms
                    // a = (dz + x*sum_xdz * div(-rms,rms*N*mean_eps))*rrms
                    // a = (dz + x*sum_xdz * div(-1,N*mean_eps))*rrms
                    // a = (dz + x*div(-sum_xdz,N*mean_eps))*rrms
                    // a = (dz + x*div(-mean_xdz,mean_eps))*rrms
                    // grad[#00] = scale(dz + scale(x, div(-mean_xdz,mean_eps)),rrms)
                    // grad[#00] = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                    // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                }
                // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                // post-order:
                // dx := x
                // dx := scale(dx,-mean_xdz/mean_eps)
                // dx := add(dx, dz)
                // dx := scale(dx, rrms)
                float * dx = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                // dx[i00] = (dz + x*(-sum_xdz/sum_eps)) * rrms
                // note: https://github.com/ggml-org/ggml/issues/1491
                const float scale_x = (float) (-sum_xdz) / sum_eps;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    dx[i00] = (dz[i00] + x[i00] * scale_x) * rrms;
                }
            }
        }
    }
}

void ggml_compute_forward_rms_norm_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_norm

static void ggml_compute_forward_group_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    // TODO: optimize

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));

    int n_channels = src0->ne[2];
    int n_groups = dst->op_params[0];
    int n_channels_per_group = (n_channels + n_groups - 1) / n_groups;
    for (int i = ith; i < n_groups; i += nth) {
        int start = i * n_channels_per_group;
        int end = start + n_channels_per_group;
        if (end > n_channels) {
            end = n_channels;
        }
        int step = end - start;

        for (int64_t i03 = 0; i03 < ne03; i03++) {
            ggml_float sum = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    ggml_float sumr = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sumr += (ggml_float)x[i00];
                    }
                    sum += sumr;
                }
            }
            const float mean = sum / (ne00 * ne01 * step);

            ggml_float sum2 = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);

                    ggml_float sumr = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        float v = x[i00] - mean;
                        y[i00] = v;
                        sumr += (ggml_float)(v * v);
                    }
                    sum2 += sumr;
                }
            }
            const float variance = sum2 / (ne00 * ne01 * step);
            const float scale = 1.0f / sqrtf(variance + eps);

            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);
                    ggml_vec_scale_f32(ne00, y, scale);
                }
            }
        }
    }
}

void ggml_compute_forward_group_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_group_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_l2_norm

static void ggml_compute_forward_l2_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;

                ggml_float sum = 0.0;
                if (nb00 == sizeof(float)) {
                    const float * xf = (const float *) x;
                    int64_t i00 = 0;
#if defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64)
                    __m128 vs0 = _mm_setzero_ps();
                    __m128 vs1 = _mm_setzero_ps();
                    for (; i00 + 7 < ne00; i00 += 8) {
                        const __m128 vx0 = _mm_loadu_ps(xf + i00 + 0);
                        const __m128 vx1 = _mm_loadu_ps(xf + i00 + 4);
#if defined(__FMA__)
                        vs0 = _mm_fmadd_ps(vx0, vx0, vs0);
                        vs1 = _mm_fmadd_ps(vx1, vx1, vs1);
#else
                        vs0 = _mm_add_ps(vs0, _mm_mul_ps(vx0, vx0));
                        vs1 = _mm_add_ps(vs1, _mm_mul_ps(vx1, vx1));
#endif
                    }
                    vs0 = _mm_add_ps(vs0, vs1);
                    __m128 sh = _mm_movehl_ps(vs0, vs0);
                    vs0 = _mm_add_ps(vs0, sh);
                    sh = _mm_shuffle_ps(vs0, vs0, 0x55);
                    vs0 = _mm_add_ss(vs0, sh);
                    sum = (ggml_float) _mm_cvtss_f32(vs0);
#endif
                    for (; i00 < ne00; i00++) {
                        sum += (ggml_float)(xf[i00] * xf[i00]);
                    }
                } else {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float xi = *(const float *) (x + i00*nb00);
                        sum += (ggml_float)(xi * xi);
                    }
                }

                const float scale = 1.0f/fmaxf(sqrtf(sum), eps);

                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    const float * xf = (const float *) x;
                    float * yf = (float *) y;
                    int64_t i00 = 0;
#if defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64)
                    const __m128 v_scale = _mm_set1_ps(scale);
                    for (; i00 + 7 < ne00; i00 += 8) {
                        const __m128 vx0 = _mm_loadu_ps(xf + i00 + 0);
                        const __m128 vx1 = _mm_loadu_ps(xf + i00 + 4);
                        _mm_storeu_ps(yf + i00 + 0, _mm_mul_ps(vx0, v_scale));
                        _mm_storeu_ps(yf + i00 + 4, _mm_mul_ps(vx1, v_scale));
                    }
#endif
                    for (; i00 < ne00; i00++) {
                        yf[i00] = xf[i00] * scale;
                    }
                } else {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float xi = *(const float *) (x + i00*nb00);
                        *(float *) (y + i00*nb0) = xi * scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_l2_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_l2_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_out_prod

static void ggml_compute_forward_out_prod_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    GGML_ASSERT(ne2 % ne02 == 0);
    GGML_ASSERT(ne3 % ne03 == 0);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // block-tiling attempt
    const int64_t blck_0 = MAX(GGML_VEC_MAD_UNROLL, 32);
    const int64_t blck_1 = 16;

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    for (int64_t bir = ir0; bir < ir1; bir += blck_1) {
        const int64_t bir1 = MIN(bir + blck_1, ir1);
        for (int64_t bi01 = 0; bi01 < ne01; bi01 += blck_0) {
            const int64_t bne01 = MIN(bi01 + blck_0, ne01);
            for (int64_t ir = bir; ir < bir1; ++ir) {
                // dst indices
                const int64_t i3 = ir/(ne2*ne1);
                const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
                const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

                const int64_t i02 = i2 / dps2;
                const int64_t i03 = i3 / dps3;

                //const int64_t i10 = i1;
                const int64_t i12 = i2;
                const int64_t i13 = i3;

#if GGML_VEC_MAD_UNROLL > 2
                const int64_t bne01_unroll = bne01 - (bne01 % GGML_VEC_MAD_UNROLL);
                for (int64_t i01 = bi01; i01 < bne01_unroll; i01 += GGML_VEC_MAD_UNROLL) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32_unroll(ne0, nb01, nb11, d, s0, s1);
                }
                for (int64_t i01 = bne01_unroll; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#else
                for (int64_t i01 = bi01; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#endif
            }
        }
    }
}

static void ggml_compute_forward_out_prod_q_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);
    GGML_ASSERT(ne2  == ne12);
    GGML_ASSERT(ne3  == ne13);

    // we don't support permuted src0 dim0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst dim0 cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 % ne02 == 0);
    GGML_ASSERT(ne3 % ne03 == 0);

    const int64_t dps2 = ne2/ne02;
    const int64_t dps3 = ne3/ne03;

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        // dst indices
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2/dps2;
        const int64_t i03 = i3/dps3;

        //const int64_t i10 = i1;
        const int64_t i12 = i2;
        const int64_t i13 = i3;

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;

            float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
            float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
            float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

            dequantize_row_q(s0, wdata, ne0);
            ggml_vec_mad_f32(ne0, d, wdata, *s1);
        }
    }
}

static void ggml_compute_forward_out_prod_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    GGML_ASSERT(ne2 % ne02 == 0);
    GGML_ASSERT(ne3 % ne03 == 0);

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb0 == sizeof(float));

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *) dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    const int64_t nr  = ne1*ne2*ne3;
    const int64_t dr  = (nr + nth - 1)/nth;
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;
    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2 / dps2;
        const int64_t i03 = i3 / dps3;

        const int64_t i12 = i2;
        const int64_t i13 = i3;

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;

            const auto * s0 = (const ggml_fp16_t *) ((const char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
            const char * s1p = (const char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13);
            float * d = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2 + i3*nb3));

            ggml_cpu_fp16_to_fp32(s0, wdata, ne0);

            const float s1v = src1->type == GGML_TYPE_F16
                ? GGML_CPU_FP16_TO_FP32(*(const ggml_fp16_t *) s1p)
                : *(const float *) s1p;

            ggml_vec_mad_f32(ne0, d, wdata, s1v);
        }
    }
}

void ggml_compute_forward_out_prod(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q6_1:
        case GGML_TYPE_Q3_0:
        case GGML_TYPE_Q3_1:
        case GGML_TYPE_Q2_0S:
        case GGML_TYPE_Q2_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_out_prod_q_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_out_prod_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_out_prod_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_scale

static void ggml_compute_forward_scale_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    float s; // scale factor
    float b; // bias

    memcpy(&s, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&b, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i = ir0; i < ir1; i++) {
        const int64_t i1 = i % ne01;
        const int64_t i2 = (i / ne01) % ne02;
        const int64_t i3 = i / (ne01*ne02);

        float *       y = (float *)       ((char *) dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
        const float * x = (const float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        if (b == 0.0f) {
            if (dst->data != src0->data) {
                // src0 is same shape as dst => same indices
                // TODO: add x parameter to ggml_vec_scale_f32 and remove this memcpy
                memcpy(y, x, nc * sizeof(float));
            }
            ggml_vec_scale_f32(nc, y, s);
        } else {
            ggml_vec_mad1_f32(nc, y, x, s, b);
        }
    }
}

template <typename T>
static void ggml_compute_forward_scale_half(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    float s; // scale factor
    float b; // bias

    memcpy(&s, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&b, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i = ir0; i < ir1; i++) {
        const int64_t i1 = i % ne01;
        const int64_t i2 = (i / ne01) % ne02;
        const int64_t i3 = i / (ne01*ne02);

        const T * x = (const T *) ((const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
        T       * y = (T *)       ((char *)       dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
        for (int k = 0; k < nc; k++) {
            y[k] = type_conversion_table<T>::from_f32(s*type_conversion_table<T>::to_f32(x[k]) + b);
        }
    }
}

void ggml_compute_forward_scale(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_scale_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_scale_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_scale_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_set

static void ggml_compute_forward_set_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

static void ggml_compute_forward_set_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(int32_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_i32(nc,
                (int32_t *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (int32_t *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

void ggml_compute_forward_set(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_set_f32(params, dst);
            } break;
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_set_i32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cpy

void ggml_compute_forward_cpy(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_cont

void ggml_compute_forward_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_get_rows

static void ggml_compute_forward_get_rows_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q =
#if defined(__x86_64__) || defined(_M_AMD64) || defined(__i386__) || defined(_M_IX86)
        type == GGML_TYPE_IQ4_NL ? (ggml_to_float_t) ggml_cpu_dequantize_row_iq4_nl_x86 :
#endif
        ggml_get_type_traits(type)->to_float;

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == ggml_type_size(type));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16);
    std::vector<float> tmp(dst->type == GGML_TYPE_F32 ? 0 : nc);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        const void * src_row = (const char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03;
        void * dst_row = (char *) dst->data + i10*nb1 + i11*nb2 + i12*nb3;

        if (dst->type == GGML_TYPE_F32) {
            dequantize_row_q(src_row, (float *) dst_row, nc);
        } else {
            dequantize_row_q(src_row, tmp.data(), nc);
            if (dst->type == GGML_TYPE_F16) {
                ggml_cpu_fp32_to_fp16(tmp.data(), (ggml_fp16_t *) dst_row, nc);
            } else {
                ggml_cpu_fp32_to_bf16(tmp.data(), (ggml_bf16_t *) dst_row, nc);
            }
        }
    }
}

static void ggml_compute_forward_get_rows_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_fp16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16);
    std::vector<float> tmp(dst->type == GGML_TYPE_BF16 ? nc : 0);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        const auto * src_row = (const ggml_fp16_t *)
                ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03);
        void * dst_row = (char *) dst->data + i10*nb1 + i11*nb2 + i12*nb3;
        if (dst->type == GGML_TYPE_F16) {
            memcpy(dst_row, src_row, nc*sizeof(ggml_fp16_t));
        } else if (dst->type == GGML_TYPE_F32) {
            ggml_cpu_fp16_to_fp32(src_row, (float *) dst_row, nc);
        } else {
            ggml_cpu_fp16_to_fp32(src_row, tmp.data(), nc);
            ggml_cpu_fp32_to_bf16(tmp.data(), (ggml_bf16_t *) dst_row, nc);
        }
    }
}

static void ggml_compute_forward_get_rows_bf16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_bf16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16);
    std::vector<float> tmp(dst->type == GGML_TYPE_F16 ? nc : 0);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        const auto * src_row = (const ggml_bf16_t *)
                ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03);
        void * dst_row = (char *) dst->data + i10*nb1 + i11*nb2 + i12*nb3;
        if (dst->type == GGML_TYPE_BF16) {
            memcpy(dst_row, src_row, nc*sizeof(ggml_bf16_t));
        } else if (dst->type == GGML_TYPE_F32) {
            ggml_cpu_bf16_to_fp32(src_row, (float *) dst_row, nc);
        } else {
            ggml_cpu_bf16_to_fp32(src_row, tmp.data(), nc);
            ggml_cpu_fp32_to_fp16(tmp.data(), (ggml_fp16_t *) dst_row, nc);
        }
    }
}

static void ggml_compute_forward_get_rows_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(float));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16);

    if (nr < nth && dst->type == GGML_TYPE_F32 && nc >= 4096) {
        const int64_t dc  = (nc + nth - 1) / nth;
        const int64_t ic0 = dc * ith;
        const int64_t ic1 = MIN(ic0 + dc, nc);
        if (ic0 < ic1) {
            for (int64_t i = 0; i < nr; ++i) {
                const int64_t i12 = i/(ne11*ne10);
                const int64_t i11 = (i - i12*ne11*ne10)/ne10;
                const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
                const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

                GGML_ASSERT(i01 >= 0 && i01 < ne01);

                const float * src_row = (const float *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03);
                float * dst_row = (float *) ((char *) dst->data + i10*nb1 + i11*nb2 + i12*nb3);
                memcpy(dst_row + ic0, src_row + ic0, (size_t)(ic1 - ic0) * sizeof(float));
            }
        }
        return;
    }

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        const float * src_row = (const float *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03);
        void * dst_row = (char *) dst->data + i10*nb1 + i11*nb2 + i12*nb3;
        if (dst->type == GGML_TYPE_F32) {
            ggml_vec_cpy_f32(nc, (float *) dst_row, src_row);
        } else if (dst->type == GGML_TYPE_F16) {
            ggml_cpu_fp32_to_fp16(src_row, (ggml_fp16_t *) dst_row, nc);
        } else {
            ggml_cpu_fp32_to_bf16(src_row, (ggml_bf16_t *) dst_row, nc);
        }
    }
}

static void ggml_compute_forward_get_rows_i32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ne0 == ne00 && ne02 == ne11 && nb00 == sizeof(int32_t));
    GGML_ASSERT(ggml_nrows(dst) == ggml_nelements(src1));

    const int64_t nr = ggml_nelements(src1);
    const int64_t dr = (nr + params->nth - 1)/params->nth;
    const int64_t ir0 = dr*params->ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = i - i12*ne11*ne10 - i11*ne10;
        const int64_t i01 = *(const int32_t *) ((const char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);
        memcpy(
                (char *) dst->data + i10*nb1 + i11*nb2 + i12*nb3,
                (const char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03,
                ne00*sizeof(int32_t));
    }
}

void ggml_compute_forward_get_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q6_1:
        case GGML_TYPE_Q3_0:
        case GGML_TYPE_Q3_1:
        case GGML_TYPE_Q2_0S:
        case GGML_TYPE_Q2_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_get_rows_q(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_get_rows_bf16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_get_rows_f32(params, dst);
            } break;
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_get_rows_i32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

template<typename src_t, typename idx_t>
static void ggml_compute_forward_set_rows_impl(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ne01;

    assert(ne0  == nc);
    assert(ne2  == ne02);
    assert(ne3  == ne03);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    assert(ne02 % ne11 == 0);
    assert(ne03 % ne12 == 0);

    const int ith = params->ith;
    const int nth = params->nth;

    if constexpr (std::is_same_v<src_t, float>) {
        if (nr == 1 && ne02 == 1 && ne03 == 1 && ne10 == 1 && ne11 == 1 && ne12 == 1 &&
            !params->use_ref &&
            (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16) &&
            dst->nb[0] == ggml_type_size(dst->type) &&
            nc >= nth * 16 && (nc % nth == 0) &&
            ((ggml_threadpool_cur_node_plan(params->threadpool, ith) & GGML_NODE_PLAN_NUMA_TP_OP) != 0)) {
            const int64_t i1 = *(idx_t *) src1->data;
            if (i1 < 0) {
                return;
            }
            GGML_ASSERT(i1 < ne1);
            const int64_t dc  = nc / nth;
            const int64_t ic0 = dc * ith;
            ggml_from_float_t const from_float_fn = ggml_get_type_traits_cpu(dst->type)->from_float;
            from_float_fn(
                (const float *) src0->data + ic0,
                (char *) dst->data + i1 * nb1 + (size_t) ic0 * dst->nb[0],
                dc);
            return;
        }
    }

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    const size_t rs = ggml_row_size(src0->type, nc);

    ggml_from_float_t const from_float = ggml_get_type_traits_cpu(dst->type)->from_float;

    for (int64_t i03 = 0; i03 < ne03; ++i03) {
        for (int64_t i02 = 0; i02 < ne02; ++i02) {
            for (int64_t i = ir0; i < ir1; ++i) {
                const int64_t i12 = i03%ne12;
                const int64_t i11 = i02%ne11;
                const int64_t i10 = i;

                const int64_t i1 = *(idx_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

                if (i1 < 0) {
                    continue;
                }
                GGML_ASSERT(i1 < ne1);

                if constexpr (std::is_same_v<src_t, float>) {
                    from_float(
                            (const float *) ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3), nc);
                } else if constexpr (std::is_same_v<src_t, ggml_fp16_t>) {
                    if (dst->type == GGML_TYPE_F16) {
                        memcpy(
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3),
                                            ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            rs);
                    } else {
                        float * wdata = (float *) params->wdata + (nc + CACHE_LINE_SIZE_F32) * ith;
                        ggml_fp16_to_fp32_row(
                                (const ggml_fp16_t *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03),
                                wdata, nc);
                        from_float(wdata,
                                ((char *) dst->data + i1*nb1 + i02*nb2 + i03*nb3), nc);
                    }
                } else if constexpr (std::is_same_v<src_t, ggml_bf16_t>) {
                    if (dst->type == GGML_TYPE_BF16) {
                        memcpy(
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3),
                                            ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            rs);
                    } else {
                        float * wdata = (float *) params->wdata + (nc + CACHE_LINE_SIZE_F32) * ith;
                        ggml_bf16_to_fp32_row(
                                (const ggml_bf16_t *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03),
                                wdata, nc);
                        from_float(wdata,
                                ((char *) dst->data + i1*nb1 + i02*nb2 + i03*nb3), nc);
                    }
                } else {
                    GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
                }
            }
        }
    }
}

void ggml_compute_forward_set_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (dst->src[3] != nullptr) {
        ggml_tensor body = *dst->src[2];
        body.src[0] = dst->src[0];
        body.src[1] = dst->src[1];
        ggml_compute_forward_set_rows_impl<float, int64_t>(params, &body);

        ggml_tensor * shadow = dst->src[3];
        const ggml_tensor * shadow_indices = dst->src[4];
        GGML_ASSERT(src0->type == GGML_TYPE_F32 &&
                (shadow->type == GGML_TYPE_F16 || shadow->type == GGML_TYPE_BF16) &&
                shadow_indices->type == GGML_TYPE_I64);
        const int64_t nr = src0->ne[1];
        const int64_t dr = (nr + params->nth - 1)/params->nth;
        const int64_t ir0 = dr*params->ith;
        const int64_t ir1 = std::min(ir0 + dr, nr);
        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(shadow->type)->from_float;
        for (int64_t level = 0; level < shadow_indices->ne[1]; ++level) {
            for (int64_t row = ir0; row < ir1; ++row) {
                const int64_t dst_row = *(const int64_t *) ((const char *) shadow_indices->data +
                        row*shadow_indices->nb[0] + level*shadow_indices->nb[1]);
                from_float((const float *) ((const char *) src0->data + row*src0->nb[1]),
                        (char *) shadow->data + dst_row*shadow->nb[1], src0->ne[0]);
            }
        }
        return;
    }

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<float, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<float, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<ggml_bf16_t, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<ggml_bf16_t, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        default:
            {
                GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_get_rows_back

static void ggml_compute_forward_get_rows_back_f32_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(ggml_fp16_t));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        GGML_ASSERT(r >= 0 && r < dst->ne[1]);

        for (int j = 0; j < nc; ++j) {
            ggml_fp16_t v = ((ggml_fp16_t *) ((char *) src0->data + i*src0->nb[1]))[j];
            ((float *) ((char *) dst->data + r*dst->nb[1]))[j] += GGML_CPU_FP16_TO_FP32(v);
        }
    }
}

static void ggml_compute_forward_get_rows_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(float));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        GGML_ASSERT(r >= 0 && r < dst->ne[1]);

        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *) src0->data + i*src0->nb[1]));
    }
}

void ggml_compute_forward_get_rows_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_back_f32_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_get_rows_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

// ggml_compute_forward_diag

template <typename T>
static void ggml_compute_forward_diag_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    // TODO: handle transposed/permuted matrices

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne00 == ne0);
    GGML_ASSERT(ne00 == ne1);
    GGML_ASSERT(ne01 == 1);
    GGML_ASSERT(ne02 == ne2);
    GGML_ASSERT(ne03 == ne3);

    GGML_ASSERT(nb00 == sizeof(T));
    GGML_ASSERT(nb0  == sizeof(T));

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            for (int i1 = 0; i1 < ne1; i1++) {
                T * d = (T *)((char *)  dst->data + i3*nb3  + i2*nb2 + i1*nb1);
                T * s = (T *)((char *) src0->data + i3*nb03 + i2*nb02);
                for (int i0 = 0; i0 < i1; i0++) {
                    d[i0] = 0;
                }
                d[i1] = s[i1];
                for (int i0 = i1+1; i0 < ne0; i0++) {
                    d[i0] = 0;
                }
            }
        }
    }
}

void ggml_compute_forward_diag(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_diag_t<uint32_t>(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_diag_t<uint16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_diag_mask_inf

static void ggml_compute_forward_diag_mask_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const float value) {

    const ggml_tensor * src0 = dst->src[0];

    const int ith = params->ith;
    const int nth = params->nth;

    const int  n_past  = ((int32_t *) dst->op_params)[0];
    const bool inplace = src0->data == dst->data;

    GGML_ASSERT(n_past >= 0);

    if (!inplace) {
        if (ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
            GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    // TODO: handle transposed/permuted matrices

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];
    const int nr = src0->ne[1];
    const int nz = n/nr;

    GGML_ASSERT( dst->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[0] == sizeof(float));

    for (int k = 0; k < nz; k++) {
        for (int j = ith; j < nr; j += nth) {
            for (int i = n_past; i < nc; i++) {
                if (i > n_past + j) {
                    *(float *)((char *) dst->data + k*dst->nb[2] + j*dst->nb[1] + i*dst->nb[0]) = value;
                }
            }
        }
    }
}

static void ggml_compute_forward_diag_mask_inf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_diag_mask_f32(params, dst, -INFINITY);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_diag_mask_zero(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_diag_mask_f32(params, dst, 0);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_soft_max

static void ggml_compute_forward_soft_max_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    assert(ggml_is_contiguous(dst));
    assert(ggml_are_same_shape(src0, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t nb11 = src1 ? src1->nb[1] : 1;
    const int64_t nb12 = src1 ? src1->nb[2] : 1;
    const int64_t nb13 = src1 ? src1->nb[3] : 1;

    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t ne13 = src1 ? src1->ne[3] : 1;

    // TODO: is this supposed to be ceil instead of floor?
    //       https://huggingface.co/mosaicml/mpt-7b/blob/main/attention.py#L370
    const uint32_t n_head      = ne02;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    float * wp = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);

    // sinks
    const float * sk = src2 ? (float *)((char *) src2->data) : nullptr;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const int64_t i11 = i01;
                const int64_t i12 = i02%ne12;
                const int64_t i13 = i03%ne13;

                // ALiBi
                const uint32_t h = i02; // head
                const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

                float * sp = (float *)((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                float * dp = (float *)((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3);

                // broadcast the mask across rows
                ggml_fp16_t * mp_f16 = src1 ? (ggml_fp16_t *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;
                float       * mp_f32 = src1 ? (float       *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;

                ggml_vec_cpy_f32  (ne00, wp, sp);
                ggml_vec_scale_f32(ne00, wp, scale);
                if (mp_f32) {
                    if (use_f16) {
                        for (int i = 0; i < ne00; ++i) {
                            wp[i] += slope*GGML_CPU_FP16_TO_FP32(mp_f16[i]);
                        }
                    } else {
                        for (int i = 0; i < ne00; ++i) {
                            wp[i] += slope*mp_f32[i];
                        }
                    }
                }

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    //printf("p[%d] = %f\n", i, p[i]);
                    assert(!isnan(wp[i]));
                }
#endif // NDEBUG

                float max = -INFINITY;
                ggml_vec_max_f32(ne00, &max, wp);

                // if we have sinks, make a correction as if they were included in the softmax
                if (sk) {
                    max = MAX(max, sk[i02]);
                }

                ggml_float sum = ggml_vec_soft_max_f32(ne00, dp, wp, max);
                assert(sum > 0.0);

                if (sk) {
                    sum += (ggml_float) expf(sk[i02] - max);
                }

                sum = 1.0/sum;
                ggml_vec_scale_f32(ne00, dp, sum);

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    assert(!isnan(dp[i]));
                    assert(!isinf(dp[i]));
                }
#endif // NDEBUG
            }
        }
    }
}

void ggml_compute_forward_soft_max(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_soft_max_ext_back

static void ggml_compute_forward_soft_max_ext_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    GGML_ASSERT(max_bias == 0.0f);

    // TODO: handle transposed/permuted matrices

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float *dy = (float *)((char *) src0->data + i1*src0->nb[1]);
        float *y  = (float *)((char *) src1->data + i1*src1->nb[1]);
        float *dx = (float *)((char *) dst->data  + i1*dst->nb[1]);

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(dy[i]));
            assert(!isnan(y[i]));
        }
#endif // NDEBUG
        // Jii = yi - yi*yi
        // Jij = -yi*yj
        // J = diag(y)-y.T*y
        // dx = J * dy
        // dxk = sum_i(Jki * dyi)
        // dxk = sum_i(-yk*yi * dyi) - (-yk*yk)*dyk + (yk - yk*yk)*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*yk*dyk + yk*dyk - yk*yk*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*dyk
        // dxk = -yk * sum_i(yi * dyi) + yk*dyk
        // dxk = -yk * dot(y, dy) + yk*dyk
        // dxk = yk * (- dot(y, dy) + dyk)
        // dxk = yk * (dyk - dot(y, dy))
        //
        // post-order:
        // dot_y_dy := dot(y, dy)
        // dx := dy
        // dx := dx - dot_y_dy
        // dx := dx * y

        // linear runtime, no additional memory
        float dot_y_dy = 0;
        ggml_vec_dot_f32(nc, &dot_y_dy, 0, y, 0, dy, 0, 1);
        for (int i = 0; i < nc; i++) {
            dx[i] = scale * (dy[i] - dot_y_dy) * y[i];
        }

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            assert(!isnan(dx[i]));
            assert(!isinf(dx[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_soft_max_ext_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_ext_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_clamp

static void ggml_compute_forward_clamp_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    for (int j = ith; j < n; j += nth) {
        const int64_t i1 = j % ne01;
        const int64_t i2 = (j / ne01) % ne02;
        const int64_t i3 = j / (ne01*ne02);

        float * dst_ptr  = (float *) ((char *)  dst->data + i1*nb1  + i2*nb2  + i3*nb3);
        float * src0_ptr = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        for (int i = 0; i < nc; i++) {
            dst_ptr[i] = MAX(MIN(src0_ptr[i], max), min);
        }
    }
}

template <typename T>
static void ggml_compute_forward_clamp_half(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(T));
    GGML_ASSERT(nb00 == sizeof(T));

    for (int j = ith; j < n; j += nth) {
        const int64_t i1 = j % ne01;
        const int64_t i2 = (j / ne01) % ne02;
        const int64_t i3 = j / (ne01*ne02);

        T * dst_ptr  = (T *) ((char *)  dst->data + i1*nb1  + i2*nb2  + i3*nb3);
        T * src0_ptr = (T *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        for (int i = 0; i < nc; i++) {
            float v = type_conversion_table<T>::to_f32(src0_ptr[i]);
            dst_ptr[i] = type_conversion_table<T>::from_f32(MAX(MIN(v, max), min));
        }
    }
}

void ggml_compute_forward_clamp(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_clamp_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_clamp_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_clamp_half<ggml_bf16_t>(params, dst);
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_Q6_1:
        case GGML_TYPE_Q3_0:
        case GGML_TYPE_Q3_1:
        case GGML_TYPE_Q2_0S:
        case GGML_TYPE_Q2_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
        case GGML_TYPE_F64:
        case GGML_TYPE_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rope

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / MAX(0.001f, high - low);
    return 1 - MIN(1, MAX(0, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
static void rope_yarn(
    float theta_extrap, float freq_scale, float corr_dims[2], int64_t i0, float ext_factor, float mscale,
    float * cos_theta, float * sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *cos_theta = cosf(theta) * mscale;
    *sin_theta = sinf(theta) * mscale;
}

static void ggml_rope_cache_init(
     float theta_base, float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta = theta_base;
    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;
        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta *= theta_scale;
    }
}

static void ggml_mrope_cache_init(
     float theta_base_t, float theta_base_h, float theta_base_w, float theta_base_e, int sections[4], bool is_imrope, bool indep_sects,
     float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta_t = theta_base_t;
    float theta_h = theta_base_h;
    float theta_w = theta_base_w;
    float theta_e = theta_base_e;  // extra position id for vision encoder
    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    int sec_w = sections[1] + sections[0];
    int sec_e = sections[2] + sec_w;
    GGML_ASSERT(sect_dims <= ne0);

    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;

        int sector = (i0 / 2) % sect_dims;
        if (indep_sects) {
            // compute theta independently for each dim sections
            // (i.e. reset corresponding theta when `i0` go from one section to another)
            if (sector == 0) {
                theta_t = theta_base_t;
            }
            else if (sector == sections[0]) {
                theta_h = theta_base_h;;
            }
            else if (sector == sec_w) {
                theta_w = theta_base_w;
            }
            else if (sector == sec_e) {
                theta_e = theta_base_e;
            }
        }

        float theta = theta_t;
        if (is_imrope) { // qwen3vl apply interleaved mrope
            if (sector % 3 == 1 && sector < 3 * sections[1]) {
                theta = theta_h;
            } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
                theta = theta_w;
            } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
                theta = theta_t;
            } else {
                theta = theta_e;
            }
        } else {
            if (sector >= sections[0] && sector < sec_w) {
                theta = theta_h;
            }
            else if (sector >= sec_w && sector < sec_w + sections[2]) {
                theta = theta_w;
            }
            else if (sector >= sec_w + sections[2]) {
                theta = theta_e;
            }
        }

        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta_t *= theta_scale;
        theta_w *= theta_scale;
        theta_h *= theta_scale;
        theta_e *= theta_scale;
    }
}


template<typename T>
static void rotate_pairs(const int64_t n, const int64_t n_offset, const float * cache, const T * src_data, T * dst_data, const int scale = 2) {
  for (int64_t i0 = 0; i0 < n; i0 += 2) {
    const int64_t ic = i0/scale; // hack for GGML_ROPE_TYPE_NORMAL, where we need ic = i0; for all other cases, ic = i0/2

    const float cos_theta = cache[i0 + 0];
    const float sin_theta = cache[i0 + 1];

    const T * const src = src_data + ic;
    T * dst             = dst_data + ic;

    const float x0 = type_conversion_table<T>::to_f32(src[0]);
    const float x1 = type_conversion_table<T>::to_f32(src[n_offset]);

    dst[0]        = type_conversion_table<T>::from_f32(x0*cos_theta - x1*sin_theta);
    dst[n_offset] = type_conversion_table<T>::from_f32(x0*sin_theta + x1*cos_theta);
  }
}

template<typename T> //float, ggml_fp16_t or ggml_bf16_t
static void ggml_compute_forward_rope_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const bool forward) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    int sections[4];

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    //const int n_ctx      = ((int32_t *) dst->op_params)[3];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const bool truncate = ggml_rope_get_truncate(dst);

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections,    (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const int n_offs = ((int32_t *) dst->op_params)[15];

    GGML_TENSOR_UNARY_OP_LOCALS

    //printf("ne0: %d, ne1: %d, ne2: %d, ne3: %d\n", ne0, ne1, ne2, ne3);
    //printf("n_past = %d, ne2 = %d\n", n_past, ne2);

    GGML_ASSERT(nb0 == nb00);
    GGML_ASSERT(nb0 == sizeof(T));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(dst);

    GGML_ASSERT(n_dims <= ne0);
    GGML_ASSERT(n_dims % 2 == 0);

    GGML_ASSERT(n_offs >= 0);
    GGML_ASSERT(n_offs % 2 == 0);
    GGML_ASSERT(n_offs + n_dims <= ne0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // row index used to determine which thread to use
    int ir = 0;

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);

    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE; // qwen3vl apply interleaved mrope
    const bool mrope_used = mode & GGML_ROPE_TYPE_MROPE;  // ggml_rope_multi, note: also true for vision (24 & 8 == true) and for imrope
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (mrope_used) {
        GGML_ASSERT(sections[0] > 0 || sections[1] > 0 || sections[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne0/2);
        GGML_ASSERT(n_offs == 0);
    }

    const float * freq_factors = NULL;
    if (src2 != NULL) {
        GGML_ASSERT(src2->type == GGML_TYPE_F32);
        GGML_ASSERT(src2->ne[0] >= n_dims / 2);
        freq_factors = (const float *) src2->data;
    }

    // backward process uses inverse rotation by cos and sin.
    // cos and sin build a rotation matrix, where the inverse is the transpose.
    // this essentially just switches the sign of sin.
    const float sin_sign = forward ? 1.0f : -1.0f;

    const int32_t * pos = (const int32_t *) src1->data;

    int64_t last_i2 = -1;
    float local_rope_cache[1024];
    float * rope_cache_ptr = (ne0 <= 1024)
        ? local_rope_cache
        : ((float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32)*ith);

    for (int64_t i3 = 0; i3 < ne3; i3++) { // batch
        for (int64_t i2 = 0; i2 < ne2; i2++) { // seq-len
            for (int64_t i1 = 0; i1 < ne1; i1++) { // attn-heads
                if (ir++ < ir0) continue; // skip rows mapped to other threads
                if (ir   > ir1) break;

                float * cache = rope_cache_ptr;
                if (last_i2 != i2) {
                    if (!mrope_used) {
                        const int64_t p = pos[i2];
                        ggml_rope_cache_init(p, freq_scale, freq_factors, corr_dims, ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale);
                    }
                    else {
                        const int64_t p_t = pos[i2];
                        const int64_t p_h = pos[i2 + ne2];
                        const int64_t p_w = pos[i2 + ne2 * 2];
                        const int64_t p_e = pos[i2 + ne2 * 3];
                        ggml_mrope_cache_init(
                            p_t, p_h, p_w, p_e, sections, is_imrope, is_vision,
                            freq_scale, freq_factors, corr_dims, ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale);
                    }

                    last_i2 = i2;
                }

                T * src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
                T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1);

                switch (mode) {
                    case GGML_ROPE_TYPE_NORMAL:
                        rotate_pairs<T>(n_dims, 1, cache, src + n_offs, dst_data + n_offs, 1);
                        break;
                    case GGML_ROPE_TYPE_NEOX:
                    case GGML_ROPE_TYPE_MROPE:
                    case GGML_ROPE_TYPE_IMROPE:
                        rotate_pairs<T>(n_dims, n_dims/2, cache, src + n_offs, dst_data + n_offs);
                        break;
                    case GGML_ROPE_TYPE_VISION:
                        rotate_pairs<T>(ne0, n_dims, cache, src, dst_data);
                        break;
                    default:
                        GGML_ABORT("rope type not supported");
                }

                if (!is_vision) {
                    // fill the remain channels with data from src tensor
                    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
                        if (i0 == n_offs) {
                            i0 += n_dims - 2; // skip the rotated channels
                            continue;
                        }
                        const T * const src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
                        T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + i0*nb0);

                        dst_data[0] = src[0];
                        dst_data[1] = src[1];
                    }
                }
            } //attn-heads
        }
    }
}

void ggml_compute_forward_rope(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, true);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rope_flt<ggml_bf16_t>(params, dst, true);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, true);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rope_back

void ggml_compute_forward_rope_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, false);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rope_flt<ggml_bf16_t>(params, dst, false);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, false);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_conv_transpose_1d

static void ggml_compute_forward_conv_transpose_1d_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nk = ne00*ne01*ne02;

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            ggml_fp16_t * const wdata = (ggml_fp16_t *) params->wdata + 0;

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const ggml_fp16_t * const src = (ggml_fp16_t *)((char *) src0->data + i02*nb02 + i01*nb01);
                    ggml_fp16_t * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // permute source data (src1) from (L x Cin) to (Cin x L)
        {
            ggml_fp16_t * const wdata = (ggml_fp16_t *) params->wdata + nk;
            ggml_fp16_t * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = GGML_CPU_FP32_TO_FP16(src[i10]);
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    ggml_fp16_t * const wdata     = (ggml_fp16_t *) params->wdata + 0;
    ggml_fp16_t * const wdata_src = wdata + nk;

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        ggml_fp16_t * wdata_kernel = wdata + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f16(ne02, &v, 0,
                        (ggml_fp16_t *)    wdata_src + i1n, 0,
                        (ggml_fp16_t *) wdata_kernel + i00*ne02, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

static void ggml_compute_forward_conv_transpose_1d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nk = ne00*ne01*ne02;

    GGML_ASSERT(nb00 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // prepare kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            float * const wdata = (float *) params->wdata + 0;

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * const src = (float *)((char *) src0->data + i02*nb02 + i01*nb01);
                    float * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // prepare source data (src1)
        {
            float * const wdata = (float *) params->wdata + nk;
            float * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = src[i10];
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * const wdata     = (float *) params->wdata + 0;
    float * const wdata_src = wdata + nk;

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        float * wdata_kernel = wdata + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f32(ne02, &v, 0,
                        wdata_src + i1n, 0,
                        wdata_kernel + i00*ne02, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_1d_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_1d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_im2col_f32
// src0: kernel [OC, IC, KH, KW]
// src1: image [N, IC, IH, IW]
// dst:  result [N, OH, OW, IC*KH*KW]
static void ggml_compute_forward_im2col_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne13 : ne12;
    const int64_t IC = is_2D ? ne12 : ne11;
    const int64_t IH = is_2D ? ne11 : 1;
    const int64_t IW = ne10;

    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    const int64_t OH = is_2D ? ne2 : 1;
    const int64_t OW = ne1;

    int ofs0 = is_2D ? nb13 : nb12;
    int ofs1 = is_2D ? nb12 : nb11;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t ioh = 0; ioh < OH; ioh++) { // 1
                for (int64_t iow = 0; iow < OW; iow++) {
                    for (int64_t iic = ith; iic < IC; iic += nth) {

                        // micro kernel
                        float * dst_data = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                        const float * const src_data = (float *)((char *) src1->data + in*ofs0 + iic*ofs1); // [IH, IW]

                        for (int64_t ikh = 0; ikh < KH; ikh++) {  // 1
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                const int64_t iih = ioh*s1 + ikh*d1 - p1;

                                if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = 0;
                                } else {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = (src_data[iih*IW + iiw]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}


// ggml_compute_forward_im2col_f16
// src0: kernel [OC, IC, KH, KW]
// src1: image [N, IC, IH, IW]
// dst:  result [N, OH, OW, IC*KH*KW]
static void ggml_compute_forward_im2col_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F16);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne13 : ne12;
    const int64_t IC = is_2D ? ne12 : ne11;
    const int64_t IH = is_2D ? ne11 : 1;
    const int64_t IW = ne10;

    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    const int64_t OH = is_2D ? ne2 : 1;
    const int64_t OW = ne1;

    int ofs0 = is_2D ? nb13 : nb12;
    int ofs1 = is_2D ? nb12 : nb11;

    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        ggml_fp16_t * const wdata = (ggml_fp16_t *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t ioh = 0; ioh < OH; ioh++) { // 1
                for (int64_t iow = 0; iow < OW; iow++) {
                    for (int64_t iic = ith; iic < IC; iic += nth) {

                        // micro kernel
                        ggml_fp16_t * dst_data = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                        const float * const src_data_f32 = src1->type == GGML_TYPE_F32
                            ? (const float *)((const char *) src1->data + in*ofs0 + iic*ofs1)
                            : nullptr; // [IH, IW]
                        const ggml_fp16_t * const src_data_f16 = src1->type == GGML_TYPE_F16
                            ? (const ggml_fp16_t *)((const char *) src1->data + in*ofs0 + iic*ofs1)
                            : nullptr; // [IH, IW]

                        for (int64_t ikh = 0; ikh < KH; ikh++) {  // 1
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                const int64_t iih = ioh*s1 + ikh*d1 - p1;

                                if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = 0;
                                } else {
                                    if (src_data_f32 != nullptr) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(src_data_f32[iih*IW + iiw]);
                                    } else {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = src_data_f16[iih*IW + iiw];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_im2col(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_im2col_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_im2col_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_im2col_back_f32

void ggml_compute_forward_im2col_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients of forward pass output
    const ggml_tensor * src1 = dst->src[1]; // convolution kernel

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne3 : ne2;
    const int64_t IC = is_2D ? ne2 : ne1;
    const int64_t IH = is_2D ? ne1 : 1;
    const int64_t IW = ne0;

    const int64_t KH = is_2D ? ne11 : 1;
    const int64_t KW = ne10;

    const int64_t OH = is_2D ? ne02 : 1;
    const int64_t OW = ne01;

    int ofs0 = is_2D ? nb3 : nb2;
    int ofs1 = is_2D ? nb2 : nb1;

    GGML_ASSERT(nb0  == sizeof(float));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iic = ith; iic < IC; iic += nth) {
                for (int64_t iih = 0; iih < IH; iih++) {
                    for (int64_t iiw = 0; iiw < IW; iiw++) {

                        // micro kernel
                        float grad = 0.0f;
                        for (int64_t ikh = 0; ikh < KH; ikh++) {
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                // For s0 > 1 some values were skipped over in the forward pass.
                                // These values have tmpw % s0 != 0 and need to be skipped in the backwards pass as well.
                                const int64_t tmpw = (iiw + p0 - ikw*d0);
                                if (tmpw % s0 != 0) {
                                    continue;
                                }
                                const int64_t iow = tmpw / s0;

                                // Equivalent logic as above except for s1.
                                int64_t ioh;
                                if (is_2D) {
                                    const int64_t tmph = iih + p1 - ikh*d1;

                                    if (tmph % s1 != 0) {
                                        continue;
                                    }

                                    ioh = tmph / s1;
                                } else {
                                    ioh = 0;
                                }

                                if (iow < 0 || iow >= OW || ioh < 0 || ioh >= OH) {
                                    continue;
                                }

                                const float * const grad_in = (const float *) src0->data
                                    + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                                grad += grad_in[iic*(KH*KW) + ikh*KW + ikw];
                            }
                        }
                        float * dst_data = (float *)((char *) wdata + (in*ofs0 + iic*ofs1)); // [IH, IW]
                        dst_data[iih*IW + iiw] = grad;
                    }
                }
            }
        }
    }
}


// ggml_compute_forward_im2col_3d_f16
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F16);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;
    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        ggml_fp16_t * const wdata = (ggml_fp16_t *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            ggml_fp16_t * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(*s);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ggml_compute_forward_im2col_3d_f32
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;

    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            float * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW || iid < 0 || iid >= ID) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = *s;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}


void ggml_compute_forward_im2col_3d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_im2col_3d_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_im2col_3d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_call_mul_mat(ggml_type type, const ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                              void * a, void * b, float * c) {
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    struct ggml_tensor src1 = {};
    src1.type  = type;
    src1.ne[0] = k;
    src1.ne[1] = m;
    src1.ne[2] = 1;
    src1.ne[3] = 1;
    src1.nb[0] = traits->type_size;
    src1.nb[1] = k * traits->type_size;
    src1.nb[2] = src1.nb[1];
    src1.nb[3] = src1.nb[2];
    src1.data  = a;

    struct ggml_tensor src0 = {};
    src0.type  = type;
    src0.ne[0] = k;
    src0.ne[1] = n;
    src0.ne[2] = 1;
    src0.ne[3] = 1;
    src0.nb[0] = traits->type_size;
    src0.nb[1] = k * traits->type_size;
    src0.nb[2] = src0.nb[1];
    src0.nb[3] = src0.nb[2];
    src0.data  = b;

    struct ggml_tensor dst = {};
    dst.ne[0] = n;
    dst.ne[1] = m;
    dst.ne[2] = 1;
    dst.ne[3] = 1;
    dst.nb[0] = sizeof(float);
    dst.nb[1] = n * sizeof(float);
    dst.nb[2] = dst.nb[1];
    dst.nb[3] = dst.nb[2];
    dst.data  = c;
    dst.src[0] = &src0;
    dst.src[1] = &src1;

    ggml_compute_forward_mul_mat(params, &dst);
}

static inline int64_t ggml_wrap_around(int64_t coord, int64_t size) {
    return (coord  + size) % size; // adding size avoids negative number weirdness
}

// ggml_compute_forward_col2im_1d
//
// Scatter-add columns [K*OC, T_in] -> signal [T_out, OC]
// where T_out = (T_in - 1)*s + K - 2*p.  Gather approach: each output reads ceil(K/s) inputs.
// Parallelized over the time axis so the split stays balanced whatever OC is.
// Supports F32, F16, BF16 input/output (same type), F32 accumulator.

template <typename elem_t>
static void ggml_compute_forward_col2im_1d_impl(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];  // [K*OC, T_in]

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t OC = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];

    const int64_t K_OC = src->ne[0];
    const int64_t T_in = src->ne[1];
    const int64_t K    = K_OC / OC;
    const int64_t T_out = dst->ne[0];

    const elem_t * col_data = (const elem_t *) src->data;
    elem_t       * dst_data = (elem_t *) dst->data;

    const int ith = params->ith;
    const int nth = params->nth;

    // Parallelize over the time axis: the split stays balanced whatever OC is,
    // down to OC = 1 for mono audio, and threads read disjoint column bands
    const int64_t dr = (T_out + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = it0 + dr < T_out ? it0 + dr : T_out;

    for (int64_t oc = 0; oc < OC; oc++) {
        for (int64_t t_out = it0; t_out < it1; t_out++) {
            const int64_t t_abs = t_out + p0;  // absolute position in uncropped signal
            // Gather: find all (t_in, k) where t_in * s + k == t_abs, 0 <= k < K
            int64_t t_in_min = (t_abs - K + 1 + s0 - 1) / s0;  // ceil((t_abs-K+1)/s)
            if (t_in_min < 0) t_in_min = 0;
            int64_t t_in_max = t_abs / s0;
            if (t_in_max >= T_in) t_in_max = T_in - 1;

            float sum = 0.0f;
            for (int64_t t_in = t_in_min; t_in <= t_in_max; t_in++) {
                int64_t k = t_abs - t_in * s0;
                if (k >= 0 && k < K) {
                    // col layout: [K*OC, T_in], element (oc*K+k, t_in)
                    sum += type_conversion_table<elem_t>::to_f32(col_data[(oc * K + k) + t_in * K_OC]);
                }
            }
            // dst layout: [T_out, OC], element (t_out, oc)
            dst_data[t_out + oc * T_out] = type_conversion_table<elem_t>::from_f32(sum);
        }
    }
}

void ggml_compute_forward_col2im_1d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:  ggml_compute_forward_col2im_1d_impl<float>      (params, dst); break;
        case GGML_TYPE_F16:  ggml_compute_forward_col2im_1d_impl<ggml_fp16_t>(params, dst); break;
        case GGML_TYPE_BF16: ggml_compute_forward_col2im_1d_impl<ggml_bf16_t>(params, dst); break;
        default: GGML_ABORT("col2im_1d: unsupported type %d", dst->src[0]->type);
    }
}

// ggml_compute_forward_conv_2d


static void ggml_compute_forward_conv_2d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,  // [KW, KH, IC, OC]
                                              const ggml_tensor *         src,     // [W, H, C, N]
                                              ggml_tensor *               dst,     // [OW, OH, OC, N]
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const ggml_type_traits * traits = ggml_get_type_traits(kernel_type);

    const int32_t stride_x   = dst->op_params[0];
    const int32_t stride_y   = dst->op_params[1];
    const int32_t pad_x      = dst->op_params[2];
    const int32_t pad_y      = dst->op_params[3];
    const int32_t dilation_x = dst->op_params[4];
    const int32_t dilation_y = dst->op_params[5];

    const int64_t c_in  = src->ne[2];
    const int64_t c_out = kernel->ne[3];
    GGML_ASSERT(c_in == kernel->ne[2]);

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n           = knl_w * knl_h * c_in;
    const int64_t patch_total     = dst->ne[3] * dst_w * dst_h;

    const int64_t space_per_patch   = knl_n * traits->type_size + c_out * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {

        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch,
                                              patch_total);
        const int64_t patch_n           = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        //im2col for a patch
        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t  batch_n     =  p / (dst_w * dst_h);
            const int64_t  src_x       = (p / dst_w) % dst_h;
            const int64_t  src_y       =  p % dst_w;

            const float * src_base = (const float *)((const char *)src_data + batch_n * src->nb[3]);
            char *        dst_row  = (char *) tmp + (p % patches_per_batch) * knl_n * traits->type_size;

            for (int64_t ic = 0; ic < c_in; ++ic) {
                for (int64_t ky = 0; ky < knl_h; ++ky) {
                    for (int64_t kx = 0; kx < knl_w; ++kx) {
                        const int64_t sy = src_x * stride_y + ky * dilation_y - pad_y;
                        const int64_t sx = src_y * stride_x + kx * dilation_x - pad_x;

                        int64_t dst_idx = ic * (knl_h * knl_w) + ky * knl_w + kx;

                        float src_val;
                        if (sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                            src_val = 0.0f;
                        } else {
                            const float * src_ptr = (const float *)((const char *)src_base + sx * src->nb[0] + sy * src->nb[1] + ic * src->nb[2]);
                            src_val               = *src_ptr;
                        }

                        char * element_ptr = dst_row + dst_idx * traits->type_size;
                        if (kernel_type == GGML_TYPE_F32) {
                            *(float *) element_ptr = src_val;
                        } else if (kernel_type == GGML_TYPE_F16) {
                            *(ggml_fp16_t *) element_ptr = GGML_CPU_FP32_TO_FP16(src_val);
                        }
                    }
                }
            }
        }   // patches handled by this thread

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n * traits->type_size);

        GGML_ASSERT(gemm_output + patch_n * c_out <= (float*)tmp + params->wsize);

        // GEMM: patches[patch_n, knl_n] × kernel[knl_n, c_out] = output[patch_n, c_out]
        ggml_call_mul_mat(kernel_type, params, patch_n, c_out, knl_n, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);


        //permute back [OC, N, OH, OW] to [N, OC, OH, OW]
        const int64_t permute_per_thread = (patch_n + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p       = patch_start_batch + i;
            const int64_t batch_n = p / (dst_w * dst_h);
            const int64_t dst_y   = (p / dst_w) % dst_h;
            const int64_t dst_x   = p % dst_w;

            for (int64_t oc = 0; oc < c_out; ++oc) {
                const float value = gemm_output[i * c_out + oc];
                float * dst_ptr = (float *)((char *)dst_data + dst_x * dst->nb[0] + dst_y * dst->nb[1] + oc * dst->nb[2] + batch_n * dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    ggml_compute_forward_conv_2d_impl(params, src0, src1, dst, src0->type);
}

// ggml_compute_forward_conv_3d

static void ggml_compute_forward_conv_3d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,
                                              const ggml_tensor *         src,
                                              ggml_tensor *               dst,
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const ggml_type_traits * traits = ggml_get_type_traits(kernel_type);

    const int32_t s0 = dst->op_params[0];
    const int32_t s1 = dst->op_params[1];
    const int32_t s2 = dst->op_params[2];
    const int32_t p0 = dst->op_params[3];
    const int32_t p1 = dst->op_params[4];
    const int32_t p2 = dst->op_params[5];
    const int32_t d0 = dst->op_params[6];
    const int32_t d1 = dst->op_params[7];
    const int32_t d2 = dst->op_params[8];
    const int32_t c  = dst->op_params[9];
    const int32_t n  = dst->op_params[10];
    const int32_t oc = dst->op_params[11];

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t src_d = src->ne[2];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t knl_d = kernel->ne[2];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];
    const int64_t dst_d = dst->ne[2];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n_per_channel = knl_w * knl_h * knl_d;
    const int64_t knl_n_total       = knl_n_per_channel * c;
    const int64_t patch_total       = n * dst_w * dst_h * dst_d;

    const int64_t space_per_patch   = knl_n_total * traits->type_size + oc * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {
        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch, patch_total);
        const int64_t patch_n_in_batch  = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            char * dst_row = (char *) tmp + (p % patches_per_batch) * knl_n_total * traits->type_size;

            for (int64_t ic = 0; ic < c; ++ic) {
                for (int64_t kz = 0; kz < knl_d; ++kz) {
                    for (int64_t ky = 0; ky < knl_h; ++ky) {
                        for (int64_t kx = 0; kx < knl_w; ++kx) {
                            const int64_t sz = dst_z * s2 + kz * d2 - p2;
                            const int64_t sy = dst_y * s1 + ky * d1 - p1;
                            const int64_t sx = dst_x * s0 + kx * d0 - p0;

                            int64_t dst_idx = ic * knl_n_per_channel + kz * (knl_h * knl_w) + ky * knl_w + kx;

                            float src_val;
                            if (sz < 0 || sz >= src_d || sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                                src_val = 0.0f;
                            } else {
                                const int64_t cn_idx = batch_idx * c + ic;
                                const float * src_ptr = (const float *)((const char *)src_data + sx*src->nb[0] + sy*src->nb[1] + sz*src->nb[2] + cn_idx*src->nb[3]);
                                src_val = *src_ptr;
                            }

                            char * element_ptr = dst_row + dst_idx * traits->type_size;
                            if (kernel_type == GGML_TYPE_F32) {
                                *(float *)element_ptr = src_val;
                            } else if (kernel_type == GGML_TYPE_F16) {
                                *(ggml_fp16_t *)element_ptr = GGML_CPU_FP32_TO_FP16(src_val);
                            }
                        }
                    }
                }
            }
        }

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n_total * traits->type_size);
        ggml_call_mul_mat(kernel_type, params, patch_n_in_batch, oc, knl_n_total, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);

        const int64_t permute_per_thread = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n_in_batch);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p = patch_start_batch + i;
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            for (int64_t ioc = 0; ioc < oc; ++ioc) {
                const float value = gemm_output[i * oc + ioc];
                const int64_t ocn_idx = batch_idx * oc + ioc;
                float * dst_ptr = (float *)((char *)dst_data + dst_x*dst->nb[0] + dst_y*dst->nb[1] + dst_z*dst->nb[2] + ocn_idx*dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_3d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    ggml_compute_forward_conv_3d_impl(params, src0, src1, dst, src0->type);
}

template <typename kernel_t>
static void ggml_compute_forward_conv_transpose_2d_impl(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nk = ne00*ne01*ne02*ne03;

    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute kernel data (src0) from (Kw x Kh x Cout x Cin) to (Cin x Kw x Kh x Cout)
        {
            kernel_t * const wdata = (kernel_t *) params->wdata + 0;

            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    const kernel_t * const src = (kernel_t *)((char *) src0->data + i03*nb03 + i02*nb02);
                    kernel_t * dst_data = wdata + i02*ne01*ne00*ne03;
                    for (int64_t i01 = 0; i01 < ne01; i01++) {
                        for (int64_t i00 = 0; i00 < ne00; i00++) {
                            dst_data[i01*ne00*ne03 + i00*ne03 + i03] = src[i01 * ne00 + i00];
                        }
                    }
                }
            }
        }

        // permute source data (src1) from (Sw x Sh x Cin) to (Cin x Sw x Sh), for all batches
        {
            kernel_t * const wdata = (kernel_t *) params->wdata + nk;
            for (int i13 = 0; i13 < ne13; i13++) {
                kernel_t * const wdata_b = wdata + i13*ne10*ne11*ne12;
                for (int i12 = 0; i12 < ne12; i12++) {
                    for (int i11 = 0; i11 < ne11; i11++) {
                        const float * const src = (float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11);
                        kernel_t * dst_data = wdata_b + i11*ne10*ne12;
                        for (int i10 = 0; i10 < ne10; i10++) {
                            if constexpr (std::is_same_v<kernel_t, ggml_fp16_t>) {
                                dst_data[i10*ne12 + i12] = GGML_CPU_FP32_TO_FP16(src[i10]);
                            } else {
                                dst_data[i10*ne12 + i12] = src[i10];
                            }
                        }
                    }
                }
            }
        }

        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t stride = ggml_get_op_params_i32(dst, 0);

    // total patches in dst
    const int np = ne2;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    kernel_t * const wdata = (kernel_t *) params->wdata + 0;
    kernel_t * const wdata_src = wdata + nk;

    for (int i2 = ip0; i2 < ip1; i2++) { // Cout
        kernel_t * wdata_kernel = wdata + i2*ne01*ne00*ne03;
        for (int i3 = 0; i3 < ne3; i3++) { // batch
            float * dst_data = (float *)((char *) dst->data + i3*nb3 + i2*nb2);
            kernel_t * wdata_src_b = wdata_src + i3*ne10*ne11*ne12;
            for (int i11 = 0; i11 < ne11; i11++) {
                for (int i10 = 0; i10 < ne10; i10++) {
                    const int i1n = i11*ne10*ne12 + i10*ne12;
                    for (int i01 = 0; i01 < ne01; i01++) {
                        for (int i00 = 0; i00 < ne00; i00++) {
                            float v = 0;
                            if constexpr (std::is_same_v<kernel_t, ggml_fp16_t>) {
                                ggml_vec_dot_f16(ne03, &v, 0,
                                        wdata_src_b + i1n, 0,
                                        wdata_kernel + i01*ne00*ne03 + i00*ne03, 0, 1);
                            } else {
                                ggml_vec_dot_f32(ne03, &v, 0,
                                        wdata_src_b + i1n, 0,
                                        wdata_kernel + i01*ne00*ne03 + i00*ne03, 0, 1);
                            }
                            dst_data[(i11*stride + i01)*ne0 + i10*stride + i00] += v;
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_2d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_2d_impl<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_2d_impl<float>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_conv_2d_dw

struct ggml_conv_2d_dw_params {
    int64_t channels;
    int64_t batch;
    int64_t src_w;
    int64_t src_h;
    int64_t dst_w;
    int64_t dst_h;
    int64_t knl_w;
    int64_t knl_h;
    int stride_x;
    int stride_y;
    int pad_x;
    int pad_y;
    int dilation_x;
    int dilation_y;
};

static inline float ggml_conv_2d_dw_knl_f32(const char * data, int64_t i, ggml_type type) {
    if (type == GGML_TYPE_F16) {
        return GGML_FP16_TO_FP32(((const ggml_fp16_t *)data)[i]);
    }
    return ((const float *)data)[i];
}

static void ggml_compute_forward_conv_2d_dw_cwhn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t c = p.channels;
    const char * knl_data = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    const int64_t rows_total = p.dst_h * p.batch;
    const int64_t rows_per_thread = (rows_total + params->nth - 1) / params->nth;
    const int64_t row_start = params->ith * rows_per_thread;
    const int64_t row_end = MIN(row_start + rows_per_thread, rows_total);

#ifdef GGML_SIMD
    int64_t c_pkg_end = 0;
    int64_t pkg_size = GGML_F32_EPR;
    if (knl_type == GGML_TYPE_F32) {
    #if defined(__ARM_FEATURE_SVE)
        pkg_size = svcntw();
    #else
        pkg_size = GGML_F32_EPR;
    #endif
        c_pkg_end = (c / pkg_size) * pkg_size;
    }
#else
    const int64_t c_pkg_end = 0;
#endif

    for (int64_t row = row_start; row < row_end; ++row) {
        const int64_t dst_y = row % p.dst_h;
        const float * src_data = (const float *)src->data + (row / p.dst_h) * p.src_w * p.src_h * c;
        for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {
            float * dst_data = (float *)dst->data + (row * p.dst_w + dst_x) * c;
            const int64_t src_y_base = dst_y * p.stride_y - p.pad_y;
            const int64_t src_x_base = dst_x * p.stride_x - p.pad_x;

#ifdef GGML_SIMD
            for (int64_t c_i = 0; c_i < c_pkg_end; c_i += pkg_size) {
                GGML_F32_VEC sum = GGML_F32_VEC_ZERO;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        const float * kp = (const float *)knl_data + (knl_y * p.knl_w + knl_x) * c + c_i;
                        GGML_F32_VEC k = GGML_F32_VEC_LOAD(kp);
                        GGML_F32_VEC s = GGML_F32_VEC_LOAD(src_data + (src_y * p.src_w + src_x) * c + c_i);
                        sum = GGML_F32_VEC_FMA(sum, k, s);
                    }
                }
                GGML_F32_VEC_STORE(dst_data + c_i, sum);
            }
#endif
            for (int64_t c_i = c_pkg_end; c_i < c; ++c_i) {
                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_data, (knl_y * p.knl_w + knl_x) * c + c_i, knl_type)
                             * src_data[(src_y * p.src_w + src_x) * c + c_i];
                    }
                }
                dst_data[c_i] = sum;
            }
        }
    }
}

static void ggml_compute_forward_conv_2d_dw_whcn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t n = p.channels * p.batch;
    const int64_t per_thread = (n + params->nth - 1) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end = MIN(start + per_thread, n);
    const char * knl_base = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    for (int64_t i = start; i < end; ++i) {
        const int64_t knl_offset = (i % p.channels) * p.knl_w * p.knl_h;
        const float * src_data = (const float *)src->data + i * p.src_w * p.src_h;
        float * dst_data = (float *)dst->data + i * p.dst_w * p.dst_h;

        for (int64_t dst_y = 0; dst_y < p.dst_h; ++dst_y) {
            for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {

                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = dst_y * p.stride_y + knl_y * p.dilation_y - p.pad_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = dst_x * p.stride_x + knl_x * p.dilation_x - p.pad_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_base, knl_offset + knl_y * p.knl_w + knl_x, knl_type)
                             * src_data[src_y * p.src_w + src_x];
                    }
                }
                dst_data[dst_y * p.dst_w + dst_x] = sum;
            }
        }
    }
}

void ggml_compute_forward_conv_2d_dw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src = dst->src[1];
    ggml_conv_2d_dw_params p;
    p.channels = src->ne[2];
    p.batch = src->ne[3];
    p.src_w = src->ne[0];
    p.src_h = src->ne[1];
    p.dst_w = dst->ne[0];
    p.dst_h = dst->ne[1];
    p.knl_w = kernel->ne[0];
    p.knl_h = kernel->ne[1];
    p.stride_x = dst->op_params[0];
    p.stride_y = dst->op_params[1];
    p.pad_x = dst->op_params[2];
    p.pad_y = dst->op_params[3];
    p.dilation_x = dst->op_params[4];
    p.dilation_y = dst->op_params[5];

    GGML_ASSERT(kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_F16);
    GGML_ASSERT(kernel->ne[3] == p.channels);
    GGML_ASSERT(dst->ne[3] == p.batch);

    if (ggml_is_contiguous(src)) {
        ggml_compute_forward_conv_2d_dw_whcn(params, src, kernel, dst, p);
    } else if (ggml_is_contiguous_channels(src)) {
        GGML_ASSERT(kernel->nb[0] >= kernel->nb[2] && kernel->nb[1] >= kernel->nb[0]);
        ggml_compute_forward_conv_2d_dw_cwhn(params, src, kernel, dst, p);
    } else {
        GGML_ABORT("non-contiguous memory layout not supported");
    }
}

// ggml_compute_forward_pool_1d_ksp
static void ggml_compute_forward_pool_1d_ksp(
        const ggml_compute_params * params,
        const ggml_op_pool op,
        const int k,
        const int s,
        const int p,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int64_t IW = src->ne[0];
    const int64_t OW = dst->ne[0];

    const int64_t nr = ggml_nrows(src);

    for (int64_t ir = 0; ir < nr; ++ir) {
        const char * srow_bytes =            (const char *) src->data + ir * src->nb[1];
        float      * drow       = (float *) ((      char *) dst->data + ir * dst->nb[1]);

        for (int64_t ow = 0; ow < OW; ++ow) {
            float res = 0;
            switch (op) {
                case GGML_OP_POOL_AVG: res = 0.0f;     break;
                case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            int count = 0;
            const int base = (int) ow * s - p;

            for (int ki = 0; ki < k; ++ki) {
                const int j = base + ki;
                if (j < 0 || j >= (int) IW) {
                    continue;
                }

                float v;
                if (src->type == GGML_TYPE_F32) {
                    v = ((const float *) srow_bytes)[j];
                } else {
                    v = GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) srow_bytes)[j]);
                }

                switch (op) {
                    case GGML_OP_POOL_AVG: res += v;                break;
                    case GGML_OP_POOL_MAX: res =  std::max(v, res); break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                ++count;
            }

            switch (op) {
                case GGML_OP_POOL_AVG: res = (count > 0) ? (res / count) : 0.0f; break;
                case GGML_OP_POOL_MAX:                                           break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            drow[ow] = res;
        }
    }
}

// ggml_compute_forward_pool_1d

void ggml_compute_forward_pool_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int s0 = opts[2];
    const int p0 = opts[3];

    ggml_compute_forward_pool_1d_ksp(params, op, k0, s0, p0, dst);
}

// ggml_compute_forward_pool_2d

void ggml_compute_forward_pool_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;

    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];
    const char * cdata = (const char*)src->data;
    const char * const data_end = cdata + ggml_nbytes(src);

    const int64_t px = dst->ne[0];
    const int64_t py = dst->ne[1];
    const int64_t pa = px * py;

    float * dplane = (float *)dst->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            float * const drow = dplane + oy * px;
            float * const out  = drow;

            for (int ox = 0; ox < px; ++ox) {
                float res = 0;
                switch (op) {
                    case GGML_OP_POOL_AVG: res = 0;        break;
                    case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                for (int ky = 0; ky < k1; ++ky) {
                    if (iy + ky < 0 || iy + ky >= src->ne[1]) {
                        continue;
                    }

                    const void * srow = (const void *)(cdata + src->nb[1] * (iy + ky));
                    for (int kx = 0; kx < k0; ++kx) {
                        int j = ix + kx;
                        if (j < 0 || j >= src->ne[0]) {
                            continue;
                        }

                        const float srow_j = (src->type == GGML_TYPE_F32) ? ((const float*)srow)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t*)srow)[j]);
                        switch (op) {
                            case GGML_OP_POOL_AVG: res += srow_j;                break;
                            case GGML_OP_POOL_MAX: res =  std::max(srow_j, res); break;
                            case GGML_OP_POOL_COUNT:               GGML_ABORT("fatal error");
                        }
                    }
                }
                switch (op) {
                    case GGML_OP_POOL_AVG:           res /= ka; break;
                    case GGML_OP_POOL_MAX:                      break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                out[ox] = res;
            }
        }

        cdata  += src->nb[2];
        dplane += pa;
    }
}

// ggml_compute_forward_pool_2d_back

void ggml_compute_forward_pool_2d_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src  = dst->src[0];
    const ggml_tensor * dstf = dst->src[1]; // forward tensor of dst

    assert(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];

    char       * cdata  = (char       *) dst->data;
    const char * cdataf = (const char *) dstf->data;
    const char * const data_end = cdata + ggml_nbytes(dst);

    GGML_ASSERT(params->ith == 0);
    memset(cdata, 0, ggml_nbytes(dst));

    const int64_t px = src->ne[0];
    const int64_t py = src->ne[1];
    const int64_t pa = px * py;

    const float * splane = (const float *) src->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            const float * const srow = splane + oy * px;
            for (int ox = 0; ox < px; ++ox) {
                const float grad0 = srow[ox];

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                if (op == GGML_OP_POOL_MAX) {
                    float maxval = -FLT_MAX;
                    int kxmax = -1;
                    int kymax = -1;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        const void * drowf = (const void *)(cdataf + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            const float val = dst->type == GGML_TYPE_F32 ?
                                ((const float *) drowf)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drowf)[j]);
                            if (val <= maxval) {
                                continue;
                            }

                            maxval = val;
                            kxmax = kx;
                            kymax = ky;
                        }
                    }

                    if (kxmax == -1 || kymax == -1) {
                        continue;
                    }

                    void * drow = (void *)(cdata + dst->nb[1] * (iy + kymax));
                    const int j = ix + kxmax;
                    if (dst->type == GGML_TYPE_F32) {
                        ((float *) drow)[j] += grad0;
                    } else {
                        ((ggml_fp16_t *) drow)[j] = GGML_CPU_FP32_TO_FP16(grad0 + GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drow)[j]));
                    }
                } else if (op == GGML_OP_POOL_AVG) {
                    const float grad = grad0 / ka;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        void * drow = (void *)(cdata + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            if (dst->type == GGML_TYPE_F32) {
                                ((float *) drow)[j] += grad;
                            } else {
                                ((ggml_fp16_t *) drow)[j] += GGML_CPU_FP32_TO_FP16(grad);
                            }
                        }
                    }
                } else {
                    GGML_ASSERT(false);
                }
            }
        }

        cdata  += dst->nb[2];
        cdataf += dst->nb[2];
        splane += pa;
    }
}

// ggml_compute_forward_upscale

static void ggml_compute_forward_upscale_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float sf0 = (float)ne0/src0->ne[0];
    float sf1 = (float)ne1/src0->ne[1];
    float sf2 = (float)ne2/src0->ne[2];
    float sf3 = (float)ne3/src0->ne[3];
    float pixel_offset = 0.5f;

    const int32_t mode_flags = ggml_get_op_params_i32(dst, 0);
    const ggml_scale_mode mode = (ggml_scale_mode) (mode_flags & 0xFF);

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        pixel_offset = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

    if (mode == GGML_SCALE_MODE_NEAREST) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const int64_t i01 = i1 / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const int64_t i00 = i0 / sf0;

                        const float * x = (float *)((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              float * y = (float *)((char *)  dst->data +  i0*nb0  +  i1*nb1  +  i2*nb2  +  i3*nb3);

                        *y = *x;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR && (mode_flags & GGML_SCALE_FLAG_ANTIALIAS)) {
        // Similar to F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)
        // https://github.com/pytorch/pytorch/blob/8871ff29b743948d1225389d5b7068f37b22750b/aten/src/ATen/native/cpu/UpSampleKernel.cpp
        auto triangle_filter = [](float x) -> float {
            return std::max(1.0f - fabsf(x), 0.0f);
        };

        // support and invscale, minimum 1 pixel for bilinear
        const float support1  = std::max(1.0f, 1.0f / sf1);
        const float invscale1 = 1.0f / support1;
        const float support0  = std::max(1.0f, 1.0f / sf0);
        const float invscale0 = 1.0f / support0;

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float) i1 + pixel_offset) / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float) i0 + pixel_offset) / sf0;

                        // the range of source pixels that contribute
                        const int64_t x_min = std::max<int64_t>(x - support0 + pixel_offset, 0);
                        const int64_t x_max = std::min<int64_t>(x + support0 + pixel_offset, ne00);
                        const int64_t y_min = std::max<int64_t>(y - support1 + pixel_offset, 0);
                        const int64_t y_max = std::min<int64_t>(y + support1 + pixel_offset, ne01);

                        // bilinear filter with antialiasing
                        float val = 0.0f;
                        float total_weight = 0.0f;

                        for (int64_t sy = y_min; sy < y_max; sy++) {
                            const float weight_y = triangle_filter((sy - y + pixel_offset) * invscale1);

                            for (int64_t sx = x_min; sx < x_max; sx++) {
                                const float weight_x = triangle_filter((sx - x + pixel_offset) * invscale0);
                                const float weight = weight_x * weight_y;

                                if (weight <= 0.0f) {
                                    continue;
                                }

                                const float pixel = *(const float *)((const char *)src0->data + sx*nb00 + sy*nb01 + i02*nb02 + i03*nb03);
                                val += pixel * weight;
                                total_weight += weight;
                            }
                        }

                        if (total_weight > 0.0f) {
                            val /= total_weight;
                        }

                        float * dst_ptr = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *dst_ptr = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    int64_t y0 = (int64_t)floorf(y);
                    int64_t y1 = y0 + 1;

                    y0 = std::max(int64_t(0), std::min(y0, ne01 - 1));
                    y1 = std::max(int64_t(0), std::min(y1, ne01 - 1));

                    float dy = y - (float)y0;
                    dy = std::max(0.0f, std::min(dy, 1.0f));

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        int64_t x0 = (int64_t)floorf(x);
                        int64_t x1 = x0 + 1;

                        x0 = std::max(int64_t(0), std::min(x0, ne00 - 1));
                        x1 = std::max(int64_t(0), std::min(x1, ne00 - 1));

                        float dx = x - (float)x0;
                        dx = std::max(0.0f, std::min(dx, 1.0f));

                        // fetch the four surrounding pixel values and interpolate
                        const float a = *(const float *)((const char *)src0->data + x0*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float b = *(const float *)((const char *)src0->data + x1*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float c = *(const float *)((const char *)src0->data + x0*nb00 + y1*nb01 + i02*nb02 + i03*nb03);
                        const float d = *(const float *)((const char *)src0->data + x1*nb00 + y1*nb01 + i02*nb02 + i03*nb03);

                        const float val = a*(1 - dx)*(1 - dy) + b*dx*(1 - dy) + c*(1 - dx)*dy + d*dx*dy;

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BICUBIC) {
        // https://en.wikipedia.org/wiki/Bicubic_interpolation#Bicubic_convolution_algorithm
        const float a = -0.75f; // use alpha = -0.75 (same as PyTorch)
        auto weight1 = [a](float x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
        auto weight2 = [a](float x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
        auto bicubic = [=](float p0, float p1, float p2, float p3, float x) {
            const float w0 = weight2(x + 1);
            const float w1 = weight1(x + 0);
            const float w2 = weight1(1 - x);
            const float w3 = weight2(2 - x);
            return p0*w0 + p1*w1 + p2*w2 + p3*w3;
        };

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    const int64_t y0 = (int64_t)floorf(y);
                    const float dy = y - (float)y0;

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        const int64_t x0 = (int64_t)floorf(x);
                        const float dx = x - (float)x0;

                        auto p = [=](int64_t x_off, int64_t y_off) -> float {
                            int64_t i00 = std::max(int64_t(0), std::min(x0 + x_off, ne00 - 1));
                            int64_t i01 = std::max(int64_t(0), std::min(y0 + y_off, ne01 - 1));
                            return *(const float *)((const char *)src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                        };

                        const float val = bicubic(
                            bicubic(p(-1,-1), p(0,-1), p(1,-1), p(2,-1), dx),
                            bicubic(p(-1, 0), p(0, 0), p(1, 0), p(2, 0), dx),
                            bicubic(p(-1, 1), p(0, 1), p(1, 1), p(2, 1), dx),
                            bicubic(p(-1, 2), p(0, 2), p(1, 2), p(2, 2), dx), dy);

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else {
        GGML_ABORT("unsupported upscale mode");
    }
}

void ggml_compute_forward_upscale(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_upscale_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_pad

template<bool circular_t>
static void ggml_compute_forward_pad_f32(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float * dst_ptr = (float *) dst->data;
    const int32_t lp0 = ggml_get_op_params_i32(dst, 0);
    const int32_t rp0 = ggml_get_op_params_i32(dst, 1);
    const int32_t lp1 = ggml_get_op_params_i32(dst, 2);
    const int32_t rp1 = ggml_get_op_params_i32(dst, 3);
    const int32_t lp2 = ggml_get_op_params_i32(dst, 4);
    const int32_t rp2 = ggml_get_op_params_i32(dst, 5);
    const int32_t lp3 = ggml_get_op_params_i32(dst, 6);
    const int32_t rp3 = ggml_get_op_params_i32(dst, 7);

    const int64_t nrows = ne1 * ne2 * ne3;
    const bool src_row_contig = src0->nb[0] == sizeof(float);

    for (int64_t row = ith; row < nrows; row += nth) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / (ne1 * ne2);

        float * dst_row = dst_ptr + row * ne0;

        if constexpr (circular_t) {
            // circular padding wraps around on a torus
            const int64_t src_i1 = ggml_wrap_around(i1 - lp1, ne01);
            const int64_t src_i2 = ggml_wrap_around(i2 - lp2, ne02);
            const int64_t src_i3 = ggml_wrap_around(i3 - lp3, ne03);

            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int64_t src_i0 = ggml_wrap_around(i0 - lp0, ne00);
                dst_row[i0] = *(const float *)((const char *) src0->data + src_i3*nb03 + src_i2*nb02 + src_i1*nb01 + src_i0*nb00);
            }
        } else {
            const bool interior = (i1 >= lp1 && i1 < ne1 - rp1)
                               && (i2 >= lp2 && i2 < ne2 - rp2)
                               && (i3 >= lp3 && i3 < ne3 - rp3);
            if (!interior) {
                memset(dst_row, 0, ne0 * sizeof(float));
                continue;
            }

            const char * src_row = (const char *) src0->data + (i3 - lp3)*nb03 + (i2 - lp2)*nb02 + (i1 - lp1)*nb01;

            if (src_row_contig && lp0 >= 0 && rp0 >= 0) {
                memset(dst_row, 0, lp0 * sizeof(float));
                memcpy(dst_row + lp0, src_row, ne00 * sizeof(float));
                memset(dst_row + lp0 + ne00, 0, rp0 * sizeof(float));
            } else {
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    if (i0 >= lp0 && i0 < ne0 - rp0) {
                        dst_row[i0] = *(const float *)(src_row + (i0 - lp0)*nb00);
                    } else {
                        dst_row[i0] = 0.0f;
                    }
                }
            }
        }
    }
}


void ggml_compute_forward_pad(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const bool circular = (bool) ggml_get_op_params_i32(dst, 8);
    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (circular) {
                    ggml_compute_forward_pad_f32<true>(params, dst);
                } else {
                    ggml_compute_forward_pad_f32<false>(params, dst);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_pad_reflect_1d

void ggml_compute_forward_pad_reflect_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    const int32_t * opts = (const int32_t *) dst->op_params;
    const int p0 = opts[0];
    const int p1 = opts[1];

    GGML_TENSOR_UNARY_OP_LOCALS

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = ith; i1 < ne1; i1 += nth) {
                float * left  = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 +         p0*nb0);
                float * right = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 + (ne0-p1-1)*nb0);

                ggml_vec_cpy_f32(ne00, left, (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

                for (int i0 = 1; i0 <= p0; i0++) { left[-i0] = left[i0];   }
                for (int i0 = 1; i0 <= p1; i0++) { right[i0] = right[-i0]; }
            }
        }
    }
}

// ggml_compute_forward_roll

static int64_t ggml_wrap_index(int64_t i, int64_t ne) {
    if (i < 0) {
        return i + ne;
    } else if (i >= ne) {
        return i - ne;
    }
    return i;
}

static void ggml_compute_forward_roll_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const float * src_data = (const float *) src0->data;
    float * dst_data = (float *) dst->data;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int s0 = ggml_get_op_params_i32(dst, 0);
    const int s1 = ggml_get_op_params_i32(dst, 1);
    const int s2 = ggml_get_op_params_i32(dst, 2);
    const int s3 = ggml_get_op_params_i32(dst, 3);

    const int64_t total = ne1 * ne2 * ne3;
    const int64_t per_thread = (total + params->nth) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end   = std::min(start + per_thread, total);

    for (int64_t i = start; i < end; ++i) {
        const int64_t i1 = i % ne1;
        const int64_t i2 = (i / ne1) % ne2;
        const int64_t i3 = i / (ne2 * ne1);
        float * dst_row = dst_data + (i3*nb3 + i2*nb2 + i1*nb1) / sizeof(float);

        const int64_t i01 = ggml_wrap_index(i1 - s1, ne01);
        const int64_t i02 = ggml_wrap_index(i2 - s2, ne02);
        const int64_t i03 = ggml_wrap_index(i3 - s3, ne03);
        const float * src_row = src_data + (i03*nb03 + i02*nb02 + i01*nb01) / sizeof(float);

        const int64_t s = ggml_wrap_index(-s0, ne00);
        const int64_t n = ne00 - s;
        ggml_vec_cpy_f32(n, dst_row,     src_row + s);
        ggml_vec_cpy_f32(s, dst_row + n, src_row);
    }
}

void ggml_compute_forward_roll(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_roll_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_arange

static void ggml_compute_forward_arange_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const float start = ggml_get_op_params_f32(dst, 0);
    const float stop  = ggml_get_op_params_f32(dst, 1);
    const float step  = ggml_get_op_params_f32(dst, 2);

    const int64_t steps = (int64_t) ceilf((stop - start) / step);

    GGML_ASSERT(ggml_nelements(dst) == steps);

    for (int64_t i = ith; i < steps; i+= nth) {
        float value = start + step * i;
        ((float *)dst->data)[i] = value;
    }
}

void ggml_compute_forward_arange(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_arange_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_timestep_embedding_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int dim = ggml_get_op_params_i32(dst, 0);
    const int max_period = ggml_get_op_params_i32(dst, 1);

    int half = dim / 2;

    for (int64_t i = 0; i < ne00; i++) {
        float * embed_data = (float *)((char *)  dst->data +  i*nb1);
        for (int64_t j = ith; j < half; j += nth) {
            float timestep = ((float *)src0->data)[i];
            float freq = (float)expf(-logf(max_period) * j / half);
            float arg = timestep * freq;
            embed_data[j] = cosf(arg);
            embed_data[j + half] = sinf(arg);
        }
        if (dim % 2 != 0 && ith == 0) {
            embed_data[2 * half] = 0.f;
        }
    }
}

void ggml_compute_forward_timestep_embedding(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_timestep_embedding_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argsort

template<enum ggml_sort_order order>
struct cmp_argsort {
    const float * data;
    bool operator()(int32_t a, int32_t b) const {
        if constexpr (order == GGML_SORT_ORDER_ASC) {
            return data[a] < data[b];
        } else {
            return data[a] > data[b];
        }
    }
};

static void ggml_compute_forward_argsort_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    ggml_sort_order order = (ggml_sort_order) ggml_get_op_params_i32(dst, 0);

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

        for (int64_t j = 0; j < ne0; j++) {
            dst_data[j] = j;
        }

        switch (order) {
            case GGML_SORT_ORDER_ASC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_ASC>{src_data});
                break;

            case GGML_SORT_ORDER_DESC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_DESC>{src_data});
                break;

            default:
                GGML_ABORT("invalid sort order");
        }
    }
}

void ggml_compute_forward_argsort(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argsort_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_top_k

struct cmp_top_k {
    const float * data;
    bool operator()(int32_t a, int32_t b) const {
        return data[a] > data[b];
    }
};

static void ggml_compute_forward_top_k_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    const int top_k = ne0;

    int32_t * tmp = (int32_t *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

        for (int64_t j = 0; j < ne00; j++) {
            tmp[j] = j;
        }

        std::partial_sort(tmp, tmp + top_k, tmp + ne00, cmp_top_k{src_data});

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

        std::copy(tmp, tmp + top_k, dst_data);

        // emphasize that the order is not important
        if (top_k > 1) {
            std::swap(dst_data[0], dst_data[1]);
        }
    }
}

void ggml_compute_forward_top_k(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_top_k_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static bool ggml_compute_forward_flash_attn_ext_kvarn(
        const ggml_compute_params * params,
        ggml_tensor * dst);

#if defined(__AVX__) && (defined(__F16C__) || defined(__AVX2__)) && (defined(__FMA__) || defined(__AVX2__))
#define GGML_WUKONG_FA_AVX1_F16C_FMA 1
static inline __m128 wukong_vexp4_ps_fma(__m128 x) {
    const __m128 x_min = _mm_set1_ps(-88.3762626647949f);
    const __m128 x_cut = _mm_set1_ps(-88.0f);
    const __m128 xc    = _mm_max_ps(x, x_min);
    const __m128 fx    = _mm_round_ps(_mm_mul_ps(xc, _mm_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m128 r = _mm_fnmadd_ps(fx, _mm_set1_ps(0.693145751953125f), xc);
    r        = _mm_fnmadd_ps(fx, _mm_set1_ps(1.42860682030941723212e-6f), r);
    const __m128 r2 = _mm_mul_ps(r, r);
    __m128 y = _mm_fmadd_ps(_mm_set1_ps(1.9875691500e-4f), r, _mm_set1_ps(1.3981999507e-3f));
    y        = _mm_fmadd_ps(y, r, _mm_set1_ps(8.3334519073e-3f));
    y        = _mm_fmadd_ps(y, r, _mm_set1_ps(4.1665795894e-2f));
    y        = _mm_fmadd_ps(y, r, _mm_set1_ps(1.6666665459e-1f));
    y        = _mm_fmadd_ps(y, r, _mm_set1_ps(0.5f));
    y        = _mm_fmadd_ps(y, r2, r);
    y        = _mm_add_ps(y, _mm_set1_ps(1.0f));
    const __m128i k     = _mm_cvtps_epi32(fx);
    const __m128i pow2i = _mm_slli_epi32(_mm_add_epi32(k, _mm_set1_epi32(127)), 23);
    const __m128  res   = _mm_mul_ps(y, _mm_castsi128_ps(pow2i));
    return _mm_and_ps(res, _mm_cmpgt_ps(x, x_cut));
}

static inline void wukong_f16c_transpose_8x8(
        const ggml_fp16_t * const * rows,
        int col_off,
        float * GGML_RESTRICT dst,
        int dst_stride) {
    __m256 r0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (rows[0] + col_off)));
    __m256 r1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (rows[1] + col_off)));
    __m256 r2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (rows[2] + col_off)));
    __m256 r3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (rows[3] + col_off)));
    __m256 r4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (rows[4] + col_off)));
    __m256 r5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (rows[5] + col_off)));
    __m256 r6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (rows[6] + col_off)));
    __m256 r7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (rows[7] + col_off)));

    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_storeu_ps(dst + 0 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
}

static inline void wukong_f32_transpose_8x8(
        const __m256 r0, const __m256 r1, const __m256 r2, const __m256 r3,
        const __m256 r4, const __m256 r5, const __m256 r6, const __m256 r7,
        float * dst, int dst_stride) {
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_storeu_ps(dst + 0 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
}

static inline float wukong_hsum256_ps_avx1(__m256 v) {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline int beehive_parse_env_mode(const char * name) {
    const char * env = std::getenv(name);
    if (!env || !env[0] || strcmp(env, "0") == 0 || strcmp(env, "off") == 0) {
        return 0;
    }
    if (strcmp(env, "2") == 0) {
        return 2;
    }
    if (strcmp(env, "1") == 0 || strcmp(env, "on") == 0) {
        return 1;
    }
    return 0;
}

static inline __m128i wukong_hsum4_i32_vec(const __m128i r[4]) {
    const __m128i t0 = _mm_unpacklo_epi32(r[0], r[1]);
    const __m128i t1 = _mm_unpackhi_epi32(r[0], r[1]);
    const __m128i t2 = _mm_unpacklo_epi32(r[2], r[3]);
    const __m128i t3 = _mm_unpackhi_epi32(r[2], r[3]);
    return _mm_add_epi32(
        _mm_add_epi32(_mm_unpacklo_epi64(t0, t2), _mm_unpackhi_epi64(t0, t2)),
        _mm_add_epi32(_mm_unpacklo_epi64(t1, t3), _mm_unpackhi_epi64(t1, t3)));
}

static inline void wukong_store128_256ps(float * dst, __m256 v) {
    _mm_storeu_ps(dst + 0, _mm256_castps256_ps128(v));
    _mm_storeu_ps(dst + 4, _mm256_extractf128_ps(v, 1));
}
#else
#define GGML_WUKONG_FA_AVX1_F16C_FMA 0
#endif

static void ggml_compute_forward_flash_attn_ext_f16_gqa_chunk(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int64_t kv0, int64_t kv1,
        int64_t ic_start, int64_t ic_end,
        int64_t stripe_rows, int64_t stripe_phase, int64_t stripe_stride,
        float * partials, int64_t partial_stride) {

    const bool write_partials = (partials != nullptr);
    GGML_UNUSED(params);
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK  = nek0;
    const int64_t DV  = nev0;
    const int64_t rk2 = neq2 / nek2;
    GGML_ASSERT(neq1 == 1 && neq3 == 1 && nek3 == 1 && nev3 == 1);
    GGML_ASSERT(rk2 >= 1 && rk2 <= 16);

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));
    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const ggml_vec_dot_t kq_vec_dot = ggml_get_type_traits_cpu(k->type)->vec_dot;
    const ggml_type      q_ktype    = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    const ggml_from_float_t k_from_float = ggml_get_type_traits_cpu(q_ktype)->from_float;
    const ggml_to_float_t   v_to_float   = ggml_get_type_traits(v->type)->to_float;
    const size_t q_row_bytes = ggml_row_size(q_ktype, DK);

    static thread_local std::vector<float>   tls_vkq32;
    static thread_local std::vector<float>   tls_qf32;
    static thread_local std::vector<uint8_t> tls_qq;
    static thread_local std::vector<float>   tls_v32;

    if (tls_vkq32.size() < (size_t) (rk2 * DV)) {
        tls_vkq32.resize((size_t) (rk2 * DV));
    }
    if (tls_qf32.size() < (size_t) (rk2 * DK)) {
        tls_qf32.resize((size_t) (rk2 * DK));
    }
    if (tls_qq.size() < (size_t) rk2 * q_row_bytes + 64) {
        tls_qq.resize((size_t) rk2 * q_row_bytes + 64);
    }
    if (tls_v32.size() < (size_t) DV) {
        tls_v32.resize((size_t) DV);
    }

    const bool fast_f16_k = GGML_WUKONG_FA_AVX1_F16C_FMA && k->type == GGML_TYPE_F16 && (DK % 8) == 0;
    const bool fast_q8_k  = GGML_WUKONG_FA_AVX1_F16C_FMA && k->type == GGML_TYPE_Q8_0 && (DK % QK8_0) == 0;
    const bool fast_q4_k  = GGML_WUKONG_FA_AVX1_F16C_FMA && k->type == GGML_TYPE_Q4_0 && (DK % QK4_0) == 0;
    const bool fast_f16_v = GGML_WUKONG_FA_AVX1_F16C_FMA && v->type == GGML_TYPE_F16 && (DV % 8) == 0;
    const bool fast_q8_v  = GGML_WUKONG_FA_AVX1_F16C_FMA && v->type == GGML_TYPE_Q8_0 && (DV % QK8_0) == 0;
    const bool fast_q4_v  = GGML_WUKONG_FA_AVX1_F16C_FMA && v->type == GGML_TYPE_Q4_0 && (DV % QK4_0) == 0;
    const bool shared_mask = mask && (mask->ne[2] == 1);
    const ggml_fp16_t * mp_shared = shared_mask ? (const ggml_fp16_t *) mask->data : nullptr;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
    static const int fa_pf_mode = []() {
        const char * env = std::getenv("BEEHIVE_FA_PREFETCH");
        if (!env || !env[0]) return 0; // 0 = none (measured faster on Opteron HW stride prefetcher), 1 = nta, 2 = t0
        if (strcmp(env, "nta") == 0 || strcmp(env, "1") == 0) return 1;
        if (strcmp(env, "t0") == 0  || strcmp(env, "2") == 0) return 2;
        return 0;
    }();
    const int fa_pv_int8 = beehive_parse_env_mode("BEEHIVE_FA_PV_INT8");
#endif

    for (int64_t kv_head = kv0; kv_head < kv1; ++kv_head) {
        float M[16];
        float S[16];
        float slopes[16];
        const ggml_fp16_t * mp_heads[16];
        float   q_scales[16][16] = {};
        int32_t q_sum_8x[16][16] = {};
        (void) q_scales;
        (void) q_sum_8x;
        float * vkq32_base = tls_vkq32.data();
        memset(vkq32_base, 0, (size_t) (rk2 * DV) * sizeof(float));

        for (int64_t g = 0; g < rk2; ++g) {
            const int64_t h = kv_head * rk2 + g;
            M[g] = -INFINITY;
            S[g] = 0.0f;
            slopes[g] = (max_bias > 0.0f)
                ? (h < (int64_t) n_head_log2 ? powf(m0, float(h + 1)) : powf(m1, float(2 * (h - n_head_log2) + 1)))
                : 1.0f;
            mp_heads[g] = mask
                ? (const ggml_fp16_t *) ((const char *) mask->data + (h % mask->ne[2]) * mask->nb[2])
                : nullptr;

            const float * q_src = (const float *) ((const char *) q->data + h * nbq2);
            if (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16) {
                uint8_t * qq_ptr = tls_qq.data() + (size_t) g * q_row_bytes;
                k_from_float(q_src, qq_ptr, DK);
                if ((fast_q8_k || fast_q4_k) && q_ktype == GGML_TYPE_Q8_0) {
                    block_q8_0 * qb = (block_q8_0 *) qq_ptr;
                    const int64_t nbk = DK / QK8_0;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const __m128i min127 = _mm_set1_epi8(-127);
#endif
                    for (int64_t ib = 0; ib < nbk && ib < 16; ++ib) {
                        q_scales[g][ib] = GGML_CPU_FP16_TO_FP32(qb[ib].d);
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                        if (fast_q8_k) {
                            const __m128i c0 = _mm_max_epi8(_mm_loadu_si128((const __m128i *) (qb[ib].qs +  0)), min127);
                            const __m128i c1 = _mm_max_epi8(_mm_loadu_si128((const __m128i *) (qb[ib].qs + 16)), min127);
                            _mm_storeu_si128((__m128i *) (qb[ib].qs +  0), c0);
                            _mm_storeu_si128((__m128i *) (qb[ib].qs + 16), c1);
                        }
#endif
                        int32_t bsum = 0;
                        for (int j = 0; j < QK8_0; ++j) {
                            bsum += qb[ib].qs[j];
                        }
                        q_sum_8x[g][ib] = bsum * 8;
                    }
                }
            } else {
                memcpy(tls_qf32.data() + g * DK, q_src, (size_t) DK * sizeof(float));
            }
        }

        const char * k_head_base = (const char *) k->data + kv_head * nbk2;
        const char * v_head_base = (const char *) v->data + kv_head * nbv2;

        // Iterate either a single contiguous [ic_start, ic_end) range or NUMA-local stripes.
        const int64_t seg_step = (stripe_rows > 0) ? stripe_rows * stripe_stride : (ic_end - ic_start);
        const int64_t seg_init = (stripe_rows > 0) ? stripe_phase * stripe_rows : ic_start;

        for (int64_t seg_s = seg_init; seg_s < ic_end; seg_s += (seg_step > 0 ? seg_step : 1)) {
            const int64_t seg_e = (stripe_rows > 0) ? MIN(seg_s + stripe_rows, ic_end) : ic_end;
            int64_t ic = MAX(seg_s, ic_start);

            // Process 8 KV tokens per step (GQA K/V load reuse + vectorized online softmax + FP32 VKQ32).
            for (; ic + 8 <= seg_e; ic += 8) {
                if (mp_shared) {
                    uint64_t m_lo = 0, m_hi = 0;
                    memcpy(&m_lo, mp_shared + ic + 0, sizeof(m_lo));
                    memcpy(&m_hi, mp_shared + ic + 4, sizeof(m_hi));
                    if (m_lo == 0xFC00FC00FC00FC00ULL && m_hi == 0xFC00FC00FC00FC00ULL) {
                        continue;
                    }
                }
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                if (fa_pf_mode == 1 && ic + 16 <= seg_e) {
                    _mm_prefetch(k_head_base + (ic + 8) * nbk1, _MM_HINT_NTA);
                    _mm_prefetch(k_head_base + (ic + 8) * nbk1 + 128, _MM_HINT_NTA);
                    _mm_prefetch(v_head_base + (ic + 8) * nbv1, _MM_HINT_NTA);
                    _mm_prefetch(v_head_base + (ic + 8) * nbv1 + 128, _MM_HINT_NTA);
                } else if (fa_pf_mode == 2 && ic + 16 <= seg_e) {
                    _mm_prefetch(k_head_base + (ic + 8) * nbk1, _MM_HINT_T0);
                    _mm_prefetch(k_head_base + (ic + 8) * nbk1 + 128, _MM_HINT_T0);
                    _mm_prefetch(v_head_base + (ic + 8) * nbv1, _MM_HINT_T0);
                    _mm_prefetch(v_head_base + (ic + 8) * nbv1 + 128, _MM_HINT_T0);
                }
#endif

                float scores[16][8];
                if (fast_f16_k) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const float * qf = tls_qf32.data();
                    for (int b = 0; b < 8; ++b) {
                        const ggml_fp16_t * k_f16 = (const ggml_fp16_t *) (k_head_base + (ic + b) * nbk1);
                        if (rk2 == 3) {
                            const float * q0 = qf + 0 * DK;
                            const float * q1 = qf + 1 * DK;
                            const float * q2 = qf + 2 * DK;
                            __m256 a0 = _mm256_setzero_ps();
                            __m256 a1 = _mm256_setzero_ps();
                            __m256 a2 = _mm256_setzero_ps();
                            for (int64_t d = 0; d < DK; d += 8) {
                                const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (k_f16 + d)));
                                a0 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(q0 + d), a0);
                                a1 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(q1 + d), a1);
                                a2 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(q2 + d), a2);
                            }
                            scores[0][b] = wukong_hsum256_ps_avx1(a0);
                            scores[1][b] = wukong_hsum256_ps_avx1(a1);
                            scores[2][b] = wukong_hsum256_ps_avx1(a2);
                        } else {
                            for (int64_t g0 = 0; g0 < rk2; g0 += 4) {
                                const int64_t gn = MIN((int64_t) 4, rk2 - g0);
                                __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
                                for (int64_t d = 0; d < DK; d += 8) {
                                    const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (k_f16 + d)));
                                    for (int64_t j = 0; j < gn; ++j) {
                                        acc[j] = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qf + (g0 + j) * DK + d), acc[j]);
                                    }
                                }
                                for (int64_t j = 0; j < gn; ++j) {
                                    scores[g0 + j][b] = wukong_hsum256_ps_avx1(acc[j]);
                                }
                            }
                        }
                    }
#endif
                } else if (fast_q8_k && (DK / QK8_0) <= 16) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const int64_t nbk = DK / QK8_0;
                    const __m128i ones = _mm_set1_epi16(1);
                    if (rk2 == 3) {
                        for (int b0 = 0; b0 < 8; b0 += 4) {
                            const block_q8_0 * kb0 = (const block_q8_0 *) (k_head_base + (ic + b0 + 0) * nbk1);
                            const block_q8_0 * kb1 = (const block_q8_0 *) (k_head_base + (ic + b0 + 1) * nbk1);
                            const block_q8_0 * kb2 = (const block_q8_0 *) (k_head_base + (ic + b0 + 2) * nbk1);
                            const block_q8_0 * kb3 = (const block_q8_0 *) (k_head_base + (ic + b0 + 3) * nbk1);
                            const block_q8_0 * qb0 = (const block_q8_0 *) (tls_qq.data() + 0 * q_row_bytes);
                            const block_q8_0 * qb1 = (const block_q8_0 *) (tls_qq.data() + 1 * q_row_bytes);
                            const block_q8_0 * qb2 = (const block_q8_0 *) (tls_qq.data() + 2 * q_row_bytes);
                            __m128 vacc0 = _mm_setzero_ps();
                            __m128 vacc1 = _mm_setzero_ps();
                            __m128 vacc2 = _mm_setzero_ps();
                            for (int64_t ib = 0; ib < nbk; ++ib) {
                                const __m128i q0_0 = _mm_loadu_si128((const __m128i *) (qb0[ib].qs +  0));
                                const __m128i q0_1 = _mm_loadu_si128((const __m128i *) (qb0[ib].qs + 16));
                                const __m128i q1_0 = _mm_loadu_si128((const __m128i *) (qb1[ib].qs +  0));
                                const __m128i q1_1 = _mm_loadu_si128((const __m128i *) (qb1[ib].qs + 16));
                                const __m128i q2_0 = _mm_loadu_si128((const __m128i *) (qb2[ib].qs +  0));
                                const __m128i q2_1 = _mm_loadu_si128((const __m128i *) (qb2[ib].qs + 16));
                                const block_q8_0 * kbs[4] = { &kb0[ib], &kb1[ib], &kb2[ib], &kb3[ib] };
                                __m128i r0[4], r1[4], r2[4];
                                for (int t = 0; t < 4; ++t) {
                                    const __m128i k0 = _mm_loadu_si128((const __m128i *) (kbs[t]->qs +  0));
                                    const __m128i k1 = _mm_loadu_si128((const __m128i *) (kbs[t]->qs + 16));
                                    const __m128i ax0 = _mm_sign_epi8(k0, k0);
                                    const __m128i ax1 = _mm_sign_epi8(k1, k1);
#if defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)
                                    r0[t] = _mm_maddd_epi16(_mm_maddubs_epi16(ax1, _mm_sign_epi8(q0_1, k1)), ones, _mm_madd_epi16(_mm_maddubs_epi16(ax0, _mm_sign_epi8(q0_0, k0)), ones));
                                    r1[t] = _mm_maddd_epi16(_mm_maddubs_epi16(ax1, _mm_sign_epi8(q1_1, k1)), ones, _mm_madd_epi16(_mm_maddubs_epi16(ax0, _mm_sign_epi8(q1_0, k0)), ones));
                                    r2[t] = _mm_maddd_epi16(_mm_maddubs_epi16(ax1, _mm_sign_epi8(q2_1, k1)), ones, _mm_madd_epi16(_mm_maddubs_epi16(ax0, _mm_sign_epi8(q2_0, k0)), ones));
#else
                                    r0[t] = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(ax0, _mm_sign_epi8(q0_0, k0)), ones), _mm_madd_epi16(_mm_maddubs_epi16(ax1, _mm_sign_epi8(q0_1, k1)), ones));
                                    r1[t] = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(ax0, _mm_sign_epi8(q1_0, k0)), ones), _mm_madd_epi16(_mm_maddubs_epi16(ax1, _mm_sign_epi8(q1_1, k1)), ones));
                                    r2[t] = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(ax0, _mm_sign_epi8(q2_0, k0)), ones), _mm_madd_epi16(_mm_maddubs_epi16(ax1, _mm_sign_epi8(q2_1, k1)), ones));
#endif
                                }
                                const __m128 vkd = _mm_set_ps(
                                    GGML_CPU_FP16_TO_FP32(kbs[3]->d), GGML_CPU_FP16_TO_FP32(kbs[2]->d),
                                    GGML_CPU_FP16_TO_FP32(kbs[1]->d), GGML_CPU_FP16_TO_FP32(kbs[0]->d));
                                vacc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(wukong_hsum4_i32_vec(r0)), _mm_mul_ps(vkd, _mm_set1_ps(q_scales[0][ib])), vacc0);
                                vacc1 = _mm_fmadd_ps(_mm_cvtepi32_ps(wukong_hsum4_i32_vec(r1)), _mm_mul_ps(vkd, _mm_set1_ps(q_scales[1][ib])), vacc1);
                                vacc2 = _mm_fmadd_ps(_mm_cvtepi32_ps(wukong_hsum4_i32_vec(r2)), _mm_mul_ps(vkd, _mm_set1_ps(q_scales[2][ib])), vacc2);
                            }
                            _mm_storeu_ps(&scores[0][b0], vacc0);
                            _mm_storeu_ps(&scores[1][b0], vacc1);
                            _mm_storeu_ps(&scores[2][b0], vacc2);
                        }
                    } else {
                        for (int b0 = 0; b0 < 8; b0 += 4) {
                            const block_q8_0 * kb0 = (const block_q8_0 *) (k_head_base + (ic + b0 + 0) * nbk1);
                            const block_q8_0 * kb1 = (const block_q8_0 *) (k_head_base + (ic + b0 + 1) * nbk1);
                            const block_q8_0 * kb2 = (const block_q8_0 *) (k_head_base + (ic + b0 + 2) * nbk1);
                            const block_q8_0 * kb3 = (const block_q8_0 *) (k_head_base + (ic + b0 + 3) * nbk1);
                            __m128 vacc[16];
                            for (int64_t g = 0; g < rk2; ++g) {
                                vacc[g] = _mm_setzero_ps();
                            }
                            for (int64_t ib = 0; ib < nbk; ++ib) {
                                const block_q8_0 * kbs[4] = { &kb0[ib], &kb1[ib], &kb2[ib], &kb3[ib] };
                                __m128i k0s[4], k1s[4], ax0s[4], ax1s[4];
                                for (int t = 0; t < 4; ++t) {
                                    k0s[t]  = _mm_loadu_si128((const __m128i *) (kbs[t]->qs +  0));
                                    k1s[t]  = _mm_loadu_si128((const __m128i *) (kbs[t]->qs + 16));
                                    ax0s[t] = _mm_sign_epi8(k0s[t], k0s[t]);
                                    ax1s[t] = _mm_sign_epi8(k1s[t], k1s[t]);
                                }
                                const __m128 vkd = _mm_set_ps(
                                    GGML_CPU_FP16_TO_FP32(kbs[3]->d), GGML_CPU_FP16_TO_FP32(kbs[2]->d),
                                    GGML_CPU_FP16_TO_FP32(kbs[1]->d), GGML_CPU_FP16_TO_FP32(kbs[0]->d));
                                for (int64_t g = 0; g < rk2; ++g) {
                                    const block_q8_0 * qb = (const block_q8_0 *) (tls_qq.data() + (size_t) g * q_row_bytes);
                                    const __m128i q0 = _mm_loadu_si128((const __m128i *) (qb[ib].qs +  0));
                                    const __m128i q1 = _mm_loadu_si128((const __m128i *) (qb[ib].qs + 16));
                                    __m128i rg[4];
                                    for (int t = 0; t < 4; ++t) {
                                        const __m128i p0 = _mm_maddubs_epi16(ax0s[t], _mm_sign_epi8(q0, k0s[t]));
                                        const __m128i p1 = _mm_maddubs_epi16(ax1s[t], _mm_sign_epi8(q1, k1s[t]));
#if defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)
                                        rg[t] = _mm_maddd_epi16(p1, ones, _mm_madd_epi16(p0, ones));
#else
                                        rg[t] = _mm_add_epi32(_mm_madd_epi16(p0, ones), _mm_madd_epi16(p1, ones));
#endif
                                    }
                                    vacc[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(wukong_hsum4_i32_vec(rg)), _mm_mul_ps(vkd, _mm_set1_ps(q_scales[g][ib])), vacc[g]);
                                }
                            }
                            for (int64_t g = 0; g < rk2; ++g) {
                                _mm_storeu_ps(&scores[g][b0], vacc[g]);
                            }
                        }
                    }
#endif
                } else if (fast_q4_k && (DK / QK4_0) <= 16) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const int64_t nbk = DK / QK4_0;
                    const __m128i ones = _mm_set1_epi16(1);
                    const __m128i m0f  = _mm_set1_epi8(0x0F);
                    if (rk2 == 3) {
                        for (int b0 = 0; b0 < 8; b0 += 4) {
                            const block_q4_0 * kb0 = (const block_q4_0 *) (k_head_base + (ic + b0 + 0) * nbk1);
                            const block_q4_0 * kb1 = (const block_q4_0 *) (k_head_base + (ic + b0 + 1) * nbk1);
                            const block_q4_0 * kb2 = (const block_q4_0 *) (k_head_base + (ic + b0 + 2) * nbk1);
                            const block_q4_0 * kb3 = (const block_q4_0 *) (k_head_base + (ic + b0 + 3) * nbk1);
                            const block_q8_0 * qb0 = (const block_q8_0 *) (tls_qq.data() + 0 * q_row_bytes);
                            const block_q8_0 * qb1 = (const block_q8_0 *) (tls_qq.data() + 1 * q_row_bytes);
                            const block_q8_0 * qb2 = (const block_q8_0 *) (tls_qq.data() + 2 * q_row_bytes);
                            __m128 vacc0 = _mm_setzero_ps();
                            __m128 vacc1 = _mm_setzero_ps();
                            __m128 vacc2 = _mm_setzero_ps();
                            for (int64_t ib = 0; ib < nbk; ++ib) {
                                const __m128i q0_0 = _mm_loadu_si128((const __m128i *) (qb0[ib].qs +  0));
                                const __m128i q0_1 = _mm_loadu_si128((const __m128i *) (qb0[ib].qs + 16));
                                const __m128i q1_0 = _mm_loadu_si128((const __m128i *) (qb1[ib].qs +  0));
                                const __m128i q1_1 = _mm_loadu_si128((const __m128i *) (qb1[ib].qs + 16));
                                const __m128i q2_0 = _mm_loadu_si128((const __m128i *) (qb2[ib].qs +  0));
                                const __m128i q2_1 = _mm_loadu_si128((const __m128i *) (qb2[ib].qs + 16));
                                const block_q4_0 * kbs[4] = { &kb0[ib], &kb1[ib], &kb2[ib], &kb3[ib] };
                                __m128i r0[4], r1[4], r2[4];
                                for (int t = 0; t < 4; ++t) {
                                    const __m128i raw = _mm_loadu_si128((const __m128i *) kbs[t]->qs);
                                    const __m128i u0  = _mm_and_si128(raw, m0f);
                                    const __m128i u1  = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
#if defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)
                                    r0[t] = _mm_maddd_epi16(_mm_maddubs_epi16(u1, q0_1), ones, _mm_madd_epi16(_mm_maddubs_epi16(u0, q0_0), ones));
                                    r1[t] = _mm_maddd_epi16(_mm_maddubs_epi16(u1, q1_1), ones, _mm_madd_epi16(_mm_maddubs_epi16(u0, q1_0), ones));
                                    r2[t] = _mm_maddd_epi16(_mm_maddubs_epi16(u1, q2_1), ones, _mm_madd_epi16(_mm_maddubs_epi16(u0, q2_0), ones));
#else
                                    r0[t] = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(u0, q0_0), ones), _mm_madd_epi16(_mm_maddubs_epi16(u1, q0_1), ones));
                                    r1[t] = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(u0, q1_0), ones), _mm_madd_epi16(_mm_maddubs_epi16(u1, q1_1), ones));
                                    r2[t] = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(u0, q2_0), ones), _mm_madd_epi16(_mm_maddubs_epi16(u1, q2_1), ones));
#endif
                                }
                                const __m128 vkd = _mm_set_ps(
                                    GGML_CPU_FP16_TO_FP32(kbs[3]->d), GGML_CPU_FP16_TO_FP32(kbs[2]->d),
                                    GGML_CPU_FP16_TO_FP32(kbs[1]->d), GGML_CPU_FP16_TO_FP32(kbs[0]->d));
                                auto hsum4 = [&](const __m128i r[4], int32_t qsum) -> __m128 {
                                    return _mm_cvtepi32_ps(_mm_sub_epi32(wukong_hsum4_i32_vec(r), _mm_set1_epi32(qsum)));
                                };
                                vacc0 = _mm_fmadd_ps(hsum4(r0, q_sum_8x[0][ib]), _mm_mul_ps(vkd, _mm_set1_ps(q_scales[0][ib])), vacc0);
                                vacc1 = _mm_fmadd_ps(hsum4(r1, q_sum_8x[1][ib]), _mm_mul_ps(vkd, _mm_set1_ps(q_scales[1][ib])), vacc1);
                                vacc2 = _mm_fmadd_ps(hsum4(r2, q_sum_8x[2][ib]), _mm_mul_ps(vkd, _mm_set1_ps(q_scales[2][ib])), vacc2);
                            }
                            _mm_storeu_ps(&scores[0][b0], vacc0);
                            _mm_storeu_ps(&scores[1][b0], vacc1);
                            _mm_storeu_ps(&scores[2][b0], vacc2);
                        }
                    } else {
                        for (int b0 = 0; b0 < 8; b0 += 4) {
                            const block_q4_0 * kb0 = (const block_q4_0 *) (k_head_base + (ic + b0 + 0) * nbk1);
                            const block_q4_0 * kb1 = (const block_q4_0 *) (k_head_base + (ic + b0 + 1) * nbk1);
                            const block_q4_0 * kb2 = (const block_q4_0 *) (k_head_base + (ic + b0 + 2) * nbk1);
                            const block_q4_0 * kb3 = (const block_q4_0 *) (k_head_base + (ic + b0 + 3) * nbk1);
                            __m128 vacc[16];
                            for (int64_t g = 0; g < rk2; ++g) {
                                vacc[g] = _mm_setzero_ps();
                            }
                            for (int64_t ib = 0; ib < nbk; ++ib) {
                                const block_q4_0 * kbs[4] = { &kb0[ib], &kb1[ib], &kb2[ib], &kb3[ib] };
                                __m128i u0s[4], u1s[4];
                                for (int t = 0; t < 4; ++t) {
                                    const __m128i raw = _mm_loadu_si128((const __m128i *) kbs[t]->qs);
                                    u0s[t] = _mm_and_si128(raw, m0f);
                                    u1s[t] = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                                }
                                const __m128 vkd = _mm_set_ps(
                                    GGML_CPU_FP16_TO_FP32(kbs[3]->d), GGML_CPU_FP16_TO_FP32(kbs[2]->d),
                                    GGML_CPU_FP16_TO_FP32(kbs[1]->d), GGML_CPU_FP16_TO_FP32(kbs[0]->d));
                                for (int64_t g = 0; g < rk2; ++g) {
                                    const block_q8_0 * qb = (const block_q8_0 *) (tls_qq.data() + (size_t) g * q_row_bytes);
                                    const __m128i q0 = _mm_loadu_si128((const __m128i *) (qb[ib].qs +  0));
                                    const __m128i q1 = _mm_loadu_si128((const __m128i *) (qb[ib].qs + 16));
                                    __m128i rg[4];
                                    for (int t = 0; t < 4; ++t) {
                                        const __m128i p0 = _mm_maddubs_epi16(u0s[t], q0);
                                        const __m128i p1 = _mm_maddubs_epi16(u1s[t], q1);
#if defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)
                                        rg[t] = _mm_maddd_epi16(p1, ones, _mm_madd_epi16(p0, ones));
#else
                                        rg[t] = _mm_add_epi32(_mm_madd_epi16(p0, ones), _mm_madd_epi16(p1, ones));
#endif
                                    }
                                    const __m128i sumi = _mm_sub_epi32(wukong_hsum4_i32_vec(rg), _mm_set1_epi32(q_sum_8x[g][ib]));
                                    vacc[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(sumi), _mm_mul_ps(vkd, _mm_set1_ps(q_scales[g][ib])), vacc[g]);
                                }
                            }
                            for (int64_t g = 0; g < rk2; ++g) {
                                _mm_storeu_ps(&scores[g][b0], vacc[g]);
                            }
                        }
                    }
#endif
                } else {
                    for (int b = 0; b < 8; ++b) {
                        const char * k_data = k_head_base + (ic + b) * nbk1;
                        if (k->type == GGML_TYPE_F32) {
                            for (int64_t g = 0; g < rk2; ++g) {
                                ggml_vec_dot_f32((int) DK, &scores[g][b], 0, (const float *) k_data, 0, tls_qf32.data() + g * DK, 0, 1);
                            }
                        } else {
                            for (int64_t g = 0; g < rk2; ++g) {
                                kq_vec_dot((int) DK, &scores[g][b], 0, k_data, 0, tls_qq.data() + (size_t) g * q_row_bytes, 0, 1);
                            }
                        }
                    }
                }

                float probs[16][8];
                uint32_t active_b_mask = 0;

                for (int64_t g = 0; g < rk2; ++g) {
                    const ggml_fp16_t * mp = mp_heads[g];
                    float m_blk = -INFINITY;
                    for (int b = 0; b < 8; ++b) {
                        float s = scores[g][b] * scale;
                        if (logit_softcap != 0.0f) {
                            s = logit_softcap * tanhf(s);
                        }
                        if (mp) {
                            uint16_t mbits;
                            memcpy(&mbits, &mp[ic + b], sizeof(mbits));
                            if (mbits == 0xFC00u) {
                                s = -INFINITY;
                            } else {
                                s += slopes[g] * GGML_CPU_FP16_TO_FP32(mp[ic + b]);
                            }
                        }
                        scores[g][b] = s;
                        if (s > m_blk) {
                            m_blk = s;
                        }
                    }
                    if (m_blk == -INFINITY) {
                        memset(probs[g], 0, sizeof(probs[g]));
                        continue;
                    }

                    const float Mold = M[g];
                    const float Mnew = fmaxf(Mold, m_blk);
                    if (Mnew > Mold) {
                        const float ms = (Mold == -INFINITY) ? 0.0f : expf(Mold - Mnew);
                        ggml_vec_scale_f32((int) DV, vkq32_base + g * DV, ms);
                        S[g] *= ms;
                        M[g] = Mnew;
                    }

#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const __m128 v_m = _mm_set1_ps(Mnew);
                    const __m128 p0  = wukong_vexp4_ps_fma(_mm_sub_ps(_mm_loadu_ps(&scores[g][0]), v_m));
                    const __m128 p1  = wukong_vexp4_ps_fma(_mm_sub_ps(_mm_loadu_ps(&scores[g][4]), v_m));
                    _mm_storeu_ps(&probs[g][0], p0);
                    _mm_storeu_ps(&probs[g][4], p1);
                    const __m128 ps = _mm_add_ps(p0, p1);
                    const __m128 psum = _mm_add_ps(ps, _mm_movehl_ps(ps, ps));
                    S[g] += _mm_cvtss_f32(_mm_add_ss(psum, _mm_shuffle_ps(psum, psum, 1)));
                    for (int b = 0; b < 8; ++b) {
                        if (probs[g][b] > 0.0f) active_b_mask |= (1u << b);
                    }
#else
                    float sum_p = 0.0f;
                    for (int b = 0; b < 8; ++b) {
                        const float pv = (scores[g][b] == -INFINITY) ? 0.0f : expf(scores[g][b] - Mnew);
                        probs[g][b] = pv;
                        sum_p += pv;
                        if (pv > 0.0f) active_b_mask |= (1u << b);
                    }
                    S[g] += sum_p;
#endif
                }

                if (active_b_mask == 0) {
                    continue;
                }

                if (fast_f16_v) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    if (rk2 == 3) {
                        const ggml_fp16_t * vp[8];
                        for (int b = 0; b < 8; ++b) {
                            vp[b] = (active_b_mask & (1u << b))
                                ? (const ggml_fp16_t *) (v_head_base + (ic + b) * nbv1)
                                : nullptr;
                        }
                        float * o0 = vkq32_base + 0 * DV;
                        float * o1 = vkq32_base + 1 * DV;
                        float * o2 = vkq32_base + 2 * DV;
                        for (int64_t d = 0; d < DV; d += 8) {
                            __m256 a0 = _mm256_loadu_ps(o0 + d);
                            __m256 a1 = _mm256_loadu_ps(o1 + d);
                            __m256 a2 = _mm256_loadu_ps(o2 + d);
                            for (int b = 0; b < 8; ++b) {
                                if (!vp[b]) continue;
                                const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (vp[b] + d)));
                                a0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(probs[0][b]), a0);
                                a1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(probs[1][b]), a1);
                                a2 = _mm256_fmadd_ps(vv, _mm256_set1_ps(probs[2][b]), a2);
                            }
                            _mm256_storeu_ps(o0 + d, a0);
                            _mm256_storeu_ps(o1 + d, a1);
                            _mm256_storeu_ps(o2 + d, a2);
                        }
                    } else {
                        for (int b = 0; b < 8; ++b) {
                            if ((active_b_mask & (1u << b)) == 0) continue;
                            const ggml_fp16_t * v_f16 = (const ggml_fp16_t *) (v_head_base + (ic + b) * nbv1);
                            for (int64_t d = 0; d < DV; d += 8) {
                                const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (v_f16 + d)));
                                for (int64_t g = 0; g < rk2; ++g) {
                                    float * og = vkq32_base + g * DV + d;
                                    _mm256_storeu_ps(og, _mm256_fmadd_ps(vv, _mm256_set1_ps(probs[g][b]), _mm256_loadu_ps(og)));
                                }
                            }
                        }
                    }
#endif
                } else if (fast_q8_v) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const int64_t nbv = DV / QK8_0;
                    const block_q8_0 * vp[8];
                    for (int b = 0; b < 8; ++b) {
                        vp[b] = (active_b_mask & (1u << b))
                            ? (const block_q8_0 *) (v_head_base + (ic + b) * nbv1)
                            : nullptr;
                    }
                    if (fa_pv_int8 > 0) {
                        // Upgraded Strategy B: 8-token paired VPMADDUBSW (mode 1) or Q15 VPMADDWD/VPMADCSWD (mode 2)
                        for (int64_t ib = 0; ib < nbv; ++ib) {
                            float vd[8] = {};
                            bool all_nonneg = true;
                            for (int b = 0; b < 8; ++b) {
                                if (vp[b]) {
                                    vd[b] = GGML_CPU_FP16_TO_FP32(vp[b][ib].d);
                                    if (vd[b] < 0.0f) {
                                        all_nonneg = false;
                                    }
                                }
                            }
                            if (!all_nonneg) {
                                for (int sub = 0; sub < 4; ++sub) {
                                    for (int b = 0; b < 8; ++b) {
                                        if (!vp[b]) continue;
                                        const __m128i q8 = _mm_loadl_epi64((const __m128i *) (vp[b][ib].qs + sub * 8));
                                        const __m128 vlo = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(q8));
                                        const __m128 vhi = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q8, 4)));
                                        for (int64_t g = 0; g < rk2; ++g) {
                                            const __m128 wg = _mm_set1_ps(probs[g][b] * vd[b]);
                                            float * og = vkq32_base + g * DV + ib * QK8_0 + sub * 8;
                                            _mm_storeu_ps(og + 0, _mm_fmadd_ps(vlo, wg, _mm_loadu_ps(og + 0)));
                                            _mm_storeu_ps(og + 4, _mm_fmadd_ps(vhi, wg, _mm_loadu_ps(og + 4)));
                                        }
                                    }
                                }
                                continue;
                            }

                            float wscale[16] = {};
                            int16_t wq[16][8] = {};
                            const float qmax_w = (fa_pv_int8 == 2) ? 32767.0f : 127.0f;
                            for (int64_t g = 0; g < rk2; ++g) {
                                float wf[8] = {};
                                float wmax = 0.0f;
                                for (int b = 0; b < 8; ++b) {
                                    if (vp[b]) {
                                        wf[b] = probs[g][b] * vd[b];
                                        if (wf[b] > wmax) wmax = wf[b];
                                    }
                                }
                                if (wmax > 0.0f) {
                                    wscale[g] = wmax / qmax_w;
                                    const float inv_ws = qmax_w / wmax;
                                    for (int b = 0; b < 8; ++b) {
                                        wq[g][b] = (int16_t) lroundf(wf[b] * inv_ws);
                                    }
                                }
                            }

                            __m128i acc32[16][8];
                            for (int64_t g = 0; g < rk2; ++g) {
                                for (int k = 0; k < 8; ++k) acc32[g][k] = _mm_setzero_si128();
                            }

                            for (int p = 0; p < 4; ++p) {
                                const int t0 = 2 * p;
                                const int t1 = 2 * p + 1;
                                if (!vp[t0] && !vp[t1]) continue;
                                const __m128i lo0 = vp[t0] ? _mm_loadu_si128((const __m128i *) (vp[t0][ib].qs +  0)) : _mm_setzero_si128();
                                const __m128i hi0 = vp[t0] ? _mm_loadu_si128((const __m128i *) (vp[t0][ib].qs + 16)) : _mm_setzero_si128();
                                const __m128i lo1 = vp[t1] ? _mm_loadu_si128((const __m128i *) (vp[t1][ib].qs +  0)) : _mm_setzero_si128();
                                const __m128i hi1 = vp[t1] ? _mm_loadu_si128((const __m128i *) (vp[t1][ib].qs + 16)) : _mm_setzero_si128();
                                const __m128i v_0 = _mm_unpacklo_epi8(lo0, lo1);
                                const __m128i v_1 = _mm_unpackhi_epi8(lo0, lo1);
                                const __m128i v_2 = _mm_unpacklo_epi8(hi0, hi1);
                                const __m128i v_3 = _mm_unpackhi_epi8(hi0, hi1);

                                if (fa_pv_int8 == 2) {
                                    const __m128i vs[8] = {
                                        _mm_cvtepi8_epi16(v_0), _mm_cvtepi8_epi16(_mm_srli_si128(v_0, 8)),
                                        _mm_cvtepi8_epi16(v_1), _mm_cvtepi8_epi16(_mm_srli_si128(v_1, 8)),
                                        _mm_cvtepi8_epi16(v_2), _mm_cvtepi8_epi16(_mm_srli_si128(v_2, 8)),
                                        _mm_cvtepi8_epi16(v_3), _mm_cvtepi8_epi16(_mm_srli_si128(v_3, 8))
                                    };
                                    for (int64_t g = 0; g < rk2; ++g) {
                                        if (wscale[g] == 0.0f) continue;
                                        const uint32_t pair32 = (uint32_t) (uint16_t) wq[g][t0] | ((uint32_t) (uint16_t) wq[g][t1] << 16);
                                        const __m128i wp = _mm_set1_epi32((int) pair32);
                                        for (int k = 0; k < 8; ++k) {
#if defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)
                                            acc32[g][k] = _mm_maddd_epi16(vs[k], wp, acc32[g][k]);
#else
                                            acc32[g][k] = _mm_add_epi32(acc32[g][k], _mm_madd_epi16(vs[k], wp));
#endif
                                        }
                                    }
                                } else {
                                    for (int64_t g = 0; g < rk2; ++g) {
                                        if (wscale[g] == 0.0f) continue;
                                        const uint16_t pair16 = (uint16_t) ((uint8_t) wq[g][t0] | ((uint16_t) (uint8_t) wq[g][t1] << 8));
                                        const __m128i wp = _mm_set1_epi16((short) pair16);
                                        const __m128i p0 = _mm_maddubs_epi16(wp, v_0);
                                        const __m128i p1 = _mm_maddubs_epi16(wp, v_1);
                                        const __m128i p2 = _mm_maddubs_epi16(wp, v_2);
                                        const __m128i p3 = _mm_maddubs_epi16(wp, v_3);
                                        acc32[g][0] = _mm_add_epi32(acc32[g][0], _mm_cvtepi16_epi32(p0));
                                        acc32[g][1] = _mm_add_epi32(acc32[g][1], _mm_cvtepi16_epi32(_mm_srli_si128(p0, 8)));
                                        acc32[g][2] = _mm_add_epi32(acc32[g][2], _mm_cvtepi16_epi32(p1));
                                        acc32[g][3] = _mm_add_epi32(acc32[g][3], _mm_cvtepi16_epi32(_mm_srli_si128(p1, 8)));
                                        acc32[g][4] = _mm_add_epi32(acc32[g][4], _mm_cvtepi16_epi32(p2));
                                        acc32[g][5] = _mm_add_epi32(acc32[g][5], _mm_cvtepi16_epi32(_mm_srli_si128(p2, 8)));
                                        acc32[g][6] = _mm_add_epi32(acc32[g][6], _mm_cvtepi16_epi32(p3));
                                        acc32[g][7] = _mm_add_epi32(acc32[g][7], _mm_cvtepi16_epi32(_mm_srli_si128(p3, 8)));
                                    }
                                }
                            }

                            for (int64_t g = 0; g < rk2; ++g) {
                                if (wscale[g] == 0.0f) continue;
                                const __m128 vws = _mm_set1_ps(wscale[g]);
                                float * og = vkq32_base + g * DV + ib * QK8_0;
                                for (int k = 0; k < 8; ++k) {
                                    const __m128 vf = _mm_cvtepi32_ps(acc32[g][k]);
                                    _mm_storeu_ps(og + k * 4, _mm_fmadd_ps(vf, vws, _mm_loadu_ps(og + k * 4)));
                                }
                            }
                        }
                    } else {
                        // Strategy A: FP32 probabilities x fused SIMD Q8_0 V decoding directly into FP32 VKQ32
                        for (int64_t ib = 0; ib < nbv; ++ib) {
                            float w_buf[16][8] = {};
                            for (int b = 0; b < 8; ++b) {
                                if (!vp[b]) continue;
                                const float vd = GGML_CPU_FP16_TO_FP32(vp[b][ib].d);
                                for (int64_t g = 0; g < rk2; ++g) {
                                    w_buf[g][b] = probs[g][b] * vd;
                                }
                            }
                            if (rk2 == 3) {
                                float * o0 = vkq32_base + 0 * DV + ib * QK8_0;
                                float * o1 = vkq32_base + 1 * DV + ib * QK8_0;
                                float * o2 = vkq32_base + 2 * DV + ib * QK8_0;
                                for (int sub = 0; sub < 4; ++sub) {
                                    __m128 a0_lo = _mm_loadu_ps(o0 + sub * 8 + 0);
                                    __m128 a0_hi = _mm_loadu_ps(o0 + sub * 8 + 4);
                                    __m128 a1_lo = _mm_loadu_ps(o1 + sub * 8 + 0);
                                    __m128 a1_hi = _mm_loadu_ps(o1 + sub * 8 + 4);
                                    __m128 a2_lo = _mm_loadu_ps(o2 + sub * 8 + 0);
                                    __m128 a2_hi = _mm_loadu_ps(o2 + sub * 8 + 4);
                                    for (int b = 0; b < 8; ++b) {
                                        if (!vp[b]) continue;
                                        const __m128i q8 = _mm_loadl_epi64((const __m128i *) (vp[b][ib].qs + sub * 8));
                                        const __m128 vlo = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(q8));
                                        const __m128 vhi = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q8, 4)));
                                        const __m128 w0  = _mm_set1_ps(w_buf[0][b]);
                                        const __m128 w1  = _mm_set1_ps(w_buf[1][b]);
                                        const __m128 w2  = _mm_set1_ps(w_buf[2][b]);
                                        a0_lo = _mm_fmadd_ps(vlo, w0, a0_lo); a0_hi = _mm_fmadd_ps(vhi, w0, a0_hi);
                                        a1_lo = _mm_fmadd_ps(vlo, w1, a1_lo); a1_hi = _mm_fmadd_ps(vhi, w1, a1_hi);
                                        a2_lo = _mm_fmadd_ps(vlo, w2, a2_lo); a2_hi = _mm_fmadd_ps(vhi, w2, a2_hi);
                                    }
                                    _mm_storeu_ps(o0 + sub * 8 + 0, a0_lo); _mm_storeu_ps(o0 + sub * 8 + 4, a0_hi);
                                    _mm_storeu_ps(o1 + sub * 8 + 0, a1_lo); _mm_storeu_ps(o1 + sub * 8 + 4, a1_hi);
                                    _mm_storeu_ps(o2 + sub * 8 + 0, a2_lo); _mm_storeu_ps(o2 + sub * 8 + 4, a2_hi);
                                }
                            } else {
                                for (int sub = 0; sub < 4; ++sub) {
                                    for (int b = 0; b < 8; ++b) {
                                        if (!vp[b]) continue;
                                        const __m128i q8 = _mm_loadl_epi64((const __m128i *) (vp[b][ib].qs + sub * 8));
                                        const __m256 vv = _mm256_set_m128(
                                            _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q8, 4))),
                                            _mm_cvtepi32_ps(_mm_cvtepi8_epi32(q8)));
                                        for (int64_t g = 0; g < rk2; ++g) {
                                            float * og = vkq32_base + g * DV + ib * QK8_0 + sub * 8;
                                            _mm256_storeu_ps(og, _mm256_fmadd_ps(vv, _mm256_set1_ps(w_buf[g][b]), _mm256_loadu_ps(og)));
                                        }
                                    }
                                }
                            }
                        }
                    }
#endif
                } else if (fast_q4_v) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const int64_t nbv = DV / QK4_0;
                    const __m128i m0f = _mm_set1_epi8(0x0F);
                    const __m128i m8  = _mm_set1_epi8(8);
                    const block_q4_0 * vp[8];
                    for (int b = 0; b < 8; ++b) {
                        vp[b] = (active_b_mask & (1u << b))
                            ? (const block_q4_0 *) (v_head_base + (ic + b) * nbv1)
                            : nullptr;
                    }
                    if (fa_pv_int8 > 0) {
                        for (int64_t ib = 0; ib < nbv; ++ib) {
                            float vd[8] = {};
                            bool all_nonneg = true;
                            for (int b = 0; b < 8; ++b) {
                                if (vp[b]) {
                                    vd[b] = GGML_CPU_FP16_TO_FP32(vp[b][ib].d);
                                    if (vd[b] < 0.0f) {
                                        all_nonneg = false;
                                    }
                                }
                            }
                            if (!all_nonneg) {
                                for (int b = 0; b < 8; ++b) {
                                    if (!vp[b]) continue;
                                    const __m128i raw = _mm_loadu_si128((const __m128i *) vp[b][ib].qs);
                                    const __m128i slo = _mm_sub_epi8(_mm_and_si128(raw, m0f), m8);
                                    const __m128i shi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), m8);
                                    const __m128 vs[8] = {
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(slo)),
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 4))),
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 8))),
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 12))),
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(shi)),
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 4))),
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 8))),
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 12))),
                                    };
                                    for (int64_t g = 0; g < rk2; ++g) {
                                        const __m128 wg = _mm_set1_ps(probs[g][b] * vd[b]);
                                        float * og = vkq32_base + g * DV + ib * QK4_0;
                                        for (int s = 0; s < 8; ++s) {
                                            _mm_storeu_ps(og + s * 4, _mm_fmadd_ps(vs[s], wg, _mm_loadu_ps(og + s * 4)));
                                        }
                                    }
                                }
                                continue;
                            }

                            float wscale[16] = {};
                            uint16_t wq[16][8] = {};
                            const float qmax_w = (fa_pv_int8 == 2) ? 32767.0f : 255.0f;
                            for (int64_t g = 0; g < rk2; ++g) {
                                float wf[8] = {};
                                float wmax = 0.0f;
                                for (int b = 0; b < 8; ++b) {
                                    if (vp[b]) {
                                        wf[b] = probs[g][b] * vd[b];
                                        if (wf[b] > wmax) wmax = wf[b];
                                    }
                                }
                                if (wmax > 0.0f) {
                                    wscale[g] = wmax / qmax_w;
                                    const float inv_ws = qmax_w / wmax;
                                    for (int b = 0; b < 8; ++b) {
                                        wq[g][b] = (uint16_t) lroundf(wf[b] * inv_ws);
                                    }
                                }
                            }

                            if (fa_pv_int8 == 2) {
                                __m128i acc32[16][8];
                                for (int64_t g = 0; g < rk2; ++g) {
                                    for (int k = 0; k < 8; ++k) acc32[g][k] = _mm_setzero_si128();
                                }
                                for (int p = 0; p < 4; ++p) {
                                    const int t0 = 2 * p;
                                    const int t1 = 2 * p + 1;
                                    if (!vp[t0] && !vp[t1]) continue;
                                    const __m128i raw0 = vp[t0] ? _mm_loadu_si128((const __m128i *) vp[t0][ib].qs) : _mm_setzero_si128();
                                    const __m128i raw1 = vp[t1] ? _mm_loadu_si128((const __m128i *) vp[t1][ib].qs) : _mm_setzero_si128();
                                    const __m128i lo0 = vp[t0] ? _mm_sub_epi8(_mm_and_si128(raw0, m0f), m8) : _mm_setzero_si128();
                                    const __m128i hi0 = vp[t0] ? _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw0, 4), m0f), m8) : _mm_setzero_si128();
                                    const __m128i lo1 = vp[t1] ? _mm_sub_epi8(_mm_and_si128(raw1, m0f), m8) : _mm_setzero_si128();
                                    const __m128i hi1 = vp[t1] ? _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw1, 4), m0f), m8) : _mm_setzero_si128();
                                    const __m128i v_0 = _mm_unpacklo_epi8(lo0, lo1);
                                    const __m128i v_1 = _mm_unpackhi_epi8(lo0, lo1);
                                    const __m128i v_2 = _mm_unpacklo_epi8(hi0, hi1);
                                    const __m128i v_3 = _mm_unpackhi_epi8(hi0, hi1);
                                    const __m128i vs[8] = {
                                        _mm_cvtepi8_epi16(v_0), _mm_cvtepi8_epi16(_mm_srli_si128(v_0, 8)),
                                        _mm_cvtepi8_epi16(v_1), _mm_cvtepi8_epi16(_mm_srli_si128(v_1, 8)),
                                        _mm_cvtepi8_epi16(v_2), _mm_cvtepi8_epi16(_mm_srli_si128(v_2, 8)),
                                        _mm_cvtepi8_epi16(v_3), _mm_cvtepi8_epi16(_mm_srli_si128(v_3, 8))
                                    };
                                    for (int64_t g = 0; g < rk2; ++g) {
                                        if (wscale[g] == 0.0f) continue;
                                        const uint32_t pair32 = (uint32_t) wq[g][t0] | ((uint32_t) wq[g][t1] << 16);
                                        const __m128i wp = _mm_set1_epi32((int) pair32);
                                        for (int k = 0; k < 8; ++k) {
#if defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)
                                            acc32[g][k] = _mm_maddd_epi16(vs[k], wp, acc32[g][k]);
#else
                                            acc32[g][k] = _mm_add_epi32(acc32[g][k], _mm_madd_epi16(vs[k], wp));
#endif
                                        }
                                    }
                                }
                                for (int64_t g = 0; g < rk2; ++g) {
                                    if (wscale[g] == 0.0f) continue;
                                    const __m128 vws = _mm_set1_ps(wscale[g]);
                                    float * og = vkq32_base + g * DV + ib * QK4_0;
                                    for (int k = 0; k < 8; ++k) {
                                        _mm_storeu_ps(og + k * 4, _mm_fmadd_ps(_mm_cvtepi32_ps(acc32[g][k]), vws, _mm_loadu_ps(og + k * 4)));
                                    }
                                }
                            } else {
                                __m128i acc16[16][4];
                                for (int64_t g = 0; g < rk2; ++g) {
                                    for (int k = 0; k < 4; ++k) acc16[g][k] = _mm_setzero_si128();
                                }
                                for (int p = 0; p < 4; ++p) {
                                    const int t0 = 2 * p;
                                    const int t1 = 2 * p + 1;
                                    if (!vp[t0] && !vp[t1]) continue;
                                    const __m128i raw0 = vp[t0] ? _mm_loadu_si128((const __m128i *) vp[t0][ib].qs) : _mm_setzero_si128();
                                    const __m128i raw1 = vp[t1] ? _mm_loadu_si128((const __m128i *) vp[t1][ib].qs) : _mm_setzero_si128();
                                    const __m128i lo0 = vp[t0] ? _mm_sub_epi8(_mm_and_si128(raw0, m0f), m8) : _mm_setzero_si128();
                                    const __m128i hi0 = vp[t0] ? _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw0, 4), m0f), m8) : _mm_setzero_si128();
                                    const __m128i lo1 = vp[t1] ? _mm_sub_epi8(_mm_and_si128(raw1, m0f), m8) : _mm_setzero_si128();
                                    const __m128i hi1 = vp[t1] ? _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw1, 4), m0f), m8) : _mm_setzero_si128();
                                    const __m128i v_0 = _mm_unpacklo_epi8(lo0, lo1);
                                    const __m128i v_1 = _mm_unpackhi_epi8(lo0, lo1);
                                    const __m128i v_2 = _mm_unpacklo_epi8(hi0, hi1);
                                    const __m128i v_3 = _mm_unpackhi_epi8(hi0, hi1);
                                    for (int64_t g = 0; g < rk2; ++g) {
                                        if (wscale[g] == 0.0f) continue;
                                        const uint16_t pair16 = (uint16_t) ((uint8_t) wq[g][t0] | ((uint16_t) (uint8_t) wq[g][t1] << 8));
                                        const __m128i wp = _mm_set1_epi16((short) pair16);
                                        acc16[g][0] = _mm_add_epi16(acc16[g][0], _mm_maddubs_epi16(wp, v_0));
                                        acc16[g][1] = _mm_add_epi16(acc16[g][1], _mm_maddubs_epi16(wp, v_1));
                                        acc16[g][2] = _mm_add_epi16(acc16[g][2], _mm_maddubs_epi16(wp, v_2));
                                        acc16[g][3] = _mm_add_epi16(acc16[g][3], _mm_maddubs_epi16(wp, v_3));
                                    }
                                }
                                for (int64_t g = 0; g < rk2; ++g) {
                                    if (wscale[g] == 0.0f) continue;
                                    const __m128 vws = _mm_set1_ps(wscale[g]);
                                    float * og = vkq32_base + g * DV + ib * QK4_0;
                                    for (int k = 0; k < 4; ++k) {
                                        const __m128 f_lo = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(acc16[g][k]));
                                        const __m128 f_hi = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(acc16[g][k], 8)));
                                        _mm_storeu_ps(og + k * 8 + 0, _mm_fmadd_ps(f_lo, vws, _mm_loadu_ps(og + k * 8 + 0)));
                                        _mm_storeu_ps(og + k * 8 + 4, _mm_fmadd_ps(f_hi, vws, _mm_loadu_ps(og + k * 8 + 4)));
                                    }
                                }
                            }
                        }
                    } else {
                        for (int64_t ib = 0; ib < nbv; ++ib) {
                        float w_buf[16][8] = {};
                        for (int b = 0; b < 8; ++b) {
                            if (!vp[b]) continue;
                            const float vd = GGML_CPU_FP16_TO_FP32(vp[b][ib].d);
                            for (int64_t g = 0; g < rk2; ++g) {
                                w_buf[g][b] = probs[g][b] * vd;
                            }
                        }
                        if (rk2 == 3) {
                            float * o0 = vkq32_base + 0 * DV + ib * QK4_0;
                            float * o1 = vkq32_base + 1 * DV + ib * QK4_0;
                            float * o2 = vkq32_base + 2 * DV + ib * QK4_0;
                            for (int half = 0; half < 2; ++half) {
                                const int h_off = half * 16;
                                __m128 a0_0 = _mm_loadu_ps(o0 + h_off +  0);
                                __m128 a0_1 = _mm_loadu_ps(o0 + h_off +  4);
                                __m128 a0_2 = _mm_loadu_ps(o0 + h_off +  8);
                                __m128 a0_3 = _mm_loadu_ps(o0 + h_off + 12);
                                __m128 a1_0 = _mm_loadu_ps(o1 + h_off +  0);
                                __m128 a1_1 = _mm_loadu_ps(o1 + h_off +  4);
                                __m128 a1_2 = _mm_loadu_ps(o1 + h_off +  8);
                                __m128 a1_3 = _mm_loadu_ps(o1 + h_off + 12);
                                __m128 a2_0 = _mm_loadu_ps(o2 + h_off +  0);
                                __m128 a2_1 = _mm_loadu_ps(o2 + h_off +  4);
                                __m128 a2_2 = _mm_loadu_ps(o2 + h_off +  8);
                                __m128 a2_3 = _mm_loadu_ps(o2 + h_off + 12);
                                for (int b = 0; b < 8; ++b) {
                                    if (!vp[b]) continue;
                                    const __m128i raw = _mm_loadu_si128((const __m128i *) vp[b][ib].qs);
                                    const __m128i s16 = half
                                        ? _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), m8)
                                        : _mm_sub_epi8(_mm_and_si128(raw, m0f), m8);
                                    const __m128 v0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(s16));
                                    const __m128 v1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(s16, 4)));
                                    const __m128 v2 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(s16, 8)));
                                    const __m128 v3 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(s16, 12)));
                                    const __m128 w0 = _mm_set1_ps(w_buf[0][b]);
                                    const __m128 w1 = _mm_set1_ps(w_buf[1][b]);
                                    const __m128 w2 = _mm_set1_ps(w_buf[2][b]);
                                    a0_0 = _mm_fmadd_ps(v0, w0, a0_0); a1_0 = _mm_fmadd_ps(v0, w1, a1_0); a2_0 = _mm_fmadd_ps(v0, w2, a2_0);
                                    a0_1 = _mm_fmadd_ps(v1, w0, a0_1); a1_1 = _mm_fmadd_ps(v1, w1, a1_1); a2_1 = _mm_fmadd_ps(v1, w2, a2_1);
                                    a0_2 = _mm_fmadd_ps(v2, w0, a0_2); a1_2 = _mm_fmadd_ps(v2, w1, a1_2); a2_2 = _mm_fmadd_ps(v2, w2, a2_2);
                                    a0_3 = _mm_fmadd_ps(v3, w0, a0_3); a1_3 = _mm_fmadd_ps(v3, w1, a1_3); a2_3 = _mm_fmadd_ps(v3, w2, a2_3);
                                }
                                _mm_storeu_ps(o0 + h_off +  0, a0_0); _mm_storeu_ps(o0 + h_off +  4, a0_1); _mm_storeu_ps(o0 + h_off +  8, a0_2); _mm_storeu_ps(o0 + h_off + 12, a0_3);
                                _mm_storeu_ps(o1 + h_off +  0, a1_0); _mm_storeu_ps(o1 + h_off +  4, a1_1); _mm_storeu_ps(o1 + h_off +  8, a1_2); _mm_storeu_ps(o1 + h_off + 12, a1_3);
                                _mm_storeu_ps(o2 + h_off +  0, a2_0); _mm_storeu_ps(o2 + h_off +  4, a2_1); _mm_storeu_ps(o2 + h_off +  8, a2_2); _mm_storeu_ps(o2 + h_off + 12, a2_3);
                            }
                        } else {
                            for (int b = 0; b < 8; ++b) {
                                if (!vp[b]) continue;
                                const __m128i raw = _mm_loadu_si128((const __m128i *) vp[b][ib].qs);
                                const __m128i slo = _mm_sub_epi8(_mm_and_si128(raw, m0f), m8);
                                const __m128i shi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), m8);
                                const __m256 vs[4] = {
                                    _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 4))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(slo))),
                                    _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 12))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 8)))),
                                    _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 4))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(shi))),
                                    _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 12))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 8)))),
                                };
                                for (int64_t g = 0; g < rk2; ++g) {
                                    const __m256 wg = _mm256_set1_ps(w_buf[g][b]);
                                    float * og = vkq32_base + g * DV + ib * QK4_0;
                                    for (int s = 0; s < 4; ++s) {
                                        _mm256_storeu_ps(og + s * 8, _mm256_fmadd_ps(vs[s], wg, _mm256_loadu_ps(og + s * 8)));
                                    }
                                }
                            }
                        }
                    }
                    }
#endif
                } else {
                    for (int b = 0; b < 8; ++b) {
                        if ((active_b_mask & (1u << b)) == 0) continue;
                        const char * v_data = v_head_base + (ic + b) * nbv1;
                        const float * v32_ptr = (const float *) v_data;
                        if (v->type != GGML_TYPE_F32) {
                            v_to_float(v_data, tls_v32.data(), (int) DV);
                            v32_ptr = tls_v32.data();
                        }
                        for (int64_t g = 0; g < rk2; ++g) {
                            if (probs[g][b] > 0.0f) {
                                ggml_vec_mad_f32((int) DV, vkq32_base + g * DV, v32_ptr, probs[g][b]);
                            }
                        }
                    }
                }
            }

            // Tail < 8 KV tokens
            for (; ic < seg_e; ++ic) {
                if (mp_shared) {
                    uint16_t mbits;
                    memcpy(&mbits, &mp_shared[ic], sizeof(mbits));
                    if (mbits == 0xFC00u) {
                        continue;
                    }
                }

                float s_arr[16];
                if (fast_f16_k) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const ggml_fp16_t * k_f16 = (const ggml_fp16_t *) (k_head_base + ic * nbk1);
                    const float * qf = tls_qf32.data();
                    for (int64_t g0 = 0; g0 < rk2; g0 += 4) {
                        const int64_t gn = MIN((int64_t) 4, rk2 - g0);
                        __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
                        for (int64_t d = 0; d < DK; d += 8) {
                            const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (k_f16 + d)));
                            for (int64_t j = 0; j < gn; ++j) {
                                acc[j] = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qf + (g0 + j) * DK + d), acc[j]);
                            }
                        }
                        for (int64_t j = 0; j < gn; ++j) {
                            s_arr[g0 + j] = wukong_hsum256_ps_avx1(acc[j]);
                        }
                    }
#endif
                } else {
                    const char * k_data = k_head_base + ic * nbk1;
                    if (k->type == GGML_TYPE_F32) {
                        for (int64_t g = 0; g < rk2; ++g) {
                            ggml_vec_dot_f32((int) DK, &s_arr[g], 0, (const float *) k_data, 0, tls_qf32.data() + g * DK, 0, 1);
                        }
                    } else {
                        for (int64_t g = 0; g < rk2; ++g) {
                            kq_vec_dot((int) DK, &s_arr[g], 0, k_data, 0, tls_qq.data() + (size_t) g * q_row_bytes, 0, 1);
                        }
                    }
                }

                float vs_arr[16] = {};
                bool any_active = false;
                for (int64_t g = 0; g < rk2; ++g) {
                    float s = s_arr[g] * scale;
                    if (logit_softcap != 0.0f) {
                        s = logit_softcap * tanhf(s);
                    }
                    const ggml_fp16_t * mp = mp_heads[g];
                    if (mp) {
                        uint16_t mbits;
                        memcpy(&mbits, &mp[ic], sizeof(mbits));
                        if (mbits == 0xFC00u) {
                            continue;
                        }
                        const float mv = slopes[g] * GGML_CPU_FP16_TO_FP32(mp[ic]);
                        if (mv == -INFINITY) {
                            continue;
                        }
                        s += mv;
                    }
                    float ms = 1.0f;
                    float vs = 1.0f;
                    if (s > M[g]) {
                        ms = (M[g] == -INFINITY) ? 0.0f : expf(M[g] - s);
                        M[g] = s;
                        ggml_vec_scale_f32((int) DV, vkq32_base + g * DV, ms);
                    } else {
                        vs = expf(s - M[g]);
                    }
                    S[g] = S[g] * ms + vs;
                    vs_arr[g] = vs;
                    if (vs > 0.0f) any_active = true;
                }
                if (any_active) {
                    const char * v_data = v_head_base + ic * nbv1;
                    if (fast_f16_v) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                        const ggml_fp16_t * v_f16 = (const ggml_fp16_t *) v_data;
                        for (int64_t d = 0; d < DV; d += 8) {
                            const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (v_f16 + d)));
                            for (int64_t g = 0; g < rk2; ++g) {
                                float * og = vkq32_base + g * DV + d;
                                _mm256_storeu_ps(og, _mm256_fmadd_ps(vv, _mm256_set1_ps(vs_arr[g]), _mm256_loadu_ps(og)));
                            }
                        }
#endif
                    } else {
                        const float * v32_ptr = (const float *) v_data;
                        if (v->type != GGML_TYPE_F32) {
                            v_to_float(v_data, tls_v32.data(), (int) DV);
                            v32_ptr = tls_v32.data();
                        }
                        for (int64_t g = 0; g < rk2; ++g) {
                            if (vs_arr[g] > 0.0f) {
                                ggml_vec_mad_f32((int) DV, vkq32_base + g * DV, v32_ptr, vs_arr[g]);
                            }
                        }
                    }
                }
            }
        }

        const bool is_first_chunk = (stripe_rows > 0) ? (stripe_phase == 0 && ic_start == 0) : (ic_start == 0);
        for (int64_t g = 0; g < rk2; ++g) {
            const int64_t h = kv_head * rk2 + g;
            float * vkq32 = vkq32_base + g * DV;
            if (sinks && is_first_chunk) {
                const float s = ((const float *) sinks->data)[h];
                float ms = 1.0f;
                float vs = 1.0f;
                if (s > M[g]) {
                    ms = (M[g] == -INFINITY) ? 0.0f : expf(M[g] - s);
                    M[g] = s;
                    ggml_vec_scale_f32((int) DV, vkq32, ms);
                } else {
                    vs = expf(s - M[g]);
                }
                S[g] = S[g] * ms + vs;
            }
            if (write_partials) {
                float * partial = partials + h * partial_stride;
                partial[0] = M[g];
                partial[1] = S[g];
                memcpy(partial + 2, vkq32, (size_t) DV * sizeof(float));
            } else {
                const float S_inv = S[g] == 0.0f ? 0.0f : 1.0f / S[g];
                ggml_vec_scale_f32((int) DV, vkq32, S_inv);
                memcpy((char *) dst->data + h * nb1, vkq32, nb1);
            }
        }
    }
}

// Sequence-Major Linear Pass: outer loop over KV token segments (NUMA stripes), inner loop over kv_head.
// Touches each contiguous [n_kv_heads * DK_bytes] token row in one sequential sweep instead of nek2 passes.
static void ggml_compute_forward_flash_attn_ext_seq_major_chunk(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int64_t ic_start, int64_t ic_end,
        int64_t stripe_rows, int64_t stripe_phase, int64_t stripe_stride,
        float * partials, int64_t partial_stride) {

    const bool write_partials = (partials != nullptr);
    GGML_UNUSED(params);
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK  = nek0;
    const int64_t DV  = nev0;
    const int64_t rk2 = neq2 / nek2;
    GGML_ASSERT(neq1 == 1 && neq3 == 1 && nek3 == 1 && nev3 == 1);
    GGML_ASSERT(neq2 <= 32 && rk2 >= 1 && rk2 <= 16);

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));
    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const ggml_vec_dot_t    kq_vec_dot   = ggml_get_type_traits_cpu(k->type)->vec_dot;
    const ggml_type         q_ktype      = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    const ggml_from_float_t k_from_float = ggml_get_type_traits_cpu(q_ktype)->from_float;
    const ggml_to_float_t   v_to_float   = ggml_get_type_traits(v->type)->to_float;
    const size_t q_row_bytes = ggml_row_size(q_ktype, DK);

    static thread_local std::vector<float>   tls_sm_vkq32;
    static thread_local std::vector<float>   tls_sm_qf32;
    static thread_local std::vector<uint8_t> tls_sm_qq;
    static thread_local std::vector<float>   tls_sm_v32;

    if (tls_sm_vkq32.size() < (size_t) (neq2 * DV)) {
        tls_sm_vkq32.resize((size_t) (neq2 * DV));
    }
    if (tls_sm_qf32.size() < (size_t) (neq2 * DK)) {
        tls_sm_qf32.resize((size_t) (neq2 * DK));
    }
    if (tls_sm_qq.size() < (size_t) neq2 * q_row_bytes + 64) {
        tls_sm_qq.resize((size_t) neq2 * q_row_bytes + 64);
    }
    if (tls_sm_v32.size() < (size_t) DV) {
        tls_sm_v32.resize((size_t) DV);
    }

    const bool fast_f16_k = GGML_WUKONG_FA_AVX1_F16C_FMA && k->type == GGML_TYPE_F16 && (DK % 8) == 0;
    const bool fast_q8_k  = GGML_WUKONG_FA_AVX1_F16C_FMA && k->type == GGML_TYPE_Q8_0 && (DK % QK8_0) == 0;
    const bool fast_q4_k  = GGML_WUKONG_FA_AVX1_F16C_FMA && k->type == GGML_TYPE_Q4_0 && (DK % QK4_0) == 0;
    const bool fast_f16_v = GGML_WUKONG_FA_AVX1_F16C_FMA && v->type == GGML_TYPE_F16 && (DV % 8) == 0;
    const bool fast_q8_v  = GGML_WUKONG_FA_AVX1_F16C_FMA && v->type == GGML_TYPE_Q8_0 && (DV % QK8_0) == 0;
    const bool fast_q4_v  = GGML_WUKONG_FA_AVX1_F16C_FMA && v->type == GGML_TYPE_Q4_0 && (DV % QK4_0) == 0;
    const bool shared_mask = mask && (mask->ne[2] == 1);
    const ggml_fp16_t * mp_shared = shared_mask ? (const ggml_fp16_t *) mask->data : nullptr;

#if GGML_WUKONG_FA_AVX1_F16C_FMA
    static const int sm_pf_mode = []() {
        const char * env = std::getenv("BEEHIVE_FA_PREFETCH");
        if (!env || !env[0]) return 0;
        if (strcmp(env, "nta") == 0 || strcmp(env, "1") == 0) return 1;
        if (strcmp(env, "t0") == 0  || strcmp(env, "2") == 0) return 2;
        return 0;
    }();
#endif

    float M[32];
    float S[32];
    float slopes[32];
    const ggml_fp16_t * mp_heads[32];
    float   q_scales[32][16] = {};
    int32_t q_sum_8x[32][16] = {};
    (void) q_scales;
    (void) q_sum_8x;
    float * vkq32_base = tls_sm_vkq32.data();
    memset(vkq32_base, 0, (size_t) (neq2 * DV) * sizeof(float));

    for (int64_t h = 0; h < neq2; ++h) {
        M[h] = -INFINITY;
        S[h] = 0.0f;
        slopes[h] = (max_bias > 0.0f)
            ? (h < (int64_t) n_head_log2 ? powf(m0, float(h + 1)) : powf(m1, float(2 * (h - n_head_log2) + 1)))
            : 1.0f;
        mp_heads[h] = mask
            ? (const ggml_fp16_t *) ((const char *) mask->data + (h % mask->ne[2]) * mask->nb[2])
            : nullptr;

        const float * q_src = (const float *) ((const char *) q->data + h * nbq2);
        if (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16) {
            uint8_t * qq_ptr = tls_sm_qq.data() + (size_t) h * q_row_bytes;
            k_from_float(q_src, qq_ptr, DK);
            if ((fast_q8_k || fast_q4_k) && q_ktype == GGML_TYPE_Q8_0) {
                block_q8_0 * qb = (block_q8_0 *) qq_ptr;
                const int64_t nbk = DK / QK8_0;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                const __m128i min127 = _mm_set1_epi8(-127);
#endif
                for (int64_t ib = 0; ib < nbk && ib < 16; ++ib) {
                    q_scales[h][ib] = GGML_CPU_FP16_TO_FP32(qb[ib].d);
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    if (fast_q8_k) {
                        const __m128i c0 = _mm_max_epi8(_mm_loadu_si128((const __m128i *) (qb[ib].qs +  0)), min127);
                        const __m128i c1 = _mm_max_epi8(_mm_loadu_si128((const __m128i *) (qb[ib].qs + 16)), min127);
                        _mm_storeu_si128((__m128i *) (qb[ib].qs +  0), c0);
                        _mm_storeu_si128((__m128i *) (qb[ib].qs + 16), c1);
                    }
#endif
                    int32_t bsum = 0;
                    for (int j = 0; j < QK8_0; ++j) {
                        bsum += qb[ib].qs[j];
                    }
                    q_sum_8x[h][ib] = bsum * 8;
                }
            }
        } else {
            memcpy(tls_sm_qf32.data() + h * DK, q_src, (size_t) DK * sizeof(float));
        }
    }

    const char * k_base = (const char *) k->data;
    const char * v_base = (const char *) v->data;
    const int64_t seg_step = (stripe_rows > 0) ? stripe_rows * stripe_stride : (ic_end - ic_start);
    const int64_t seg_init = (stripe_rows > 0) ? stripe_phase * stripe_rows : ic_start;

    for (int64_t seg_s = seg_init; seg_s < ic_end; seg_s += (seg_step > 0 ? seg_step : 1)) {
        const int64_t seg_e = (stripe_rows > 0) ? MIN(seg_s + stripe_rows, ic_end) : ic_end;
        int64_t ic = MAX(seg_s, ic_start);

        for (; ic + 8 <= seg_e; ic += 8) {
            if (mp_shared) {
                uint64_t m_lo = 0, m_hi = 0;
                memcpy(&m_lo, mp_shared + ic + 0, sizeof(m_lo));
                memcpy(&m_hi, mp_shared + ic + 4, sizeof(m_hi));
                if (m_lo == 0xFC00FC00FC00FC00ULL && m_hi == 0xFC00FC00FC00FC00ULL) {
                    continue;
                }
            }
#if GGML_WUKONG_FA_AVX1_F16C_FMA
            if (sm_pf_mode != 0 && ic + 16 <= seg_e) {
                const char * pk = k_base + (ic + 8) * nbk1;
                const char * pv = v_base + (ic + 8) * nbv1;
                const size_t k_span = (size_t) nek2 * nbk2;
                const size_t v_span = (size_t) nev2 * nbv2;
                if (sm_pf_mode == 1) {
                    for (size_t off = 0; off < k_span; off += 64) _mm_prefetch(pk + off, _MM_HINT_NTA);
                    for (size_t off = 0; off < v_span; off += 64) _mm_prefetch(pv + off, _MM_HINT_NTA);
                } else {
                    for (size_t off = 0; off < k_span; off += 64) _mm_prefetch(pk + off, _MM_HINT_T0);
                    for (size_t off = 0; off < v_span; off += 64) _mm_prefetch(pv + off, _MM_HINT_T0);
                }
            }
#endif

            for (int64_t kv_head = 0; kv_head < nek2; ++kv_head) {
                const int64_t h0 = kv_head * rk2;
                const char * k_head_base = k_base + kv_head * nbk2;
                const char * v_head_base = v_base + kv_head * nbv2;

                float scores[16][8];
                if (fast_f16_k) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const float * qf = tls_sm_qf32.data() + h0 * DK;
                    for (int b = 0; b < 8; ++b) {
                        const ggml_fp16_t * k_f16 = (const ggml_fp16_t *) (k_head_base + (ic + b) * nbk1);
                        if (rk2 == 3) {
                            const float * q0 = qf + 0 * DK;
                            const float * q1 = qf + 1 * DK;
                            const float * q2 = qf + 2 * DK;
                            __m256 a0 = _mm256_setzero_ps();
                            __m256 a1 = _mm256_setzero_ps();
                            __m256 a2 = _mm256_setzero_ps();
                            for (int64_t d = 0; d < DK; d += 8) {
                                const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (k_f16 + d)));
                                a0 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(q0 + d), a0);
                                a1 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(q1 + d), a1);
                                a2 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(q2 + d), a2);
                            }
                            scores[0][b] = wukong_hsum256_ps_avx1(a0);
                            scores[1][b] = wukong_hsum256_ps_avx1(a1);
                            scores[2][b] = wukong_hsum256_ps_avx1(a2);
                        } else {
                            for (int64_t g0 = 0; g0 < rk2; g0 += 4) {
                                const int64_t gn = MIN((int64_t) 4, rk2 - g0);
                                __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
                                for (int64_t d = 0; d < DK; d += 8) {
                                    const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (k_f16 + d)));
                                    for (int64_t j = 0; j < gn; ++j) {
                                        acc[j] = _mm256_fmadd_ps(kv, _mm256_loadu_ps(qf + (g0 + j) * DK + d), acc[j]);
                                    }
                                }
                                for (int64_t j = 0; j < gn; ++j) {
                                    scores[g0 + j][b] = wukong_hsum256_ps_avx1(acc[j]);
                                }
                            }
                        }
                    }
#endif
                } else if (fast_q8_k && (DK / QK8_0) <= 16) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const int64_t nbk = DK / QK8_0;
                    const __m128i ones = _mm_set1_epi16(1);
                    for (int b0 = 0; b0 < 8; b0 += 4) {
                        const block_q8_0 * kb0 = (const block_q8_0 *) (k_head_base + (ic + b0 + 0) * nbk1);
                        const block_q8_0 * kb1 = (const block_q8_0 *) (k_head_base + (ic + b0 + 1) * nbk1);
                        const block_q8_0 * kb2 = (const block_q8_0 *) (k_head_base + (ic + b0 + 2) * nbk1);
                        const block_q8_0 * kb3 = (const block_q8_0 *) (k_head_base + (ic + b0 + 3) * nbk1);
                        __m128 vacc[16];
                        for (int64_t g = 0; g < rk2; ++g) {
                            vacc[g] = _mm_setzero_ps();
                        }
                        for (int64_t ib = 0; ib < nbk; ++ib) {
                            const block_q8_0 * kbs[4] = { &kb0[ib], &kb1[ib], &kb2[ib], &kb3[ib] };
                            __m128i k0s[4], k1s[4], ax0s[4], ax1s[4];
                            for (int t = 0; t < 4; ++t) {
                                k0s[t]  = _mm_loadu_si128((const __m128i *) (kbs[t]->qs +  0));
                                k1s[t]  = _mm_loadu_si128((const __m128i *) (kbs[t]->qs + 16));
                                ax0s[t] = _mm_sign_epi8(k0s[t], k0s[t]);
                                ax1s[t] = _mm_sign_epi8(k1s[t], k1s[t]);
                            }
                            const __m128 vkd = _mm_set_ps(
                                GGML_CPU_FP16_TO_FP32(kbs[3]->d), GGML_CPU_FP16_TO_FP32(kbs[2]->d),
                                GGML_CPU_FP16_TO_FP32(kbs[1]->d), GGML_CPU_FP16_TO_FP32(kbs[0]->d));
                            for (int64_t g = 0; g < rk2; ++g) {
                                const block_q8_0 * qb = (const block_q8_0 *) (tls_sm_qq.data() + (size_t) (h0 + g) * q_row_bytes);
                                const __m128i q0 = _mm_loadu_si128((const __m128i *) (qb[ib].qs +  0));
                                const __m128i q1 = _mm_loadu_si128((const __m128i *) (qb[ib].qs + 16));
                                __m128i rg[4];
                                for (int t = 0; t < 4; ++t) {
                                    const __m128i p0 = _mm_maddubs_epi16(ax0s[t], _mm_sign_epi8(q0, k0s[t]));
                                    const __m128i p1 = _mm_maddubs_epi16(ax1s[t], _mm_sign_epi8(q1, k1s[t]));
#if defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)
                                    rg[t] = _mm_maddd_epi16(p1, ones, _mm_madd_epi16(p0, ones));
#else
                                    rg[t] = _mm_add_epi32(_mm_madd_epi16(p0, ones), _mm_madd_epi16(p1, ones));
#endif
                                }
                                vacc[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(wukong_hsum4_i32_vec(rg)), _mm_mul_ps(vkd, _mm_set1_ps(q_scales[h0 + g][ib])), vacc[g]);
                            }
                        }
                        for (int64_t g = 0; g < rk2; ++g) {
                            _mm_storeu_ps(&scores[g][b0], vacc[g]);
                        }
                    }
#endif
                } else if (fast_q4_k && (DK / QK4_0) <= 16) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const int64_t nbk = DK / QK4_0;
                    const __m128i ones = _mm_set1_epi16(1);
                    const __m128i m0f  = _mm_set1_epi8(0x0F);
                    for (int b0 = 0; b0 < 8; b0 += 4) {
                        const block_q4_0 * kb0 = (const block_q4_0 *) (k_head_base + (ic + b0 + 0) * nbk1);
                        const block_q4_0 * kb1 = (const block_q4_0 *) (k_head_base + (ic + b0 + 1) * nbk1);
                        const block_q4_0 * kb2 = (const block_q4_0 *) (k_head_base + (ic + b0 + 2) * nbk1);
                        const block_q4_0 * kb3 = (const block_q4_0 *) (k_head_base + (ic + b0 + 3) * nbk1);
                        __m128 vacc[16];
                        for (int64_t g = 0; g < rk2; ++g) {
                            vacc[g] = _mm_setzero_ps();
                        }
                        for (int64_t ib = 0; ib < nbk; ++ib) {
                            const block_q4_0 * kbs[4] = { &kb0[ib], &kb1[ib], &kb2[ib], &kb3[ib] };
                            __m128i u0s[4], u1s[4];
                            for (int t = 0; t < 4; ++t) {
                                const __m128i raw = _mm_loadu_si128((const __m128i *) kbs[t]->qs);
                                u0s[t] = _mm_and_si128(raw, m0f);
                                u1s[t] = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                            }
                            const __m128 vkd = _mm_set_ps(
                                GGML_CPU_FP16_TO_FP32(kbs[3]->d), GGML_CPU_FP16_TO_FP32(kbs[2]->d),
                                GGML_CPU_FP16_TO_FP32(kbs[1]->d), GGML_CPU_FP16_TO_FP32(kbs[0]->d));
                            for (int64_t g = 0; g < rk2; ++g) {
                                const block_q8_0 * qb = (const block_q8_0 *) (tls_sm_qq.data() + (size_t) (h0 + g) * q_row_bytes);
                                const __m128i q0 = _mm_loadu_si128((const __m128i *) (qb[ib].qs +  0));
                                const __m128i q1 = _mm_loadu_si128((const __m128i *) (qb[ib].qs + 16));
                                __m128i rg[4];
                                for (int t = 0; t < 4; ++t) {
                                    const __m128i p0 = _mm_maddubs_epi16(u0s[t], q0);
                                    const __m128i p1 = _mm_maddubs_epi16(u1s[t], q1);
#if defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)
                                    rg[t] = _mm_maddd_epi16(p1, ones, _mm_madd_epi16(p0, ones));
#else
                                    rg[t] = _mm_add_epi32(_mm_madd_epi16(p0, ones), _mm_madd_epi16(p1, ones));
#endif
                                }
                                const __m128i sumi = _mm_sub_epi32(wukong_hsum4_i32_vec(rg), _mm_set1_epi32(q_sum_8x[h0 + g][ib]));
                                vacc[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(sumi), _mm_mul_ps(vkd, _mm_set1_ps(q_scales[h0 + g][ib])), vacc[g]);
                            }
                        }
                        for (int64_t g = 0; g < rk2; ++g) {
                            _mm_storeu_ps(&scores[g][b0], vacc[g]);
                        }
                    }
#endif
                } else {
                    for (int b = 0; b < 8; ++b) {
                        const char * k_data = k_head_base + (ic + b) * nbk1;
                        if (k->type == GGML_TYPE_F32) {
                            for (int64_t g = 0; g < rk2; ++g) {
                                ggml_vec_dot_f32((int) DK, &scores[g][b], 0, (const float *) k_data, 0, tls_sm_qf32.data() + (h0 + g) * DK, 0, 1);
                            }
                        } else {
                            for (int64_t g = 0; g < rk2; ++g) {
                                kq_vec_dot((int) DK, &scores[g][b], 0, k_data, 0, tls_sm_qq.data() + (size_t) (h0 + g) * q_row_bytes, 0, 1);
                            }
                        }
                    }
                }

                float probs[16][8];
                uint32_t active_b_mask = 0;
                for (int64_t g = 0; g < rk2; ++g) {
                    const int64_t h = h0 + g;
                    const ggml_fp16_t * mp = mp_heads[h];
                    float m_blk = -INFINITY;
                    for (int b = 0; b < 8; ++b) {
                        float s = scores[g][b] * scale;
                        if (logit_softcap != 0.0f) s = logit_softcap * tanhf(s);
                        if (mp) {
                            uint16_t mbits;
                            memcpy(&mbits, &mp[ic + b], sizeof(mbits));
                            if (mbits == 0xFC00u) s = -INFINITY;
                            else s += slopes[h] * GGML_CPU_FP16_TO_FP32(mp[ic + b]);
                        }
                        scores[g][b] = s;
                        if (s > m_blk) m_blk = s;
                    }
                    if (m_blk == -INFINITY) {
                        memset(probs[g], 0, sizeof(probs[g]));
                        continue;
                    }
                    const float Mold = M[h];
                    const float Mnew = fmaxf(Mold, m_blk);
                    if (Mnew > Mold) {
                        const float ms = (Mold == -INFINITY) ? 0.0f : expf(Mold - Mnew);
                        ggml_vec_scale_f32((int) DV, vkq32_base + h * DV, ms);
                        S[h] *= ms;
                        M[h] = Mnew;
                    }
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const __m128 v_m = _mm_set1_ps(Mnew);
                    const __m128 p0  = wukong_vexp4_ps_fma(_mm_sub_ps(_mm_loadu_ps(&scores[g][0]), v_m));
                    const __m128 p1  = wukong_vexp4_ps_fma(_mm_sub_ps(_mm_loadu_ps(&scores[g][4]), v_m));
                    _mm_storeu_ps(&probs[g][0], p0);
                    _mm_storeu_ps(&probs[g][4], p1);
                    const __m128 ps = _mm_add_ps(p0, p1);
                    const __m128 psum = _mm_add_ps(ps, _mm_movehl_ps(ps, ps));
                    S[h] += _mm_cvtss_f32(_mm_add_ss(psum, _mm_shuffle_ps(psum, psum, 1)));
                    for (int b = 0; b < 8; ++b) {
                        if (probs[g][b] > 0.0f) active_b_mask |= (1u << b);
                    }
#else
                    float sum_p = 0.0f;
                    for (int b = 0; b < 8; ++b) {
                        const float pv = (scores[g][b] == -INFINITY) ? 0.0f : expf(scores[g][b] - Mnew);
                        probs[g][b] = pv;
                        sum_p += pv;
                        if (pv > 0.0f) active_b_mask |= (1u << b);
                    }
                    S[h] += sum_p;
#endif
                }

                if (active_b_mask == 0) continue;

                float * kv_vkq = vkq32_base + h0 * DV;
                if (fast_f16_v) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    if (rk2 == 3) {
                        const ggml_fp16_t * vp[8];
                        for (int b = 0; b < 8; ++b) {
                            vp[b] = (active_b_mask & (1u << b)) ? (const ggml_fp16_t *) (v_head_base + (ic + b) * nbv1) : nullptr;
                        }
                        float * o0 = kv_vkq + 0 * DV;
                        float * o1 = kv_vkq + 1 * DV;
                        float * o2 = kv_vkq + 2 * DV;
                        for (int64_t d = 0; d < DV; d += 8) {
                            __m256 a0 = _mm256_loadu_ps(o0 + d);
                            __m256 a1 = _mm256_loadu_ps(o1 + d);
                            __m256 a2 = _mm256_loadu_ps(o2 + d);
                            for (int b = 0; b < 8; ++b) {
                                if (!vp[b]) continue;
                                const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (vp[b] + d)));
                                a0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(probs[0][b]), a0);
                                a1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(probs[1][b]), a1);
                                a2 = _mm256_fmadd_ps(vv, _mm256_set1_ps(probs[2][b]), a2);
                            }
                            _mm256_storeu_ps(o0 + d, a0);
                            _mm256_storeu_ps(o1 + d, a1);
                            _mm256_storeu_ps(o2 + d, a2);
                        }
                    } else {
                        for (int b = 0; b < 8; ++b) {
                            if ((active_b_mask & (1u << b)) == 0) continue;
                            const ggml_fp16_t * v_f16 = (const ggml_fp16_t *) (v_head_base + (ic + b) * nbv1);
                            for (int64_t d = 0; d < DV; d += 8) {
                                const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (v_f16 + d)));
                                for (int64_t g = 0; g < rk2; ++g) {
                                    float * og = kv_vkq + g * DV + d;
                                    _mm256_storeu_ps(og, _mm256_fmadd_ps(vv, _mm256_set1_ps(probs[g][b]), _mm256_loadu_ps(og)));
                                }
                            }
                        }
                    }
#endif
                } else if (fast_q8_v) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const int64_t nbv = DV / QK8_0;
                    const block_q8_0 * vp[8];
                    for (int b = 0; b < 8; ++b) {
                        vp[b] = (active_b_mask & (1u << b)) ? (const block_q8_0 *) (v_head_base + (ic + b) * nbv1) : nullptr;
                    }
                    for (int64_t ib = 0; ib < nbv; ++ib) {
                        float w_buf[16][8] = {};
                        for (int b = 0; b < 8; ++b) {
                            if (!vp[b]) continue;
                            const float vd = GGML_CPU_FP16_TO_FP32(vp[b][ib].d);
                            for (int64_t g = 0; g < rk2; ++g) w_buf[g][b] = probs[g][b] * vd;
                        }
                        if (rk2 == 3) {
                            float * o0 = kv_vkq + 0 * DV + ib * QK8_0;
                            float * o1 = kv_vkq + 1 * DV + ib * QK8_0;
                            float * o2 = kv_vkq + 2 * DV + ib * QK8_0;
                            for (int sub = 0; sub < 4; ++sub) {
                                __m256 a0 = _mm256_loadu_ps(o0 + sub * 8);
                                __m256 a1 = _mm256_loadu_ps(o1 + sub * 8);
                                __m256 a2 = _mm256_loadu_ps(o2 + sub * 8);
                                for (int b = 0; b < 8; ++b) {
                                    if (!vp[b]) continue;
                                    const __m128i q8 = _mm_loadl_epi64((const __m128i *) (vp[b][ib].qs + sub * 8));
                                    const __m256 vv = _mm256_set_m128(
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q8, 4))),
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(q8)));
                                    a0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(w_buf[0][b]), a0);
                                    a1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(w_buf[1][b]), a1);
                                    a2 = _mm256_fmadd_ps(vv, _mm256_set1_ps(w_buf[2][b]), a2);
                                }
                                _mm256_storeu_ps(o0 + sub * 8, a0);
                                _mm256_storeu_ps(o1 + sub * 8, a1);
                                _mm256_storeu_ps(o2 + sub * 8, a2);
                            }
                        } else {
                            for (int sub = 0; sub < 4; ++sub) {
                                for (int b = 0; b < 8; ++b) {
                                    if (!vp[b]) continue;
                                    const __m128i q8 = _mm_loadl_epi64((const __m128i *) (vp[b][ib].qs + sub * 8));
                                    const __m256 vv = _mm256_set_m128(
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q8, 4))),
                                        _mm_cvtepi32_ps(_mm_cvtepi8_epi32(q8)));
                                    for (int64_t g = 0; g < rk2; ++g) {
                                        float * og = kv_vkq + g * DV + ib * QK8_0 + sub * 8;
                                        _mm256_storeu_ps(og, _mm256_fmadd_ps(vv, _mm256_set1_ps(w_buf[g][b]), _mm256_loadu_ps(og)));
                                    }
                                }
                            }
                        }
                    }
#endif
                } else if (fast_q4_v) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const int64_t nbv = DV / QK4_0;
                    const __m128i m0f = _mm_set1_epi8(0x0F);
                    const __m128i m8  = _mm_set1_epi8(8);
                    const block_q4_0 * vp[8];
                    for (int b = 0; b < 8; ++b) {
                        vp[b] = (active_b_mask & (1u << b)) ? (const block_q4_0 *) (v_head_base + (ic + b) * nbv1) : nullptr;
                    }
                    for (int64_t ib = 0; ib < nbv; ++ib) {
                        float w_buf[16][8] = {};
                        for (int b = 0; b < 8; ++b) {
                            if (!vp[b]) continue;
                            const float vd = GGML_CPU_FP16_TO_FP32(vp[b][ib].d);
                            for (int64_t g = 0; g < rk2; ++g) w_buf[g][b] = probs[g][b] * vd;
                        }
                        if (rk2 == 3) {
                            float * o0 = kv_vkq + 0 * DV + ib * QK4_0;
                            float * o1 = kv_vkq + 1 * DV + ib * QK4_0;
                            float * o2 = kv_vkq + 2 * DV + ib * QK4_0;
                            __m256 a0[4], a1[4], a2[4];
                            for (int s = 0; s < 4; ++s) {
                                a0[s] = _mm256_loadu_ps(o0 + s * 8);
                                a1[s] = _mm256_loadu_ps(o1 + s * 8);
                                a2[s] = _mm256_loadu_ps(o2 + s * 8);
                            }
                            for (int b = 0; b < 8; ++b) {
                                if (!vp[b]) continue;
                                const __m128i raw = _mm_loadu_si128((const __m128i *) vp[b][ib].qs);
                                const __m128i slo = _mm_sub_epi8(_mm_and_si128(raw, m0f), m8);
                                const __m128i shi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), m8);
                                const __m256 v0 = _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 4))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(slo)));
                                const __m256 v1 = _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 12))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 8))));
                                const __m256 v2 = _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 4))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(shi)));
                                const __m256 v3 = _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 12))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 8))));
                                const __m256 w0 = _mm256_set1_ps(w_buf[0][b]);
                                const __m256 w1 = _mm256_set1_ps(w_buf[1][b]);
                                const __m256 w2 = _mm256_set1_ps(w_buf[2][b]);
                                a0[0] = _mm256_fmadd_ps(v0, w0, a0[0]); a1[0] = _mm256_fmadd_ps(v0, w1, a1[0]); a2[0] = _mm256_fmadd_ps(v0, w2, a2[0]);
                                a0[1] = _mm256_fmadd_ps(v1, w0, a0[1]); a1[1] = _mm256_fmadd_ps(v1, w1, a1[1]); a2[1] = _mm256_fmadd_ps(v1, w2, a2[1]);
                                a0[2] = _mm256_fmadd_ps(v2, w0, a0[2]); a1[2] = _mm256_fmadd_ps(v2, w1, a1[2]); a2[2] = _mm256_fmadd_ps(v2, w2, a2[2]);
                                a0[3] = _mm256_fmadd_ps(v3, w0, a0[3]); a1[3] = _mm256_fmadd_ps(v3, w1, a1[3]); a2[3] = _mm256_fmadd_ps(v3, w2, a2[3]);
                            }
                            for (int s = 0; s < 4; ++s) {
                                _mm256_storeu_ps(o0 + s * 8, a0[s]);
                                _mm256_storeu_ps(o1 + s * 8, a1[s]);
                                _mm256_storeu_ps(o2 + s * 8, a2[s]);
                            }
                        } else {
                            for (int b = 0; b < 8; ++b) {
                                if (!vp[b]) continue;
                                const __m128i raw = _mm_loadu_si128((const __m128i *) vp[b][ib].qs);
                                const __m128i slo = _mm_sub_epi8(_mm_and_si128(raw, m0f), m8);
                                const __m128i shi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), m8);
                                const __m256 vs[4] = {
                                    _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 4))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(slo))),
                                    _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 12))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 8)))),
                                    _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 4))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(shi))),
                                    _mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 12))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 8)))),
                                };
                                for (int64_t g = 0; g < rk2; ++g) {
                                    const __m256 wg = _mm256_set1_ps(w_buf[g][b]);
                                    float * og = kv_vkq + g * DV + ib * QK4_0;
                                    for (int s = 0; s < 4; ++s) {
                                        _mm256_storeu_ps(og + s * 8, _mm256_fmadd_ps(vs[s], wg, _mm256_loadu_ps(og + s * 8)));
                                    }
                                }
                            }
                        }
                    }
#endif
                } else {
                    for (int b = 0; b < 8; ++b) {
                        if ((active_b_mask & (1u << b)) == 0) continue;
                        const char * v_data = v_head_base + (ic + b) * nbv1;
                        const float * v32_ptr = (const float *) v_data;
                        if (v->type != GGML_TYPE_F32) {
                            v_to_float(v_data, tls_sm_v32.data(), (int) DV);
                            v32_ptr = tls_sm_v32.data();
                        }
                        for (int64_t g = 0; g < rk2; ++g) {
                            if (probs[g][b] > 0.0f) {
                                ggml_vec_mad_f32((int) DV, kv_vkq + g * DV, v32_ptr, probs[g][b]);
                            }
                        }
                    }
                }
            }
        }

        // Tail < 8 KV tokens
        for (; ic < seg_e; ++ic) {
            if (mp_shared) {
                uint16_t mbits;
                memcpy(&mbits, &mp_shared[ic], sizeof(mbits));
                if (mbits == 0xFC00u) continue;
            }
            for (int64_t kv_head = 0; kv_head < nek2; ++kv_head) {
                const int64_t h0 = kv_head * rk2;
                const char * k_data = k_base + ic * nbk1 + kv_head * nbk2;
                const char * v_data = v_base + ic * nbv1 + kv_head * nbv2;
                float s_arr[16];
                if (k->type == GGML_TYPE_F32) {
                    for (int64_t g = 0; g < rk2; ++g) {
                        ggml_vec_dot_f32((int) DK, &s_arr[g], 0, (const float *) k_data, 0, tls_sm_qf32.data() + (h0 + g) * DK, 0, 1);
                    }
                } else if (fast_f16_k) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const ggml_fp16_t * k_f16 = (const ggml_fp16_t *) k_data;
                    const float * qf = tls_sm_qf32.data() + h0 * DK;
                    for (int64_t g = 0; g < rk2; ++g) {
                        __m256 acc = _mm256_setzero_ps();
                        for (int64_t d = 0; d < DK; d += 8) {
                            acc = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (k_f16 + d))), _mm256_loadu_ps(qf + g * DK + d), acc);
                        }
                        s_arr[g] = wukong_hsum256_ps_avx1(acc);
                    }
#endif
                } else {
                    for (int64_t g = 0; g < rk2; ++g) {
                        kq_vec_dot((int) DK, &s_arr[g], 0, k_data, 0, tls_sm_qq.data() + (size_t) (h0 + g) * q_row_bytes, 0, 1);
                    }
                }

                float vs_arr[16] = {};
                bool any_active = false;
                for (int64_t g = 0; g < rk2; ++g) {
                    const int64_t h = h0 + g;
                    float s = s_arr[g] * scale;
                    if (logit_softcap != 0.0f) s = logit_softcap * tanhf(s);
                    const ggml_fp16_t * mp = mp_heads[h];
                    if (mp) {
                        uint16_t mbits;
                        memcpy(&mbits, &mp[ic], sizeof(mbits));
                        if (mbits == 0xFC00u) continue;
                        const float mv = slopes[h] * GGML_CPU_FP16_TO_FP32(mp[ic]);
                        if (mv == -INFINITY) continue;
                        s += mv;
                    }
                    float ms = 1.0f, vs = 1.0f;
                    if (s > M[h]) {
                        ms = (M[h] == -INFINITY) ? 0.0f : expf(M[h] - s);
                        M[h] = s;
                        ggml_vec_scale_f32((int) DV, vkq32_base + h * DV, ms);
                    } else {
                        vs = expf(s - M[h]);
                    }
                    S[h] = S[h] * ms + vs;
                    vs_arr[g] = vs;
                    if (vs > 0.0f) any_active = true;
                }
                if (any_active) {
                    const float * v32_ptr = (const float *) v_data;
                    if (v->type != GGML_TYPE_F32) {
                        v_to_float(v_data, tls_sm_v32.data(), (int) DV);
                        v32_ptr = tls_sm_v32.data();
                    }
                    for (int64_t g = 0; g < rk2; ++g) {
                        if (vs_arr[g] > 0.0f) {
                            ggml_vec_mad_f32((int) DV, vkq32_base + (h0 + g) * DV, v32_ptr, vs_arr[g]);
                        }
                    }
                }
            }
        }
    }

    const bool is_first_chunk = (stripe_rows > 0) ? (stripe_phase == 0 && ic_start == 0) : (ic_start == 0);
    for (int64_t h = 0; h < neq2; ++h) {
        float * vkq32 = vkq32_base + h * DV;
        if (sinks && is_first_chunk) {
            const float s = ((const float *) sinks->data)[h];
            float ms = 1.0f, vs = 1.0f;
            if (s > M[h]) {
                ms = (M[h] == -INFINITY) ? 0.0f : expf(M[h] - s);
                M[h] = s;
                ggml_vec_scale_f32((int) DV, vkq32, ms);
            } else {
                vs = expf(s - M[h]);
            }
            S[h] = S[h] * ms + vs;
        }
        if (write_partials) {
            float * partial = partials + h * partial_stride;
            partial[0] = M[h];
            partial[1] = S[h];
            memcpy(partial + 2, vkq32, (size_t) DV * sizeof(float));
        } else {
            const float S_inv = S[h] == 0.0f ? 0.0f : 1.0f / S[h];
            ggml_vec_scale_f32((int) DV, vkq32, S_inv);
            memcpy((char *) dst->data + h * nb1, vkq32, nb1);
        }
    }
}

static void ggml_compute_forward_flash_attn_ext_f16_one_chunk(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int ir0, int ir1,
        int64_t ic_start, int64_t ic_end,
        float * partials, int64_t partial_stride) {

    const bool write_partials = (partials != nullptr);
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5] && dst->src[5]->type == GGML_TYPE_I32 ? dst->src[5] : nullptr;
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // broadcast factors
    const int64_t rk2 = neq2/nek2;
    const int64_t rk3 = neq3/nek3;

    const int64_t rv2 = neq2/nev2;
    const int64_t rv3 = neq3/nev3;

    const int64_t n_bins = bias ? bias->ne[0] : 0;

    // parallelize by q rows using ggml_vec_dot_f32

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    ggml_type         const k_vec_dot_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    ggml_from_float_t const q_to_vec_dot   = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
    ggml_vec_dot_t    const kq_vec_dot     = ggml_get_type_traits_cpu(k->type)->vec_dot;
    ggml_to_float_t   const v_to_float     = ggml_get_type_traits(v->type)->to_float;

    GGML_ASSERT((                            q_to_vec_dot) && "fattn: unsupported K-type");
    GGML_ASSERT((v->type == GGML_TYPE_F32 || v_to_float  ) && "fattn: unsupported V-type");

    int ith = params->ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // q indices
        const int iq3 = ir/(neq2*neq1);
        const int iq2 = (ir - iq3*neq2*neq1)/neq1;
        const int iq1 = (ir - iq3*neq2*neq1 - iq2*neq1);

        const uint32_t h = iq2; // head index
        const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

        float S = 0.0f;      // sum
        float M = -INFINITY; // maximum KQ value

        float       * VKQ32 = (float       *) params->wdata + ith*(1*DK + 2*DV + CACHE_LINE_SIZE_F32); // FP32 VKQ accumulator
        float       * V32   =                 (VKQ32 + 1*DV); // (temporary) FP32 V buffer
        ggml_fp16_t * VKQ16 = (ggml_fp16_t *) (VKQ32 + 1*DV); // (temporary) FP16 VKQ accumulator
        ggml_fp16_t * Q_q   = (ggml_fp16_t *) (VKQ32 + 2*DV); // (temporary) buffer for Q converted to quantized/FP16

        if (v->type == GGML_TYPE_F16) {
            memset(VKQ16, 0, DV*sizeof(ggml_fp16_t));
        } else {
            memset(VKQ32, 0, DV*sizeof(float));
        }

        const ggml_fp16_t * mp = mask ? (ggml_fp16_t *)((char *) mask->data + iq1*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]) : NULL;

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        const float * pq = (const float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + iq3*nbq3));
        q_to_vec_dot(pq, Q_q, DK);

        const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3*kv_rows->nb[1]) : nullptr;

        // bias rows of this query and head, queries of all streams are flattened
        const float   * bias_row = bias      ? (const float   *) ((const char *) bias->data      + (iq3*neq1 + iq1)*bias->nb[2] + iq2*bias->nb[1]) : nullptr;
        const int32_t * bins     = bias_idxs ? (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1)*bias_idxs->nb[1]) : nullptr;

        // online softmax / attention
        // loop over n_kv and n_head_kv
        // ref: https://arxiv.org/pdf/2112.05682.pdf

        for (int64_t ic = ic_start; ic < ic_end; ++ic) {
            if (mp && !bias_row) {
                uint16_t m_bits;
                memcpy(&m_bits, &mp[ic], sizeof(m_bits));
                if (m_bits == 0xFC00u) {
                    continue;
                }
            }
            float mv = mp ? GGML_CPU_FP16_TO_FP32(mp[ic]) : 0.0f;
            if (bias_row) {
                GGML_ASSERT(bins[ic] >= 0 && bins[ic] < n_bins);
                mv += bias_row[bins[ic]];
            }
            mv *= slope;
            if (mv == -INFINITY) {
                continue;
            }

            float s; // KQ value

            const int64_t row_idx = rows ? rows[ic] : ic;
            const char * k_data = (const char *) k->data + (row_idx*nbk1 + ik2*nbk2 + ik3*nbk3);
            kq_vec_dot(DK, &s, 0, k_data, 0, Q_q, 0, 1);

            s = s*scale; // scale KQ value

            if (logit_softcap != 0.0f) {
                s = logit_softcap*tanhf(s);
            }

            s += mv; // apply mask

            const float Mold = M;

            float ms = 1.0f; // upon new higher max val, scale VKQ and KQ sum with this value
            float vs = 1.0f; // post-softmax KQ value, expf(s - M)

            const char * v_data = ((const char *) v->data + (row_idx*nbv1 + iv2*nbv2 + iv3*nbv3));

            if (v->type == GGML_TYPE_F16) {
                if (s > M) {
                    // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
                    M = s;
                    ms = expf(Mold - M);

                    // V = V*expf(Mold - M)
                    ggml_vec_scale_f16(DV, VKQ16, ms);
                } else {
                    // no new maximum, ms == 1.0f, vs != 1.0f
                    vs = expf(s - M);
                }

                // V += v*expf(s - M)
                ggml_vec_mad_f16(DV, VKQ16, (const ggml_fp16_t *) v_data, vs);
            } else {
                if (s > M) {
                    // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
                    M = s;
                    ms = expf(Mold - M);

                    // V = V*expf(Mold - M)
                    ggml_vec_scale_f32(DV, VKQ32, ms);
                } else {
                    // no new maximum, ms == 1.0f, vs != 1.0f
                    vs = expf(s - M);
                }

                // V += v*expf(s - M)
                if (v_to_float) {
                    v_to_float(v_data, V32, DV);
                    ggml_vec_mad_f32(DV, VKQ32, V32, vs);
                } else {
                    // V is F32
                    ggml_vec_mad_f32(DV, VKQ32, (const float *) v_data, vs);
                }
            }

            S = S*ms + vs; // scale and increment sum with partial sum
        }

        if (v->type == GGML_TYPE_F16) {
            for (int64_t d = 0; d < DV; ++d) {
                VKQ32[d] = GGML_CPU_FP16_TO_FP32(VKQ16[d]);
            }
        }

        // sinks - apply only on the first kv-chunk
        if (sinks && ic_start == 0) {
            const float s = ((float *)((char *) sinks->data))[h];

            float ms = 1.0f;
            float vs = 1.0f;

            if (s > M) {
                ms = expf(M - s);
                M = s;
                ggml_vec_scale_f32(DV, VKQ32, ms);
            } else {
                vs = expf(s - M);
            }

            S = S*ms + vs;
        }

        if (write_partials) {
            // Write M, S, VKQ to partials for later reduction
            // partials layout: [M, S, VKQ[DV]] per query head
            float * partial = partials + ir * partial_stride;
            partial[0] = M;
            partial[1] = S;
            memcpy(partial + 2, VKQ32, DV * sizeof(float));
        } else {
            // V /= S
            const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
            ggml_vec_scale_f32(DV, VKQ32, S_inv);

            // dst indices
            const int i1 = iq1;
            const int i2 = iq2;
            const int i3 = iq3;

            // permute(0, 2, 1, 3)
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32, nb1);
        }
    }
}

static void ggml_compute_forward_flash_attn_ext_tiled(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int ir0, int ir1) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const ggml_type k_type = k->type;
    const ggml_type v_type = v->type;
    const ggml_to_float_t k_to_float = ggml_get_type_traits(k_type)->to_float;
    const ggml_to_float_t v_to_float = ggml_get_type_traits(v_type)->to_float;
    GGML_ASSERT(k_type == GGML_TYPE_F32 || k_type == GGML_TYPE_F16 || k_to_float != nullptr);
    GGML_ASSERT(v_type == GGML_TYPE_F32 || v_type == GGML_TYPE_F16 || v_to_float != nullptr);


    // broadcast factors
    const int64_t rk2 = neq2/nek2;
    const int64_t rk3 = neq3/nek3;

    const int64_t rv2 = neq2/nev2;
    const int64_t rv3 = neq3/nev3;

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    int ith = params->ith;

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;

    // with kv_rows the loop runs over the mask columns and reads K/V rows through kv_rows
    const ggml_tensor * kv_rows = dst->src[5] && dst->src[5]->type == GGML_TYPE_I32 ? dst->src[5] : nullptr;
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;

    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];
    const int64_t n_bins = bias ? bias->ne[0] : 0;

    int ir = ir0;
    while (ir < ir1) {
        // q indices for the start of this tile
        const int iq3 = ir/(neq2*neq1);
        const int iq2 = (ir - iq3*neq2*neq1)/neq1;
        const int iq1 = (ir - iq3*neq2*neq1 - iq2*neq1);

        // padding rows are masked, read row 0 for them
        const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3*kv_rows->nb[1]) : nullptr;
        auto kv_row = [rows](int64_t i) -> int64_t { return rows ? std::max<int32_t>(rows[i], 0) : i; };

        // Number of valid rows in this tile:
        // - limited by tile size (Q_TILE_SZ)
        // - limited by chunk boundary (ir1 - ir)
        // - limited by head boundary (neq1 - iq1) to avoid crossing into next head
        const int tile_rows = MIN(Q_TILE_SZ, MIN((int)(ir1 - ir), (int)(neq1 - iq1)));
        GGML_ASSERT(tile_rows > 0);

        const uint32_t h = iq2; // head index
        const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

        float S[Q_TILE_SZ];
        float M[Q_TILE_SZ];

        for (int i = 0 ; i < Q_TILE_SZ; ++i) {
            S[i] = 0.;
            M[i] = -INFINITY;
        }

        // Per-thread scratch layout:
        // Q_q:    Q_TILE_SZ * DK (converted Q tile — F32 for GEMM, KV type for scalar)
        // KQ:     Q_TILE_SZ * KV_TILE_SZ (attention scores in float)
        // mask:   Q_TILE_SZ * KV_TILE_SZ (mask in float)
        // VKQ32:  Q_TILE_SZ * DV (FP32 output accumulator)
        // V32:    KV_TILE_SZ * DV (F32 buffer for V tile)
        // K_f32:  KV_TILE_SZ * DK (F32 buffer for K tile — GEMM path)
        float * base  = (float *) params->wdata + ith*(Q_TILE_SZ*DK + 2*Q_TILE_SZ*KV_TILE_SZ + Q_TILE_SZ*DV + KV_TILE_SZ*DV + KV_TILE_SZ*DK + CACHE_LINE_SIZE_F32);

        void  * Q_q    = base;
        float * KQ     = (float *)((char *)base + Q_TILE_SZ * DK * sizeof(float));
        float * mask32 = KQ + Q_TILE_SZ * KV_TILE_SZ;
        float * VKQ32  = mask32 + Q_TILE_SZ * KV_TILE_SZ;
        float * V32    = VKQ32 + Q_TILE_SZ * DV;
        float * K_f32  = V32 + KV_TILE_SZ * DV;

        memset(VKQ32, 0, Q_TILE_SZ * DV * sizeof(float));
        memset(mask32, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        {
            float * Q_f32 = (float *)Q_q;
            for (int tq = 0; tq < tile_rows; tq++) {
                const float * pq = (const float *) ((char *) q->data + ((iq1 + tq)*nbq1 + iq2*nbq2 + iq3*nbq3));
                memcpy(Q_f32 + tq * DK, pq, DK * sizeof(float));
            }
            for (int tq = tile_rows; tq < Q_TILE_SZ; tq++) {
                memset(Q_f32 + tq * DK, 0, DK * sizeof(float));
            }
        }

        memset(K_f32, 0, DK * KV_TILE_SZ * sizeof(float));
        memset(V32,   0, KV_TILE_SZ * DV * sizeof(float));

        for (int64_t ic = 0; ic < n_kv_cols; ic += KV_TILE_SZ) {
            const int kv_tile = (int)std::min((int64_t)KV_TILE_SZ, n_kv_cols - ic);

            // skip the tile entirely if all the masks are -inf
            if (mask) {
                bool can_skip = true;
                for (int tq = 0; tq < tile_rows; tq++) {
                    const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + tq)*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]);
                    const float   * bias_row = bias      ? (const float   *) ((const char *) bias->data      + (iq3*neq1 + iq1 + tq)*bias->nb[2] + iq2*bias->nb[1]) : nullptr;
                    const int32_t * bins     = bias_idxs ? (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1 + tq)*bias_idxs->nb[1]) : nullptr;
                    for (int tk = 0; tk < kv_tile; tk++) {
                        float m = GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                        if (bias_row) {
                            GGML_ASSERT(bins[ic + tk] >= 0 && bins[ic + tk] < n_bins);
                            m += bias_row[bins[ic + tk]];
                        }
                        mask32[tq * KV_TILE_SZ + tk] = slope * m;
                        if (mask32[tq * KV_TILE_SZ + tk] != -INFINITY) {
                            can_skip = false;
                        }
                    }
                    // Pad remaining mask entries with -inf
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        mask32[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }

                if (can_skip) {
                    continue;
                }
            }

            // Pack K tile transposed: K_f32[dk][kv] so KV_TILE is contiguous (SIMD dim)
            // Zero-pad the last tile so the GEMM always operates on KV_TILE_SZ columns
            if (k_type == GGML_TYPE_F16 && GGML_WUKONG_FA_AVX1_F16C_FMA && (DK % 8) == 0) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                int tk = 0;
                for (; tk + 8 <= kv_tile; tk += 8) {
                    const ggml_fp16_t * rows[8];
                    for (int r = 0; r < 8; ++r) {
                        rows[r] = (const ggml_fp16_t *) ((const char *) k->data + kv_row(ic + tk + r) * nbk1 + ik2 * nbk2 + ik3 * nbk3);
                    }
                    for (int64_t dk = 0; dk < DK; dk += 8) {
                        wukong_f16c_transpose_8x8(rows, (int) dk, &K_f32[dk * KV_TILE_SZ + tk], KV_TILE_SZ);
                    }
                }
                for (; tk < kv_tile; tk++) {
                    const ggml_fp16_t * k_f16 = (const ggml_fp16_t *) ((const char *) k->data + kv_row(ic + tk) * nbk1 + ik2 * nbk2 + ik3 * nbk3);
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                    }
                }
#endif
            } else {
                for (int tk = 0; tk < kv_tile; tk++) {
                    const char * k_data = (const char *)k->data + kv_row(ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;
                    if (k_type == GGML_TYPE_F16) {
                        const ggml_fp16_t * k_f16 = (const ggml_fp16_t *)k_data;
                        for (int64_t dk = 0; dk < DK; dk++) {
                            K_f32[dk * KV_TILE_SZ + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                        }
                    } else if (k_type != GGML_TYPE_F32 && k_to_float != nullptr) {
                        GGML_ASSERT(DK <= KV_TILE_SZ * DV);
                        k_to_float(k_data, V32, DK);
                        for (int64_t dk = 0; dk < DK; dk++) {
                            K_f32[dk * KV_TILE_SZ + tk] = V32[dk];
                        }
                    } else {
                        const float * k_f32_src = (const float *)k_data;
                        for (int64_t dk = 0; dk < DK; dk++) {
                            K_f32[dk * KV_TILE_SZ + tk] = k_f32_src[dk];
                        }
                    }
                }
            }
            memset(KQ, 0, (size_t) tile_rows * KV_TILE_SZ * sizeof(float));
            simd_gemm(KQ, (const float *)Q_q, K_f32, tile_rows, DK, KV_TILE_SZ);
            ggml_vec_scale_f32(tile_rows * KV_TILE_SZ, KQ, scale);

            if (logit_softcap != 0.0f) {
                ggml_vec_tanh_f32(tile_rows * KV_TILE_SZ, KQ, KQ);
                ggml_vec_scale_f32(tile_rows * KV_TILE_SZ, KQ, logit_softcap);
            }

            // Set padded KQ entries to -inf so softmax gives them zero weight
            if (kv_tile < KV_TILE_SZ) {
                for (int tq = 0; tq < tile_rows; tq++) {
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        KQ[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }
            }

            if (mask) {
                ggml_vec_add_f32(tile_rows * KV_TILE_SZ, KQ, KQ, mask32);
            }

            bool skip[Q_TILE_SZ] = {};

            for (int tq = 0; tq < tile_rows; tq++) {
                float * kq_row = KQ + tq * KV_TILE_SZ;

                float tile_max;
                ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);

                if (tile_max == -INFINITY) {
                    skip[tq] = true;
                    continue;
                }

                const float Mold = M[tq];
                const float Mnew = fmaxf(Mold, tile_max);

                if (Mnew > Mold) {
                    const float ms = expf(Mold - Mnew);
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                    S[tq] *= ms;
                }
                M[tq] = Mnew;


                S[tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
            }

            // V accumulation: VKQ32 += softmax(KQ) * V
            // Pack V tile to contiguous F32, zero-padded
            for (int tk = 0; tk < kv_tile; tk++) {
                const char * v_data = (const char *)v->data + kv_row(ic + tk)*nbv1 + iv2*nbv2 + iv3*nbv3;
                if (v_type == GGML_TYPE_F16) {
                    if (GGML_WUKONG_FA_AVX1_F16C_FMA && (DV % 8) == 0) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                        const ggml_fp16_t * v_f16 = (const ggml_fp16_t *) v_data;
                        float * dst_v = V32 + tk * DV;
                        for (int64_t dv = 0; dv < DV; dv += 8) {
                            _mm256_storeu_ps(dst_v + dv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (v_f16 + dv))));
                        }
#endif
                    } else {
                        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *)v_data, V32 + tk * DV, DV);
                    }
                } else if (v_type != GGML_TYPE_F32 && v_to_float != nullptr) {
                    v_to_float(v_data, V32 + tk * DV, DV);
                } else {
                    memcpy(V32 + tk * DV, v_data, DV * sizeof(float));
                }
            }
            for (int tq = 0; tq < tile_rows; tq++) {
                if (skip[tq]) {
                    memset(KQ + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(float));
                }
            }
            simd_gemm(VKQ32, KQ, V32, tile_rows, KV_TILE_SZ, DV);
        }

        // sinks (apply only to valid rows in the tile)
        if (sinks) {
            const float s = ((float *)((char *) sinks->data))[h];

            for (int tq = 0; tq < tile_rows; tq++) {
                float ms = 1.0f;
                float vs = 1.0f;

                if (s > M[tq]) {
                    ms = expf(M[tq] - s);
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                } else {
                    vs = expf(s - M[tq]);
                }

                S[tq] = S[tq] * ms + vs;
            }
        }

        for (int tq = 0; tq < tile_rows; tq++) {
            // V /= S
            const float S_inv = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
            ggml_vec_scale_f32(DV, VKQ32 + tq * DV, S_inv);

            // dst indices
            const int i1 = iq1 + tq;
            const int i2 = iq2;
            const int i3 = iq3;

            // permute(0, 2, 1, 3)
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32 + tq * DV, nb1);
        }

        ir += tile_rows;
    }
}

// GQA-batched tiled prefill: loads, converts, and transposes K/V tiles once per GQA group.
static void ggml_compute_forward_flash_attn_ext_tiled_gqa(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int64_t gqa_tile_idx) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK  = nek0;
    const int64_t DV  = nev0;
    const int64_t N   = neq1;
    const int64_t rk2 = neq2 / nek2;
    const int64_t rk3 = neq3 / nek3;
    const int64_t rv2 = neq2 / nev2;
    const int64_t rv3 = neq3 / nev3;
    GGML_ASSERT(rk2 >= 1 && rk2 <= 16);
    const ggml_type k_type = k->type;
    const ggml_type v_type = v->type;
    const ggml_to_float_t k_to_float = ggml_get_type_traits(k_type)->to_float;
    const ggml_to_float_t v_to_float = ggml_get_type_traits(v_type)->to_float;

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;

    const int64_t n_q_tiles = (N + Q_TILE_SZ - 1) / Q_TILE_SZ;
    const int64_t iq3       = gqa_tile_idx / (nek2 * n_q_tiles);
    const int64_t rem       = gqa_tile_idx % (nek2 * n_q_tiles);
    const int64_t kv_head   = rem / n_q_tiles;
    const int64_t iq1       = (rem % n_q_tiles) * Q_TILE_SZ;
    const int     tile_rows = (int) std::min<int64_t>(Q_TILE_SZ, N - iq1);

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));
    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const int ith = params->ith;
    float * base  = (float *) params->wdata + ith * (Q_TILE_SZ * DK + 2 * Q_TILE_SZ * KV_TILE_SZ + Q_TILE_SZ * DV + KV_TILE_SZ * DV + KV_TILE_SZ * DK + CACHE_LINE_SIZE_F32);
    float * mask32 = base + Q_TILE_SZ * DK + Q_TILE_SZ * KV_TILE_SZ;
    float * V32    = mask32 + Q_TILE_SZ * KV_TILE_SZ + Q_TILE_SZ * DV;
    float * K_f32  = V32 + KV_TILE_SZ * DV;
    memset(K_f32, 0, (size_t) (DK * KV_TILE_SZ) * sizeof(float));
    memset(V32,   0, (size_t) (KV_TILE_SZ * DV) * sizeof(float));

    static thread_local std::vector<float> tls_q;
    static thread_local std::vector<float> tls_vkq;
    static thread_local std::vector<float> tls_kq;
    if (tls_q.size()   < (size_t) (rk2 * Q_TILE_SZ * DK))         tls_q.resize((size_t) (rk2 * Q_TILE_SZ * DK));
    if (tls_vkq.size() < (size_t) (rk2 * Q_TILE_SZ * DV))         tls_vkq.resize((size_t) (rk2 * Q_TILE_SZ * DV));
    if (tls_kq.size()  < (size_t) (rk2 * Q_TILE_SZ * KV_TILE_SZ)) tls_kq.resize((size_t) (rk2 * Q_TILE_SZ * KV_TILE_SZ));

    memset(tls_vkq.data(), 0, (size_t) (rk2 * tile_rows * DV) * sizeof(float));

    float M[16][Q_TILE_SZ];
    float S[16][Q_TILE_SZ];
    float slopes[16];
    for (int64_t g = 0; g < rk2; ++g) {
        const int64_t h = kv_head * rk2 + g;
        slopes[g] = (max_bias > 0.0f)
            ? (h < (int64_t) n_head_log2 ? powf(m0, float(h + 1)) : powf(m1, float(2 * (h - n_head_log2) + 1)))
            : 1.0f;
        for (int tq = 0; tq < tile_rows; ++tq) {
            M[g][tq] = -INFINITY;
            S[g][tq] = 0.0f;
            const float * pq = (const float *) ((const char *) q->data + (iq1 + tq) * nbq1 + h * nbq2 + iq3 * nbq3);
            memcpy(tls_q.data() + (g * tile_rows + tq) * DK, pq, (size_t) DK * sizeof(float));
        }
    }

    const int64_t ik3 = iq3 / rk3;
    const int64_t iv3 = iq3 / rv3;
    const int64_t ik2 = kv_head;
    const int64_t iv2 = (kv_head * rk2) / rv2;
    const bool shared_mask = mask && (mask->ne[2] == 1);

    for (int64_t ic = 0; ic < nek1; ic += KV_TILE_SZ) {
        const int kv_tile = (int) std::min<int64_t>(KV_TILE_SZ, nek1 - ic);

        if (shared_mask) {
            bool can_skip = true;
            for (int tq = 0; tq < tile_rows; ++tq) {
                const ggml_fp16_t * mp_row = (const ggml_fp16_t *) ((const char *) mask->data +
                    (iq1 + tq) * mask->nb[1] + (iq3 % mask->ne[3]) * mask->nb[3]);
                int tk = 0;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                for (; tk + 8 <= kv_tile; tk += 8) {
                    uint64_t m_lo = 0, m_hi = 0;
                    memcpy(&m_lo, mp_row + ic + tk + 0, sizeof(m_lo));
                    memcpy(&m_hi, mp_row + ic + tk + 4, sizeof(m_hi));
                    if (m_lo == 0xFC00FC00FC00FC00ULL && m_hi == 0xFC00FC00FC00FC00ULL) {
                        const __m256 vinf = _mm256_set1_ps(-INFINITY);
                        _mm256_storeu_ps(&mask32[tq * KV_TILE_SZ + tk], vinf);
                    } else {
                        const __m256 vm = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (mp_row + ic + tk)));
                        _mm256_storeu_ps(&mask32[tq * KV_TILE_SZ + tk], vm);
                        can_skip = false;
                    }
                }
#endif
                for (; tk < kv_tile; ++tk) {
                    const float mv = GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                    mask32[tq * KV_TILE_SZ + tk] = mv;
                    if (mv != -INFINITY) can_skip = false;
                }
                for (int tk_pad = kv_tile; tk_pad < KV_TILE_SZ; ++tk_pad) {
                    mask32[tq * KV_TILE_SZ + tk_pad] = -INFINITY;
                }
            }
            if (can_skip) {
                continue;
            }
        }

        // Load & transpose K tile ONCE for the entire GQA group.
        if (k_type == GGML_TYPE_F16 && GGML_WUKONG_FA_AVX1_F16C_FMA && (DK % 8) == 0) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
            int tk = 0;
            for (; tk + 8 <= kv_tile; tk += 8) {
                const ggml_fp16_t * rows[8];
                for (int r = 0; r < 8; ++r) {
                    rows[r] = (const ggml_fp16_t *) ((const char *) k->data + (ic + tk + r) * nbk1 + ik2 * nbk2 + ik3 * nbk3);
                }
                for (int64_t dk = 0; dk < DK; dk += 8) {
                    wukong_f16c_transpose_8x8(rows, (int) dk, &K_f32[dk * KV_TILE_SZ + tk], KV_TILE_SZ);
                }
            }
            for (; tk < kv_tile; ++tk) {
                const ggml_fp16_t * k_f16 = (const ggml_fp16_t *) ((const char *) k->data + (ic + tk) * nbk1 + ik2 * nbk2 + ik3 * nbk3);
                for (int64_t dk = 0; dk < DK; ++dk) {
                    K_f32[dk * KV_TILE_SZ + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                }
            }
#endif
        } else if (k_type == GGML_TYPE_Q8_0 && GGML_WUKONG_FA_AVX1_F16C_FMA && (DK % QK8_0) == 0) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
            const int64_t nbk = DK / QK8_0;
            int tk = 0;
            for (; tk + 8 <= kv_tile; tk += 8) {
                const block_q8_0 * rows[8];
                for (int r = 0; r < 8; ++r) {
                    rows[r] = (const block_q8_0 *) ((const char *) k->data + (ic + tk + r) * nbk1 + ik2 * nbk2 + ik3 * nbk3);
                }
                for (int64_t ib = 0; ib < nbk; ++ib) {
                    for (int sub = 0; sub < 4; ++sub) {
                        __m256 rv[8];
                        for (int r = 0; r < 8; ++r) {
                            const __m256 vd = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(rows[r][ib].d));
                            const __m128i q8 = _mm_loadl_epi64((const __m128i *) (rows[r][ib].qs + sub * 8));
                            const __m256 vf = _mm256_set_m128(
                                _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q8, 4))),
                                _mm_cvtepi32_ps(_mm_cvtepi8_epi32(q8)));
                            rv[r] = _mm256_mul_ps(vf, vd);
                        }
                        wukong_f32_transpose_8x8(rv[0], rv[1], rv[2], rv[3], rv[4], rv[5], rv[6], rv[7],
                            &K_f32[(ib * QK8_0 + sub * 8) * KV_TILE_SZ + tk], KV_TILE_SZ);
                    }
                }
            }
            for (; tk < kv_tile; ++tk) {
                const char * k_data = (const char *) k->data + (ic + tk) * nbk1 + ik2 * nbk2 + ik3 * nbk3;
                k_to_float(k_data, V32, (int) DK);
                for (int64_t dk = 0; dk < DK; ++dk) K_f32[dk * KV_TILE_SZ + tk] = V32[dk];
            }
#endif
        } else if (k_type == GGML_TYPE_Q4_0 && GGML_WUKONG_FA_AVX1_F16C_FMA && (DK % QK4_0) == 0) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
            const int64_t nbk = DK / QK4_0;
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m128i m8  = _mm_set1_epi8(8);
            int tk = 0;
            for (; tk + 8 <= kv_tile; tk += 8) {
                const block_q4_0 * rows[8];
                for (int r = 0; r < 8; ++r) {
                    rows[r] = (const block_q4_0 *) ((const char *) k->data + (ic + tk + r) * nbk1 + ik2 * nbk2 + ik3 * nbk3);
                }
                for (int64_t ib = 0; ib < nbk; ++ib) {
                    __m256 r0[8], r1[8], r2[8], r3[8];
                    for (int r = 0; r < 8; ++r) {
                        const __m256 vd = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(rows[r][ib].d));
                        const __m128i raw = _mm_loadu_si128((const __m128i *) rows[r][ib].qs);
                        const __m128i slo = _mm_sub_epi8(_mm_and_si128(raw, m0f), m8);
                        const __m128i shi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), m8);
                        r0[r] = _mm256_mul_ps(_mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 4))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(slo))), vd);
                        r1[r] = _mm256_mul_ps(_mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 12))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 8)))), vd);
                        r2[r] = _mm256_mul_ps(_mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 4))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(shi))), vd);
                        r3[r] = _mm256_mul_ps(_mm256_set_m128(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 12))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 8)))), vd);
                    }
                    wukong_f32_transpose_8x8(r0[0], r0[1], r0[2], r0[3], r0[4], r0[5], r0[6], r0[7], &K_f32[(ib * QK4_0 +  0) * KV_TILE_SZ + tk], KV_TILE_SZ);
                    wukong_f32_transpose_8x8(r1[0], r1[1], r1[2], r1[3], r1[4], r1[5], r1[6], r1[7], &K_f32[(ib * QK4_0 +  8) * KV_TILE_SZ + tk], KV_TILE_SZ);
                    wukong_f32_transpose_8x8(r2[0], r2[1], r2[2], r2[3], r2[4], r2[5], r2[6], r2[7], &K_f32[(ib * QK4_0 + 16) * KV_TILE_SZ + tk], KV_TILE_SZ);
                    wukong_f32_transpose_8x8(r3[0], r3[1], r3[2], r3[3], r3[4], r3[5], r3[6], r3[7], &K_f32[(ib * QK4_0 + 24) * KV_TILE_SZ + tk], KV_TILE_SZ);
                }
            }
            for (; tk < kv_tile; ++tk) {
                const char * k_data = (const char *) k->data + (ic + tk) * nbk1 + ik2 * nbk2 + ik3 * nbk3;
                k_to_float(k_data, V32, (int) DK);
                for (int64_t dk = 0; dk < DK; ++dk) K_f32[dk * KV_TILE_SZ + tk] = V32[dk];
            }
#endif
        } else {
            for (int tk = 0; tk < kv_tile; ++tk) {
                const char * k_data = (const char *) k->data + (ic + tk) * nbk1 + ik2 * nbk2 + ik3 * nbk3;
                if (k_type == GGML_TYPE_F16) {
                    const ggml_fp16_t * k_f16 = (const ggml_fp16_t *) k_data;
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        K_f32[dk * KV_TILE_SZ + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                    }
                } else if (k_type != GGML_TYPE_F32 && k_to_float != nullptr) {
                    GGML_ASSERT(DK <= KV_TILE_SZ * DV);
                    k_to_float(k_data, V32, (int) DK);
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        K_f32[dk * KV_TILE_SZ + tk] = V32[dk];
                    }
                } else {
                    const float * k_f32_src = (const float *) k_data;
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        K_f32[dk * KV_TILE_SZ + tk] = k_f32_src[dk];
                    }
                }
            }
        }

        bool any_active_v = false;
        bool skip[16][Q_TILE_SZ] = {};
        for (int64_t g = 0; g < rk2; ++g) {
            const int64_t h = kv_head * rk2 + g;
            float * KQg = tls_kq.data() + g * tile_rows * KV_TILE_SZ;
            memset(KQg, 0, (size_t) (tile_rows * KV_TILE_SZ) * sizeof(float));
            simd_gemm(KQg, tls_q.data() + g * tile_rows * DK, K_f32, tile_rows, (int) DK, KV_TILE_SZ);
            ggml_vec_scale_f32(tile_rows * KV_TILE_SZ, KQg, scale);
            if (logit_softcap != 0.0f) {
                ggml_vec_tanh_f32(tile_rows * KV_TILE_SZ, KQg, KQg);
                ggml_vec_scale_f32(tile_rows * KV_TILE_SZ, KQg, logit_softcap);
            }
            if (kv_tile < KV_TILE_SZ) {
                for (int tq = 0; tq < tile_rows; ++tq) {
                    for (int tk = kv_tile; tk < KV_TILE_SZ; ++tk) {
                        KQg[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }
            }
            if (mask) {
                if (shared_mask) {
                    if (slopes[g] == 1.0f) {
                        ggml_vec_add_f32(tile_rows * KV_TILE_SZ, KQg, KQg, mask32);
                    } else {
                        for (int idx = 0; idx < tile_rows * KV_TILE_SZ; ++idx) {
                            KQg[idx] += slopes[g] * mask32[idx];
                        }
                    }
                } else {
                    for (int tq = 0; tq < tile_rows; ++tq) {
                        const ggml_fp16_t * mp_row = (const ggml_fp16_t *) ((const char *) mask->data +
                            (iq1 + tq) * mask->nb[1] + (h % mask->ne[2]) * mask->nb[2] + (iq3 % mask->ne[3]) * mask->nb[3]);
                        for (int tk = 0; tk < kv_tile; ++tk) {
                            KQg[tq * KV_TILE_SZ + tk] += slopes[g] * GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                        }
                    }
                }
            }

            for (int tq = 0; tq < tile_rows; ++tq) {
                float * kq_row = KQg + tq * KV_TILE_SZ;
                float tile_max;
                ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);
                if (tile_max == -INFINITY) {
                    skip[g][tq] = true;
                    continue;
                }
                any_active_v = true;
                const float Mold = M[g][tq];
                const float Mnew = fmaxf(Mold, tile_max);
                if (Mnew > Mold) {
                    const float ms = expf(Mold - Mnew);
                    ggml_vec_scale_f32((int) DV, tls_vkq.data() + (g * tile_rows + tq) * DV, ms);
                    S[g][tq] *= ms;
                }
                M[g][tq] = Mnew;
                S[g][tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
            }
        }

        if (!any_active_v) {
            continue;
        }

        // Load & convert V tile ONCE for the entire GQA group.
        for (int tk = 0; tk < kv_tile; ++tk) {
            const char * v_data = (const char *) v->data + (ic + tk) * nbv1 + iv2 * nbv2 + iv3 * nbv3;
            if (v_type == GGML_TYPE_F16) {
                if (GGML_WUKONG_FA_AVX1_F16C_FMA && (DV % 8) == 0) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const ggml_fp16_t * v_f16 = (const ggml_fp16_t *) v_data;
                    float * dst_v = V32 + tk * DV;
                    for (int64_t dv = 0; dv < DV; dv += 8) {
                        _mm256_storeu_ps(dst_v + dv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (v_f16 + dv))));
                    }
#endif
                } else {
                    ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) v_data, V32 + tk * DV, (int) DV);
                }
            } else if (v_type == GGML_TYPE_Q8_0 && GGML_WUKONG_FA_AVX1_F16C_FMA && (DV % QK8_0) == 0) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                const block_q8_0 * vb = (const block_q8_0 *) v_data;
                float * dst_v = V32 + tk * DV;
                const int64_t nbv = DV / QK8_0;
                for (int64_t ib = 0; ib < nbv; ++ib) {
                    const __m128 vd = _mm_set1_ps(GGML_CPU_FP16_TO_FP32(vb[ib].d));
                    for (int sub = 0; sub < 4; ++sub) {
                        const __m128i q8 = _mm_loadl_epi64((const __m128i *) (vb[ib].qs + sub * 8));
                        _mm_storeu_ps(dst_v + ib * QK8_0 + sub * 8 + 0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q8)), vd));
                        _mm_storeu_ps(dst_v + ib * QK8_0 + sub * 8 + 4, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q8, 4))), vd));
                    }
                }
#endif
            } else if (v_type == GGML_TYPE_Q4_0 && GGML_WUKONG_FA_AVX1_F16C_FMA && (DV % QK4_0) == 0) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                const block_q4_0 * vb = (const block_q4_0 *) v_data;
                float * dst_v = V32 + tk * DV;
                const int64_t nbv = DV / QK4_0;
                const __m128i m0f = _mm_set1_epi8(0x0F);
                const __m128i m8  = _mm_set1_epi8(8);
                for (int64_t ib = 0; ib < nbv; ++ib) {
                    const __m128 vd = _mm_set1_ps(GGML_CPU_FP16_TO_FP32(vb[ib].d));
                    const __m128i raw = _mm_loadu_si128((const __m128i *) vb[ib].qs);
                    const __m128i slo = _mm_sub_epi8(_mm_and_si128(raw, m0f), m8);
                    const __m128i shi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), m0f), m8);
                    _mm_storeu_ps(dst_v + ib * QK4_0 +  0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(slo)), vd));
                    _mm_storeu_ps(dst_v + ib * QK4_0 +  4, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 4))), vd));
                    _mm_storeu_ps(dst_v + ib * QK4_0 +  8, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 8))), vd));
                    _mm_storeu_ps(dst_v + ib * QK4_0 + 12, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(slo, 12))), vd));
                    _mm_storeu_ps(dst_v + ib * QK4_0 + 16, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(shi)), vd));
                    _mm_storeu_ps(dst_v + ib * QK4_0 + 20, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 4))), vd));
                    _mm_storeu_ps(dst_v + ib * QK4_0 + 24, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 8))), vd));
                    _mm_storeu_ps(dst_v + ib * QK4_0 + 28, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(shi, 12))), vd));
                }
#endif
            } else if (v_type != GGML_TYPE_F32 && v_to_float != nullptr) {
                v_to_float(v_data, V32 + tk * DV, (int) DV);
            } else {
                memcpy(V32 + tk * DV, v_data, (size_t) DV * sizeof(float));
            }
        }

        for (int64_t g = 0; g < rk2; ++g) {
            float * KQg = tls_kq.data() + g * tile_rows * KV_TILE_SZ;
            for (int tq = 0; tq < tile_rows; ++tq) {
                if (skip[g][tq]) {
                    memset(KQg + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(float));
                }
            }
            simd_gemm(tls_vkq.data() + g * tile_rows * DV, KQg, V32, tile_rows, KV_TILE_SZ, (int) DV);
        }
    }

    for (int64_t g = 0; g < rk2; ++g) {
        const int64_t h = kv_head * rk2 + g;
        if (sinks) {
            const float s = ((const float *) sinks->data)[h];
            for (int tq = 0; tq < tile_rows; ++tq) {
                float ms = 1.0f, vs = 1.0f;
                if (s > M[g][tq]) {
                    ms = expf(M[g][tq] - s);
                    ggml_vec_scale_f32((int) DV, tls_vkq.data() + (g * tile_rows + tq) * DV, ms);
                } else {
                    vs = expf(s - M[g][tq]);
                }
                S[g][tq] = S[g][tq] * ms + vs;
            }
        }
        for (int tq = 0; tq < tile_rows; ++tq) {
            const float S_inv = S[g][tq] == 0.0f ? 0.0f : 1.0f / S[g][tq];
            float * vkq = tls_vkq.data() + (g * tile_rows + tq) * DV;
            ggml_vec_scale_f32((int) DV, vkq, S_inv);
            memcpy((char *) dst->data + (iq3 * ne2 * ne1 + h + (iq1 + tq) * ne1) * nb1, vkq, nb1);
        }
    }
}

// Reduction function: combines partial results across KV chunks
// Partials layout in wdata: [n_q_heads][n_chunks][2 + DV]
static void ggml_flash_attn_ext_reduce_partials(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const int64_t n_chunks,
        const int64_t chunk_size) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    const int64_t DK        = k->ne[0];
    const int64_t DV        = v->ne[0];
    const int64_t nek1      = k->ne[1];
    const int64_t n_q_heads = q->ne[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t wdata_per_thread = DK + 2*DV + CACHE_LINE_SIZE_F32;
    float *       thread_wdata     = (float *) params->wdata + ith * wdata_per_thread;

    const int64_t partials_offset  = nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);
    const int64_t partial_size     = 2 + DV;
    const float * partials_base    = (const float *) params->wdata + partials_offset;
    GGML_UNUSED(chunk_size);
    GGML_UNUSED(nek1);

    // Output layout
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const size_t  nb1 = dst->nb[1];

    // Each thread reduces a subset of query heads
    for (int64_t q_head = ith; q_head < n_q_heads; q_head += nth) {
        float   M_final   = -INFINITY;
        float   S_final   = 0.0f;
        float * VKQ_final = thread_wdata;
        memset(VKQ_final, 0, DV * sizeof(float));

        // Combine partials from all chunks
        for (int64_t chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
            const float * partial   = partials_base + (q_head * n_chunks + chunk_idx) * partial_size;
            const float   M_chunk   = partial[0];
            const float   S_chunk   = partial[1];
            const float * VKQ_chunk = partial + 2;

            if (S_chunk == 0.0f) continue;

            const float M_new     = fmaxf(M_final, M_chunk);
            const float scale_old = expf(M_final - M_new);
            const float scale_new = expf(M_chunk - M_new);

            for (int64_t d = 0; d < DV; ++d) {
                VKQ_final[d] = VKQ_final[d] * scale_old + VKQ_chunk[d] * scale_new;
            }
            S_final = S_final * scale_old + S_chunk * scale_new;
            M_final = M_new;
        }

        // Normalize and write to output
        if (S_final != 0.0f) {
            const float S_inv = 1.0f / S_final;
            ggml_vec_scale_f32(DV, VKQ_final, S_inv);
        }
        // iq1=0, iq3=0 for decode
        memcpy((char *) dst->data + (0*ne2*ne1 + q_head + 0*ne1)*nb1, VKQ_final, nb1);
    }
}

static void ggml_compute_forward_flash_attn_ext_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;


    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    GGML_ASSERT(q->type == GGML_TYPE_F32);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int ith = params->ith;
    const int nth = params->nth;

    // When use_ref is set, force the vec-only reference implementation (no tiling, no KV-chunking)
    const bool use_ref = params->use_ref;

    if (!use_ref && wukong_louver_env_enabled() && wukong_louver_ops_try_attend_f16(params, dst)) {
        return;
    }

    // with kv_rows the loops run over the mask columns, the split KV path does not support it
    const ggml_tensor * kv_rows = dst->src[5] && dst->src[5]->type == GGML_TYPE_I32 ? dst->src[5] : nullptr;
    const bool has_indexed_bias = dst->src[6] != nullptr;
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;

    auto is_fa_kv_supported = [](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0;
    };
    const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16) && (k->type == v->type);
    const bool kv_is_supported_pair = is_fa_kv_supported(k->type) && is_fa_kv_supported(v->type);
    const int64_t rk2 = neq2 / nek2;
    const char * gqa_env = getenv("BEEHIVE_FA_GQA");
    const bool use_fa_gqa = !(gqa_env && gqa_env[0] == '0') &&
                            !use_ref && !kv_rows && !has_indexed_bias &&
                            (neq1 == 1 && neq3 == 1) && (nek3 == 1 && nev3 == 1) &&
                            (rk2 > 1 && rk2 <= 16) && (neq2 / nev2 == rk2) &&
                            kv_is_supported_pair && q->type == GGML_TYPE_F32;

    const bool use_split_kv_path = !use_ref && !kv_rows && !has_indexed_bias && (neq1 == 1 && neq3 == 1) &&
        (use_fa_gqa ? kv_is_supported_pair : kv_is_f32_or_f16) &&
        q->type == GGML_TYPE_F32 && nek1 >= 512;

    if (use_split_kv_path) {
        const int64_t chunk_size = (nek1 + nth - 1) / nth;

        // Partials buffer layout: [q_head][kv_chunk][M, S, VKQ]
        const int64_t partial_size  = 2 + DV;
        float *       partials_base = (float *) params->wdata + nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);

        const int64_t partial_stride = nth * partial_size;
        float *       chunk_partials = partials_base + ith * partial_size;

        const struct ggml_tensor * base_k = k;
        while (base_k->view_src) base_k = base_k->view_src;
        const int64_t stripe_rows = ggml_topology_kv_stripe_rows();
        int node_slot = 0, local_ith = 0, local_nth = 1, n_numa = 1;
        const bool use_numa_stripes = use_fa_gqa && stripe_rows > 0 &&
            base_k->ne[2] == 1 && base_k->ne[1] >= stripe_rows * 2 &&
            ggml_threadpool_numa_info(params->threadpool, ith, &node_slot, &n_numa) &&
            ggml_threadpool_numa_local_rank(params->threadpool, ith, &node_slot, &local_ith, &local_nth);

        const char * sm_env = getenv("BEEHIVE_FA_SEQ_MAJOR");
        const bool use_seq_major = use_fa_gqa && (neq2 <= 32) &&
            (sm_env && sm_env[0] == '1');

        if (use_numa_stripes) {
            const int64_t stripe_phase  = (int64_t) node_slot + (int64_t) local_ith * n_numa;
            const int64_t stripe_stride = (int64_t) n_numa * local_nth;
            if (stripe_phase * stripe_rows < nek1) {
                if (use_seq_major) {
                    ggml_compute_forward_flash_attn_ext_seq_major_chunk(
                        params, dst, 0, nek1,
                        stripe_rows, stripe_phase, stripe_stride, chunk_partials, partial_stride);
                } else {
                    ggml_compute_forward_flash_attn_ext_f16_gqa_chunk(
                        params, dst, 0, nek2, 0, nek1,
                        stripe_rows, stripe_phase, stripe_stride, chunk_partials, partial_stride);
                }
            } else {
                for (int64_t q_head = 0; q_head < neq2; q_head++) {
                    float * q_partials = chunk_partials + q_head * partial_stride;
                    q_partials[0] = -INFINITY;
                    q_partials[1] = 0.0f;
                }
            }
        } else {
            const int64_t ic_start = ith * chunk_size;
            const int64_t ic_end   = std::min(ic_start + chunk_size, nek1);

            if (ic_start < nek1) {
                if (use_seq_major) {
                    ggml_compute_forward_flash_attn_ext_seq_major_chunk(
                        params, dst, ic_start, ic_end,
                        0, 0, 1, chunk_partials, partial_stride);
                } else if (use_fa_gqa) {
                    ggml_compute_forward_flash_attn_ext_f16_gqa_chunk(
                        params, dst, 0, nek2, ic_start, ic_end,
                        0, 0, 1, chunk_partials, partial_stride);
                } else {
                    for (int64_t q_head = 0; q_head < neq2; q_head++) {
                        ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                            params, dst, q_head, q_head + 1, ic_start, ic_end,
                            chunk_partials, partial_stride);
                    }
                }
            } else {
                for (int64_t q_head = 0; q_head < neq2; q_head++) {
                    float * q_partials = chunk_partials + q_head * partial_stride;
                    q_partials[0] = -INFINITY;  // M
                    q_partials[1] = 0.0f;       // S
                }
            }
        }

        ggml_barrier(params->threadpool);
        ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size);
    } else {

        // total rows in q
        const int64_t nr = neq1*neq2*neq3;

        static constexpr int64_t Q_TILE_SZ  = ggml_fa_tile_config::Q;
        const char * min_q_env = getenv("BEEHIVE_FA_TILED_MIN_Q");
        const int64_t tiled_min_q = (min_q_env && min_q_env[0]) ? std::max<int64_t>(1, atoi(min_q_env)) : 16;
        bool use_tiled = !use_ref &&
                               (q->type == GGML_TYPE_F32 &&
                                ((k->type == v->type && (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0)) ||
                                 (kv_is_supported_pair && rk2 > 1 && rk2 <= 16)) &&
                                neq1 >= tiled_min_q);
#if defined(GGML_SIMD) && !defined(__x86_64__) && !defined(_M_X64)
#if defined(__ARM_FEATURE_SVE)
        const int64_t f32_epr = svcntw();
#else
        const int64_t f32_epr = GGML_F32_EPR;
#endif
        use_tiled &= (DV % f32_epr == 0);
#endif

        const char * tgqa_env = getenv("BEEHIVE_FA_TILED_GQA");
        const bool use_tiled_gqa = use_tiled && !kv_rows && !has_indexed_bias && !(tgqa_env && tgqa_env[0] == '0') &&
                                   (rk2 > 1 && rk2 <= 16) && (neq2 / nev2 == rk2) &&
                                   (neq3 == nek3 && nek3 == nev3);

        if (!use_ref && !use_tiled && nr >= nth && (nr % nth == 0) &&
            ((ggml_threadpool_cur_node_plan(params->threadpool, ith) & GGML_NODE_PLAN_NUMA_TP_OP) != 0)) {
            if (use_fa_gqa && (nek2 % nth == 0)) {
                const int64_t dkv = nek2 / nth;
                ggml_compute_forward_flash_attn_ext_f16_gqa_chunk(
                    params, dst, dkv * ith, dkv * (ith + 1), 0, nek1, 0, 0, 1, nullptr, 0);
            } else {
                const int64_t dr  = nr / nth;
                const int64_t ir0 = dr * ith;
                const int64_t ir1 = ir0 + dr;
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(params, dst, ir0, ir1, 0, n_kv_cols, nullptr, 0);
            }
            return;
        }

        if (use_tiled_gqa) {
            const int64_t n_q_tiles = (neq1 + Q_TILE_SZ - 1) / Q_TILE_SZ;
            const int64_t n_gqa_tasks = neq3 * nek2 * n_q_tiles;
            if (ith == 0) {
                ggml_threadpool_chunk_set(params->threadpool, nth);
            }
            ggml_barrier(params->threadpool);
            int64_t cur = ith;
            while (cur < n_gqa_tasks) {
                ggml_compute_forward_flash_attn_ext_tiled_gqa(params, dst, cur);
                cur = ggml_threadpool_chunk_add(params->threadpool, 1);
            }
            return;
        }

        // Non-tiled GQA decode path when !use_split_kv_path (e.g. nek1 < 512 without NUMA_TP_OP)
        if (use_fa_gqa && !use_tiled) {
            if (ith == 0) {
                ggml_threadpool_chunk_set(params->threadpool, nth);
            }
            ggml_barrier(params->threadpool);
            int64_t cur = ith;
            while (cur < nek2) {
                ggml_compute_forward_flash_attn_ext_f16_gqa_chunk(
                    params, dst, cur, cur + 1, 0, nek1, 0, 0, 1, nullptr, 0);
                cur = ggml_threadpool_chunk_add(params->threadpool, 1);
            }
            return;
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        // 4x chunks per thread
        int nth_scaled = nth * 4;
        int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
        int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

        if (nth == 1 || nchunk < nth || disable_chunking) {
            nchunk = nth;
        }

        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }

        ggml_barrier(params->threadpool);

        const int64_t dr = (nr + nchunk - 1) / nchunk;

        int current_chunk = ith;

        while (current_chunk < nchunk) {
            const int64_t ir0 = dr * current_chunk;
            const int64_t ir1 = MIN(ir0 + dr, nr);

            if (use_tiled) {
                ggml_compute_forward_flash_attn_ext_tiled(params, dst, ir0, ir1);
            } else {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(params, dst, ir0, ir1, 0, n_kv_cols, nullptr, 0);
            }

            current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
    }
}

static void ggml_compute_forward_flash_attn_ext_tail_ref(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * q  = dst->src[0];
    const ggml_tensor * k  = dst->src[1];
    const ggml_tensor * v  = dst->src[2];
    const ggml_tensor * mb = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * kt = dst->src[5];
    const ggml_tensor * vt = dst->src[6];
    const ggml_tensor * mt = dst->src[7];
    const ggml_tensor * qo = dst->src[8];
    const ggml_tensor * rd = dst->src[9];
    const ggml_tensor * kv_rows_tail = dst->src[10] && dst->src[10]->type == GGML_TYPE_I32 ? dst->src[10] : nullptr;
    const ggml_tensor * kt_current = kv_rows_tail ? nullptr : dst->src[10];
    const ggml_tensor * vt_current = kv_rows_tail ? nullptr : dst->src[11];

    GGML_ASSERT(q && k && v && kt && vt && mt && qo && rd);
    GGML_ASSERT((kt_current == nullptr) == (vt_current == nullptr));
    GGML_ASSERT(kv_rows_tail == nullptr || dst->src[11] == nullptr);
    if (kv_rows_tail != nullptr) {
        GGML_ASSERT(k->ne[3] == 1 && v->ne[3] == 1 && kv_rows_tail->ne[1] == q->ne[3]);
    }
    GGML_ASSERT(q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(kt->ne[0] == q->ne[0] && vt->ne[0] == v->ne[0]);
    GGML_ASSERT(kt->ne[1] == vt->ne[1] && kt->ne[2] == k->ne[2] && vt->ne[2] == v->ne[2]);
    GGML_ASSERT(kt->ne[3] == 1 && vt->ne[3] == 1);
    if (kt_current != nullptr) {
        GGML_ASSERT(kt_current->ne[0] == q->ne[0] && vt_current->ne[0] == v->ne[0]);
        GGML_ASSERT(kt_current->ne[1] == vt_current->ne[1] &&
                    kt_current->ne[2] == k->ne[2] && vt_current->ne[2] == v->ne[2]);
        GGML_ASSERT(kt_current->ne[3] == 1 && vt_current->ne[3] == 1);
    }
    GGML_ASSERT(qo->type == GGML_TYPE_I32 && rd->type == GGML_TYPE_I32 && rd->ne[0] >= 4);
    GGML_ASSERT(qo->ne[1] == rd->ne[1]);
    const int32_t configured_history_slots = ggml_get_op_params_i32(
            dst, GGML_FLASH_ATTN_EXT_OP_PARAM_TAIL_HISTORY_SLOTS);
    const int64_t history_slots = configured_history_slots > 0 ?
            configured_history_slots : kt->ne[1];
    GGML_ASSERT(history_slots > 0 && history_slots <= kt->ne[1]);

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const int64_t dk = q->ne[0];
    const int64_t dv = dst->ne[0];
    const int64_t nq = q->ne[1];
    const int64_t nh = q->ne[2];
    const int64_t ns = q->ne[3];
    const int64_t nh_kv = k->ne[2];
    const int64_t gqa = nh/nh_kv;
    const uint32_t nh_log2 = 1u << uint32_t(floor(log2(double(nh))));
    const float m0 = powf(2.0f, -max_bias/nh_log2);
    const float m1 = powf(2.0f, -(max_bias/2.0f)/nh_log2);

    const ggml_to_float_t k_to_float = ggml_get_type_traits(k->type)->to_float;
    const ggml_to_float_t v_to_float = ggml_get_type_traits(v->type)->to_float;
    const ggml_to_float_t kt_to_float = ggml_get_type_traits(kt->type)->to_float;
    const ggml_to_float_t vt_to_float = ggml_get_type_traits(vt->type)->to_float;
    const ggml_to_float_t kt_current_to_float = kt_current ?
        ggml_get_type_traits(kt_current->type)->to_float : nullptr;
    const ggml_to_float_t vt_current_to_float = vt_current ?
        ggml_get_type_traits(vt_current->type)->to_float : nullptr;
    GGML_ASSERT((k->type == GGML_TYPE_F32 || k_to_float) && (v->type == GGML_TYPE_F32 || v_to_float));
    GGML_ASSERT((kt->type == GGML_TYPE_F32 || kt_to_float) && (vt->type == GGML_TYPE_F32 || vt_to_float));
    GGML_ASSERT(kt_current == nullptr ||
        ((kt_current->type == GGML_TYPE_F32 || kt_current_to_float) &&
         (vt_current->type == GGML_TYPE_F32 || vt_current_to_float)));

    auto convert = [](const ggml_tensor * t, const char * row, float * out, int64_t n, ggml_to_float_t fn) {
        if (t->type == GGML_TYPE_F32) {
            memcpy(out, row, n*sizeof(float));
        } else {
            fn(row, out, n);
        }
    };

    const int64_t nr = nq*nh*ns;
    for (int64_t ir = params->ith; ir < nr; ir += params->nth) {
        const int64_t is = ir/(nq*nh);
        const int64_t rem = ir - is*nq*nh;
        const int64_t iq = rem/nh;
        const int64_t ih = rem - iq*nh;
        const int64_t ikh = ih/gqa;
        const int64_t its = is*nq + iq;
        const float slope = max_bias > 0.0f ?
            (ih < nh_log2 ? powf(m0, ih + 1) : powf(m1, 2*(ih - nh_log2) + 1)) : 1.0f;

        const float * qrow = (const float *) ((const char *) q->data + iq*q->nb[1] + ih*q->nb[2] + is*q->nb[3]);
        std::vector<float> krow(dk), vrow(dv), acc(dv, 0.0f);
        float max_score = -INFINITY;
        float rowsum = 0.0f;

        auto consume = [&](const char * kdata, const char * vdata, float mask_value,
                           const ggml_tensor * ks, const ggml_tensor * vs,
                           ggml_to_float_t kconv, ggml_to_float_t vconv) {
            if (mask_value == -INFINITY) {
                return;
            }
            convert(ks, kdata, krow.data(), dk, kconv);
            convert(vs, vdata, vrow.data(), dv, vconv);
            double dot = 0.0;
            for (int64_t d = 0; d < dk; ++d) {
                dot += double(qrow[d])*krow[d];
            }
            float score = float(dot)*scale;
            if (logit_softcap != 0.0f) {
                score = logit_softcap*tanhf(score/logit_softcap);
            }
            score += slope*mask_value;
            const float next_max = std::max(max_score, score);
            const float old_scale = max_score == -INFINITY ? 0.0f : expf(max_score - next_max);
            const float weight = expf(score - next_max);
            for (int64_t d = 0; d < dv; ++d) {
                acc[d] = acc[d]*old_scale + vrow[d]*weight;
            }
            rowsum = rowsum*old_scale + weight;
            max_score = next_max;
        };

        int64_t active = -1;
        for (int64_t packed = 0; packed < ggml_nelements(qo); ++packed) {
            if (((const int32_t *) qo->data)[packed] == its) {
                active = packed/qo->ne[0];
                break;
            }
        }
        GGML_ASSERT(active >= 0 && active < rd->ne[1]);

        const int64_t ik3 = is/(q->ne[3]/k->ne[3]);
        const int32_t * desc = (const int32_t *) rd->data + rd->ne[0]*active;
        const bool body_packed = !kv_rows_tail && rd->ne[0] > 6 + mt->ne[0];
        const int64_t n_body = kv_rows_tail ? kv_rows_tail->ne[0] : (body_packed ? desc[5] : k->ne[1]);
        const int32_t * rows_slice = kv_rows_tail ?
            (const int32_t *) ((const char *) kv_rows_tail->data + is * kv_rows_tail->nb[1]) : nullptr;
        for (int64_t packed_body = 0; packed_body < n_body; ++packed_body) {
            if (rows_slice != nullptr) {
                const int32_t token = rows_slice[packed_body];
                if (token < 0) {
                    continue;
                }
                const float mask_value = mb ? ggml_fp16_to_fp32(*(const ggml_fp16_t *)
                    ((const char *) mb->data + packed_body*mb->nb[0] + iq*mb->nb[1] +
                     (ih%mb->ne[2])*mb->nb[2] + (is%mb->ne[3])*mb->nb[3])) : 0.0f;
                consume((const char *) k->data + token*k->nb[1] + ikh*k->nb[2],
                        (const char *) v->data + token*v->nb[1] + ikh*v->nb[2],
                        mask_value, k, v, k_to_float, v_to_float);
                continue;
            }
            const int64_t flat = body_packed ? desc[6 + mt->ne[0] + packed_body] : ik3*k->ne[1] + packed_body;
            const int64_t body_stream = flat/k->ne[1];
            const int64_t token = flat - body_stream*k->ne[1];
            const float mask_value = mb ? ggml_fp16_to_fp32(*(const ggml_fp16_t *)
                ((const char *) mb->data + token*mb->nb[0] + iq*mb->nb[1] +
                 (ih%mb->ne[2])*mb->nb[2] + (body_stream%mb->ne[3])*mb->nb[3])) : 0.0f;
            consume((const char *) k->data + token*k->nb[1] + ikh*k->nb[2] + body_stream*k->nb[3],
                    (const char *) v->data + token*v->nb[1] + ikh*v->nb[2] + body_stream*v->nb[3],
                    mask_value, k, v, k_to_float, v_to_float);
        }

        const int64_t n_tail = desc[4];
        for (int64_t token = 0; token < n_tail; ++token) {
            const float mask_value = ggml_fp16_to_fp32(*(const ggml_fp16_t *)
                ((const char *) mt->data + token*mt->nb[0] + iq*mt->nb[1] + is*mt->nb[3]));
            const int64_t slot = desc[6 + token];
            const bool from_current = kt_current != nullptr && slot >= history_slots;
            const ggml_tensor * ks = from_current ? kt_current : kt;
            const ggml_tensor * vs = from_current ? vt_current : vt;
            const int64_t row = from_current ? slot - history_slots : slot;
            GGML_ASSERT(row >= 0 && row < ks->ne[1] && row < vs->ne[1]);
            consume((const char *) ks->data + row*ks->nb[1] + ikh*ks->nb[2],
                    (const char *) vs->data + row*vs->nb[1] + ikh*vs->nb[2],
                    mask_value, ks, vs,
                    from_current ? kt_current_to_float : kt_to_float,
                    from_current ? vt_current_to_float : vt_to_float);
        }

        if (sinks) {
            const float score = ((const float *) sinks->data)[ih];
            const float next_max = std::max(max_score, score);
            const float old_scale = max_score == -INFINITY ? 0.0f : expf(max_score - next_max);
            rowsum = rowsum*old_scale + expf(score - next_max);
            for (int64_t d = 0; d < dv; ++d) {
                acc[d] *= old_scale;
            }
            max_score = next_max;
        }

        float * out = (float *) ((char *) dst->data + ih*dst->nb[1] + iq*dst->nb[2] + is*dst->nb[3]);
        const float inv = rowsum > 0.0f ? 1.0f/rowsum : 0.0f;
        for (int64_t d = 0; d < dv; ++d) {
            out[d] = acc[d]*inv;
        }
    }
}

void ggml_compute_forward_flash_attn_ext(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_ASSERT(ggml_validate_flash_attn_ext_indexed_bias(dst));
    if (ggml_compute_forward_flash_attn_ext_kvarn(params, dst)) {
        return;
    }
    if (dst->src[5] != nullptr && dst->src[5]->type != GGML_TYPE_I32) {
        ggml_compute_forward_flash_attn_ext_tail_ref(params, dst);
        return;
    }
    switch (ggml_prec_get_acc(dst)) {
        case GGML_PREC_UNDEFINED:
        case GGML_PREC_F32:
            {
                // uses F32 accumulators
                ggml_compute_forward_flash_attn_ext_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_flash_attn_back

static void ggml_compute_forward_flash_attn_back_f32(
        const ggml_compute_params * params,
        const bool masked,
              ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * d = dst->src[3];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ned, d,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbd, d,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t D = neq0;
    const int64_t N = neq1;
    const int64_t P = nek1 - N;
    const int64_t M = P + N;

    const int Mup  = ggml_up(M, GGML_SOFT_MAX_UNROLL);
    const int mxDM = MAX(D, Mup);

    // GGML_ASSERT(ne0 == D);
    // GGML_ASSERT(ne1 == N);
    GGML_ASSERT(P >= 0);

    GGML_ASSERT(nbq0 == sizeof(float));
    GGML_ASSERT(nbk0 == sizeof(float));
    GGML_ASSERT(nbv0 == sizeof(float));

    GGML_ASSERT(neq0 == D);
    GGML_ASSERT(nek0 == D);
    GGML_ASSERT(nev1 == D);
    GGML_ASSERT(ned0 == D);

    GGML_ASSERT(neq1 == N);
    GGML_ASSERT(nek1 == N + P);
    GGML_ASSERT(nev1 == D);
    GGML_ASSERT(ned1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    if (ith == 0) {
        memset(dst->data, 0, nb0*ne0*ne1*ne2*ne3);
    }
    ggml_barrier(params->threadpool);

    const int64_t elem_q = ggml_nelements(q);
    const int64_t elem_k = ggml_nelements(k);

    ggml_type result_type = dst->type;
    GGML_ASSERT(ggml_blck_size(result_type) == 1);
    const size_t tsize = ggml_type_size(result_type);

    const size_t offs_q = 0;
    const size_t offs_k = offs_q + GGML_PAD(elem_q * tsize, GGML_MEM_ALIGN);
    const size_t offs_v = offs_k + GGML_PAD(elem_k * tsize, GGML_MEM_ALIGN);

    void * grad_q = (char *) dst->data;
    void * grad_k = (char *) dst->data + offs_k;
    void * grad_v = (char *) dst->data + offs_v;

    const size_t nbgq1 = nb0*neq0;
    const size_t nbgq2 = nb0*neq0*neq1;
    const size_t nbgq3 = nb0*neq0*neq1*neq2;

    const size_t nbgk1 = nb0*nek0;
    const size_t nbgk2 = nb0*nek0*nek1;
    const size_t nbgk3 = nb0*nek0*nek1*neq2;

    const size_t nbgv1 = nb0*nev0;
    const size_t nbgv2 = nb0*nev0*nev1;
    const size_t nbgv3 = nb0*nev0*nev1*neq2;

    // parallelize by k rows using ggml_vec_dot_f32

    // total rows in k
    const int nr = nek2*nek3;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const float scale = 1.0f/sqrtf(D);

    //printf("P=%d N=%d D=%d ir0=%d ir1=%d scale = %f\n", P, N, D, ir0, ir1, scale);

    // how often k2 (and v2) is repeated in q2
    int nrep = neq2/nek2;

    for (int ir = ir0; ir < ir1; ++ir) {
        // q indices
        const int ik3 = ir/(nek2);
        const int ik2 = ir - ik3*nek2;

        const int iq3 = ik3;
        const int id3 = ik3;
        const int iv3 = ik3;
        const int iv2 = ik2;

        for (int irep = 0; irep < nrep; ++irep) {
            const int iq2 = ik2 + irep*nek2;
            const int id2 = iq2;

            // (ik2 + irep*nek2) % nek2 == ik2
            for (int iq1 = 0; iq1 < neq1; ++iq1) {
                const int id1 = iq1;

                // not sure about CACHE_LINE_SIZE_F32..
                // - maybe it must not be multiplied by 2 and excluded from .. in SM 1*(..) offset?
                float * S  = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 0*(mxDM+CACHE_LINE_SIZE_F32);
                float * SM = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 1*(mxDM+CACHE_LINE_SIZE_F32);

                for (int i = M; i < Mup; ++i) {
                    S[i] = -INFINITY;
                }

                const int64_t masked_begin = masked ? (P + iq1 + 1) : M;
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    // k indices
                    const int ik1 = ic;

                    // S indices
                    const int i1 = ik1;

                    ggml_vec_dot_f32(neq0,
                            S + i1, 0,
                            (float *) ((char *) k->data + (ik1*nbk1 + ik2*nbk2 + ik3*nbk3)), 0,
                            (float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + iq3*nbq3)), 0, 1);
                }

                // scale
                ggml_vec_scale_f32(masked_begin, S, scale);

                for (int64_t i = masked_begin; i < M; i++) {
                    S[i] = -INFINITY;
                }

                // softmax
                // exclude known -INF S[..] values from max and loop
                // dont forget to set their SM values to zero
                {
                    float max = -INFINITY;
                    ggml_vec_max_f32(masked_begin, &max, S);

                    ggml_float sum = 0.0;
                    {
#ifdef GGML_SOFT_MAX_ACCELERATE
                        max = -max;
                        vDSP_vsadd(SM, 1, &max, SM, 1, Mup);
                        vvexpf(SM, SM, &Mup);
                        ggml_vec_sum_f32(Mup, &sum, SM);
#else
                        sum = ggml_vec_soft_max_f32(Mup, SM, S, max);
#endif
                    }

                    assert(sum > 0.0);

                    sum = 1.0/sum;
                    ggml_vec_scale_f32(masked_begin, SM, sum);

                }

                // step-by-step explanation
                {
                    // forward-process                    shape      grads from backward process
                    // parallel_for ik2,ik3:
                    //  for irep:
                    //   iq2 = ik2 + irep*nek2
                    //   k[:D,:M,:,:]                     [D,M,:,:]  grad[k][:D,:M,ik2,ik3]  += grad[kcur]
                    //   q[:D,:N,:,:]                     [D,N,:,:]  grad[q][:D,iq1,iq2,iq3] += grad[qcur]
                    //   v[:M,:D,:,:]                     [M,D,:,:]  grad[v][:M,:D,iv2,iv3]  += grad[vcur]
                    //   for iq1:
                    //    kcur   = k[:D,:M,ik2,ik3]       [D,M,1,1]  grad[kcur] = grad[S1].T @ qcur
                    //    qcur   = q[:D,iq1,iq2,iq3]      [D,1,1,1]  grad[qcur] = grad[S1]   @ kcur
                    //    vcur   = v[:M,:D,iv2,iv3]       [M,D,1,1]  grad[vcur] = grad[S5].T @ S4
                    //    S0     = -Inf                   [D,1,1,1]
                    //   ~S1[i]  = dot(kcur[:D,i], qcur)
                    //    S1     = qcur @ kcur.T          [M,1,1,1]  grad[S1]   = grad[S2] * scale
                    //    S2     = S1 * scale             [M,1,1,1]  grad[S2]   = diag_mask_zero(grad[S3], P)
                    //    S3     = diag_mask_inf(S2, P)   [M,1,1,1]  grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    //    S4     = softmax(S3)            [M,1,1,1]  grad[S4]   = grad[S5] @ vcur
                    //   ~S5[i]  = dot(vcur[:,i], S4)
                    //    S5     = S4 @ vcur.T            [D,1,1,1]  grad[S5]   = d[:D,id1,id2,id3]
                    //   ~dst[i,iq1,iq2,iq3]  = S5[i]              ^
                    //    dst[:D,iq1,iq2,iq3] = S5                 | grad[dst[:D,iq1,iq2,iq3]] = d[:D,id1,id2,id3]
                    // dst                               backward-/ grad[dst]                 = d
                    //
                    // output gradients with their dependencies:
                    //
                    // grad[kcur] = grad[S1].T @ qcur
                    // grad[S1]   = diag_mask_zero(grad[S3], P) * scale
                    // grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    // grad[S4]   = grad[S5] @ vcur
                    // grad[S4]   = d[:D,id1,id2,id3] @ vcur
                    // grad[qcur] = grad[S1]   @ kcur
                    // grad[vcur] = grad[S5].T @ S4
                    // grad[vcur] = d[:D,id1,id2,id3].T @ S4
                    //
                    // in post-order:
                    //
                    // S1         = qcur @ kcur.T
                    // S2         = S1 * scale
                    // S3         = diag_mask_inf(S2, P)
                    // S4         = softmax(S3)
                    // grad[S4]   = d[:D,id1,id2,id3] @ vcur
                    // grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    // grad[S1]   = diag_mask_zero(grad[S3], P) * scale
                    // grad[qcur] = grad[S1]   @ kcur
                    // grad[kcur] = grad[S1].T @ qcur
                    // grad[vcur] = d[:D,id1,id2,id3].T @ S4
                    //
                    // using less variables (SM=S4):
                    //
                    // S             = diag_mask_inf(qcur @ kcur.T * scale, P)
                    // SM            = softmax(S)
                    // S             = d[:D,iq1,iq2,iq3] @ vcur
                    // dot_SM_gradSM = dot(SM, S)
                    // S             = SM * (S - dot(SM, S))
                    // S             = diag_mask_zero(S, P) * scale
                    //
                    // grad[q][:D,iq1,iq2,iq3] += S   @ kcur
                    // grad[k][:D,:M,ik2,ik3]  += S.T @ qcur
                    // grad[v][:M,:D,iv2,iv3]  += d[:D,id1,id2,id3].T @ SM
                }

                // S = gradSM = d[:D,id1,id2,id3] @ vcur[:,:,iv2,iv3]
                // S = d[:D,id1,id2,id3] @ vcur[:,:,iv2,iv3]
                // for ic:
                //   S[:M] += vcur[:M,ic,iv2,iv3] * d[ic,id1,id2,id3]
                // exclude known future zero S[..] values from operation
                ggml_vec_set_f32(masked_begin, S, 0);
                for (int64_t ic = 0; ic < D; ++ic) {
                    ggml_vec_mad_f32(masked_begin,
                            S,
                             (float *) ((char *) v->data + (          ic*nbv1  + iv2*nbv2 + iv3*nbv3)),
                            *(float *) ((char *) d->data + (ic*nbd0 + id1*nbd1 + id2*nbd2 + id3*nbd3)));
                }

                // S = SM * (S - dot(SM, S))
                float dot_SM_gradSM = 0;
                ggml_vec_dot_f32 (masked_begin, &dot_SM_gradSM, 0, SM, 0, S, 0, 1);
                ggml_vec_acc1_f32(M, S, -dot_SM_gradSM);
                ggml_vec_mul_f32 (masked_begin, S, S, SM);

                // S = diag_mask_zero(S, P) * scale
                // already done by above ggml_vec_set_f32

                // exclude known zero S[..] values from operation
                ggml_vec_scale_f32(masked_begin, S, scale);

                // S    shape [M,1]
                // SM   shape [M,1]
                // kcur shape [D,M]
                // qcur shape [D,1]
                // vcur shape [M,D]

                // grad[q][:D,iq1,iq2,iq3] += S @ kcur
                // grad[q][:D,iq1,iq2,iq3] += shape[M,1] @ shape[D,M]
                // for ic:
                //  grad[q][:D,iq1,iq2,iq3] += S[ic] * kcur[:D,ic,ik2,ik3]
                // exclude known zero S[..] values from loop
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_q  + (iq1*nbgq1 + iq2*nbgq2  + iq3*nbgq3)),
                            (float *) ((char *) k->data + (ic*nbk1   + ik2*nbk2   + ik3*nbk3)),
                            S[ic]);
                }

                // grad[k][:D,:M,iq2,iq3] += S.T @ qcur
                // for ic:
                //  grad[k][:D,ic,iq2,iq3] += S.T[0,ic] * qcur[:D,0]
                //  grad[k][:D,ic,iq2,iq3] += S[ic]     * qcur[:D,0]
                // exclude known zero S[..] values from loop
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_k  + (ic*nbgk1  + ik2*nbgk2  + ik3*nbgk3)),
                            (float *) ((char *) q->data + (iq1*nbq1  + iq2*nbq2   + iq3*nbq3)),
                            S[ic]);
                }

                // grad[v][:M,:D,iv2,iv3] += d[:D,id1,id2,id3].T       @ SM
                // for ic:
                //  grad[v][:M,ic,iv2,iv3] += d[:D,id1,id2,id3].T[0,ic] * SM[:M]
                //  grad[v][:M,ic,iv2,iv3] += d[ic,id1,id2,id3]         * SM[:M]
                // exclude known zero SM[..] values from mad
                for (int64_t ic = 0; ic < D; ++ic) {
                    ggml_vec_mad_f32(masked_begin,
                            (float *) ((char *) grad_v   + (          ic*nbgv1 + iv2*nbgv2 + iv3*nbgv3)),
                            SM,
                            *(float *) ((char *) d->data + (ic*nbd0 + id1*nbd1 + id2*nbd2  + id3*nbd3)));
                }
            }
        }
    }
}

void ggml_compute_forward_flash_attn_back(
        const ggml_compute_params * params,
        const bool masked,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];

    switch (q->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_flash_attn_back_f32(params, masked, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_ssm_conv

static bool beehive_gdn_orion_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char * env = std::getenv("BEEHIVE_GDN_ORION");
        if (env && (env[0] == '0' || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0)) {
            cached = 0;
        } else {
            cached = 1;
        }
    }
    return cached != 0;
}

static void ggml_compute_forward_ssm_conv_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // conv_x
    const ggml_tensor * src1 = dst->src[1]; // conv1d.weight

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc  = src1->ne[0]; // d_conv
    const int ncs = src0->ne[0]; // d_conv - 1 + n_t
    const int nr  = src0->ne[1]; // d_inner
    const int n_t =  dst->ne[1]; // tokens per sequence
    const int n_s =  dst->ne[2]; // number of sequences in the batch

    GGML_ASSERT( dst->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0]*sizeof(float));

    if (!params->use_ref && beehive_gdn_orion_enabled() &&
        nc == 4 && dst->nb[0] == sizeof(float) && src1->nb[1] == 4 * sizeof(float) && n_s == 1) {
        wukong_ssm_conv_orion_tensor(params, dst, false);
        return;
    }

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);
    const int ir  = ir1 - ir0;

    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {
            // {d_conv - 1 + n_t, d_inner, n_seqs}
            // sliding window
            const float * s = (const float *) ((const char *) src0->data + ir0*(src0->nb[1]) + i2*(src0->nb[0]) + i3*(src0->nb[2])); // {d_conv, d_inner, n_s}
            const float * c = (const float *) ((const char *) src1->data + ir0*(src1->nb[1])); // {d_conv, d_inner}
            float * x = (float *) ((char *) dst->data + ir0*(dst->nb[0]) + i2*(dst->nb[1]) + i3*(dst->nb[2])); // {d_inner, n_t, n_s}

            // TODO: transpose the output for smaller strides for big batches?
            // d_inner
            int i1 = 0;
#if defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64)
            if (nc == 4 && dst->nb[0] == sizeof(float) && src1->nb[1] == 4 * sizeof(float)) {
                for (; i1 + 3 < ir; i1 += 4) {
                    __m128 s0 = _mm_loadu_ps(s + (i1 + 0) * ncs);
                    __m128 s1 = _mm_loadu_ps(s + (i1 + 1) * ncs);
                    __m128 s2 = _mm_loadu_ps(s + (i1 + 2) * ncs);
                    __m128 s3 = _mm_loadu_ps(s + (i1 + 3) * ncs);
                    __m128 c0 = _mm_loadu_ps(c + (i1 + 0) * 4);
                    __m128 c1 = _mm_loadu_ps(c + (i1 + 1) * 4);
                    __m128 c2 = _mm_loadu_ps(c + (i1 + 2) * 4);
                    __m128 c3 = _mm_loadu_ps(c + (i1 + 3) * 4);
                    _MM_TRANSPOSE4_PS(s0, s1, s2, s3);
                    _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
                    __m128 acc = _mm_mul_ps(s0, c0);
#if defined(__FMA__)
                    acc = _mm_fmadd_ps(s1, c1, acc);
                    acc = _mm_fmadd_ps(s2, c2, acc);
                    acc = _mm_fmadd_ps(s3, c3, acc);
#else
                    acc = _mm_add_ps(acc, _mm_mul_ps(s1, c1));
                    acc = _mm_add_ps(acc, _mm_mul_ps(s2, c2));
                    acc = _mm_add_ps(acc, _mm_mul_ps(s3, c3));
#endif
                    _mm_storeu_ps(x + i1, acc);
                }
            }
#endif
            for (; i1 < ir; ++i1) {
                // rowwise dot product
                // NOTE: not using ggml_vec_dot_f32, because its sum is in double precision
                float sumf = 0.0f;

                // d_conv
                for (int i0 = 0; i0 < nc; ++i0) {
                    sumf += s[i0 + i1*ncs] * c[i0 + i1*nc];
                }
                x[i1] = sumf;
            }
        }
    }
}

void ggml_compute_forward_ssm_conv(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_conv_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_ssm_scan

static void ggml_compute_forward_ssm_scan_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // s  {d_state, dim, n_head, n_seqs+}
    const ggml_tensor * src1 = dst->src[1]; // x  {dim, n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src2 = dst->src[2]; // dt {n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src3 = dst->src[3]; // A  {d_state, n_head} or {1, n_head}
    const ggml_tensor * src4 = dst->src[4]; // B  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src5 = dst->src[5]; // C  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src6 = dst->src[6]; // ids {n_seqs}

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nc = src0->ne[0]; // d_state
    const int64_t nr = src0->ne[1]; // dim
    const int64_t nh = src1->ne[1]; // n_head
    const int64_t ng = src4->ne[1];
    const int64_t nt = src1->ne[2]; // number of tokens per sequence
    const int64_t ns = src1->ne[3]; // number of sequences in the batch
    const int64_t K  = ggml_get_op_params_i32(dst, 0);

    // can't use ggml_nbytes because src1 is not necessarily contiguous
    const int64_t s_off = ggml_nelements(src1) * ggml_element_size(src1);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(src1) + K*nc*nr*nh*ns == ggml_nelements(dst));
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src2->nb[0] == sizeof(float));
    GGML_ASSERT(src3->nb[0] == sizeof(float));
    GGML_ASSERT(src4->nb[0] == sizeof(float));
    GGML_ASSERT(src5->nb[0] == sizeof(float));
    GGML_ASSERT(src6->nb[0] == sizeof(int32_t));
    GGML_ASSERT(nh % ng == 0);
    GGML_ASSERT(src3->ne[0] == 1 || K == 1);

    // heads per thread
    const int dh = (nh + nth - 1)/nth;

    // head range for this thread
    const int ih0 = dh*ith;
    const int ih1 = MIN(ih0 + dh, nh);

    const int32_t * ids = (const int32_t *) src6->data;

    for (int i3 = 0; i3 < ns; ++i3) {
        const float * s0 = (const float *) ((const char *) src0->data + ids[i3]*(src0->nb[3])); // {d_state, dim, nh, ns}
              float * s  = (      float *) ((      char *) dst->data  + i3*(src0->nb[3]) + s_off); // {d_state, dim, nh, ns}

        for (int i2 = 0; i2 < nt; ++i2) {
            const float * x  = (const float *) ((const char *) src1->data + i2*(src1->nb[2]) + i3*(src1->nb[3])); // {dim, nh, nt, ns}
            const float * dt = (const float *) ((const char *) src2->data + i2*(src2->nb[1]) + i3*(src2->nb[2])); // {nh, nt, ns}
            const float * A  = (const float *) ((const char *) src3->data); // {d_state, nh} or {1, nh}
            const float * B  = (const float *) ((const char *) src4->data + i2*(src4->nb[2]) + i3*(src4->nb[3])); // {d_state, ng, nt, ns}
            const float * C  = (const float *) ((const char *) src5->data + i2*(src5->nb[2]) + i3*(src5->nb[3])); // {d_state, ng, nt, ns}
                  float * y  = (      float *) ((      char *) dst->data + i2*(nh*nr*sizeof(float)) + i3*(nt*nh*nr*sizeof(float))); // {dim, nh, nt, ns}

            if (src3->ne[0] == 1) {
                // Mamba-2 has a scalar decay factor per head; dA can be outside the state-wise loop

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const float dA = expf(dt_soft_plus * A[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
                        float sumf = 0.0f;
#if defined(GGML_SIMD)
    #if defined(__ARM_FEATURE_SVE)
                        const int ggml_f32_epr = svcntw();
                        const int ggml_f32_step = 1 * ggml_f32_epr;

                        const int np = (nc & ~(ggml_f32_step - 1));

                        GGML_F32_VEC sum = GGML_F32_VEC_ZERO;

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        for (int i = 0; i < np; i += ggml_f32_step) {
                            // TODO: maybe unroll more?
                            for (int j = 0; j < 1; j++) {
                                GGML_F32_VEC t0 = GGML_F32_VEC_LOAD(s0 + i + j*ggml_f32_epr + ii*nc);
                                GGML_F32_VEC t1 = GGML_F32_VEC_LOAD(B + i + j*ggml_f32_epr + g*nc);
                                GGML_F32_VEC t2 = GGML_F32_VEC_LOAD(C + i + j*ggml_f32_epr + g*nc);

                                t0 = GGML_F32_VEC_MUL(t0, adA);
                                t1 = GGML_F32_VEC_MUL(t1, axdt);

                                t0 = GGML_F32_VEC_ADD(t0, t1);

                                sum = GGML_F32_VEC_FMA(sum, t0, t2);

                                GGML_F32_VEC_STORE(s + i + j*ggml_f32_epr + ii*nc, t0);
                            }
                        }

                        sumf = GGML_F32xt_REDUCE_ONE(sum);
    #elif defined(__riscv_v)
                        int64_t np = 0;
                        if (!params->use_ref) {
                            const size_t vlmax = __riscv_vsetvlmax_e32m4();
                            vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

                            for (int64_t i0 = 0; i0 < nc; ) {
                                const size_t vl = __riscv_vsetvl_e32m4(nc - i0);
                                vfloat32m4_t t0 = __riscv_vle32_v_f32m4(s0 + i0 + ii*nc, vl);
                                vfloat32m4_t t1 = __riscv_vle32_v_f32m4(B + i0 + g*nc, vl);
                                vfloat32m4_t t2 = __riscv_vle32_v_f32m4(C + i0 + g*nc, vl);

                                t0 = __riscv_vfmul_vf_f32m4(t0, dA, vl);
                                t1 = __riscv_vfmul_vf_f32m4(t1, x_dt, vl);
                                t0 = __riscv_vfadd_vv_f32m4(t0, t1, vl);

                                sum = __riscv_vfmacc_vv_f32m4_tu(sum, t0, t2, vl);
                                __riscv_vse32_v_f32m4(s + i0 + ii*nc, t0, vl);
                                i0 += vl;
                            }

                            vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                            sumf = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, zero, vlmax));
                            np = nc;
                        }
    #else
                        const int np = (nc & ~(GGML_F32_STEP - 1));

                        GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        GGML_F32_VEC ax[GGML_F32_ARR];
                        GGML_F32_VEC ay[GGML_F32_ARR];
                        GGML_F32_VEC az[GGML_F32_ARR];

                        for (int i = 0; i < np; i += GGML_F32_STEP) {
                            for (int j = 0; j < GGML_F32_ARR; j++) {
                                ax[j] = GGML_F32_VEC_LOAD(s0 + i + j*GGML_F32_EPR + ii*nc);
                                ay[j] = GGML_F32_VEC_LOAD(B + i + j*GGML_F32_EPR + g*nc);
                                az[j] = GGML_F32_VEC_LOAD(C + i + j*GGML_F32_EPR + g*nc);

                                ax[j] = GGML_F32_VEC_MUL(ax[j], adA);
                                ay[j] = GGML_F32_VEC_MUL(ay[j], axdt);

                                ax[j] = GGML_F32_VEC_ADD(ax[j], ay[j]);

                                sum[j] = GGML_F32_VEC_FMA(sum[j], ax[j], az[j]);

                                GGML_F32_VEC_STORE(s + i + j*GGML_F32_EPR + ii*nc, ax[j]);
                            }
                        }

                        // reduce sum0..sum3 to sum0
                        GGML_F32_VEC_REDUCE(sumf, sum);
    #endif
#else
                        const int np = 0;
#endif
                        // d_state
                        for (int i0 = np; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * dA) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
                    }
                }
            } else {
                // Mamba-1 has an element-wise decay factor for the states

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
#if defined(__ARM_FEATURE_SVE)
                        svfloat32_t vx_dt = GGML_F32_VEC_SET1(x_dt);
                        svfloat32_t vdt_soft_plus = GGML_F32_VEC_SET1(dt_soft_plus);
                        svfloat32_t r1_vector = GGML_F32_VEC_ZERO;

                        // d_state
                        // TODO: what happens when (d_state % svcntw()) != 0?
                        for (int64_t k = 0; k < nc; k += svcntw()) {
                            svfloat32_t vA = GGML_F32_VEC_LOAD(&A[h*nc + k]);
                            svfloat32_t vB = GGML_F32_VEC_LOAD(&B[k + g*nc]);
                            svfloat32_t vC = GGML_F32_VEC_LOAD(&C[k + g*nc]);
                            svfloat32_t vs0 = GGML_F32_VEC_LOAD(&s0[ii*nc + k]);

                            svfloat32_t t1 = GGML_F32_VEC_MUL(vdt_soft_plus, vA);
                            t1 = exp_ps_sve(svptrue_b32(), t1);
                            svfloat32_t t2 = GGML_F32_VEC_MUL(vx_dt, vB);

                            vs0 = GGML_F32_VEC_FMA(t2, vs0, t1);
                            r1_vector = GGML_F32_VEC_ADD(GGML_F32_VEC_MUL(vs0, vC), r1_vector);

                            GGML_F32_VEC_STORE(&s[ii*nc + k], vs0);
                        }
                        y[ii] = GGML_F32xt_REDUCE_ONE(r1_vector);
#else
                        float sumf = 0.0f;
                        // NOTE: can't really use GGML_SIMD here because d_state is usually 16
                        //       and also because expf is used within the loop.
                        // d_state
                        for (int i0 = 0; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * expf(dt_soft_plus * A[i0 + h*nc])) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
#endif
                    }
                }
            }
            const int64_t slot = nt - 1 - i2;
            if (K > 1 && slot > 0 && slot < K) {
                float * s_snapshot = (float *) ((char *) dst->data + s_off + (slot*ns + i3)*(src0->nb[3]));
                for (int h = ih0; h < ih1; ++h) {
                    memcpy((char *) s_snapshot + h*src0->nb[2], (char *) s + h*src0->nb[2], src0->nb[2]);
                }
            }
            // use the output as the source when it's not the first token-wise iteration
            s0 = s;
        }
    }
}

void ggml_compute_forward_ssm_scan(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_scan_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_win_part

static void ggml_compute_forward_win_part_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t nep0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t nep1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t w    = ((const int32_t *)(dst->op_params))[2];

    assert(ne00 == ne0);
    assert(ne3  == nep0*nep1);

    // TODO: optimize / multi-thread
    for (int py = 0; py < nep1; ++py) {
        for (int px = 0; px < nep0; ++px) {
            const int64_t i3 = py*nep0 + px;
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i1 = 0; i1 < ne1; ++i1) {
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        const int64_t i02 = py*w + i2;
                        const int64_t i01 = px*w + i1;
                        const int64_t i00 = i0;

                        const int64_t i = i3*ne2*ne1*ne0 + i2*ne1*ne0    + i1*ne0   + i0;
                        const int64_t j =                  i02*ne01*ne00 + i01*ne00 + i00;

                        if (py*w + i2 >= ne02 || px*w + i1 >= ne01) {
                            ((float *) dst->data)[i] = 0.0f;
                        } else {
                            ((float *) dst->data)[i] = ((float *) src0->data)[j];
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_win_part(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_part_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_win_unpart

static void ggml_compute_forward_win_unpart_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t w = ((const int32_t *)(dst->op_params))[0];

    // padding
    const int px = (w - ne1%w)%w;
    //const int py = (w - ne2%w)%w;

    const int npx = (px + ne1)/w;
    //const int npy = (py + ne2)/w;

    assert(ne0 == ne00);

    // TODO: optimize / multi-thread
    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int ip2 = i2/w;
                const int ip1 = i1/w;

                const int64_t i02 = i2%w;
                const int64_t i01 = i1%w;
                const int64_t i00 = i0;

                const int64_t i = (ip2*npx + ip1)*ne02*ne01*ne00 + i02*ne01*ne00 + i01*ne00 + i00;
                const int64_t j =                                  i2*ne1*ne0    + i1*ne0   + i0;

                ((float *) dst->data)[j] = ((float *) src0->data)[i];
            }
        }
    }
}

void ggml_compute_forward_win_unpart(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_unpart_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_unary

void ggml_compute_forward_unary(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_unary_op op = ggml_get_unary_op(dst);

    switch (op) {
        case GGML_UNARY_OP_ABS:
            {
                ggml_compute_forward_abs(params, dst);
            } break;
        case GGML_UNARY_OP_SGN:
            {
                ggml_compute_forward_sgn(params, dst);
            } break;
        case GGML_UNARY_OP_NEG:
            {
                ggml_compute_forward_neg(params, dst);
            } break;
        case GGML_UNARY_OP_STEP:
            {
                ggml_compute_forward_step(params, dst);
            } break;
        case GGML_UNARY_OP_TANH:
            {
                ggml_compute_forward_tanh(params, dst);
            } break;
        case GGML_UNARY_OP_ELU:
            {
                ggml_compute_forward_elu(params, dst);
            } break;
        case GGML_UNARY_OP_RELU:
            {
                ggml_compute_forward_relu(params, dst);
            } break;
        case GGML_UNARY_OP_SIGMOID:
            {
                ggml_compute_forward_sigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_GELU:
            {
                ggml_compute_forward_gelu(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_ERF:
            {
                ggml_compute_forward_gelu_erf(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_QUICK:
            {
                ggml_compute_forward_gelu_quick(params, dst);
            } break;
        case GGML_UNARY_OP_SILU:
            {
                ggml_compute_forward_silu(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSWISH:
            {
                ggml_compute_forward_hardswish(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSIGMOID:
            {
                ggml_compute_forward_hardsigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_EXP:
            {
                ggml_compute_forward_exp(params, dst);
            } break;
        case GGML_UNARY_OP_FLOOR:
            {
                ggml_compute_forward_floor(params, dst);
            } break;
        case GGML_UNARY_OP_CEIL:
            {
                ggml_compute_forward_ceil(params, dst);
            } break;
        case GGML_UNARY_OP_ROUND:
            {
                ggml_compute_forward_round(params, dst);
            } break;
        case GGML_UNARY_OP_TRUNC:
            {
                ggml_compute_forward_trunc(params, dst);
            } break;
        case GGML_UNARY_OP_XIELU:
            {
                ggml_compute_forward_xielu(params, dst);
            } break;
        case GGML_UNARY_OP_EXPM1:
            {
                ggml_compute_forward_expm1(params, dst);
            } break;
        case GGML_UNARY_OP_SOFTPLUS:
            {
                ggml_compute_forward_softplus(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_glu

void ggml_compute_forward_glu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_glu_op op = ggml_get_glu_op(dst);

    switch (op) {
        case GGML_GLU_OP_REGLU:
            {
                ggml_compute_forward_reglu(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU:
            {
                ggml_compute_forward_geglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU:
            {
                ggml_compute_forward_swiglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_OAI:
            {
                ggml_compute_forward_swiglu_oai(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_ERF:
            {
                ggml_compute_forward_geglu_erf(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_QUICK:
            {
                ggml_compute_forward_geglu_quick(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_CLAMP:
            {
                ggml_compute_forward_swiglu_clamp(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_get_rel_pos

static void ggml_compute_forward_get_rel_pos_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L292-L322

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t w = ne1;

    ggml_fp16_t * src0_data = (ggml_fp16_t *) src0->data;
    ggml_fp16_t * dst_data  = (ggml_fp16_t *) dst->data;

    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            const int64_t pos = (w - i1 - 1) + i2;
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                dst_data[i2*ne1*ne0 + i1*ne0 + i0] = src0_data[pos*ne00 + i0];
            }
        }
    }
}

void ggml_compute_forward_get_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rel_pos_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_rel_pos

static void ggml_compute_forward_add_rel_pos_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const bool inplace = (bool) ((int32_t *) dst->op_params)[0];
    if (!inplace) {
        if (params->ith == 0) {
            memcpy((char *) dst->data, (char *) src0->data, ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }
    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L357-L359

    float * src1_data = (float *) src1->data;
    float * src2_data = (float *) src2->data;
    float * dst_data  = (float *) dst->data;

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int ith = params->ith;
    const int nth = params->nth;

    // total patches in dst
    const int np = ne13;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    for (int64_t i13 = ip0; i13 < ip1; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = 0; i11 < ne11; ++i11) {
                const int64_t jp1 = i13*ne12*ne11*ne10 + i12*ne11*ne10 + i11*ne10;
                for (int64_t i10 = 0; i10 < ne10; ++i10) {
                    const int64_t jp0  = jp1 + i10;
                    const float src1_e = src1_data[jp0];
                    const float src2_e = src2_data[jp0];

                    const int64_t jdh = jp0 * ne10;
                    const int64_t jdw = jdh - (ne10 - 1) * i10;

                    for (int64_t j = 0; j < ne10; ++j) {
                        dst_data[jdh + j     ] += src2_e;
                        dst_data[jdw + j*ne10] += src1_e;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_add_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_rel_pos_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rwkv_wkv6

static void ggml_compute_forward_rwkv_wkv6_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[5]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k =          (float *) dst->src[0]->data;
    float * v =          (float *) dst->src[1]->data;
    float * r =          (float *) dst->src[2]->data;
    float * time_faaaa = (float *) dst->src[3]->data;
    float * time_decay = (float *) dst->src[4]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define WKV_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define WKV_VECTOR_SIZE 4
    #endif

    #ifdef WKV_VECTOR_SIZE
        int wkv_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            wkv_vector_size = svcntw();
        #else
            wkv_vector_size = WKV_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / wkv_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    float time_decay_val = time_decay[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X r_vec = GGML_F32X_SET1(r_val);
                    GGML_F32X time_faaaa_vec = GGML_F32X_SET1(time_faaaa_val);
                    GGML_F32X time_decay_vec = GGML_F32X_SET1(time_decay_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * wkv_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = kv * time_faaaa + prev_state
                        GGML_F32X temp_vec = GGML_F32X_FMA(prev_state_vec, kv_vec, time_faaaa_vec);

                        // Update dst: dst += temp * r
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, r_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state: state = prev_state * time_decay + kv
                        GGML_F32X new_state_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, time_decay_vec);
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], new_state_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * wkv_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }

    #else
        // basically fused operations:
        // dst = r @ (time_faaaa * (k @ v) + state),
        // state = time_decay * state + (k @ v),
        // recursive through each token
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    // RWKV v6: different time_decay for each token.
                    float time_decay_val = time_decay[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv6(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv6_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gla

static void ggml_compute_forward_gla_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[4]->ne[1];
    const int64_t head_size = C / HEADS;
    const float scale = ggml_get_op_params_f32(dst, 0);

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k = (float *) dst->src[0]->data;
    float * v = (float *) dst->src[1]->data;
    float * q = (float *) dst->src[2]->data;
    float * g = (float *) dst->src[3]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define GLA_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define GLA_VECTOR_SIZE 4
    #endif

    #ifdef GLA_VECTOR_SIZE
        int gla_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            gla_vector_size = svcntw();
        #else
            gla_vector_size = GLA_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / gla_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X q_vec = GGML_F32X_SET1(q_val);
                    GGML_F32X g_vec = GGML_F32X_SET1(g_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * gla_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = prev_state * g + kv
                        GGML_F32X temp_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, g_vec);

                        // Update dst: dst += temp * q
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, q_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], temp_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * gla_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val + prev_state_val * g_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }

    #else
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = prev_state_val * g_val + kv_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_gla(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gla_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_solve_tri_f32(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // A (lower triangular)
    const struct ggml_tensor * src1 = dst->src[1];  // B (RHS)

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne00 == ne01); // A must be square
    GGML_ASSERT(ne0  == ne10); // solution cols == B cols
    GGML_ASSERT(ne1  == ne11); // solution rows == B rows

    GGML_ASSERT(ne02 == ne12 && ne12 == ne2);
    GGML_ASSERT(ne03 == ne13 && ne13 == ne3);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t k = ne10;   // number of RHS columns
    const int64_t n = ne11;   // A is n×n
    const int64_t nr = ne02 * ne03 * k; // we're parallelizing on columns here, so seq x token x column will be the unit

    // chunks per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // chunk range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float * A = (const float *) src0->data;  // [n, n, B1, B2]
    const float * B = (const float *) src1->data;  // [n, k, B1, B2]
          float * X = (      float *) dst->data;   // [n, k, B1, B2]

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*k);
        const int64_t i02 = (ir - i03*ne02*k)/k;
        const int64_t i01 = (ir - i03*ne02*k - i02*k);

        const float * A_batch = A + i02 * nb02 / sizeof(float) + i03 * nb03 / sizeof(float);
        const float * B_batch = B + i02 * nb12 / sizeof(float) + i03 * nb13 / sizeof(float);

        float * X_batch = X + i02 * nb2 / sizeof(float) + i03 * nb3 / sizeof(float);

        for (int64_t i00 = 0; i00 < n; ++i00) {
            float sum = 0.0f;
            for (int64_t t = 0; t < i00; ++t) {
                sum += A_batch[i00 * n + t] * X_batch[t * k + i01];
            }

            const float diag = A_batch[i00 * n + i00];
            assert(diag != 0.0f && "Zero diagonal in triangular matrix");

            X_batch[i00 * k + i01] = (B_batch[i00 * k + i01] - sum) / diag;
        }
    }
}

void ggml_compute_forward_solve_tri(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        ggml_compute_forward_solve_tri_f32(params, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

// ggml_compute_forward_gated_delta_net
static void ggml_compute_forward_gated_delta_net_one_chunk(
    const ggml_compute_params * params,
    ggml_tensor * dst,
    int64_t ir0,
    int64_t ir1) {

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    GGML_ASSERT(src_g->ne[0] == 1 || src_g->ne[0] == S_v);
    GGML_ASSERT(src_beta->ne[0] == 1);

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(int64_t, neg, src_g, ne);
    GGML_TENSOR_LOCALS(size_t,  nbg, src_g, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const bool kda = (neg0 == S_v);

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int64_t K     = ggml_get_op_params_i32(dst, 0);
    const int32_t flags = ggml_get_op_params_i32(dst, 3);
    GGML_ASSERT(K >= 1);
    // per-seq stride in floats (seq s starts at state + s * seq_stride)
    const int64_t state_seq_stride = src_state->nb[3] / sizeof(float);

    // replay vs rows mode vs raw_gates vs inplace
    const int64_t n_pend    = ggml_get_op_params_i32(dst, 1);
    const bool    replay    = n_pend > 0 && dst->src[6] != nullptr;
    const ggml_tensor * src_pk    = replay ? dst->src[6] : nullptr;
    const ggml_tensor * src_pv    = replay ? dst->src[7] : nullptr;
    const ggml_tensor * src_pgb   = replay ? dst->src[8] : nullptr;
    const ggml_tensor * src_n_rep = replay ? dst->src[9] : nullptr;
    const bool    keep      = replay && ggml_get_op_params_i32(dst, 2) != 0;

    const bool use_rows      = !replay && (flags & GGML_GDN_FLAG_ROWS) != 0 && dst->src[6] != nullptr;
    const bool use_raw_gates = !replay && (flags & GGML_GDN_FLAG_RAW_GATES) != 0 && dst->src[10] != nullptr && dst->src[11] != nullptr;
    const bool use_inplace   = !replay && (flags & GGML_GDN_FLAG_INPLACE) != 0;

    if (!params->use_ref && beehive_gdn_orion_enabled() &&
        wukong_gdn_orion_compute_one_chunk(params, dst, ir0, ir1, 0)) {
        return;
    }
    const int32_t * rows_ptr = use_rows ? (const int32_t *) dst->src[6]->data : nullptr;
    const float * dt_bias    = use_raw_gates ? (const float *) dst->src[10]->data : nullptr;
    const float * ssm_a      = use_raw_gates ? (const float *) dst->src[11]->data : nullptr;

    const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0);
    const int ith = params->ith;

    float * delta       = (float *)params->wdata + ith * per_thread + CACHE_LINE_SIZE_F32;
    float * state_work  = K > 1 || keep ? (delta + S_v) : nullptr;

    // output layout: [attn_scores | new_states] (or [attn_scores] only when use_inplace)
    const int64_t attn_score_elems    = S_v * H * n_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H * n_seqs;
    float * attn_out_base  = (float *)dst->data;
    float * state_out_base = use_inplace ? nullptr : ((float *)dst->data + attn_score_elems);

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

  //const int64_t rq1 = nev1 / neq1;
  //const int64_t rk1 = nev1 / nek1;
    const int64_t rq3 = nev3 / neq3;
    const int64_t rk3 = nev3 / nek3;

    const float scale = 1.0f / sqrtf((float) S_v);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iv1 = ir % H; // head_index
        const int64_t iv3 = ir / H; // sequence

        const int64_t iq1 = iv1 % neq1;
        const int64_t ik1 = iv1 % nek1;

        const int64_t iq3 = iv3 / rq3;
        const int64_t ik3 = iv3 / rk3;

        const int64_t state_row = use_rows ? (int64_t) rows_ptr[iv3] : iv3;
        GGML_ASSERT(state_row >= 0 && state_row < src_state->ne[3]);

        // In-place updates src_state directly when K=1 & !replay & !keep; otherwise write to state_out_base/state_work.
        float * s_in_mut = (float *) src_state->data + state_row * state_seq_stride + iv1 * S_v * S_v;
        if (ir + 1 < ir1 && ggml_threadpool_cmt_helper_mode(params->threadpool) == GGML_CMT_HELPER_PREFETCH) {
            const int64_t next_iv1 = (ir + 1) % H;
            const int64_t next_iv3 = (ir + 1) / H;
            const int64_t next_row = use_rows ? (int64_t) rows_ptr[next_iv3] : next_iv3;
            const float * next_s_in = (const float *) src_state->data + next_row * state_seq_stride + next_iv1 * S_v * S_v;
            const int64_t n_lines = (S_v * S_v * (int64_t) sizeof(float)) / 64;
            ggml_threadpool_cmt_prefetch(params->threadpool, ith, next_s_in, 64, n_lines, 64);
        }
        float * s_out = use_inplace
            ? s_in_mut
            : ((K > 1 || keep) ? state_work : state_out_base + (iv3 * H + iv1) * S_v * S_v);

        if (!use_inplace) {
            memcpy(s_out, s_in_mut, S_v * S_v * sizeof(float));
        }

        if (src_pk) {
            const int64_t n_r = ((const int32_t *) src_n_rep->data)[iv3];
            GGML_ASSERT(n_r >= 0 && n_r <= n_pend);

            const char * pk  = (const char *) src_pk->data  + iv3*src_pk->nb[3]  + ik1*src_pk->nb[1];
            const char * pv  = (const char *) src_pv->data  + iv3*src_pv->nb[3]  + iv1*src_pv->nb[1];
            const char * pgb = (const char *) src_pgb->data + iv3*src_pgb->nb[3] + iv1*src_pgb->nb[1];

            for (int64_t t = 0; t < n_r; t++) {
                const float * k_d    = (const float *) (pk  + t*src_pk->nb[2]);
                const float * v_d    = (const float *) (pv  + t*src_pv->nb[2]);
                const float * g_d    = (const float *) (pgb + t*src_pgb->nb[2]);
                const float beta_val = *(const float *) (pgb + (n_pend + t)*src_pgb->nb[2]);

                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) {
                        delta[i] = expf(g_d[i]);
                    }
                    for (int64_t j = 0; j < S_v; ++j) {
                        ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                    }
                } else {
                    ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                    delta[j] = (v_d[j] - sum) * beta_val;
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
                }
            }

            // the committed state, the new tokens go on in the scratch
            if (keep) {
                memcpy(state_out_base + (iv3 * H + iv1) * S_v * S_v, s_out, S_v * S_v * sizeof(float));
            }
        }

        // attn output pointer for first token of this (head, seq)
        float * attn_data = attn_out_base + (iv3 * n_tokens * H + iv1) * S_v;

        for (int64_t t = 0; t < n_tokens; t++) {
            const float * q_d = (const float *)((const char *)src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1);
            const float * k_d = (const float *)((const char *)src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1);
            const float * v_d = (const float *)((const char *)src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1);

            float beta_val = *(const float *)((const char *)src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1);
            const float * g_d = (const float *)((const char *)src_g->data + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);
            if (use_raw_gates) {
                beta_val = 1.0f / (1.0f + expf(-beta_val));
            }

            // state is stored transposed: s_out[j*S_v + i] = S[i][j]
            // so row j of s_out = column j of S (contiguous access)

            if (kda) {
                // precompute exp(g) into delta scratch (reused below)
                if (use_raw_gates) {
                    const float dt_b = dt_bias[iv1];
                    const float a_v  = ssm_a[iv1];
                    for (int64_t i = 0; i < S_v; ++i) {
                        delta[i] = expf(ggml_compute_softplus_f32(g_d[i] + dt_b) * a_v);
                    }
                } else {
                    for (int64_t i = 0; i < S_v; ++i) {
                        delta[i] = expf(g_d[i]);
                    }
                }
                // S[i][:] *= exp(g[i]) => for each row j of M: M[j][i] *= exp(g[i])
                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                }

                // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
                for (int64_t j = 0; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                    delta[j] = (v_d[j] - sum) * beta_val;
                }

                // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]
                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
                }

                // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)
                for (int64_t j = 0; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                    attn_data[j] = sum * scale;
                }
            } else {
                const float g_val = use_raw_gates
                    ? ggml_compute_softplus_f32(g_d[0] + dt_bias[iv1]) * ssm_a[iv1]
                    : g_d[0];
                const float g_exp = expf(g_val);

#if defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64)
                if (!params->use_ref && (S_v % 4 == 0)) {
                    // L1D-tiled (16 rows = 8 KiB < 16 KiB Piledriver L1D) single-pass GDN update:
                    // Pass 1 computes sk[j] = dot(s[j], k) and sq[j] = dot(s[j], q) simultaneously;
                    // Pass 2 updates s[j] = g_exp * s[j] + delta[j] * k while the 8 KiB tile is L1D-hot.
                    __m128 vkq = _mm_setzero_ps();
                    for (int64_t i = 0; i < S_v; i += 4) {
                        const __m128 vk = _mm_loadu_ps(k_d + i);
                        const __m128 vq = _mm_loadu_ps(q_d + i);
#if defined(__FMA__)
                        vkq = _mm_fmadd_ps(vk, vq, vkq);
#else
                        vkq = _mm_add_ps(vkq, _mm_mul_ps(vk, vq));
#endif
                    }
                    {
                        __m128 sh = _mm_movehl_ps(vkq, vkq);
                        vkq = _mm_add_ps(vkq, sh);
                        sh  = _mm_shuffle_ps(vkq, vkq, 0x55);
                        vkq = _mm_add_ss(vkq, sh);
                    }
                    const float kq_dot = _mm_cvtss_f32(vkq);
                    const __m128 vg = _mm_set1_ps(g_exp);

                    auto hsum_xmm = [](__m128 v) -> float {
                        __m128 sh = _mm_movehl_ps(v, v);
                        v  = _mm_add_ps(v, sh);
                        sh = _mm_shuffle_ps(v, v, 0x55);
                        v  = _mm_add_ss(v, sh);
                        return _mm_cvtss_f32(v);
                    };

                    const bool stagger_gdn = (S_v >= 64) && ((S_v & (S_v - 1)) == 0) && ggml_topology_gdn_stride_pad_enabled();
                    const int64_t sv_mask = S_v - 1;
                    for (int64_t j0 = 0; j0 < S_v; j0 += 16) {
                        const int64_t n_tile = MIN((int64_t) 16, S_v - j0);
                        if (j0 + 16 < S_v) {
                            _mm_prefetch((const char *)(s_out + (j0 + 16) * S_v), _MM_HINT_T0);
                            _mm_prefetch((const char *)(s_out + (j0 + 20) * S_v), _MM_HINT_T0);
                        }
                        float d_tile[16];

                        int64_t jj = 0;
                        for (; jj + 3 < n_tile; jj += 4) {
                            const float * r0 = s_out + (j0 + jj + 0) * S_v;
                            const float * r1 = s_out + (j0 + jj + 1) * S_v;
                            const float * r2 = s_out + (j0 + jj + 2) * S_v;
                            const float * r3 = s_out + (j0 + jj + 3) * S_v;

                            __m128 sk0 = _mm_setzero_ps(), sk1 = _mm_setzero_ps(), sk2 = _mm_setzero_ps(), sk3 = _mm_setzero_ps();
                            __m128 sq0 = _mm_setzero_ps(), sq1 = _mm_setzero_ps(), sq2 = _mm_setzero_ps(), sq3 = _mm_setzero_ps();

                            if (stagger_gdn) {
                                // Stagger column phase (+0, +64B, +128B, +192B) across the 4 concurrent rows
                                // so r0..r3 hit 4 distinct 0x100 L1D banks and 4 distinct L1D sets per step.
                                for (int64_t i = 0; i < S_v; i += 4) {
                                    const int64_t i0 = i;
                                    const int64_t i1 = (i + 16) & sv_mask;
                                    const int64_t i2 = (i + 32) & sv_mask;
                                    const int64_t i3 = (i + 48) & sv_mask;
                                    const __m128 s0 = _mm_loadu_ps(r0 + i0);
                                    const __m128 s1 = _mm_loadu_ps(r1 + i1);
                                    const __m128 s2 = _mm_loadu_ps(r2 + i2);
                                    const __m128 s3 = _mm_loadu_ps(r3 + i3);
#if defined(__FMA__)
                                    sk0 = _mm_fmadd_ps(s0, _mm_loadu_ps(k_d + i0), sk0); sq0 = _mm_fmadd_ps(s0, _mm_loadu_ps(q_d + i0), sq0);
                                    sk1 = _mm_fmadd_ps(s1, _mm_loadu_ps(k_d + i1), sk1); sq1 = _mm_fmadd_ps(s1, _mm_loadu_ps(q_d + i1), sq1);
                                    sk2 = _mm_fmadd_ps(s2, _mm_loadu_ps(k_d + i2), sk2); sq2 = _mm_fmadd_ps(s2, _mm_loadu_ps(q_d + i2), sq2);
                                    sk3 = _mm_fmadd_ps(s3, _mm_loadu_ps(k_d + i3), sk3); sq3 = _mm_fmadd_ps(s3, _mm_loadu_ps(q_d + i3), sq3);
#else
                                    sk0 = _mm_add_ps(sk0, _mm_mul_ps(s0, _mm_loadu_ps(k_d + i0))); sq0 = _mm_add_ps(sq0, _mm_mul_ps(s0, _mm_loadu_ps(q_d + i0)));
                                    sk1 = _mm_add_ps(sk1, _mm_mul_ps(s1, _mm_loadu_ps(k_d + i1))); sq1 = _mm_add_ps(sq1, _mm_mul_ps(s1, _mm_loadu_ps(q_d + i1)));
                                    sk2 = _mm_add_ps(sk2, _mm_mul_ps(s2, _mm_loadu_ps(k_d + i2))); sq2 = _mm_add_ps(sq2, _mm_mul_ps(s2, _mm_loadu_ps(q_d + i2)));
                                    sk3 = _mm_add_ps(sk3, _mm_mul_ps(s3, _mm_loadu_ps(k_d + i3))); sq3 = _mm_add_ps(sq3, _mm_mul_ps(s3, _mm_loadu_ps(q_d + i3)));
#endif
                                }
                            } else {
                                for (int64_t i = 0; i < S_v; i += 4) {
                                    const __m128 vk = _mm_loadu_ps(k_d + i);
                                    const __m128 vq = _mm_loadu_ps(q_d + i);
                                    const __m128 s0 = _mm_loadu_ps(r0 + i);
                                    const __m128 s1 = _mm_loadu_ps(r1 + i);
                                    const __m128 s2 = _mm_loadu_ps(r2 + i);
                                    const __m128 s3 = _mm_loadu_ps(r3 + i);
#if defined(__FMA__)
                                    sk0 = _mm_fmadd_ps(s0, vk, sk0); sq0 = _mm_fmadd_ps(s0, vq, sq0);
                                    sk1 = _mm_fmadd_ps(s1, vk, sk1); sq1 = _mm_fmadd_ps(s1, vq, sq1);
                                    sk2 = _mm_fmadd_ps(s2, vk, sk2); sq2 = _mm_fmadd_ps(s2, vq, sq2);
                                    sk3 = _mm_fmadd_ps(s3, vk, sk3); sq3 = _mm_fmadd_ps(s3, vq, sq3);
#else
                                    sk0 = _mm_add_ps(sk0, _mm_mul_ps(s0, vk)); sq0 = _mm_add_ps(sq0, _mm_mul_ps(s0, vq));
                                    sk1 = _mm_add_ps(sk1, _mm_mul_ps(s1, vk)); sq1 = _mm_add_ps(sq1, _mm_mul_ps(s1, vq));
                                    sk2 = _mm_add_ps(sk2, _mm_mul_ps(s2, vk)); sq2 = _mm_add_ps(sq2, _mm_mul_ps(s2, vq));
                                    sk3 = _mm_add_ps(sk3, _mm_mul_ps(s3, vk)); sq3 = _mm_add_ps(sq3, _mm_mul_ps(s3, vq));
#endif
                                }
                            }

                            const float sk_f0 = hsum_xmm(sk0), sk_f1 = hsum_xmm(sk1), sk_f2 = hsum_xmm(sk2), sk_f3 = hsum_xmm(sk3);
                            const float sq_f0 = hsum_xmm(sq0), sq_f1 = hsum_xmm(sq1), sq_f2 = hsum_xmm(sq2), sq_f3 = hsum_xmm(sq3);

                            const float dj0 = (v_d[j0 + jj + 0] - g_exp * sk_f0) * beta_val;
                            const float dj1 = (v_d[j0 + jj + 1] - g_exp * sk_f1) * beta_val;
                            const float dj2 = (v_d[j0 + jj + 2] - g_exp * sk_f2) * beta_val;
                            const float dj3 = (v_d[j0 + jj + 3] - g_exp * sk_f3) * beta_val;

                            d_tile[jj + 0] = dj0; d_tile[jj + 1] = dj1; d_tile[jj + 2] = dj2; d_tile[jj + 3] = dj3;

                            attn_data[j0 + jj + 0] = (g_exp * sq_f0 + dj0 * kq_dot) * scale;
                            attn_data[j0 + jj + 1] = (g_exp * sq_f1 + dj1 * kq_dot) * scale;
                            attn_data[j0 + jj + 2] = (g_exp * sq_f2 + dj2 * kq_dot) * scale;
                            attn_data[j0 + jj + 3] = (g_exp * sq_f3 + dj3 * kq_dot) * scale;
                        }
                        for (; jj < n_tile; ++jj) {
                            const float * r0 = s_out + (j0 + jj) * S_v;
                            __m128 sk0 = _mm_setzero_ps(), sq0 = _mm_setzero_ps();
                            for (int64_t i = 0; i < S_v; i += 4) {
                                const __m128 vk = _mm_loadu_ps(k_d + i);
                                const __m128 vq = _mm_loadu_ps(q_d + i);
                                const __m128 s0 = _mm_loadu_ps(r0 + i);
#if defined(__FMA__)
                                sk0 = _mm_fmadd_ps(s0, vk, sk0); sq0 = _mm_fmadd_ps(s0, vq, sq0);
#else
                                sk0 = _mm_add_ps(sk0, _mm_mul_ps(s0, vk)); sq0 = _mm_add_ps(sq0, _mm_mul_ps(s0, vq));
#endif
                            }
                            const float dj = (v_d[j0 + jj] - g_exp * hsum_xmm(sk0)) * beta_val;
                            d_tile[jj] = dj;
                            attn_data[j0 + jj] = (g_exp * hsum_xmm(sq0) + dj * kq_dot) * scale;
                        }

                        // Pass 2: L1D-hot update s_out[j] = g_exp * s_out[j] + delta[j] * k_d
                        jj = 0;
                        for (; jj + 3 < n_tile; jj += 4) {
                            float * r0 = s_out + (j0 + jj + 0) * S_v;
                            float * r1 = s_out + (j0 + jj + 1) * S_v;
                            float * r2 = s_out + (j0 + jj + 2) * S_v;
                            float * r3 = s_out + (j0 + jj + 3) * S_v;
                            const __m128 vd0 = _mm_set1_ps(d_tile[jj + 0]);
                            const __m128 vd1 = _mm_set1_ps(d_tile[jj + 1]);
                            const __m128 vd2 = _mm_set1_ps(d_tile[jj + 2]);
                            const __m128 vd3 = _mm_set1_ps(d_tile[jj + 3]);

                            if (stagger_gdn) {
                                for (int64_t i = 0; i < S_v; i += 4) {
                                    const int64_t i0 = i;
                                    const int64_t i1 = (i + 16) & sv_mask;
                                    const int64_t i2 = (i + 32) & sv_mask;
                                    const int64_t i3 = (i + 48) & sv_mask;
                                    const __m128 s0 = _mm_mul_ps(vg, _mm_loadu_ps(r0 + i0));
                                    const __m128 s1 = _mm_mul_ps(vg, _mm_loadu_ps(r1 + i1));
                                    const __m128 s2 = _mm_mul_ps(vg, _mm_loadu_ps(r2 + i2));
                                    const __m128 s3 = _mm_mul_ps(vg, _mm_loadu_ps(r3 + i3));
#if defined(__FMA__)
                                    _mm_storeu_ps(r0 + i0, _mm_fmadd_ps(vd0, _mm_loadu_ps(k_d + i0), s0));
                                    _mm_storeu_ps(r1 + i1, _mm_fmadd_ps(vd1, _mm_loadu_ps(k_d + i1), s1));
                                    _mm_storeu_ps(r2 + i2, _mm_fmadd_ps(vd2, _mm_loadu_ps(k_d + i2), s2));
                                    _mm_storeu_ps(r3 + i3, _mm_fmadd_ps(vd3, _mm_loadu_ps(k_d + i3), s3));
#else
                                    _mm_storeu_ps(r0 + i0, _mm_add_ps(s0, _mm_mul_ps(vd0, _mm_loadu_ps(k_d + i0))));
                                    _mm_storeu_ps(r1 + i1, _mm_add_ps(s1, _mm_mul_ps(vd1, _mm_loadu_ps(k_d + i1))));
                                    _mm_storeu_ps(r2 + i2, _mm_add_ps(s2, _mm_mul_ps(vd2, _mm_loadu_ps(k_d + i2))));
                                    _mm_storeu_ps(r3 + i3, _mm_add_ps(s3, _mm_mul_ps(vd3, _mm_loadu_ps(k_d + i3))));
#endif
                                }
                            } else {
                                for (int64_t i = 0; i < S_v; i += 4) {
                                    const __m128 vk = _mm_loadu_ps(k_d + i);
                                    const __m128 s0 = _mm_mul_ps(vg, _mm_loadu_ps(r0 + i));
                                    const __m128 s1 = _mm_mul_ps(vg, _mm_loadu_ps(r1 + i));
                                    const __m128 s2 = _mm_mul_ps(vg, _mm_loadu_ps(r2 + i));
                                    const __m128 s3 = _mm_mul_ps(vg, _mm_loadu_ps(r3 + i));
#if defined(__FMA__)
                                    _mm_storeu_ps(r0 + i, _mm_fmadd_ps(vd0, vk, s0));
                                    _mm_storeu_ps(r1 + i, _mm_fmadd_ps(vd1, vk, s1));
                                    _mm_storeu_ps(r2 + i, _mm_fmadd_ps(vd2, vk, s2));
                                    _mm_storeu_ps(r3 + i, _mm_fmadd_ps(vd3, vk, s3));
#else
                                    _mm_storeu_ps(r0 + i, _mm_add_ps(s0, _mm_mul_ps(vd0, vk)));
                                    _mm_storeu_ps(r1 + i, _mm_add_ps(s1, _mm_mul_ps(vd1, vk)));
                                    _mm_storeu_ps(r2 + i, _mm_add_ps(s2, _mm_mul_ps(vd2, vk)));
                                    _mm_storeu_ps(r3 + i, _mm_add_ps(s3, _mm_mul_ps(vd3, vk)));
#endif
                                }
                            }
                        }
                        for (; jj < n_tile; ++jj) {
                            float * r0 = s_out + (j0 + jj) * S_v;
                            const __m128 vd0 = _mm_set1_ps(d_tile[jj]);
                            for (int64_t i = 0; i < S_v; i += 4) {
                                const __m128 vk = _mm_loadu_ps(k_d + i);
                                const __m128 s0 = _mm_mul_ps(vg, _mm_loadu_ps(r0 + i));
#if defined(__FMA__)
                                _mm_storeu_ps(r0 + i, _mm_fmadd_ps(vd0, vk, s0));
#else
                                _mm_storeu_ps(r0 + i, _mm_add_ps(s0, _mm_mul_ps(vd0, vk)));
#endif
                            }
                        }
                    }
                } else
#endif
                {
                    ggml_vec_scale_f32(S_v * S_v, s_out, g_exp);

                    // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
                    for (int64_t j = 0; j < S_v; ++j) {
                        float sum = 0.0f;
                        ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                        delta[j] = (v_d[j] - sum) * beta_val;
                    }

                    // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]
                    for (int64_t j = 0; j < S_v; ++j) {
                        ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
                    }

                    // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)
                    for (int64_t j = 0; j < S_v; ++j) {
                        float sum = 0.0f;
                        ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                        attn_data[j] = sum * scale;
                    }
                }
            }

            attn_data += S_v * H; // advance to next token

            if (K > 1) {
                const int64_t target_slot = n_tokens - 1 - t;
                if (target_slot >= 0 && target_slot < K) {
                    float * curr_state_o = state_out_base + target_slot * state_size_per_snap +
                                     (iv3 * H + iv1) * S_v * S_v;
                    memcpy(curr_state_o, s_out, S_v * S_v * sizeof(float));
                }
            }
        }
    }
}


static void ggml_compute_forward_gated_delta_net_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    ggml_tensor * V = dst->src[2];
    int64_t nr = V->ne[1] * V->ne[3];

    // disable for NUMA
    const bool disable_chunking = ggml_is_numa();

    int nth = params->nth;
    int ith = params->ith;

    // 4x chunks per thread
    int nth_scaled = nth * 4;
    int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
    int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

    if (nth == 1 || nchunk < nth || disable_chunking) {
      nchunk = nth;
    }

    const int64_t dr = (nr + nchunk - 1) / nchunk;

    if (nchunk <= nth) {
        if (ith < nchunk) {
            const int64_t ir0 = dr * ith;
            const int64_t ir1 = MIN(ir0 + dr, nr);
            if (ir0 < ir1) {
                ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);
            }
        }
        return;
    }

    if (ith == 0) {
      ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    int current_chunk = ith;

    while (current_chunk < nchunk) {
        const int64_t ir0 = dr * current_chunk;
        const int64_t ir1 = MIN(ir0 + dr, nr);

        ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);
        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}

void ggml_compute_forward_gated_delta_net(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gated_delta_net_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_dsv4_hc_comb

static void ggml_dsv4_hc_comb_norm_cols(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t idst = 0; idst < hc; ++idst) {
        float sum = eps;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_dsv4_hc_comb_norm_rows(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t isrc = 0; isrc < hc; ++isrc) {
        float sum = eps;
        for (int64_t idst = 0; idst < hc; ++idst) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t idst = 0; idst < hc; ++idst) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_compute_forward_dsv4_hc_comb_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc = 4;
    constexpr int64_t comb_offset = 2*hc;
    constexpr int64_t hc_mix_dim = (2 + hc)*hc;

    const int64_t n_tokens = mixes->ne[1];

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == hc);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);
    GGML_ASSERT(n_iter > 0);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t dr  = (n_tokens + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = MIN(it0 + dr, n_tokens);

    const float scale_comb = *(const float *) ((const char *) scale->data + 2*nbs0);

    for (int64_t it = it0; it < it1; ++it) {
        float comb[hc*hc];

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            float max = -INFINITY;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float xv = *(const float *) ((const char *) mixes->data + (comb_offset + idx)*nbm0 + it*nbm1);
                const float bv = *(const float *) ((const char *) base->data  + (comb_offset + idx)*nbb0);
                const float v = xv * scale_comb + bv;
                comb[idx] = v;
                max = MAX(max, v);
            }

            float sum = 0.0f;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float v = expf(comb[idx] - max);
                comb[idx] = v;
                sum += v;
            }

            const float inv_sum = 1.0f / sum;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                comb[idx] = comb[idx] * inv_sum + eps;
            }
        }

        ggml_dsv4_hc_comb_norm_cols(comb, eps);
        for (int32_t i = 1; i < n_iter; ++i) {
            ggml_dsv4_hc_comb_norm_rows(comb, eps);
            ggml_dsv4_hc_comb_norm_cols(comb, eps);
        }

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                *(float *) ((char *) dst->data + idst*nbd0 + isrc*nbd1 + it*nbd2) = comb[idx];
            }
        }
    }
}

void ggml_compute_forward_dsv4_hc_comb(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_comb_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_dsv4_hc_pre

static void ggml_compute_forward_dsv4_hc_pre_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == n_tokens);
    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_embd * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0 = ir % n_embd;
        const int64_t it = ir / n_embd;

        float sum = 0.0f;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float xv = *(const float *) ((const char *) x->data + i0*nbx0 + ih*nbx1 + it*nbx2);
            float wv;
            if (gated) {
                const float gv = *(const float *) ((const char *) weights->data + i0*nbw0 + ih*nbw1 + it*nbw2);
                wv = 1.0f / (1.0f + expf(-gv));
            } else {
                wv = *(const float *) ((const char *) weights->data + ih*nbw0 + it*nbw1);
            }
            sum += xv * wv;
        }

        *(float *) ((char *) dst->data + i0*nbd0 + it*nbd1) = scale * sum;
    }
}

void ggml_compute_forward_dsv4_hc_pre(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_pre_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_dsv4_hc_post

static void ggml_compute_forward_dsv4_hc_post_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(residual->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[2] == n_tokens);
    GGML_ASSERT(post->ne[0] == hc);
    GGML_ASSERT(post->ne[1] == n_tokens);

    // comb == NULL: identity mixing, each stream keeps its own residual
    size_t nbc0 = 0;
    size_t nbc1 = 0;
    size_t nbc2 = 0;
    if (comb) {
        GGML_ASSERT(comb->type == GGML_TYPE_F32);
        GGML_ASSERT(comb->ne[0] == hc);
        GGML_ASSERT(comb->ne[1] == hc);
        GGML_ASSERT(comb->ne[2] == n_tokens);
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_embd * hc * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0     = ir % n_embd;
        const int64_t idst   = (ir / n_embd) % hc;
        const int64_t it     = ir / (n_embd * hc);

        const float xv = *(const float *) ((const char *) x->data    + i0*nbx0 + it*nbx1);
        const float pv = *(const float *) ((const char *) post->data + idst*nbp0 + it*nbp1);

        float sum = xv * pv;
        if (comb) {
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const float rv = *(const float *) ((const char *) residual->data + i0*nbr0 + isrc*nbr1 + it*nbr2);
                const float cv = *(const float *) ((const char *) comb->data     + idst*nbc0 + isrc*nbc1 + it*nbc2);
                sum += rv * cv;
            }
        } else {
            sum += *(const float *) ((const char *) residual->data + i0*nbr0 + idst*nbr1 + it*nbr2);
        }

        *(float *) ((char *) dst->data + i0*nbd0 + idst*nbd1 + it*nbd2) = sum;
    }
}

void ggml_compute_forward_dsv4_hc_post(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_post_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_kvarn_store

static constexpr int KVAR_N_GROUP = 128;
static constexpr int KVAR_N_OP_PARAM_BITS = 0;
static constexpr int KVAR_N_OP_PARAM_ITERS = 1;
static constexpr int KVAR_N_OP_PARAM_MAT_VALUE = 1;
static constexpr int KVAR_N_OP_PARAM_STORE_VALUE = 2;
static constexpr int KVAR_N_OP_PARAM_MAT_STREAM_START = 2;
static constexpr int KVAR_N_OP_PARAM_MAT_N_STREAM = 3;
static constexpr int KVAR_N_OP_PARAM_STORE_SWA = 4;
static constexpr int KVAR_N_OP_PARAM_HEAD_SLICES = 5;
static constexpr int KVAR_N_OP_PARAM_MAT_EMIT_ROTATED = 4;
static constexpr int KVAR_N_OP_PARAM_MAT_SWA = 6;
static constexpr int KVAR_N_OP_PARAM_STAGE_GROUPS = 7;
static constexpr int KVAR_N_OP_PARAM_TAIL_GROUPS = 8;
static constexpr int KVAR_N_OP_PARAM_EAGER_RECORDS = 9;
static constexpr int KVAR_N_OP_PARAM_READ_INDIRECT = 10;
static inline int64_t kvarn_cpu_index_payload(int64_t encoded) {
    return encoded < -1 ? -(encoded + 2) : encoded;
}

static inline int64_t kvarn_cpu_read_cell(
        int64_t encoded, bool read_indirect, bool swa, bool & staged,
        int64_t * assigned_slot = nullptr) {
    GGML_UNUSED(read_indirect);
    staged = !swa && encoded < -1;
    const uint64_t payload = uint64_t(kvarn_cpu_index_payload(encoded));
    if (assigned_slot != nullptr) {
        const uint32_t packed = uint32_t(payload >> 32u);
        *assigned_slot = swa || packed == 0 ? -1 : int64_t(packed - 1u);
    }
    return int64_t(uint32_t(payload));
}

static inline int64_t kvarn_cpu_swa_stream(int64_t encoded) {
    return int64_t(uint64_t(encoded) >> 32u);
}

#if GGML_WUKONG_FA_AVX1_F16C_FMA
// Piledriver (bdver2) silicon splits 256-bit ymm stores into 18-21 cycle microcode ops;
// always emit paired 128-bit xmm stores (1 cycle throughput each).
static inline void wukong_store128_ps(float * dst, __m256 v) {
    _mm_store_ps(dst + 0, _mm256_castps256_ps128(v));
#if defined(__clang__) || defined(__GNUC__)
    __asm__ volatile("" : "+m"(*(float (*)[8]) dst));
#endif
    _mm_store_ps(dst + 4, _mm256_extractf128_ps(v, 1));
}

static inline void wukong_storeu128_ps(float * dst, __m256 v) {
    _mm_storeu_ps(dst + 0, _mm256_castps256_ps128(v));
#if defined(__clang__) || defined(__GNUC__)
    __asm__ volatile("" : "+m"(*(float (*)[8]) dst));
#endif
    _mm_storeu_ps(dst + 4, _mm256_extractf128_ps(v, 1));
}

template <int BITS>
static inline void kvarn_cpu_unpack8_xmm_t(const uint8_t * ptr, __m128 & flo, __m128 & fhi) {
    if constexpr (BITS == 4) {
        uint32_t w;
        memcpy(&w, ptr, sizeof(w));
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i vw  = _mm_cvtsi32_si128((int) w);
        const __m128i ev  = _mm_and_si128(vw, m0f);
        const __m128i od  = _mm_and_si128(_mm_srli_epi16(vw, 4), m0f);
        const __m128i b07 = _mm_unpacklo_epi8(ev, od);
        flo = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(b07));
        fhi = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b07, 4)));
    } else if constexpr (BITS == 8) {
        const __m128i b07 = _mm_loadl_epi64((const __m128i *) ptr);
        flo = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(b07));
        fhi = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b07, 4)));
    } else if constexpr (BITS == 2) {
        uint16_t w;
        memcpy(&w, ptr, sizeof(w));
        const int b0 = w & 0xFF;
        const int b1 = (w >> 8) & 0xFF;
        const __m128i raw = _mm_set_epi16(
            (short) b1, (short) b1, (short) b1, (short) b1,
            (short) b0, (short) b0, (short) b0, (short) b0);
        const __m128i mul = _mm_set_epi16(1, 4, 16, 64, 1, 4, 16, 64);
        const __m128i q16 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(raw, mul), 6), _mm_set1_epi16(3));
        flo = _mm_cvtepi32_ps(_mm_cvtepu16_epi32(q16));
        fhi = _mm_cvtepi32_ps(_mm_cvtepu16_epi32(_mm_srli_si128(q16, 8)));
    } else if constexpr (BITS == 3) {
        uint32_t w = 0;
        memcpy(&w, ptr, 3);
        const __m128i m3  = _mm_set1_epi32(7);
        const __m128i mul = _mm_set_epi32(1, 8, 64, 512);
        const __m128i vlo = _mm_shuffle_epi32(_mm_cvtsi32_si128((int) (w & 0xFFFu)), 0);
        const __m128i vhi = _mm_shuffle_epi32(_mm_cvtsi32_si128((int) ((w >> 12) & 0xFFFu)), 0);
        flo = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(_mm_mullo_epi32(vlo, mul), 9), m3));
        fhi = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(_mm_mullo_epi32(vhi, mul), 9), m3));
    } else if constexpr (BITS == 5) {
        uint64_t w = 0;
        memcpy(&w, ptr, 5);
        const uint64_t p0 = (w & 0x3FFull) | (((w >> 10) & 0x3FFull) << 32);
        const uint64_t p1 = ((w >> 20) & 0x3FFull) | (((w >> 30) & 0x3FFull) << 32);
        const __m128i m5  = _mm_set1_epi32(0x1F);
        const __m128i mul = _mm_set_epi32(1, 32, 1, 32);
        const __m128i vlo = _mm_shuffle_epi32(_mm_cvtsi64_si128((long long) p0), _MM_SHUFFLE(1, 1, 0, 0));
        const __m128i vhi = _mm_shuffle_epi32(_mm_cvtsi64_si128((long long) p1), _MM_SHUFFLE(1, 1, 0, 0));
        flo = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(_mm_mullo_epi32(vlo, mul), 5), m5));
        fhi = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(_mm_mullo_epi32(vhi, mul), 5), m5));
    } else {
        uint64_t w = 0;
        memcpy(&w, ptr, 6);
        const uint64_t p0 = (w & 0xFFFull) | (((w >> 12) & 0xFFFull) << 32);
        const uint64_t p1 = ((w >> 24) & 0xFFFull) | (((w >> 36) & 0xFFFull) << 32);
        const __m128i m6  = _mm_set1_epi32(0x3F);
        const __m128i mul = _mm_set_epi32(1, 64, 1, 64);
        const __m128i vlo = _mm_shuffle_epi32(_mm_cvtsi64_si128((long long) p0), _MM_SHUFFLE(1, 1, 0, 0));
        const __m128i vhi = _mm_shuffle_epi32(_mm_cvtsi64_si128((long long) p1), _MM_SHUFFLE(1, 1, 0, 0));
        flo = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(_mm_mullo_epi32(vlo, mul), 6), m6));
        fhi = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(_mm_mullo_epi32(vhi, mul), 6), m6));
    }
}

static inline void kvarn_cpu_unpack8_xmm(const uint8_t * ptr, int bits, __m128 & flo, __m128 & fhi) {
    switch (bits) {
        case 4: kvarn_cpu_unpack8_xmm_t<4>(ptr, flo, fhi); return;
        case 8: kvarn_cpu_unpack8_xmm_t<8>(ptr, flo, fhi); return;
        case 2: kvarn_cpu_unpack8_xmm_t<2>(ptr, flo, fhi); return;
        case 3: kvarn_cpu_unpack8_xmm_t<3>(ptr, flo, fhi); return;
        case 5: kvarn_cpu_unpack8_xmm_t<5>(ptr, flo, fhi); return;
        default: kvarn_cpu_unpack8_xmm_t<6>(ptr, flo, fhi); return;
    }
}

template <int BITS>
static inline __m256 kvarn_cpu_unpack8_ps_t(const uint8_t * ptr) {
    __m128 flo, fhi;
    kvarn_cpu_unpack8_xmm_t<BITS>(ptr, flo, fhi);
    return _mm256_set_m128(fhi, flo);
}

static inline __m256 kvarn_cpu_unpack8_ps(const uint8_t * ptr, int bits) {
    __m128 flo, fhi;
    kvarn_cpu_unpack8_xmm(ptr, bits, flo, fhi);
    return _mm256_set_m128(fhi, flo);
}

static inline void kvarn_cpu_hadamard_64_avx(__m256 v[8], const float * in) {
    for (int i = 0; i < 8; ++i) {
        v[i] = _mm256_loadu_ps(in + i * 8);
    }
    const __m256 sgn1 = _mm256_set_ps(-1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f);
    for (int i = 0; i < 8; ++i) {
        const __m256 sw = _mm256_permute_ps(v[i], _MM_SHUFFLE(2, 3, 0, 1));
        v[i] = _mm256_fmadd_ps(v[i], sgn1, sw);
    }
    const __m256 sgn2 = _mm256_set_ps(-1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f);
    for (int i = 0; i < 8; ++i) {
        const __m256 sw = _mm256_permute_ps(v[i], _MM_SHUFFLE(1, 0, 3, 2));
        v[i] = _mm256_fmadd_ps(v[i], sgn2, sw);
    }
    const __m256 sgn4 = _mm256_set_ps(-1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f);
    for (int i = 0; i < 8; ++i) {
        const __m256 sw = _mm256_permute2f128_ps(v[i], v[i], 0x01);
        v[i] = _mm256_fmadd_ps(v[i], sgn4, sw);
    }
    for (int stride = 1; stride < 8; stride <<= 1) {
        for (int base = 0; base < 8; base += 2 * stride) {
            for (int i = 0; i < stride; ++i) {
                const __m256 a = v[base + i];
                const __m256 b = v[base + stride + i];
                v[base + i]          = _mm256_add_ps(a, b);
                v[base + stride + i] = _mm256_sub_ps(a, b);
            }
        }
    }
}
#endif

static void kvarn_cpu_hadamard_n(float * values, int width) {
    GGML_ASSERT(width == 64 || width == KVAR_N_GROUP);
#if GGML_WUKONG_FA_AVX1_F16C_FMA
    if (width == 64) {
        __m256 v[8];
        kvarn_cpu_hadamard_64_avx(v, values);
        const __m256 vs = _mm256_set1_ps(0.125f);
        for (int i = 0; i < 8; ++i) {
            wukong_storeu128_ps(values + i * 8, _mm256_mul_ps(v[i], vs));
        }
        return;
    }
    if (width == KVAR_N_GROUP) {
        __m256 lo[8];
        __m256 hi[8];
        kvarn_cpu_hadamard_64_avx(lo, values);
        kvarn_cpu_hadamard_64_avx(hi, values + 64);
        const __m256 vs = _mm256_set1_ps(0.08838834764831845f);
        for (int i = 0; i < 8; ++i) {
            const __m256 a = lo[i];
            const __m256 b = hi[i];
            wukong_storeu128_ps(values + i * 8,      _mm256_mul_ps(_mm256_add_ps(a, b), vs));
            wukong_storeu128_ps(values + 64 + i * 8, _mm256_mul_ps(_mm256_sub_ps(a, b), vs));
        }
        return;
    }
#endif
    for (int stride = 1; stride < width; stride *= 2) {
        for (int base = 0; base < width; base += 2 * stride) {
            for (int i = 0; i < stride; ++i) {
                const float a = values[base + i];
                const float b = values[base + stride + i];
                values[base + i] = a + b;
                values[base + stride + i] = a - b;
            }
        }
    }
    const float scale = width == 64 ? 0.125f : 0.08838834764831845f;
    for (int i = 0; i < width; ++i) {
        values[i] *= scale;
    }
}

static void kvarn_cpu_hadamard_head(
        std::array<std::array<float, KVAR_N_GROUP>, 4> & values,
        int head_slices,
        int record_dim = KVAR_N_GROUP) {
    GGML_ASSERT(head_slices == 1 || head_slices == 2 || head_slices == 4);
    GGML_ASSERT((record_dim == 64 && head_slices == 1) || record_dim == KVAR_N_GROUP);

    for (int slice = 0; slice < head_slices; ++slice) {
        kvarn_cpu_hadamard_n(values[slice].data(), record_dim);
    }
    if (head_slices == 1) {
        return;
    }

    const float scale = head_slices == 2 ? 0.7071067811865475f : 0.5f;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
    const __m256 vsc = _mm256_set1_ps(scale);
    if (head_slices == 2) {
        for (int d = 0; d < KVAR_N_GROUP; d += 8) {
            const __m256 x0 = _mm256_loadu_ps(values[0].data() + d);
            const __m256 x1 = _mm256_loadu_ps(values[1].data() + d);
            wukong_storeu128_ps(values[0].data() + d, _mm256_mul_ps(_mm256_add_ps(x0, x1), vsc));
            wukong_storeu128_ps(values[1].data() + d, _mm256_mul_ps(_mm256_sub_ps(x0, x1), vsc));
        }
        return;
    }
    if (head_slices == 4) {
        for (int d = 0; d < KVAR_N_GROUP; d += 8) {
            const __m256 x0 = _mm256_loadu_ps(values[0].data() + d);
            const __m256 x1 = _mm256_loadu_ps(values[1].data() + d);
            const __m256 x2 = _mm256_loadu_ps(values[2].data() + d);
            const __m256 x3 = _mm256_loadu_ps(values[3].data() + d);
            const __m256 a0 = _mm256_add_ps(x0, x1);
            const __m256 a1 = _mm256_sub_ps(x0, x1);
            const __m256 a2 = _mm256_add_ps(x2, x3);
            const __m256 a3 = _mm256_sub_ps(x2, x3);
            wukong_storeu128_ps(values[0].data() + d, _mm256_mul_ps(_mm256_add_ps(a0, a2), vsc));
            wukong_storeu128_ps(values[1].data() + d, _mm256_mul_ps(_mm256_add_ps(a1, a3), vsc));
            wukong_storeu128_ps(values[2].data() + d, _mm256_mul_ps(_mm256_sub_ps(a0, a2), vsc));
            wukong_storeu128_ps(values[3].data() + d, _mm256_mul_ps(_mm256_sub_ps(a1, a3), vsc));
        }
        return;
    }
#endif
    for (int d = 0; d < KVAR_N_GROUP; ++d) {
        std::array<float, 4> x = {};
        for (int slice = 0; slice < head_slices; ++slice) {
            x[slice] = values[slice][d];
        }
        for (int stride = 1; stride < head_slices; stride <<= 1) {
            for (int base = 0; base < head_slices; base += 2 * stride) {
                for (int i = 0; i < stride; ++i) {
                    const float a = x[base + i];
                    const float b = x[base + stride + i];
                    x[base + i] = a + b;
                    x[base + stride + i] = a - b;
                }
            }
        }
        for (int slice = 0; slice < head_slices; ++slice) {
            values[slice][d] = x[slice] * scale;
        }
    }
}

void ggml_compute_forward_kvarn_wht(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    GGML_ASSERT(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16 || src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == src->type);

    int head_width;
    memcpy(&head_width, dst->op_params, sizeof(int));
    GGML_ASSERT(head_width == 64 || head_width == 128 || head_width == 256 || head_width == 512);
    const int record_dim = head_width == 64 ? 64 : KVAR_N_GROUP;
    const int head_slices = head_width / record_dim;

    const int64_t n_total = ggml_nelements(src);
    GGML_ASSERT(n_total % head_width == 0);
    const int64_t n_groups = n_total / head_width;
    const auto load = [&](int64_t index) {
        switch (src->type) {
            case GGML_TYPE_F32:  return ((const float *) src->data)[index];
            case GGML_TYPE_F16:  return ggml_fp16_to_fp32(((const ggml_fp16_t *) src->data)[index]);
            case GGML_TYPE_BF16: return ggml_bf16_to_fp32(((const ggml_bf16_t *) src->data)[index]);
            default:             GGML_ABORT("unsupported KVarN WHT input type");
        }
    };
    const auto store = [&](int64_t index, float value) {
        switch (dst->type) {
            case GGML_TYPE_F32:  ((float *) dst->data)[index] = value; break;
            case GGML_TYPE_F16:  ((ggml_fp16_t *) dst->data)[index] = ggml_fp32_to_fp16(value); break;
            case GGML_TYPE_BF16: ((ggml_bf16_t *) dst->data)[index] = ggml_fp32_to_bf16(value); break;
            default:             GGML_ABORT("unsupported KVarN WHT output type");
        }
    };

    const int64_t ith = params->ith;
    const int64_t nth = params->nth;
    const int64_t grp_start = (n_groups * ith) / nth;
    const int64_t grp_end = (n_groups * (ith + 1)) / nth;

#if GGML_WUKONG_FA_AVX1_F16C_FMA
    if (src->type == GGML_TYPE_F16 || src->type == GGML_TYPE_F32) {
        if (head_slices == 1 && record_dim == 64) {
            const __m256 vs = _mm256_set1_ps(0.125f);
            for (int64_t g = grp_start; g < grp_end; ++g) {
                alignas(32) float buf[64];
                if (src->type == GGML_TYPE_F32) {
                    const float * sp = (const float *) src->data + g * 64;
                    __m256 v[8];
                    kvarn_cpu_hadamard_64_avx(v, sp);
                    float * dp = (float *) dst->data + g * 64;
                    for (int i = 0; i < 8; ++i) wukong_storeu128_ps(dp + i * 8, _mm256_mul_ps(v[i], vs));
                } else {
                    const ggml_fp16_t * sp = (const ggml_fp16_t *) src->data + g * 64;
                    for (int i = 0; i < 8; ++i) wukong_store128_ps(buf + i * 8, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (sp + i * 8))));
                    __m256 v[8];
                    kvarn_cpu_hadamard_64_avx(v, buf);
                    ggml_fp16_t * dp = (ggml_fp16_t *) dst->data + g * 64;
                    for (int i = 0; i < 8; ++i) {
                        _mm_storeu_si128((__m128i *) (dp + i * 8), _mm256_cvtps_ph(_mm256_mul_ps(v[i], vs), _MM_FROUND_TO_NEAREST_INT));
                    }
                }
            }
            return;
        }
        if (head_slices == 1 && record_dim == KVAR_N_GROUP) {
            const __m256 vs = _mm256_set1_ps(0.08838834764831845f);
            for (int64_t g = grp_start; g < grp_end; ++g) {
                alignas(32) float buf[128];
                __m256 lo[8], hi[8];
                if (src->type == GGML_TYPE_F32) {
                    const float * sp = (const float *) src->data + g * 128;
                    kvarn_cpu_hadamard_64_avx(lo, sp);
                    kvarn_cpu_hadamard_64_avx(hi, sp + 64);
                    float * dp = (float *) dst->data + g * 128;
                    for (int i = 0; i < 8; ++i) {
                        wukong_storeu128_ps(dp + i * 8,      _mm256_mul_ps(_mm256_add_ps(lo[i], hi[i]), vs));
                        wukong_storeu128_ps(dp + 64 + i * 8, _mm256_mul_ps(_mm256_sub_ps(lo[i], hi[i]), vs));
                    }
                } else {
                    const ggml_fp16_t * sp = (const ggml_fp16_t *) src->data + g * 128;
                    for (int i = 0; i < 16; ++i) wukong_store128_ps(buf + i * 8, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (sp + i * 8))));
                    kvarn_cpu_hadamard_64_avx(lo, buf);
                    kvarn_cpu_hadamard_64_avx(hi, buf + 64);
                    ggml_fp16_t * dp = (ggml_fp16_t *) dst->data + g * 128;
                    for (int i = 0; i < 8; ++i) {
                        _mm_storeu_si128((__m128i *) (dp + i * 8),      _mm256_cvtps_ph(_mm256_mul_ps(_mm256_add_ps(lo[i], hi[i]), vs), _MM_FROUND_TO_NEAREST_INT));
                        _mm_storeu_si128((__m128i *) (dp + 64 + i * 8), _mm256_cvtps_ph(_mm256_mul_ps(_mm256_sub_ps(lo[i], hi[i]), vs), _MM_FROUND_TO_NEAREST_INT));
                    }
                }
            }
            return;
        }
        if ((head_slices == 2 || head_slices == 4) && record_dim == KVAR_N_GROUP) {
            const __m256 vs = _mm256_set1_ps(head_slices == 2 ? 0.0625f : 0.04419417382415922f);
            for (int64_t g = grp_start; g < grp_end; ++g) {
                alignas(32) float buf[4][128];
                __m256 sl_lo[4][8], sl_hi[4][8];
                if (src->type == GGML_TYPE_F32) {
                    const float * sp = (const float *) src->data + g * head_width;
                    for (int s = 0; s < head_slices; ++s) {
                        kvarn_cpu_hadamard_64_avx(sl_lo[s], sp + s * 128);
                        kvarn_cpu_hadamard_64_avx(sl_hi[s], sp + s * 128 + 64);
                    }
                } else {
                    const ggml_fp16_t * sp = (const ggml_fp16_t *) src->data + g * head_width;
                    for (int s = 0; s < head_slices; ++s) {
                        for (int i = 0; i < 16; ++i) {
                            wukong_store128_ps(buf[s] + i * 8, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (sp + s * 128 + i * 8))));
                        }
                        kvarn_cpu_hadamard_64_avx(sl_lo[s], buf[s]);
                        kvarn_cpu_hadamard_64_avx(sl_hi[s], buf[s] + 64);
                    }
                }
                const auto emit_8 = [&](int out_off, __m256 v) {
                    const __m256 scaled = _mm256_mul_ps(v, vs);
                    if (dst->type == GGML_TYPE_F32) {
                        wukong_storeu128_ps((float *) dst->data + g * head_width + out_off, scaled);
                    } else {
                        _mm_storeu_si128((__m128i *) ((ggml_fp16_t *) dst->data + g * head_width + out_off),
                            _mm256_cvtps_ph(scaled, _MM_FROUND_TO_NEAREST_INT));
                    }
                };
                if (head_slices == 2) {
                    for (int i = 0; i < 8; ++i) {
                        const __m256 l0 = _mm256_add_ps(sl_lo[0][i], sl_hi[0][i]);
                        const __m256 h0 = _mm256_sub_ps(sl_lo[0][i], sl_hi[0][i]);
                        const __m256 l1 = _mm256_add_ps(sl_lo[1][i], sl_hi[1][i]);
                        const __m256 h1 = _mm256_sub_ps(sl_lo[1][i], sl_hi[1][i]);
                        emit_8(0 * 128 + i * 8,      _mm256_add_ps(l0, l1));
                        emit_8(0 * 128 + 64 + i * 8, _mm256_add_ps(h0, h1));
                        emit_8(1 * 128 + i * 8,      _mm256_sub_ps(l0, l1));
                        emit_8(1 * 128 + 64 + i * 8, _mm256_sub_ps(h0, h1));
                    }
                } else {
                    for (int i = 0; i < 8; ++i) {
                        const __m256 l0 = _mm256_add_ps(sl_lo[0][i], sl_hi[0][i]);
                        const __m256 l1 = _mm256_add_ps(sl_lo[1][i], sl_hi[1][i]);
                        const __m256 l2 = _mm256_add_ps(sl_lo[2][i], sl_hi[2][i]);
                        const __m256 l3 = _mm256_add_ps(sl_lo[3][i], sl_hi[3][i]);
                        const __m256 la0 = _mm256_add_ps(l0, l1), la1 = _mm256_sub_ps(l0, l1);
                        const __m256 la2 = _mm256_add_ps(l2, l3), la3 = _mm256_sub_ps(l2, l3);
                        emit_8(0 * 128 + i * 8, _mm256_add_ps(la0, la2));
                        emit_8(1 * 128 + i * 8, _mm256_add_ps(la1, la3));
                        emit_8(2 * 128 + i * 8, _mm256_sub_ps(la0, la2));
                        emit_8(3 * 128 + i * 8, _mm256_sub_ps(la1, la3));

                        const __m256 h0 = _mm256_sub_ps(sl_lo[0][i], sl_hi[0][i]);
                        const __m256 h1 = _mm256_sub_ps(sl_lo[1][i], sl_hi[1][i]);
                        const __m256 h2 = _mm256_sub_ps(sl_lo[2][i], sl_hi[2][i]);
                        const __m256 h3 = _mm256_sub_ps(sl_lo[3][i], sl_hi[3][i]);
                        const __m256 ha0 = _mm256_add_ps(h0, h1), ha1 = _mm256_sub_ps(h0, h1);
                        const __m256 ha2 = _mm256_add_ps(h2, h3), ha3 = _mm256_sub_ps(h2, h3);
                        emit_8(0 * 128 + 64 + i * 8, _mm256_add_ps(ha0, ha2));
                        emit_8(1 * 128 + 64 + i * 8, _mm256_add_ps(ha1, ha3));
                        emit_8(2 * 128 + 64 + i * 8, _mm256_sub_ps(ha0, ha2));
                        emit_8(3 * 128 + 64 + i * 8, _mm256_sub_ps(ha1, ha3));
                    }
                }
            }
            return;
        }
    }
#endif

    for (int64_t g = grp_start; g < grp_end; ++g) {
        std::array<std::array<float, KVAR_N_GROUP>, 4> values = {};
        for (int slice = 0; slice < head_slices; ++slice) {
            for (int d = 0; d < record_dim; ++d) {
                values[slice][d] = load(g * head_width + slice * record_dim + d);
            }
        }

        kvarn_cpu_hadamard_head(values, head_slices, record_dim);

        for (int slice = 0; slice < head_slices; ++slice) {
            for (int d = 0; d < record_dim; ++d) {
                store(g * head_width + slice * record_dim + d, values[slice][d]);
            }
        }
    }
}

static void kvarn_cpu_col_stds(const float * tile, int rows, int cols, float * out_std) {
    alignas(32) float sum[KVAR_N_GROUP] = {};
    alignas(32) float sum_sq[KVAR_N_GROUP] = {};
    const float inv_n = 1.0f / float(rows);
    const float inv_nm1 = 1.0f / float(rows - 1);
#if GGML_WUKONG_FA_AVX1_F16C_FMA
    for (int r = 0; r < rows; ++r) {
        const float * row = tile + r * cols;
        for (int c = 0; c < cols; c += 8) {
            const __m256 x = _mm256_load_ps(row + c);
            _mm256_store_ps(sum + c,    _mm256_add_ps(_mm256_load_ps(sum + c), x));
            _mm256_store_ps(sum_sq + c, _mm256_fmadd_ps(x, x, _mm256_load_ps(sum_sq + c)));
        }
    }
    const __m256 v_inv_n   = _mm256_set1_ps(inv_n);
    const __m256 v_inv_nm1 = _mm256_set1_ps(inv_nm1);
    const __m256 v_zero    = _mm256_setzero_ps();
    for (int c = 0; c < cols; c += 8) {
        const __m256 s  = _mm256_load_ps(sum + c);
        const __m256 ss = _mm256_load_ps(sum_sq + c);
        // var = max(0, (ss - s * s * inv_n) * inv_nm1)
        const __m256 num = _mm256_fnmadd_ps(_mm256_mul_ps(s, s), v_inv_n, ss);
        const __m256 var = _mm256_max_ps(v_zero, _mm256_mul_ps(num, v_inv_nm1));
        _mm256_store_ps(out_std + c, _mm256_sqrt_ps(var));
    }
#else
    for (int r = 0; r < rows; ++r) {
        const float * row = tile + r * cols;
        for (int c = 0; c < cols; ++c) {
            const float x = row[c];
            sum[c] += x;
            sum_sq[c] += x * x;
        }
    }
    for (int c = 0; c < cols; ++c) {
        const double mean = double(sum[c]) * inv_n;
        out_std[c] = float(std::sqrt(std::max(0.0, (double(sum_sq[c]) - double(rows) * mean * mean) * inv_nm1)));
    }
#endif
}

static void kvarn_cpu_row_stds(const float * tile, int rows, int cols, float * out_std) {
    const float inv_n = 1.0f / float(cols);
    const float inv_nm1 = 1.0f / float(cols - 1);
    for (int r = 0; r < rows; ++r) {
        const float * row = tile + r * cols;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
        __m256 vs  = _mm256_setzero_ps();
        __m256 vss = _mm256_setzero_ps();
        for (int c = 0; c < cols; c += 8) {
            const __m256 x = _mm256_load_ps(row + c);
            vs  = _mm256_add_ps(vs, x);
            vss = _mm256_fmadd_ps(x, x, vss);
        }
        const __m128 s4  = _mm_add_ps(_mm256_castps256_ps128(vs),  _mm256_extractf128_ps(vs, 1));
        const __m128 ss4 = _mm_add_ps(_mm256_castps256_ps128(vss), _mm256_extractf128_ps(vss, 1));
        __m128 hs  = _mm_hadd_ps(s4, s4);   hs  = _mm_hadd_ps(hs, hs);
        __m128 hss = _mm_hadd_ps(ss4, ss4); hss = _mm_hadd_ps(hss, hss);
        const float s  = _mm_cvtss_f32(hs);
        const float ss = _mm_cvtss_f32(hss);
        const float var = std::max(0.0f, (ss - s * s * inv_n) * inv_nm1);
        out_std[r] = std::sqrt(var);
#else
        double s = 0.0, ss = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double x = row[c];
            s += x;
            ss += x * x;
        }
        const double mean = s * inv_n;
        out_std[r] = float(std::sqrt(std::max(0.0, (ss - double(cols) * mean * mean) * inv_nm1)));
#endif
    }
}

static float kvarn_cpu_imbalance_from_stds(const float * col_std, int cols, const float * row_std, int rows) {
    float col_min = std::numeric_limits<float>::infinity();
    float col_max = 0.0f;
    float row_min = std::numeric_limits<float>::infinity();
    float row_max = 0.0f;
    for (int c = 0; c < cols; ++c) {
        col_min = std::min(col_min, col_std[c]);
        col_max = std::max(col_max, col_std[c]);
    }
    for (int r = 0; r < rows; ++r) {
        row_min = std::min(row_min, row_std[r]);
        row_max = std::max(row_max, row_std[r]);
    }
    return col_max / std::max(col_min, 1e-8f) + row_max / std::max(row_min, 1e-8f);
}

static void kvarn_cpu_variance_normalize(
        const float * tile,
        int rows,
        int cols,
        int iterations,
        float * balanced,
        float * s_col_best,
        float * s_row_best) {
    alignas(32) float log_s_col[KVAR_N_GROUP] = {};
    alignas(32) float log_s_row[KVAR_N_GROUP] = {};
    alignas(32) float inv_col[KVAR_N_GROUP];
    alignas(32) float inv_row[KVAR_N_GROUP];
    alignas(32) float col_std[KVAR_N_GROUP];
    alignas(32) float row_std[KVAR_N_GROUP];
    struct tls_vn_buf { alignas(32) float cur[KVAR_N_GROUP * KVAR_N_GROUP]; };
    static thread_local tls_vn_buf tls_vn;
    float * cur = tls_vn.cur;
    memcpy(cur, tile, size_t(rows) * cols * sizeof(float));

    for (int c = 0; c < cols; ++c) { s_col_best[c] = 1.0f; inv_col[c] = 1.0f; }
    for (int r = 0; r < rows; ++r) { s_row_best[r] = 1.0f; inv_row[r] = 1.0f; }
    kvarn_cpu_col_stds(cur, rows, cols, col_std);
    kvarn_cpu_row_stds(cur, rows, cols, row_std);
    float imbalance_best = kvarn_cpu_imbalance_from_stds(col_std, cols, row_std, rows);

    auto rebuild = [&]() {
        for (int r = 0; r < rows; ++r) {
            const float ir = inv_row[r];
            const float * trow = tile + r * cols;
            float * crow = cur + r * cols;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
            const __m256 vir = _mm256_set1_ps(ir);
            for (int c = 0; c < cols; c += 8) {
                const __m256 vt = _mm256_load_ps(trow + c);
                const __m256 vc = _mm256_load_ps(inv_col + c);
                _mm256_store_ps(crow + c, _mm256_mul_ps(vt, _mm256_mul_ps(vc, vir)));
            }
#else
            for (int c = 0; c < cols; ++c) {
                crow[c] = trow[c] * (inv_col[c] * ir);
            }
#endif
        }
    };

    for (int iter = 0; iter < iterations; ++iter) {
        kvarn_cpu_col_stds(cur, rows, cols, col_std);
        for (int c = 0; c < cols; ++c) {
            const float std_v = std::clamp(col_std[c], 1e-3f, 1e3f);
            log_s_col[c] = std::clamp(log_s_col[c] + std::log(std_v), -0.3f, 10.0f);
            inv_col[c] = std::exp(-log_s_col[c]);
        }
        rebuild();
        kvarn_cpu_row_stds(cur, rows, cols, row_std);
        for (int r = 0; r < rows; ++r) {
            const float std_v = std::clamp(row_std[r], 1e-3f, 1e3f);
            log_s_row[r] = std::clamp(log_s_row[r] + std::log(std_v), -0.3f, 10.0f);
            inv_row[r] = std::exp(-log_s_row[r]);
        }
        rebuild();

        kvarn_cpu_col_stds(cur, rows, cols, col_std);
        kvarn_cpu_row_stds(cur, rows, cols, row_std);
        const float imbalance = kvarn_cpu_imbalance_from_stds(col_std, cols, row_std, rows);
        if (imbalance <= imbalance_best) {
            imbalance_best = imbalance;
            for (int c = 0; c < cols; ++c) {
                s_col_best[c] = 1.0f / inv_col[c];
            }
            for (int r = 0; r < rows; ++r) {
                s_row_best[r] = 1.0f / inv_row[r];
            }
        }
    }

    for (int c = 0; c < cols; ++c) inv_col[c] = 1.0f / s_col_best[c];
    for (int r = 0; r < rows; ++r) inv_row[r] = 1.0f / s_row_best[r];
    for (int r = 0; r < rows; ++r) {
        const float ir = inv_row[r];
        const float * trow = tile + r * cols;
        float * brow = balanced + r * cols;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
        const __m256 vir = _mm256_set1_ps(ir);
        for (int c = 0; c < cols; c += 8) {
            const __m256 vt = _mm256_load_ps(trow + c);
            const __m256 vc = _mm256_load_ps(inv_col + c);
            _mm256_store_ps(brow + c, _mm256_mul_ps(vt, _mm256_mul_ps(vc, vir)));
        }
#else
        for (int c = 0; c < cols; ++c) {
            brow[c] = trow[c] * (inv_col[c] * ir);
        }
#endif
    }
}

static void kvarn_cpu_pack_raw(const uint8_t * values, size_t n_values, int bits, uint8_t * payload) {
    const size_t payload_bytes = (n_values * size_t(bits) + 7) / 8;
    if (bits == 4 && (n_values & 1u) == 0) {
        const size_t n2 = n_values / 2;
        for (size_t i = 0; i < n2; ++i) {
            payload[i] = uint8_t((values[2 * i] & 0x0Fu) | ((values[2 * i + 1] & 0x0Fu) << 4));
        }
        return;
    }
    memset(payload, 0, payload_bytes);
    for (size_t i = 0; i < n_values; ++i) {
        const size_t bit_offset = i * size_t(bits);
        for (int bit = 0; bit < bits; ++bit) {
            const size_t dst_bit = bit_offset + size_t(bit);
            payload[dst_bit / 8] |= uint8_t(((values[i] >> bit) & 1u) << (dst_bit % 8));
        }
    }
}

static uint8_t kvarn_cpu_unpack(const uint8_t * payload, int index, int bits) {
    uint8_t value = 0;
    const size_t bit_offset = size_t(index) * size_t(bits);
    for (int bit = 0; bit < bits; ++bit) {
        const size_t src_bit = bit_offset + size_t(bit);
        value |= uint8_t(((payload[src_bit / 8] >> (src_bit % 8)) & 1u) << bit);
    }
    return value;
}

struct kvarn_cpu_record_layout {
    int rows;
    int cols;
    size_t payload_bytes;
    size_t scale_axis_off;
    size_t zp_axis_off;
    size_t other_axis_off;
    size_t record_bytes;
};

static kvarn_cpu_record_layout kvarn_cpu_make_record_layout(int record_dim, int bits, bool value) {
    GGML_ASSERT(record_dim == 64 || record_dim == KVAR_N_GROUP);
    const int rows = value ? KVAR_N_GROUP : record_dim;
    const int cols = value ? record_dim : KVAR_N_GROUP;
    const size_t payload_bytes = (size_t(rows) * cols * bits + 7) / 8;
    const size_t scale_axis_off = payload_bytes;
    const size_t zp_axis_off = scale_axis_off + size_t(rows) * sizeof(ggml_fp16_t);
    const size_t other_axis_off = zp_axis_off + size_t(rows) * sizeof(ggml_fp16_t);
    return { rows, cols, payload_bytes, scale_axis_off, zp_axis_off, other_axis_off,
        other_axis_off + size_t(cols) * sizeof(ggml_fp16_t) };
}

static float kvarn_cpu_record_value(
        const uint8_t * record, int record_dim, int bits, bool value, int token, int dim) {
    const auto layout = kvarn_cpu_make_record_layout(record_dim, bits, value);
    const int row = value ? token : dim;
    const int col = value ? dim : token;
    ggml_fp16_t scale_fp16;
    ggml_fp16_t zp_fp16;
    ggml_fp16_t other_fp16;
    memcpy(&scale_fp16, record + layout.scale_axis_off + row * sizeof(scale_fp16), sizeof(scale_fp16));
    memcpy(&zp_fp16, record + layout.zp_axis_off + row * sizeof(zp_fp16), sizeof(zp_fp16));
    memcpy(&other_fp16, record + layout.other_axis_off + col * sizeof(other_fp16), sizeof(other_fp16));
    const float scale = ggml_fp16_to_fp32(scale_fp16);
    const float zp = ggml_fp16_to_fp32(zp_fp16);
    const float other = ggml_fp16_to_fp32(other_fp16);
    const uint8_t q = kvarn_cpu_unpack(record, row * layout.cols + col, bits);
    return (float(q) * scale + zp) * other;
}

static void kvarn_cpu_quantize_stage(
        const ggml_tensor * stage,
        int64_t head,
        int64_t stage_base,
        int64_t stage_slot,
        int bits,
        int iterations,
        bool value,
        uint8_t * record) {
    const int record_dim = int(stage->ne[0]);
    const auto layout = kvarn_cpu_make_record_layout(record_dim, bits, value);
    struct tls_qs_buf {
        alignas(32) float tile[KVAR_N_GROUP * KVAR_N_GROUP];
        alignas(32) float balanced[KVAR_N_GROUP * KVAR_N_GROUP];
        alignas(32) uint8_t q[KVAR_N_GROUP * KVAR_N_GROUP];
    };
    static thread_local tls_qs_buf tls_qs;
    float * tile = tls_qs.tile;
    float * balanced = tls_qs.balanced;
    uint8_t * q = tls_qs.q;

    const bool contig_dim = (stage->nb[0] == sizeof(ggml_fp16_t));
    if (value && contig_dim) {
        for (int t = 0; t < KVAR_N_GROUP; ++t) {
            const int64_t stage_pos = stage_base + stage_slot * KVAR_N_GROUP + t;
            const ggml_fp16_t * sp = (const ggml_fp16_t *) ((const char *) stage->data + head * stage->nb[1] + stage_pos * stage->nb[2]);
            float * dst_row = tile + t * record_dim;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
            for (int d = 0; d < record_dim; d += 8) {
                _mm256_store_ps(dst_row + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (sp + d))));
            }
#else
            for (int d = 0; d < record_dim; ++d) {
                dst_row[d] = ggml_fp16_to_fp32(sp[d]);
            }
#endif
        }
    } else {
        for (int t = 0; t < KVAR_N_GROUP; ++t) {
            const int64_t stage_pos = stage_base + stage_slot * KVAR_N_GROUP + t;
            const char * base = (const char *) stage->data + head * stage->nb[1] + stage_pos * stage->nb[2];
            for (int d = 0; d < record_dim; ++d) {
                const float x = ggml_fp16_to_fp32(*(const ggml_fp16_t *) (base + d * stage->nb[0]));
                tile[value ? t * record_dim + d : d * KVAR_N_GROUP + t] = x;
            }
        }
    }

    alignas(32) float s_col[KVAR_N_GROUP];
    alignas(32) float s_row[KVAR_N_GROUP];
    kvarn_cpu_variance_normalize(tile, layout.rows, layout.cols, iterations, balanced, s_col, s_row);

    const int qmax = (1 << bits) - 1;
    for (int r = 0; r < layout.rows; ++r) {
        const float * brow = balanced + r * layout.cols;
        uint8_t * qrow = q + r * layout.cols;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
        __m256 vmin = _mm256_load_ps(brow);
        __m256 vmax = vmin;
        for (int c = 8; c < layout.cols; c += 8) {
            const __m256 vx = _mm256_load_ps(brow + c);
            vmin = _mm256_min_ps(vmin, vx);
            vmax = _mm256_max_ps(vmax, vx);
        }
        __m128 mn4 = _mm_min_ps(_mm256_castps256_ps128(vmin), _mm256_extractf128_ps(vmin, 1));
        mn4 = _mm_min_ps(mn4, _mm_movehl_ps(mn4, mn4));
        mn4 = _mm_min_ss(mn4, _mm_shuffle_ps(mn4, mn4, 1));
        __m128 mx4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        mx4 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
        mx4 = _mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 1));
        const float lo = _mm_cvtss_f32(mn4);
        const float hi = _mm_cvtss_f32(mx4);
#else
        float lo = brow[0], hi = brow[0];
        for (int c = 1; c < layout.cols; ++c) {
            lo = std::min(lo, brow[c]);
            hi = std::max(hi, brow[c]);
        }
#endif
        const float scale = std::max((hi - lo) / qmax, 1e-10f);
        const float inv_scale = 1.0f / scale;
        for (int c = 0; c < layout.cols; ++c) {
            qrow[c] = uint8_t(std::clamp(
                std::round((brow[c] - lo) * inv_scale), 0.0f, float(qmax)));
        }
        const ggml_fp16_t scale_fp16 = ggml_fp32_to_fp16(s_row[r] * scale);
        const ggml_fp16_t zp_fp16 = ggml_fp32_to_fp16(s_row[r] * lo);
        memcpy(record + layout.scale_axis_off + r * sizeof(scale_fp16), &scale_fp16, sizeof(scale_fp16));
        memcpy(record + layout.zp_axis_off + r * sizeof(zp_fp16), &zp_fp16, sizeof(zp_fp16));
    }
    for (int i = 0; i < layout.cols; ++i) {
        const ggml_fp16_t other_fp16 = ggml_fp32_to_fp16(s_col[i]);
        memcpy(record + layout.other_axis_off + i * sizeof(other_fp16), &other_fp16, sizeof(other_fp16));
    }
    kvarn_cpu_pack_raw(q, size_t(layout.rows) * layout.cols, bits, record);
}

void ggml_compute_forward_kvarn_store(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * current = dst->src[0];
    const ggml_tensor * indices = dst->src[1];
    ggml_tensor * stage = dst->src[2];
    ggml_tensor * records = dst->src[3];
    const int bits = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_BITS);
    const int iterations = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_ITERS);
    const bool value = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_STORE_VALUE) != 0;
    // SWA sliding-window ring mode: records form a circular buffer of
    // groups_per_stream tiles (single stream); the index carries the absolute
    // token position, there is no permanent group-0 sink, and the fp16 staging
    // is a ping-pong over the most recent tiles.
    const bool swa = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_STORE_SWA) != 0;
    // Dynamic stage depth: op_params[7] carries stage_groups and op_params[8]
    // carries tail_groups. Older direct callers fall back to stage_groups - 1.
    const int stage_groups = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_STAGE_GROUPS);
    const int tail_groups_param = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_TAIL_GROUPS);
    const int tail_groups = tail_groups_param > 0 ? tail_groups_param : stage_groups - 1;
    const bool eager_records = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_EAGER_RECORDS) != 0;
    const int head_slices_param = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_HEAD_SLICES);
    const int head_slices = head_slices_param > 0 ? head_slices_param : 1;
    GGML_ASSERT(head_slices == 1 || head_slices == 2 || head_slices == 4);
    GGML_ASSERT(stage_groups >= 2);
    GGML_ASSERT(tail_groups >= 1 && tail_groups <= stage_groups);
    GGML_ASSERT(stage->ne[2] % (KVAR_N_GROUP * stage_groups) == 0);
    const int record_dim = int(stage->ne[0]);
    GGML_ASSERT(record_dim == 64 || record_dim == KVAR_N_GROUP);
    GGML_ASSERT(current->ne[0] == record_dim);
    GGML_ASSERT((record_dim == 64 && head_slices == 1) || record_dim == KVAR_N_GROUP);
    GGML_ASSERT(records->ne[0] == (int64_t) kvarn_cpu_make_record_layout(record_dim, bits, value).record_bytes);
    const int64_t n_heads = current->ne[1];
    GGML_ASSERT(n_heads % head_slices == 0);
    const int64_t n_tokens = current->ne[2];
    const int64_t * idx_data = (const int64_t *) indices->data;
    const int64_t n_stream = stage->ne[2] / (KVAR_N_GROUP * stage_groups);
    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(records->ne[2] % n_stream == 0);
    const int64_t groups_per_stream = records->ne[2] / n_stream;

    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t encoded_idx = idx_data[t];
        GGML_ASSERT(encoded_idx >= 0);
        const uint64_t payload = uint64_t(encoded_idx);
        const uint32_t packed_slot = uint32_t(payload >> 32u);
        const int64_t assigned_slot = swa || packed_slot == 0 ? -1 : int64_t(packed_slot - 1u);
        const int64_t idx = int64_t(uint32_t(payload));
        const int64_t group_global = idx / 128;
        const int64_t pos = idx % 128;
        const int64_t stream = swa ? kvarn_cpu_swa_stream(encoded_idx) : group_global / groups_per_stream;
        const int64_t group = swa ? group_global : group_global - stream * groups_per_stream;
        GGML_ASSERT(stream >= 0 && stream < n_stream);
        if (!swa) {
            GGML_ASSERT(group >= 0 && group < groups_per_stream);
        }

        const int64_t stage_base = stream * 128 * stage_groups;

        if (!eager_records && pos == 0 && (swa ? group >= tail_groups : group > tail_groups)) {
            if (params->nth > 1) {
                ggml_barrier(params->threadpool);
            }
            const int64_t flush_group = group - tail_groups;
            const int64_t flush_ring = swa ? flush_group % groups_per_stream : flush_group;
            const int64_t flush_slot = swa ? flush_group % stage_groups : 1 + ((flush_group - 1) % tail_groups);
            const int64_t flush_record_group = stream * groups_per_stream + flush_ring;
            for (int64_t h = params->ith; h < n_heads; h += params->nth) {
                uint8_t * record = (uint8_t *) records->data + h * records->nb[1] + flush_record_group * records->nb[2];
                kvarn_cpu_quantize_stage(stage, h, stage_base, flush_slot, bits, iterations, value, record);
            }
            if (params->nth > 1) {
                ggml_barrier(params->threadpool);
            }
        }

        const int64_t stage_slot = assigned_slot >= 0 ? assigned_slot :
            (swa ? group % stage_groups : (group == 0 ? 0 : 1 + ((group - 1) % tail_groups)));
        GGML_ASSERT(stage_slot >= 0 && stage_slot < stage_groups);
        const int64_t stage_pos = stage_base + stage_slot * 128 + pos;
        for (int64_t h0 = (int64_t) params->ith * head_slices; h0 < n_heads; h0 += (int64_t) params->nth * head_slices) {
            std::array<std::array<float, KVAR_N_GROUP>, 4> rows = {};
            for (int slice = 0; slice < head_slices; ++slice) {
                const int64_t h = h0 + slice;
                for (int d = 0; d < record_dim; ++d) {
                    const char * src = (const char *) current->data + d * current->nb[0] + h * current->nb[1] + t * current->nb[2];
                    rows[slice][d] = *(const float *) src;
                }
            }
            kvarn_cpu_hadamard_head(rows, head_slices, record_dim);
            for (int slice = 0; slice < head_slices; ++slice) {
                const int64_t h = h0 + slice;
                for (int d = 0; d < record_dim; ++d) {
                    char * out = (char *) stage->data + d * stage->nb[0] + h * stage->nb[1] + stage_pos * stage->nb[2];
                    *(ggml_fp16_t *) out = ggml_fp32_to_fp16(rows[slice][d]);
                }
            }
        }

        if (eager_records && pos == KVAR_N_GROUP - 1 && (swa || group > 0)) {
            if (params->nth > 1) {
                ggml_barrier(params->threadpool);
            }
            const int64_t record_ring = swa ? group % groups_per_stream : group;
            const int64_t record_group = stream * groups_per_stream + record_ring;
            for (int64_t h = params->ith; h < n_heads; h += params->nth) {
                uint8_t * record = (uint8_t *) records->data + h * records->nb[1] + record_group * records->nb[2];
                kvarn_cpu_quantize_stage(stage, h, stage_base, stage_slot, bits, iterations, value, record);
            }
            if (params->nth > 1) {
                ggml_barrier(params->threadpool);
            }
        }
    }
}

void ggml_compute_forward_kvarn_materialize(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * records = dst->src[0];
    const ggml_tensor * stage = dst->src[1];
    const ggml_tensor * indices = dst->src[2];
    const int bits = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_BITS);
    const bool value = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_MAT_VALUE) != 0;
    const int64_t stream_start = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_MAT_STREAM_START);
    const int64_t n_stream = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_MAT_N_STREAM);
    const bool emit_rotated = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_MAT_EMIT_ROTATED) != 0;
    const bool swa = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_MAT_SWA) != 0;
    const int stage_groups = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_STAGE_GROUPS);
    const int tail_groups_param = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_TAIL_GROUPS);
    const int tail_groups = tail_groups_param > 0 ? tail_groups_param : stage_groups - 1;
    const bool eager_records = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_EAGER_RECORDS) != 0;
    const bool read_indirect = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_READ_INDIRECT) != 0;
    const int head_slices_param = ggml_get_op_params_i32(dst, KVAR_N_OP_PARAM_HEAD_SLICES);
    const int head_slices = head_slices_param > 0 ? head_slices_param : 1;
    GGML_ASSERT(stage_groups >= 2 && tail_groups >= 1 && tail_groups <= stage_groups);
    GGML_ASSERT(head_slices == 1 || head_slices == 2 || head_slices == 4);
    GGML_ASSERT(stream_start >= 0 && n_stream > 0);
    GGML_ASSERT(stage->ne[2] % (KVAR_N_GROUP * stage_groups) == 0);
    const int record_dim = int(stage->ne[0]);
    GGML_ASSERT(record_dim == 64 || record_dim == KVAR_N_GROUP);
    GGML_ASSERT(dst->ne[0] == record_dim);
    GGML_ASSERT((record_dim == 64 && head_slices == 1) || record_dim == KVAR_N_GROUP);
    GGML_ASSERT(records->ne[0] == (int64_t) kvarn_cpu_make_record_layout(record_dim, bits, value).record_bytes);
    const int64_t n_heads = dst->ne[1];
    const int64_t n_kv = dst->ne[2];
    GGML_ASSERT(n_heads % head_slices == 0);
    const int64_t * idx_data = (const int64_t *) indices->data;
    const int64_t n_total_stream = stage->ne[2] / (KVAR_N_GROUP * stage_groups);
    GGML_ASSERT(n_total_stream > 0 && records->ne[2] % n_total_stream == 0);
    const int64_t groups_per_stream = records->ne[2] / n_total_stream;
    GGML_ASSERT(stream_start + n_stream <= n_total_stream);

    std::vector<int64_t> live_groups(n_stream, 0);
    std::vector<int64_t> live_positions(n_stream, 0);
    for (int64_t i = 0; i < indices->ne[0]; ++i) {
        const int64_t encoded = idx_data[i];
        if (encoded == -1) {
            GGML_ASSERT(swa || read_indirect);
            continue;
        }
        bool staged;
        const int64_t idx = kvarn_cpu_read_cell(encoded, read_indirect, swa, staged);
        const int64_t group_global = idx / KVAR_N_GROUP;
        const int64_t pos = idx % KVAR_N_GROUP;
        const int64_t stream = swa ? kvarn_cpu_swa_stream(encoded) : group_global / groups_per_stream;
        if (stream < stream_start || stream >= stream_start + n_stream) {
            continue;
        }
        const int64_t out_stream = stream - stream_start;
        const int64_t group = swa ? group_global : group_global - stream * groups_per_stream;
        if (group > live_groups[out_stream] ||
                (group == live_groups[out_stream] && pos > live_positions[out_stream])) {
            live_groups[out_stream] = group;
            live_positions[out_stream] = pos;
        }
    }

    const int64_t logical_heads = n_heads / head_slices;
    const int64_t n_work = n_kv * n_stream * logical_heads;
    const int64_t w0 = n_work * params->ith / params->nth;
    const int64_t w1 = n_work * (params->ith + 1) / params->nth;
    for (int64_t w = w0; w < w1; ++w) {
        const int64_t logical_head = w % logical_heads;
        const int64_t cell_stream = w / logical_heads;
        const int64_t cell = cell_stream % n_kv;
        const int64_t out_stream = cell_stream / n_kv;
        const int64_t stream = stream_start + out_stream;
        const int64_t encoded = swa ? idx_data[stream*n_kv + cell] :
                (read_indirect ? idx_data[cell] : cell);
        std::array<std::array<float, KVAR_N_GROUP>, 4> rows = {};
        if (encoded != -1) {
            bool explicitly_staged;
            int64_t assigned_slot = -1;
            const int64_t abs_pos = kvarn_cpu_read_cell(
                    encoded, read_indirect, swa, explicitly_staged, &assigned_slot);
            const int64_t group = abs_pos / KVAR_N_GROUP;
            const int64_t pos = abs_pos % KVAR_N_GROUP;
            const int64_t live_group = live_groups[out_stream];
            const int64_t live_pos = live_positions[out_stream];
            const int64_t stage_base = stream * KVAR_N_GROUP * stage_groups;
            bool from_stage = false;
            bool from_record = false;
            int64_t stage_pos = 0;
            int64_t record_group = 0;
            if (explicitly_staged) {
                from_stage = true;
                const int64_t stage_slot = assigned_slot >= 0 ? assigned_slot :
                    (group == 0 ? 0 : 1 + ((group - 1) % tail_groups));
                stage_pos = stage_base + stage_slot*KVAR_N_GROUP + pos;
            } else if (read_indirect && !swa) {
                from_stage = explicitly_staged;
                from_record = !from_stage;
                stage_pos = stage_base + (group == 0 ? pos :
                    KVAR_N_GROUP + ((group - 1) % tail_groups) * KVAR_N_GROUP + pos);
                record_group = stream * groups_per_stream + group;
            } else if (eager_records) {
                from_stage = (!swa && group == 0) || (group == live_group && live_pos < KVAR_N_GROUP - 1);
                const bool completed = group < live_group ||
                    (group == live_group && live_pos == KVAR_N_GROUP - 1);
                from_record = !from_stage && completed && (swa ?
                    (group >= 0 && live_group - group < groups_per_stream) :
                    (group > 0 && group < groups_per_stream));
                stage_pos = stage_base + (swa ? group % stage_groups :
                    (group == 0 ? 0 : 1 + ((group - 1) % tail_groups))) * KVAR_N_GROUP + pos;
                record_group = stream * groups_per_stream + (swa ? group % groups_per_stream : group);
            } else if (swa) {
                const int64_t stage_begin = live_group >= tail_groups - 1 ? live_group - (tail_groups - 1) : 0;
                from_stage = group >= stage_begin && group <= live_group;
                from_record = !from_stage && group >= 0 && group < stage_begin &&
                    live_group - group < groups_per_stream + tail_groups;
                stage_pos = stage_base + (group % stage_groups) * KVAR_N_GROUP + pos;
                record_group = stream * groups_per_stream + (group % groups_per_stream);
            } else {
                from_stage = group == 0 || (group > 0 && group <= live_group &&
                    group + (tail_groups - 1) >= live_group);
                from_record = !from_stage && group < live_group && group < groups_per_stream;
                stage_pos = stage_base + (group == 0 ? pos :
                    KVAR_N_GROUP + ((group - 1) % tail_groups) * KVAR_N_GROUP + pos);
                record_group = stream * groups_per_stream + group;
            }

            for (int slice = 0; slice < head_slices; ++slice) {
                const int64_t h = logical_head * head_slices + slice;
                if (from_stage) {
                    for (int d = 0; d < record_dim; ++d) {
                        const char * src = (const char *) stage->data + d * stage->nb[0] +
                            h * stage->nb[1] + stage_pos * stage->nb[2];
                        rows[slice][d] = ggml_fp16_to_fp32(*(const ggml_fp16_t *) src);
                    }
                } else if (from_record) {
                    const uint8_t * record = (const uint8_t *) records->data +
                        h * records->nb[1] + record_group * records->nb[2];
                    for (int d = 0; d < record_dim; ++d) {
                        rows[slice][d] = kvarn_cpu_record_value(record, record_dim, bits, value, int(pos), d);
                    }
                }
            }
        }
        if (!emit_rotated) {
            kvarn_cpu_hadamard_head(rows, head_slices, record_dim);
        }
        for (int slice = 0; slice < head_slices; ++slice) {
            const int64_t h = logical_head * head_slices + slice;
            for (int d = 0; d < record_dim; ++d) {
                char * out = (char *) dst->data + d * dst->nb[0] + h * dst->nb[1] +
                    cell * dst->nb[2] + out_stream * dst->nb[3];
                *(ggml_fp16_t *) out = ggml_fp32_to_fp16(rows[slice][d]);
            }
        }
    }
}

struct kvarn_cpu_attn_side {
    const ggml_tensor * view = nullptr;
    const ggml_tensor * records = nullptr;
    const ggml_tensor * stage = nullptr;
    const ggml_tensor * indices = nullptr;
    int bits = 0;
    int stream_start = 0;
    int n_stream = 0;
    int stage_groups = 0;
    int tail_groups = 0;
    int groups_per_stream = 0;
    int head_slices = 0;
    int record_dim = 0;
    bool value = false;
    bool swa = false;
    bool eager_records = false;
    bool read_indirect = false;
    std::vector<int64_t> live_groups;
    std::vector<int64_t> live_positions;
};

static const ggml_tensor * kvarn_cpu_attn_view_base(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->op != GGML_OP_PERMUTE ||
            ggml_get_op_params_i32(tensor, 0) != 0 ||
            ggml_get_op_params_i32(tensor, 1) != 2 ||
            ggml_get_op_params_i32(tensor, 2) != 1 ||
            ggml_get_op_params_i32(tensor, 3) != 3) {
        return nullptr;
    }

    tensor = tensor->src[0];
    if (tensor != nullptr && tensor->op == GGML_OP_RESHAPE) {
        tensor = tensor->src[0];
    }
    return tensor != nullptr && tensor->op == GGML_OP_KVARN_VIEW ? tensor : nullptr;
}

static bool kvarn_cpu_attn_parse_side(const ggml_tensor * tensor, kvarn_cpu_attn_side & side) {
    side.view = kvarn_cpu_attn_view_base(tensor);
    if (side.view == nullptr || side.view->src[0] == nullptr ||
            side.view->src[1] == nullptr || side.view->src[2] == nullptr) {
        return false;
    }

    side.records = side.view->src[0];
    side.stage = side.view->src[1];
    side.indices = side.view->src[2];
    side.bits = ggml_get_op_params_i32(side.view, KVAR_N_OP_PARAM_BITS);
    side.value = ggml_get_op_params_i32(side.view, KVAR_N_OP_PARAM_MAT_VALUE) != 0;
    side.stream_start = ggml_get_op_params_i32(side.view, KVAR_N_OP_PARAM_MAT_STREAM_START);
    side.n_stream = ggml_get_op_params_i32(side.view, KVAR_N_OP_PARAM_MAT_N_STREAM);
    side.swa = ggml_get_op_params_i32(side.view, KVAR_N_OP_PARAM_MAT_SWA) != 0;
    side.stage_groups = ggml_get_op_params_i32(side.view, KVAR_N_OP_PARAM_STAGE_GROUPS);
    const int tail_groups = ggml_get_op_params_i32(side.view, KVAR_N_OP_PARAM_TAIL_GROUPS);
    side.tail_groups = tail_groups > 0 ? tail_groups : side.stage_groups - 1;
    side.eager_records = ggml_get_op_params_i32(side.view, KVAR_N_OP_PARAM_EAGER_RECORDS) != 0;
    side.read_indirect = ggml_get_op_params_i32(side.view, KVAR_N_OP_PARAM_READ_INDIRECT) != 0;
    const int head_slices = ggml_get_op_params_i32(side.view, KVAR_N_OP_PARAM_HEAD_SLICES);
    side.head_slices = head_slices > 0 ? head_slices : 1;
    side.record_dim = int(side.stage->ne[0]);

    const bool valid_bits = side.bits == 2 || side.bits == 3 || side.bits == 4 ||
        side.bits == 5 || side.bits == 6 || side.bits == 8;
    if (!valid_bits ||
            side.records->type != GGML_TYPE_I8 ||
            side.stage->type != GGML_TYPE_F16 ||
            side.indices->type != GGML_TYPE_I64 ||
            side.stage_groups < 2 ||
            side.tail_groups < 1 || side.tail_groups > side.stage_groups ||
            (side.head_slices != 1 && side.head_slices != 2 && side.head_slices != 4) ||
            (side.record_dim != 64 && side.record_dim != KVAR_N_GROUP) ||
            (side.record_dim == 64 && side.head_slices != 1) ||
            side.records->ne[0] != (int64_t) kvarn_cpu_make_record_layout(
                side.record_dim, side.bits, side.value).record_bytes ||
            side.stream_start < 0 || side.n_stream <= 0 ||
            side.stage->ne[2] % (KVAR_N_GROUP * side.stage_groups) != 0) {
        return false;
    }

    const int64_t total_streams = side.stage->ne[2] / (KVAR_N_GROUP * side.stage_groups);
    if (total_streams <= 0 || side.records->ne[2] % total_streams != 0 ||
            side.stream_start + side.n_stream > total_streams) {
        return false;
    }
    side.groups_per_stream = int(side.records->ne[2] / total_streams);
    if (side.groups_per_stream <= 0 ||
            side.view->ne[0] != side.record_dim ||
            side.view->ne[1] % side.head_slices != 0 ||
            tensor->ne[0] != side.record_dim * side.head_slices ||
            tensor->ne[1] != side.view->ne[2] ||
            tensor->ne[2] * side.head_slices != side.view->ne[1] ||
            tensor->ne[3] != side.n_stream) {
        return false;
    }

    side.live_groups.assign(size_t(side.n_stream), 0);
    side.live_positions.assign(size_t(side.n_stream), 0);
    const int64_t * indices = (const int64_t *) side.indices->data;
    for (int64_t i = 0; i < side.indices->ne[0]; ++i) {
        const int64_t encoded = indices[i];
        if (encoded == -1) {
            if (!side.swa && !side.read_indirect) {
                return false;
            }
            continue;
        }
        bool staged;
        const int64_t index = kvarn_cpu_read_cell(encoded, side.read_indirect, side.swa, staged);
        const int64_t global_group = index / KVAR_N_GROUP;
        const int64_t position = index % KVAR_N_GROUP;
        const int64_t stream = side.swa ? kvarn_cpu_swa_stream(encoded) : global_group / side.groups_per_stream;
        if (stream < side.stream_start || stream >= side.stream_start + side.n_stream) {
            continue;
        }
        const int64_t out_stream = stream - side.stream_start;
        const int64_t group = side.swa ? global_group :
            global_group - stream * side.groups_per_stream;
        if (group > side.live_groups[size_t(out_stream)] ||
                (group == side.live_groups[size_t(out_stream)] &&
                 position > side.live_positions[size_t(out_stream)])) {
            side.live_groups[size_t(out_stream)] = group;
            side.live_positions[size_t(out_stream)] = position;
        }
    }
    return true;
}

struct kvarn_cpu_attn_ref {
    bool from_stage = false;
    bool from_record = false;
    int64_t stage_pos = 0;
    int64_t record_group = 0;
    int64_t position = 0;
};

static kvarn_cpu_attn_ref kvarn_cpu_attn_resolve(
        const kvarn_cpu_attn_side & side,
        int64_t token,
        int64_t out_stream) {
    GGML_ASSERT(token >= 0 && token < side.view->ne[2]);
    GGML_ASSERT(out_stream >= 0 && out_stream < side.n_stream);

    const int64_t stream = side.stream_start + out_stream;
    const int64_t * indices = (const int64_t *) side.indices->data;
    const int64_t encoded = side.swa ? indices[stream * side.view->ne[2] + token] :
        (side.read_indirect ? indices[token] : token);
    if (encoded == -1) {
        return {};
    }
    bool explicitly_staged;
    int64_t assigned_slot = -1;
    const int64_t absolute_pos = kvarn_cpu_read_cell(
            encoded, side.read_indirect, side.swa, explicitly_staged, &assigned_slot);

    const int64_t group = absolute_pos / KVAR_N_GROUP;
    const int64_t position = absolute_pos % KVAR_N_GROUP;
    const int64_t live_group = side.live_groups[size_t(out_stream)];
    const int64_t live_position = side.live_positions[size_t(out_stream)];
    const int64_t stage_base = stream * KVAR_N_GROUP * side.stage_groups;
    kvarn_cpu_attn_ref result;
    result.position = position;

    if (explicitly_staged) {
        result.from_stage = true;
        const int64_t stage_slot = assigned_slot >= 0 ? assigned_slot :
            (group == 0 ? 0 : 1 + ((group - 1) % side.tail_groups));
        result.stage_pos = stage_base + stage_slot*KVAR_N_GROUP + position;
    } else if (side.read_indirect && !side.swa) {
        result.from_stage = explicitly_staged;
        result.from_record = !result.from_stage;
        result.stage_pos = stage_base + (group == 0 ? position :
            KVAR_N_GROUP + ((group - 1) % side.tail_groups) * KVAR_N_GROUP + position);
        result.record_group = stream * side.groups_per_stream + group;
    } else if (side.eager_records) {
        result.from_stage = (!side.swa && group == 0) ||
            (group == live_group && live_position < KVAR_N_GROUP - 1);
        const bool completed = group < live_group ||
            (group == live_group && live_position == KVAR_N_GROUP - 1);
        result.from_record = !result.from_stage && completed && (side.swa ?
            live_group - group < side.groups_per_stream :
            group > 0 && group < side.groups_per_stream);
        result.stage_pos = stage_base + (side.swa ? group % side.stage_groups :
            (group == 0 ? 0 : 1 + ((group - 1) % side.tail_groups))) *
            KVAR_N_GROUP + position;
        result.record_group = stream * side.groups_per_stream +
            (side.swa ? group % side.groups_per_stream : group);
    } else if (side.swa) {
        const int64_t stage_begin = live_group >= side.tail_groups - 1 ?
            live_group - (side.tail_groups - 1) : 0;
        result.from_stage = group >= stage_begin && group <= live_group;
        result.from_record = !result.from_stage && group >= 0 && group < stage_begin &&
            live_group - group < side.groups_per_stream + side.tail_groups;
        result.stage_pos = stage_base + (group % side.stage_groups) * KVAR_N_GROUP + position;
        result.record_group = stream * side.groups_per_stream + (group % side.groups_per_stream);
    } else {
        result.from_stage = group == 0 ||
            (group > 0 && group <= live_group &&
             group + (side.tail_groups - 1) >= live_group);
        result.from_record = !result.from_stage && group < live_group && group < side.groups_per_stream;
        result.stage_pos = stage_base + (group == 0 ? position :
            KVAR_N_GROUP + ((group - 1) % side.tail_groups) *
            KVAR_N_GROUP + position);
        result.record_group = stream * side.groups_per_stream + group;
    }
    return result;
}

#if GGML_WUKONG_FA_AVX1_F16C_FMA
constexpr int KVAR_RB_Q_STRIDE = 4 * KVAR_N_GROUP + 16; // 528 floats = 2112B (avoids 0x100 L1D bank & 2048B set aliasing)
constexpr int KVAR_RB_G_STRIDE = KVAR_N_GROUP + 16;     // 144 floats = 576B
constexpr int KVAR_RB_H_STRIDE = KVAR_N_GROUP / 2 + 16; // 80 floats = 320B

template <int K_BITS>
static inline void kvarn_cpu_rb_qk_slice_t(
        const uint8_t * rec_ks,
        int rec_dim,
        int k_pos0,
        int64_t gqa,
        int slice,
        const float (*Q_scaled_rb)[KVAR_RB_Q_STRIDE],
        const float (*k_bias_rb)[4],
        const float * k_other_slice,
        __m256 * raw_dot) {
    constexpr int k_row_bytes = (KVAR_N_GROUP * K_BITS) / 8;
    const int k_byte_off = (k_pos0 >> 3) * K_BITS;
    const __m256 v_k_oth = _mm256_load_ps(k_other_slice + k_pos0);
    const int slice_off = slice * rec_dim;
    for (int64_t g0 = 0; g0 < gqa; g0 += 4) {
        const int64_t gn = std::min<int64_t>(4, gqa - g0);
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        const float * q0 = Q_scaled_rb[g0 + 0] + slice_off;
        const float * q1 = gn > 1 ? Q_scaled_rb[g0 + 1] + slice_off : q0;
        const float * q2 = gn > 2 ? Q_scaled_rb[g0 + 2] + slice_off : q0;
        const float * q3 = gn > 3 ? Q_scaled_rb[g0 + 3] + slice_off : q0;
        for (int d = 0; d < rec_dim; ++d) {
            if (d + 8 < rec_dim) {
                _mm_prefetch((const char *)(rec_ks + (d + 8) * k_row_bytes + k_byte_off), _MM_HINT_T0);
            }
            const __m256 qf = kvarn_cpu_unpack8_ps_t<K_BITS>(rec_ks + d * k_row_bytes + k_byte_off);
            a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(q0 + d), qf, a0);
            if (gn > 1) a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(q1 + d), qf, a1);
            if (gn > 2) a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(q2 + d), qf, a2);
            if (gn > 3) a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(q3 + d), qf, a3);
        }
        raw_dot[g0 + 0] = _mm256_fmadd_ps(_mm256_add_ps(a0, _mm256_set1_ps(k_bias_rb[g0 + 0][slice])), v_k_oth, raw_dot[g0 + 0]);
        if (gn > 1) raw_dot[g0 + 1] = _mm256_fmadd_ps(_mm256_add_ps(a1, _mm256_set1_ps(k_bias_rb[g0 + 1][slice])), v_k_oth, raw_dot[g0 + 1]);
        if (gn > 2) raw_dot[g0 + 2] = _mm256_fmadd_ps(_mm256_add_ps(a2, _mm256_set1_ps(k_bias_rb[g0 + 2][slice])), v_k_oth, raw_dot[g0 + 2]);
        if (gn > 3) raw_dot[g0 + 3] = _mm256_fmadd_ps(_mm256_add_ps(a3, _mm256_set1_ps(k_bias_rb[g0 + 3][slice])), v_k_oth, raw_dot[g0 + 3]);
    }
}

template <int V_BITS>
static inline void kvarn_cpu_rb_pv_slice_t(
        const uint8_t * rec_vs,
        int rec_dim,
        int v_pos0,
        int64_t gqa,
        int slice,
        uint8_t active_mask,
        const float (*w_sc_slice)[8],
        float (*acc_rec_rb)[KVAR_RB_Q_STRIDE]) {
    if (active_mask == 0) return;
    const int v_row_bytes = (rec_dim * V_BITS) / 8;
    const int slice_off   = slice * rec_dim;
    const uint8_t * v_base = rec_vs + v_pos0 * v_row_bytes;

    if constexpr (V_BITS == 4) {
        if (gqa == 3 && active_mask == 0xFFu) {
            const float * __restrict w0 = w_sc_slice[0];
            const float * __restrict w1 = w_sc_slice[1];
            const float * __restrict w2 = w_sc_slice[2];
            float * __restrict ar0_base = acc_rec_rb[0] + slice_off;
            float * __restrict ar1_base = acc_rec_rb[1] + slice_off;
            float * __restrict ar2_base = acc_rec_rb[2] + slice_off;
            const __m128i m0f = _mm_set1_epi8(0x0F);
            for (int d = 0; d < rec_dim; d += 8) {
                __m128 a0_lo = _mm_load_ps(ar0_base + d + 0), a0_hi = _mm_load_ps(ar0_base + d + 4);
                __m128 a1_lo = _mm_load_ps(ar1_base + d + 0), a1_hi = _mm_load_ps(ar1_base + d + 4);
                __m128 a2_lo = _mm_load_ps(ar2_base + d + 0), a2_hi = _mm_load_ps(ar2_base + d + 4);
                const int pay_off = (d >> 3) * 4;
                for (int b = 0; b < 8; ++b) {
                    uint32_t w;
                    memcpy(&w, v_base + b * v_row_bytes + pay_off, sizeof(w));
                    const __m128i vw_i = _mm_cvtsi32_si128((int) w);
                    const __m128i ev   = _mm_and_si128(vw_i, m0f);
                    const __m128i od   = _mm_and_si128(_mm_srli_epi16(vw_i, 4), m0f);
                    const __m128i b07  = _mm_unpacklo_epi8(ev, od);
                    const __m128 vlo   = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(b07));
                    const __m128 vhi   = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b07, 4)));
                    const __m128 vw0   = _mm_broadcast_ss(w0 + b);
                    const __m128 vw1   = _mm_broadcast_ss(w1 + b);
                    const __m128 vw2   = _mm_broadcast_ss(w2 + b);
                    a0_lo = _mm_fmadd_ps(vw0, vlo, a0_lo); a0_hi = _mm_fmadd_ps(vw0, vhi, a0_hi);
                    a1_lo = _mm_fmadd_ps(vw1, vlo, a1_lo); a1_hi = _mm_fmadd_ps(vw1, vhi, a1_hi);
                    a2_lo = _mm_fmadd_ps(vw2, vlo, a2_lo); a2_hi = _mm_fmadd_ps(vw2, vhi, a2_hi);
                }
                _mm_store_ps(ar0_base + d + 0, a0_lo); _mm_store_ps(ar0_base + d + 4, a0_hi);
                _mm_store_ps(ar1_base + d + 0, a1_lo); _mm_store_ps(ar1_base + d + 4, a1_hi);
                _mm_store_ps(ar2_base + d + 0, a2_lo); _mm_store_ps(ar2_base + d + 4, a2_hi);
            }
            return;
        }
    }

    for (int64_t g0 = 0; g0 < gqa; g0 += 2) {
        const int64_t gn = std::min<int64_t>(2, gqa - g0);
        const float * __restrict w0 = w_sc_slice[g0 + 0];
        const float * __restrict w1 = gn > 1 ? w_sc_slice[g0 + 1] : w0;
        float * __restrict ar0_base = acc_rec_rb[g0 + 0] + slice_off;
        float * __restrict ar1_base = gn > 1 ? acc_rec_rb[g0 + 1] + slice_off : ar0_base;
        for (int d = 0; d < rec_dim; d += 8) {
            __m128 a0_lo = _mm_load_ps(ar0_base + d + 0), a0_hi = _mm_load_ps(ar0_base + d + 4);
            __m128 a1_lo = gn > 1 ? _mm_load_ps(ar1_base + d + 0) : _mm_setzero_ps();
            __m128 a1_hi = gn > 1 ? _mm_load_ps(ar1_base + d + 4) : _mm_setzero_ps();
            const int pay_off = (d >> 3) * V_BITS;
            if (active_mask == 0xFFu) {
                for (int b = 0; b < 8; ++b) {
                    __m128 vlo, vhi;
                    kvarn_cpu_unpack8_xmm_t<V_BITS>(v_base + b * v_row_bytes + pay_off, vlo, vhi);
                    const __m128 vw0 = _mm_broadcast_ss(w0 + b);
                    a0_lo = _mm_fmadd_ps(vw0, vlo, a0_lo);
                    a0_hi = _mm_fmadd_ps(vw0, vhi, a0_hi);
                    if (gn > 1) {
                        const __m128 vw1 = _mm_broadcast_ss(w1 + b);
                        a1_lo = _mm_fmadd_ps(vw1, vlo, a1_lo);
                        a1_hi = _mm_fmadd_ps(vw1, vhi, a1_hi);
                    }
                }
            } else {
                for (int b = 0; b < 8; ++b) {
                    if ((active_mask & (1u << b)) == 0) continue;
                    __m128 vlo, vhi;
                    kvarn_cpu_unpack8_xmm_t<V_BITS>(v_base + b * v_row_bytes + pay_off, vlo, vhi);
                    const __m128 vw0 = _mm_broadcast_ss(w0 + b);
                    a0_lo = _mm_fmadd_ps(vw0, vlo, a0_lo);
                    a0_hi = _mm_fmadd_ps(vw0, vhi, a0_hi);
                    if (gn > 1) {
                        const __m128 vw1 = _mm_broadcast_ss(w1 + b);
                        a1_lo = _mm_fmadd_ps(vw1, vlo, a1_lo);
                        a1_hi = _mm_fmadd_ps(vw1, vhi, a1_hi);
                    }
                }
            }
            _mm_store_ps(ar0_base + d + 0, a0_lo);
            _mm_store_ps(ar0_base + d + 4, a0_hi);
            if (gn > 1) {
                _mm_store_ps(ar1_base + d + 0, a1_lo);
                _mm_store_ps(ar1_base + d + 4, a1_hi);
            }
        }
    }
}

struct tls_kvarn_pf_scratch {
    alignas(32) float k_u8[KVAR_N_GROUP * 8];
    alignas(32) float scores[128][8];
    alignas(32) float w_pf[128][8];
    alignas(32) float w_sc[128][8];
};

template <int K_BITS, int V_BITS>
static void kvarn_cpu_pf_rb_chunk_t(
        const kvarn_cpu_attn_side & k,
        const kvarn_cpu_attn_side & v,
        const kvarn_cpu_attn_ref & rk,
        const kvarn_cpu_attn_ref & rv,
        int64_t kv_head,
        int64_t q0,
        int64_t nq,
        int64_t gqa,
        int pf_slices,
        int pf_rdim,
        int64_t p0,
        int64_t nb,
        int64_t pos_in_grp,
        const ggml_tensor * mask,
        const float * slopes,
        const float (*pf_k_other)[KVAR_N_GROUP],
        const float (*pf_k_bias)[128],
        const float (*pf_v_scale)[KVAR_N_GROUP],
        const float (*pf_v_zp)[KVAR_N_GROUP],
        const float * tls_pf_qsc,
        float * tls_pf_accrec,
        float * pf_M_rec,
        float * pf_S_rec,
        float (*pf_zp_sum)[128]) {
    static thread_local tls_kvarn_pf_scratch pf_tmp;
    const int64_t n_qg = nq * gqa;
    constexpr int k_row_bytes = (KVAR_N_GROUP * K_BITS) / 8;
    const int v_row_bytes = (pf_rdim * V_BITS) / 8;

    for (int64_t b8 = 0; b8 < nb; b8 += 8) {
        const int64_t pos8 = pos_in_grp + b8;
        const int k_byte_off = int(pos8 >> 3) * K_BITS;
        memset(pf_tmp.scores, 0, size_t(n_qg * 8) * sizeof(float));

        for (int s = 0; s < pf_slices; ++s) {
            const uint8_t * rec_ks = (const uint8_t *) k.records->data +
                (kv_head * pf_slices + s) * k.records->nb[1] + rk.record_group * k.records->nb[2];
            for (int d = 0; d < pf_rdim; ++d) {
                wukong_store128_ps(pf_tmp.k_u8 + d * 8, kvarn_cpu_unpack8_ps_t<K_BITS>(rec_ks + d * k_row_bytes + k_byte_off));
            }
            const __m256 vkoth = _mm256_load_ps(pf_k_other[s] + pos8);
            const float * qsc_slice = tls_pf_qsc + s * n_qg * pf_rdim;
            for (int64_t qg0 = 0; qg0 < n_qg; qg0 += 4) {
                const int64_t qgn = std::min<int64_t>(4, n_qg - qg0);
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                const float * q0p = qsc_slice + (qg0 + 0) * pf_rdim;
                const float * q1p = qgn > 1 ? qsc_slice + (qg0 + 1) * pf_rdim : q0p;
                const float * q2p = qgn > 2 ? qsc_slice + (qg0 + 2) * pf_rdim : q0p;
                const float * q3p = qgn > 3 ? qsc_slice + (qg0 + 3) * pf_rdim : q0p;
                for (int d = 0; d < pf_rdim; ++d) {
                    const __m256 qf = _mm256_load_ps(pf_tmp.k_u8 + d * 8);
                    a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(q0p + d), qf, a0);
                    if (qgn > 1) a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(q1p + d), qf, a1);
                    if (qgn > 2) a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(q2p + d), qf, a2);
                    if (qgn > 3) a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(q3p + d), qf, a3);
                }
                wukong_store128_ps(pf_tmp.scores[qg0 + 0], _mm256_fmadd_ps(_mm256_add_ps(a0, _mm256_set1_ps(pf_k_bias[s][qg0 + 0])), vkoth, _mm256_load_ps(pf_tmp.scores[qg0 + 0])));
                if (qgn > 1) wukong_store128_ps(pf_tmp.scores[qg0 + 1], _mm256_fmadd_ps(_mm256_add_ps(a1, _mm256_set1_ps(pf_k_bias[s][qg0 + 1])), vkoth, _mm256_load_ps(pf_tmp.scores[qg0 + 1])));
                if (qgn > 2) wukong_store128_ps(pf_tmp.scores[qg0 + 2], _mm256_fmadd_ps(_mm256_add_ps(a2, _mm256_set1_ps(pf_k_bias[s][qg0 + 2])), vkoth, _mm256_load_ps(pf_tmp.scores[qg0 + 2])));
                if (qgn > 3) wukong_store128_ps(pf_tmp.scores[qg0 + 3], _mm256_fmadd_ps(_mm256_add_ps(a3, _mm256_set1_ps(pf_k_bias[s][qg0 + 3])), vkoth, _mm256_load_ps(pf_tmp.scores[qg0 + 3])));
            }
        }

        uint8_t active8 = 0;
        for (int64_t qg = 0; qg < n_qg; ++qg) {
            const int64_t qi = qg / gqa;
            const int64_t g  = qg % gqa;
            alignas(32) float m_arr[8];
            if (mask != nullptr) {
                const int64_t qh = kv_head * gqa + g;
                const char * mbase = (const char *) mask->data + (q0 + qi) * mask->nb[1] + (qh % mask->ne[2]) * mask->nb[2];
                for (int b = 0; b < 8; ++b) {
                    const char * mptr = mbase + (p0 + b8 + b) * mask->nb[0];
                    uint16_t mbits;
                    memcpy(&mbits, mptr, sizeof(mbits));
                    m_arr[b] = (mbits == 0xFC00u) ? -INFINITY : slopes[g] * ggml_fp16_to_fp32(*(const ggml_fp16_t *) mptr);
                }
            } else {
                memset(m_arr, 0, sizeof(m_arr));
            }
            const __m256 sc8 = _mm256_add_ps(_mm256_load_ps(pf_tmp.scores[qg]), _mm256_load_ps(m_arr));
            __m128 mx4 = _mm_max_ps(_mm256_castps256_ps128(sc8), _mm256_extractf128_ps(sc8, 1));
            mx4 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
            mx4 = _mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 1));
            const float m_blk = _mm_cvtss_f32(mx4);
            if (m_blk == -INFINITY) {
                memset(pf_tmp.w_pf[qg], 0, sizeof(pf_tmp.w_pf[qg]));
                continue;
            }
            const float next_m = std::max(pf_M_rec[qg], m_blk);
            const __m128 vnm   = _mm_set1_ps(next_m);
            const __m128 w_lo  = wukong_vexp4_ps_fma(_mm_sub_ps(_mm256_castps256_ps128(sc8), vnm));
            const __m128 w_hi  = wukong_vexp4_ps_fma(_mm_sub_ps(_mm256_extractf128_ps(sc8, 1), vnm));
            const float old_s  = (pf_M_rec[qg] == -INFINITY) ? 0.0f : expf(pf_M_rec[qg] - next_m);
            if (old_s != 1.0f && pf_M_rec[qg] != -INFINITY) {
                const __m256 vos = _mm256_set1_ps(old_s);
                for (int s = 0; s < pf_slices; ++s) {
                    float * ar = tls_pf_accrec + (s * n_qg + qg) * pf_rdim;
                    for (int d = 0; d < pf_rdim; d += 8) {
                        wukong_storeu128_ps(ar + d, _mm256_mul_ps(_mm256_loadu_ps(ar + d), vos));
                    }
                    pf_zp_sum[s][qg] *= old_s;
                }
                pf_S_rec[qg] *= old_s;
            }
            pf_M_rec[qg] = next_m;

            __m128 sw4 = _mm_add_ps(w_lo, w_hi);
            sw4 = _mm_hadd_ps(sw4, sw4);
            sw4 = _mm_hadd_ps(sw4, sw4);
            pf_S_rec[qg] += _mm_cvtss_f32(sw4);

            _mm_store_ps(pf_tmp.w_pf[qg] + 0, w_lo);
            _mm_store_ps(pf_tmp.w_pf[qg] + 4, w_hi);
            for (int b = 0; b < 8; ++b) {
                if (pf_tmp.w_pf[qg][b] > 0.0f) active8 |= uint8_t(1u << b);
            }
        }
        if (active8 == 0) continue;

        for (int s = 0; s < pf_slices; ++s) {
            const __m256 vvzp  = _mm256_load_ps(pf_v_zp[s] + pos8);
            const __m256 vvsc  = _mm256_load_ps(pf_v_scale[s] + pos8);
            for (int64_t qg = 0; qg < n_qg; ++qg) {
                const __m256 vw  = _mm256_load_ps(pf_tmp.w_pf[qg]);
                const __m256 wzp = _mm256_mul_ps(vw, vvzp);
                __m128 szp4 = _mm_add_ps(_mm256_castps256_ps128(wzp), _mm256_extractf128_ps(wzp, 1));
                szp4 = _mm_hadd_ps(szp4, szp4);
                szp4 = _mm_hadd_ps(szp4, szp4);
                pf_zp_sum[s][qg] += _mm_cvtss_f32(szp4);
                wukong_store128_ps(pf_tmp.w_sc[qg], _mm256_mul_ps(vw, vvsc));
            }

            const uint8_t * rec_vs = (const uint8_t *) v.records->data +
                (kv_head * pf_slices + s) * v.records->nb[1] + rv.record_group * v.records->nb[2] +
                pos8 * v_row_bytes;
            float * acc_slice = tls_pf_accrec + s * n_qg * pf_rdim;
            for (int d = 0; d < pf_rdim; d += 8) {
                __m128 vlo[8] = {}, vhi[8] = {};
                const int pay_off = (d >> 3) * V_BITS;
                if (active8 == 0xFFu) {
                    for (int b = 0; b < 8; ++b) {
                        kvarn_cpu_unpack8_xmm_t<V_BITS>(rec_vs + b * v_row_bytes + pay_off, vlo[b], vhi[b]);
                    }
                    for (int64_t qg0 = 0; qg0 < n_qg; qg0 += 2) {
                        const int64_t qgn = std::min<int64_t>(2, n_qg - qg0);
                        float * ar0 = acc_slice + (qg0 + 0) * pf_rdim + d;
                        float * ar1 = qgn > 1 ? acc_slice + (qg0 + 1) * pf_rdim + d : ar0;
                        __m128 a0_lo = _mm_loadu_ps(ar0 + 0), a0_hi = _mm_loadu_ps(ar0 + 4);
                        __m128 a1_lo = qgn > 1 ? _mm_loadu_ps(ar1 + 0) : _mm_setzero_ps();
                        __m128 a1_hi = qgn > 1 ? _mm_loadu_ps(ar1 + 4) : _mm_setzero_ps();
                        for (int b = 0; b < 8; ++b) {
                            const __m128 vw0 = _mm_broadcast_ss(&pf_tmp.w_sc[qg0 + 0][b]);
                            a0_lo = _mm_fmadd_ps(vw0, vlo[b], a0_lo);
                            a0_hi = _mm_fmadd_ps(vw0, vhi[b], a0_hi);
                            if (qgn > 1) {
                                const __m128 vw1 = _mm_broadcast_ss(&pf_tmp.w_sc[qg0 + 1][b]);
                                a1_lo = _mm_fmadd_ps(vw1, vlo[b], a1_lo);
                                a1_hi = _mm_fmadd_ps(vw1, vhi[b], a1_hi);
                            }
                        }
                        _mm_storeu_ps(ar0 + 0, a0_lo);
                        _mm_storeu_ps(ar0 + 4, a0_hi);
                        if (qgn > 1) {
                            _mm_storeu_ps(ar1 + 0, a1_lo);
                            _mm_storeu_ps(ar1 + 4, a1_hi);
                        }
                    }
                } else {
                    for (int b = 0; b < 8; ++b) {
                        if (active8 & (1u << b)) {
                            kvarn_cpu_unpack8_xmm_t<V_BITS>(rec_vs + b * v_row_bytes + pay_off, vlo[b], vhi[b]);
                        }
                    }
                    for (int64_t qg0 = 0; qg0 < n_qg; qg0 += 2) {
                        const int64_t qgn = std::min<int64_t>(2, n_qg - qg0);
                        float * ar0 = acc_slice + (qg0 + 0) * pf_rdim + d;
                        float * ar1 = qgn > 1 ? acc_slice + (qg0 + 1) * pf_rdim + d : ar0;
                        __m128 a0_lo = _mm_loadu_ps(ar0 + 0), a0_hi = _mm_loadu_ps(ar0 + 4);
                        __m128 a1_lo = qgn > 1 ? _mm_loadu_ps(ar1 + 0) : _mm_setzero_ps();
                        __m128 a1_hi = qgn > 1 ? _mm_loadu_ps(ar1 + 4) : _mm_setzero_ps();
                        for (int b = 0; b < 8; ++b) {
                            if ((active8 & (1u << b)) == 0) continue;
                            const __m128 vw0 = _mm_broadcast_ss(&pf_tmp.w_sc[qg0 + 0][b]);
                            a0_lo = _mm_fmadd_ps(vw0, vlo[b], a0_lo);
                            a0_hi = _mm_fmadd_ps(vw0, vhi[b], a0_hi);
                            if (qgn > 1) {
                                const __m128 vw1 = _mm_broadcast_ss(&pf_tmp.w_sc[qg0 + 1][b]);
                                a1_lo = _mm_fmadd_ps(vw1, vlo[b], a1_lo);
                                a1_hi = _mm_fmadd_ps(vw1, vhi[b], a1_hi);
                            }
                        }
                        _mm_storeu_ps(ar0 + 0, a0_lo);
                        _mm_storeu_ps(ar0 + 4, a0_hi);
                        if (qgn > 1) {
                            _mm_storeu_ps(ar1 + 0, a1_lo);
                            _mm_storeu_ps(ar1 + 4, a1_hi);
                        }
                    }
                }
            }
        }
    }
}
#endif

static void kvarn_cpu_attn_load_row(
        const kvarn_cpu_attn_side & side,
        int64_t token,
        int64_t logical_head,
        int64_t out_stream,
        float * dst) {
    const kvarn_cpu_attn_ref ref = kvarn_cpu_attn_resolve(side, token, out_stream);
    const int64_t head0 = logical_head * side.head_slices;
    if (ref.from_stage) {
        const bool contig_dim = (side.stage->nb[0] == sizeof(ggml_fp16_t));
        for (int64_t slice = 0; slice < side.head_slices; ++slice) {
            const int64_t head = head0 + slice;
            const char * base = (const char *) side.stage->data +
                head * side.stage->nb[1] + ref.stage_pos * side.stage->nb[2];
            float * out = dst + slice * side.record_dim;
            if (contig_dim) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                const ggml_fp16_t * sp = (const ggml_fp16_t *) base;
                for (int64_t dim = 0; dim < side.record_dim; dim += 8) {
                    wukong_storeu128_ps(out + dim, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (sp + dim))));
                }
                continue;
#endif
            }
            for (int64_t dim = 0; dim < side.record_dim; ++dim) {
                out[dim] = ggml_fp16_to_fp32(*(const ggml_fp16_t *) (base + dim * side.stage->nb[0]));
            }
        }
        return;
    }
    if (ref.from_record) {
        const auto layout = kvarn_cpu_make_record_layout(side.record_dim, side.bits, side.value);
        const int pos = int(ref.position);
        for (int64_t slice = 0; slice < side.head_slices; ++slice) {
            const int64_t head = head0 + slice;
            const uint8_t * record = (const uint8_t *) side.records->data +
                head * side.records->nb[1] + ref.record_group * side.records->nb[2];
            float * out = dst + slice * side.record_dim;

            if (side.record_dim == 64 || side.record_dim == KVAR_N_GROUP) {
                if (side.value) {
                    ggml_fp16_t s16, z16;
                    memcpy(&s16, record + layout.scale_axis_off + pos * sizeof(ggml_fp16_t), sizeof(s16));
                    memcpy(&z16, record + layout.zp_axis_off    + pos * sizeof(ggml_fp16_t), sizeof(z16));
                    const float sc = ggml_fp16_to_fp32(s16);
                    const float zp = ggml_fp16_to_fp32(z16);
                    const int row_bytes = (side.record_dim * side.bits) / 8;
                    const uint8_t * pay = record + pos * row_bytes;
                    const ggml_fp16_t * oth = (const ggml_fp16_t *) (record + layout.other_axis_off);
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const __m256 vsc = _mm256_set1_ps(sc);
                    const __m256 vzp = _mm256_set1_ps(zp);
                    if (side.bits == 4) {
                        const int n_blk = side.record_dim >> 5;
                        const __m128i m0f = _mm_set1_epi8(0x0F);
                        for (int blk = 0; blk < n_blk; ++blk) {
                            const __m128i raw = _mm_loadu_si128((const __m128i *) (pay + blk * 16));
                            const __m128i ev  = _mm_and_si128(raw, m0f);
                            const __m128i od  = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                            const __m128i b0  = _mm_unpacklo_epi8(ev, od);
                            const __m128i b1  = _mm_unpackhi_epi8(ev, od);
                            const __m128i chunks[4] = { b0, _mm_srli_si128(b0, 8), b1, _mm_srli_si128(b1, 8) };
                            for (int c = 0; c < 4; ++c) {
                                const int off = blk * 32 + c * 8;
                                const __m256 qf = _mm256_set_m128(
                                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(chunks[c], 4))),
                                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(chunks[c])));
                                const __m256 vo = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (oth + off)));
                                wukong_storeu128_ps(out + off, _mm256_mul_ps(_mm256_fmadd_ps(qf, vsc, vzp), vo));
                            }
                        }
                    } else {
                        for (int d = 0; d < side.record_dim; d += 8) {
                            const __m256 qf = kvarn_cpu_unpack8_ps(pay + (d >> 3) * side.bits, side.bits);
                            const __m256 vo = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (oth + d)));
                            wukong_storeu128_ps(out + d, _mm256_mul_ps(_mm256_fmadd_ps(qf, vsc, vzp), vo));
                        }
                    }
                    continue;
#else
                    if (side.bits == 4) {
                        for (int d = 0; d < side.record_dim; ++d) {
                            const uint8_t q = (d & 1) ? (pay[d >> 1] >> 4) : (pay[d >> 1] & 0x0Fu);
                            out[d] = (float(q) * sc + zp) * ggml_fp16_to_fp32(oth[d]);
                        }
                        continue;
                    }
#endif
                } else {
                    ggml_fp16_t o16;
                    memcpy(&o16, record + layout.other_axis_off + pos * sizeof(ggml_fp16_t), sizeof(o16));
                    const float oth = ggml_fp16_to_fp32(o16);
                    const int k_row_bytes = (KVAR_N_GROUP * side.bits) / 8;
                    const ggml_fp16_t * scp = (const ggml_fp16_t *) (record + layout.scale_axis_off);
                    const ggml_fp16_t * zpp = (const ggml_fp16_t *) (record + layout.zp_axis_off);
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const __m256 voth = _mm256_set1_ps(oth);
                    if (side.bits == 4) {
                        const int byte_off = pos >> 1;
                        const int shift = (pos & 1) * 4;
                        for (int d = 0; d < side.record_dim; d += 8) {
                            const uint8_t * bp = record + d * k_row_bytes + byte_off;
                            const __m128i bytes = _mm_set_epi8(
                                0, 0, 0, 0, 0, 0, 0, 0,
                                bp[7 * k_row_bytes], bp[6 * k_row_bytes], bp[5 * k_row_bytes], bp[4 * k_row_bytes],
                                bp[3 * k_row_bytes], bp[2 * k_row_bytes], bp[1 * k_row_bytes], bp[0 * k_row_bytes]);
                            const __m128i nibs = _mm_and_si128(
                                shift ? _mm_srli_epi16(bytes, 4) : bytes,
                                _mm_set1_epi8(0x0F));
                            const __m256 qf = _mm256_set_m128(
                                _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(nibs, 4))),
                                _mm_cvtepi32_ps(_mm_cvtepu8_epi32(nibs)));
                            const __m256 vs = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (scp + d)));
                            const __m256 vz = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (zpp + d)));
                            wukong_storeu128_ps(out + d, _mm256_mul_ps(_mm256_fmadd_ps(qf, vs, vz), voth));
                        }
                    } else {
                        const int bit_off = pos * side.bits;
                        const int byte_off = bit_off >> 3;
                        const int bit_shift = bit_off & 7;
                        const uint8_t mask_b = uint8_t((1u << side.bits) - 1u);
                        for (int d = 0; d < side.record_dim; d += 8) {
                            alignas(16) int32_t qi[8];
                            const uint8_t * bp = record + d * k_row_bytes + byte_off;
                            if (bit_shift + side.bits <= 8) {
                                for (int r = 0; r < 8; ++r) {
                                    qi[r] = (bp[r * k_row_bytes] >> bit_shift) & mask_b;
                                }
                            } else {
                                for (int r = 0; r < 8; ++r) {
                                    uint16_t raw16;
                                    memcpy(&raw16, bp + r * k_row_bytes, sizeof(raw16));
                                    qi[r] = (raw16 >> bit_shift) & mask_b;
                                }
                            }
                            const __m256 qf = _mm256_set_m128(
                                _mm_cvtepi32_ps(_mm_load_si128((const __m128i *) (qi + 4))),
                                _mm_cvtepi32_ps(_mm_load_si128((const __m128i *) qi)));
                            const __m256 vs = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (scp + d)));
                            const __m256 vz = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (zpp + d)));
                            wukong_storeu128_ps(out + d, _mm256_mul_ps(_mm256_fmadd_ps(qf, vs, vz), voth));
                        }
                    }
                    continue;
#else
                    if (side.bits == 4) {
                        const int byte_off = pos >> 1;
                        const int shift = (pos & 1) * 4;
                        for (int d = 0; d < side.record_dim; ++d) {
                            const uint8_t q = (record[d * k_row_bytes + byte_off] >> shift) & 0x0Fu;
                            out[d] = (float(q) * ggml_fp16_to_fp32(scp[d]) + ggml_fp16_to_fp32(zpp[d])) * oth;
                        }
                        continue;
                    }
#endif
                }
            }

            // General bits fallback with hoisted layout
            for (int dim = 0; dim < side.record_dim; ++dim) {
                const int row = side.value ? pos : dim;
                const int col = side.value ? dim : pos;
                ggml_fp16_t s16, z16, o16;
                memcpy(&s16, record + layout.scale_axis_off + row * sizeof(s16), sizeof(s16));
                memcpy(&z16, record + layout.zp_axis_off    + row * sizeof(z16), sizeof(z16));
                memcpy(&o16, record + layout.other_axis_off + col * sizeof(o16), sizeof(o16));
                const uint8_t q = kvarn_cpu_unpack(record, row * layout.cols + col, side.bits);
                out[dim] = (float(q) * ggml_fp16_to_fp32(s16) + ggml_fp16_to_fp32(z16)) * ggml_fp16_to_fp32(o16);
            }
        }
        return;
    }
    std::fill(dst, dst + side.record_dim * side.head_slices, 0.0f);
}

static bool ggml_compute_forward_flash_attn_ext_kvarn(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    kvarn_cpu_attn_side k;
    kvarn_cpu_attn_side v;
    const bool has_k = kvarn_cpu_attn_parse_side(dst->src[1], k);
    const bool has_v = kvarn_cpu_attn_parse_side(dst->src[2], v);
    if (!has_k && !has_v) {
        return false;
    }

    const ggml_tensor * kv_rows = nullptr;
    if (dst->src[5] != nullptr && dst->src[5]->type == GGML_TYPE_I32) {
        kv_rows = dst->src[5];
    } else if (k.view->src[3] != nullptr && k.view->src[3]->type == GGML_TYPE_I32) {
        kv_rows = k.view->src[3];
    }
    GGML_ASSERT(has_k && has_v);
    GGML_ASSERT(!k.value && v.value);
    GGML_ASSERT(k.n_stream == v.n_stream && k.stream_start == v.stream_start);
    GGML_ASSERT(k.swa == v.swa && k.head_slices == v.head_slices && k.record_dim == v.record_dim);
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->src[0]->ne[0] == dst->src[1]->ne[0]);
    GGML_ASSERT(dst->src[0]->ne[0] == dst->src[2]->ne[0]);
    GGML_ASSERT(dst->src[1]->ne[1] == dst->src[2]->ne[1]);
    GGML_ASSERT(dst->src[1]->ne[2] == dst->src[2]->ne[2]);
    GGML_ASSERT(dst->src[1]->ne[3] == dst->src[2]->ne[3]);
    if (kv_rows != nullptr) {
        GGML_ASSERT(k.n_stream == 1 && !k.swa && !k.read_indirect && !v.read_indirect);
        GGML_ASSERT(kv_rows->ne[1] == dst->src[0]->ne[3] && ggml_is_contiguous(kv_rows));
    } else {
        GGML_ASSERT(dst->src[0]->ne[3] == k.n_stream);
    }
    GGML_ASSERT(dst->src[0]->ne[2] % dst->src[1]->ne[2] == 0);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * k_tail = (dst->src[5] && dst->src[5]->type != GGML_TYPE_I32) ? dst->src[5] : nullptr;
    const ggml_tensor * v_tail = dst->src[6];
    const ggml_tensor * tail_mask = dst->src[7];
    const ggml_tensor * query_order = dst->src[8];
    const ggml_tensor * run_desc = dst->src[9];
    const ggml_tensor * k_tail_current = dst->src[10];
    const ggml_tensor * v_tail_current = dst->src[11];
    const int64_t head_dim = q->ne[0];
    const int64_t n_query = q->ne[1];
    const int64_t n_query_heads = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv = dst->src[1]->ne[1];
    const int64_t n_kv_heads = dst->src[1]->ne[2];
    const int64_t gqa = n_query_heads / n_kv_heads;
    GGML_ASSERT(head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512);
    GGML_ASSERT(k.head_slices == head_dim / k.record_dim);
    GGML_ASSERT(mask == nullptr || mask->type == GGML_TYPE_F16);
    GGML_ASSERT((k_tail == nullptr) ==
        (v_tail == nullptr && tail_mask == nullptr &&
         query_order == nullptr && run_desc == nullptr));
    GGML_ASSERT((k_tail_current == nullptr) == (v_tail_current == nullptr));
    if (k_tail != nullptr) {
        GGML_ASSERT(v_tail != nullptr && tail_mask != nullptr &&
            query_order != nullptr && run_desc != nullptr);
        GGML_ASSERT((k_tail->type == GGML_TYPE_F16 || k_tail->type == GGML_TYPE_BF16) &&
            (v_tail->type == GGML_TYPE_F16 || v_tail->type == GGML_TYPE_BF16));
        GGML_ASSERT(tail_mask->type == GGML_TYPE_F16 &&
            query_order->type == GGML_TYPE_I32 &&
            run_desc->type == GGML_TYPE_I32);
        GGML_ASSERT(k_tail->ne[0] == head_dim && v_tail->ne[0] == head_dim);
        GGML_ASSERT(k_tail->ne[2] == n_kv_heads && v_tail->ne[2] == n_kv_heads);
        GGML_ASSERT(query_order->ne[1] == run_desc->ne[1]);
        GGML_ASSERT(run_desc->ne[0] >= 6 + tail_mask->ne[0]);
        if (k_tail_current != nullptr) {
            GGML_ASSERT((k_tail_current->type == GGML_TYPE_F16 || k_tail_current->type == GGML_TYPE_BF16) &&
                (v_tail_current->type == GGML_TYPE_F16 || v_tail_current->type == GGML_TYPE_BF16));
            GGML_ASSERT(k_tail_current->ne[0] == head_dim && v_tail_current->ne[0] == head_dim);
            GGML_ASSERT(k_tail_current->ne[1] == v_tail_current->ne[1]);
            GGML_ASSERT(k_tail_current->ne[2] == n_kv_heads && v_tail_current->ne[2] == n_kv_heads);
            GGML_ASSERT(k_tail_current->ne[3] == 1 && v_tail_current->ne[3] == 1);
        }
    }

    float scale = 1.0f;
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head_log2 = 1u << uint32_t(floor(log2(double(n_query_heads))));
    const float m0 = powf(2.0f, -max_bias / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // Fast GQA + Split-KV path for single-token decode (with or without packed tail).
    const char * kvarn_fast_env = std::getenv("BEEHIVE_KVARN_FAST");
    const bool use_kvarn_fast = !kv_rows && !params->use_ref && !(kvarn_fast_env && kvarn_fast_env[0] == '0') &&
        n_query == 1 && n_stream == 1 && gqa >= 1 && gqa <= 16;

    const int32_t * fast_desc = nullptr;
    bool fast_body_packed = false;
    int64_t fast_n_body = n_kv;
    if (use_kvarn_fast && k_tail != nullptr) {
        const int32_t * order = (const int32_t *) query_order->data;
        int64_t active = -1;
        for (int64_t packed = 0; packed < ggml_nelements(query_order); ++packed) {
            if (order[packed] == 0) {
                active = packed / query_order->ne[0];
                break;
            }
        }
        GGML_ASSERT(active >= 0 && active < run_desc->ne[1]);
        fast_desc = (const int32_t *) run_desc->data + active * run_desc->ne[0];
        fast_body_packed = run_desc->ne[0] > 6 + tail_mask->ne[0];
        fast_n_body = fast_body_packed ? fast_desc[5] : n_kv;
        GGML_ASSERT(fast_n_body >= 0 && fast_n_body <= n_kv);
    }

    const size_t need_partials = (size_t) n_query_heads * (size_t) params->nth * (size_t) (2 + head_dim) * sizeof(float);
    const bool use_kvarn_split = use_kvarn_fast && fast_n_body >= 512 && params->nth > 1 && params->wsize >= need_partials;

    const char * rb_slice_env = std::getenv("BEEHIVE_KVARN_RB_SLICE");
    const bool rb_slice_en = !(rb_slice_env && rb_slice_env[0] == '0');
    const char * kvarn_stripe_env = std::getenv("BEEHIVE_KVARN_NUMA_STRIPE");
    const bool kvarn_numa_stripe_en = !(kvarn_stripe_env && kvarn_stripe_env[0] == '0');

    if (use_kvarn_fast) {
        const int64_t kv_start = use_kvarn_split ? 0 : (n_kv_heads * params->ith) / params->nth;
        const int64_t kv_end   = use_kvarn_split ? n_kv_heads : (n_kv_heads * (params->ith + 1)) / params->nth;

        const int64_t kv_stripe_rows = kvarn_numa_stripe_en ? ggml_topology_kv_stripe_rows() : 0;
        const int64_t stripe_groups = kv_stripe_rows > 0 ? std::max<int64_t>(1, kv_stripe_rows / KVAR_N_GROUP) : 0;
        const int64_t n_body_groups = (fast_n_body + KVAR_N_GROUP - 1) / KVAR_N_GROUP;
        int node_slot = 0, local_ith = 0, local_nth = 1, n_numa = 1;
        const bool use_kvarn_numa_stripes = use_kvarn_split && stripe_groups > 0 &&
            !fast_body_packed && !k.swa && !v.swa && !k.read_indirect && !v.read_indirect &&
            n_body_groups >= stripe_groups * 2 &&
            ggml_threadpool_numa_info(params->threadpool, params->ith, &node_slot, &n_numa) &&
            ggml_threadpool_numa_local_rank(params->threadpool, params->ith, &node_slot, &local_ith, &local_nth);

        int64_t contig_tok_start = 0;
        int64_t contig_tok_end   = fast_n_body;
        if (use_kvarn_split && !use_kvarn_numa_stripes) {
            const int64_t align_unit = (fast_n_body >= int64_t(params->nth) * KVAR_N_GROUP) ? KVAR_N_GROUP : 8;
            const int64_t n_units = (fast_n_body + align_unit - 1) / align_unit;
            contig_tok_start = std::min(fast_n_body, ((n_units * params->ith) / params->nth) * align_unit);
            contig_tok_end   = std::min(fast_n_body, ((n_units * (params->ith + 1)) / params->nth) * align_unit);
        }

        const int64_t partial_size   = 2 + head_dim;
        const int64_t partial_stride = params->nth * partial_size;
        float * partials_base = use_kvarn_split ? (float *) params->wdata : nullptr;
        float * chunk_partials = use_kvarn_split ? (partials_base + params->ith * partial_size) : nullptr;

        static thread_local std::vector<float> tls_kvarn_acc;
        if (tls_kvarn_acc.size() < (size_t) (gqa * head_dim)) {
            tls_kvarn_acc.resize((size_t) (gqa * head_dim));
        }

#if GGML_WUKONG_FA_AVX1_F16C_FMA
        const int kvarn_int_qk = beehive_parse_env_mode("BEEHIVE_KVARN_INT_QK");
        const int kvarn_int_pv = beehive_parse_env_mode("BEEHIVE_KVARN_INT_PV");
        struct tls_kvarn_rb_buf {
            alignas(32) float q_pre[16][KVAR_RB_Q_STRIDE];
            alignas(32) float Q_scaled_rb[16][KVAR_RB_Q_STRIDE];
            alignas(32) float acc_rec_rb[16][KVAR_RB_Q_STRIDE];
            alignas(32) float k_other_rb[4][KVAR_RB_G_STRIDE];
            alignas(32) float v_scale_rb[4][KVAR_RB_G_STRIDE];
            alignas(32) float v_zp_rb[4][KVAR_RB_G_STRIDE];
            alignas(32) float v_other_rb[4][KVAR_RB_G_STRIDE];
            alignas(32) float w_sc_arr[4][16][8];
            alignas(16) float qp32_hi_rb[8][4][KVAR_RB_H_STRIDE];
            alignas(16) float qp32_lo_rb[8][4][KVAR_RB_H_STRIDE];
        };
        static thread_local tls_kvarn_rb_buf tls_rb;
#else
        struct tls_kvarn_rb_buf {
            alignas(32) float q_pre[16][4 * KVAR_N_GROUP + 16];
        };
        static thread_local tls_kvarn_rb_buf tls_rb;
#endif

        const bool shared_mask = (mask != nullptr && mask->ne[2] == 1);
        const ggml_fp16_t * mp_shared = shared_mask ? (const ggml_fp16_t *) mask->data : nullptr;
        const bool dense_direct = !fast_body_packed && !k.read_indirect && !v.read_indirect && !k.swa && !v.swa;

        for (int64_t kv_head = kv_start; kv_head < kv_end; ++kv_head) {
            float M[16];
            float S[16];
            float slopes[16];
            const float * q_rows[16];
            const float * q_pre_rows[16];
            const ggml_fp16_t * mp_rows[16];
            float * acc_base = tls_kvarn_acc.data();
            memset(acc_base, 0, (size_t) (gqa * head_dim) * sizeof(float));

            for (int64_t g = 0; g < gqa; ++g) {
                const int64_t qh = kv_head * gqa + g;
                M[g] = -INFINITY;
                S[g] = 0.0f;
                slopes[g] = max_bias > 0.0f
                    ? (uint32_t(qh) < n_head_log2 ? powf(m0, float(qh + 1)) : powf(m1, float(2 * (qh - n_head_log2) + 1)))
                    : 1.0f;
                q_rows[g] = (const float *) ((const char *) q->data + qh * q->nb[2]);
                if (logit_softcap == 0.0f) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    const __m256 vsc = _mm256_set1_ps(scale);
                    for (int64_t d = 0; d < head_dim; d += 8) {
                        wukong_store128_ps(tls_rb.q_pre[g] + d, _mm256_mul_ps(_mm256_loadu_ps(q_rows[g] + d), vsc));
                    }
#else
                    for (int64_t d = 0; d < head_dim; ++d) {
                        tls_rb.q_pre[g][d] = q_rows[g][d] * scale;
                    }
#endif
                    q_pre_rows[g] = tls_rb.q_pre[g];
                } else {
                    q_pre_rows[g] = q_rows[g];
                }
                mp_rows[g] = mask
                    ? (const ggml_fp16_t *) ((const char *) mask->data + (qh % mask->ne[2]) * mask->nb[2])
                    : nullptr;
            }

#if GGML_WUKONG_FA_AVX1_F16C_FMA
            const bool can_record_block = (logit_softcap == 0.0f) && (rb_slice_en
                ? (k.head_slices == v.head_slices &&
                   (k.head_slices == 1 || k.head_slices == 2 || k.head_slices == 4) &&
                   (k.record_dim == 64 || k.record_dim == KVAR_N_GROUP) &&
                   gqa <= 16)
                : (k.bits == 4 && v.bits == 4 && k.head_slices == 1 && v.head_slices == 1 &&
                   (head_dim == 64 || head_dim == KVAR_N_GROUP) && gqa <= 8));
            const int n_slices = (int) k.head_slices;
            const int rec_dim  = (int) k.record_dim;
            const bool use_int_rb = (kvarn_int_qk > 0 || kvarn_int_pv > 0) &&
                k.bits == 4 && v.bits == 4 && gqa <= 8;
            const auto k_layout_rb = kvarn_cpu_make_record_layout(k.record_dim, k.bits, false);
            const auto v_layout_rb = kvarn_cpu_make_record_layout(v.record_dim, v.bits, true);
            int64_t cur_k_grp = -1;
            int64_t cur_v_grp = -1;
            float q_i8_scale_rb[8][4][KVAR_N_GROUP / 32] = {};
            float k_bias_rb[16][4] = {};
            float M_rec_rb[16];
            float S_rec_rb[16];
            float zp_sum_rb[16][4] = {};
            for (int g = 0; g < 16; ++g) {
                M_rec_rb[g] = -INFINITY;
                S_rec_rb[g] = 0.0f;
            }
            const auto flush_v_rec = [&]() {
                if (cur_v_grp < 0) return;
                for (int64_t g = 0; g < gqa; ++g) {
                    if (S_rec_rb[g] <= 0.0f) continue;
                    const float next_m = std::max(M[g], M_rec_rb[g]);
                    const float s_old  = (M[g] == -INFINITY) ? 0.0f : expf(M[g] - next_m);
                    const float s_new  = expf(M_rec_rb[g] - next_m);
                    const __m256 vsold = _mm256_set1_ps(s_old);
                    const __m256 vsnew = _mm256_set1_ps(s_new);
                    float * acc_g = acc_base + g * head_dim;
                    for (int s = 0; s < n_slices; ++s) {
                        const __m256 vzp = _mm256_set1_ps(zp_sum_rb[g][s]);
                        const float * vo_p  = tls_rb.v_other_rb[s];
                        const float * ar_p  = tls_rb.acc_rec_rb[g] + s * rec_dim;
                        float * ag_p = acc_g + s * rec_dim;
                        for (int d = 0; d < rec_dim; d += 8) {
                            const __m256 vo = _mm256_load_ps(vo_p + d);
                            const __m256 vr = _mm256_mul_ps(_mm256_add_ps(_mm256_load_ps(ar_p + d), vzp), vo);
                            const __m256 va = _mm256_loadu_ps(ag_p + d);
                            wukong_storeu128_ps(ag_p + d, _mm256_fmadd_ps(vr, vsnew, _mm256_mul_ps(va, vsold)));
                        }
                    }
                    S[g] = S[g] * s_old + S_rec_rb[g] * s_new;
                    M[g] = next_m;
                }
                cur_v_grp = -1;
            };
#endif

            const int64_t stripe_phase  = use_kvarn_numa_stripes ? (int64_t(node_slot) + int64_t(local_ith) * n_numa) : 0;
            const int64_t stripe_stride = use_kvarn_numa_stripes ? (int64_t(n_numa) * local_nth) : 1;
            const int64_t first_grp = use_kvarn_numa_stripes ? (stripe_phase * stripe_groups) : 0;
            const int64_t grp_end   = use_kvarn_numa_stripes ? n_body_groups : 1;
            const int64_t grp_step  = use_kvarn_numa_stripes ? (stripe_stride * stripe_groups) : 1;

            for (int64_t stripe_grp = first_grp; stripe_grp < grp_end; stripe_grp += grp_step) {
                const int64_t range_start = use_kvarn_numa_stripes ? (stripe_grp * KVAR_N_GROUP) : contig_tok_start;
                const int64_t range_end   = use_kvarn_numa_stripes
                    ? std::min(fast_n_body, (stripe_grp + stripe_groups) * KVAR_N_GROUP)
                    : contig_tok_end;
                int64_t cached_dense_grp = -1;
                bool cached_dense_rec_ok = false;
                int64_t cached_k_grp = -1;
                int64_t cached_v_grp = -1;

                for (int64_t packed = range_start; packed < range_end; ) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    if (can_record_block && packed + 8 <= range_end) {
                        bool batch_ok = false;
                        int batch_n = 8;
                        int64_t k_rec_grp = -1, k_pos0 = 0;
                        int64_t v_rec_grp = -1, v_pos0 = 0;
                        int64_t toks[16];
                        if (dense_direct) {
                            const int64_t dg = packed / KVAR_N_GROUP;
                            const int64_t dp = packed & (KVAR_N_GROUP - 1);
                            if (dg != cached_dense_grp) {
                                cached_dense_grp = dg;
                                const kvarn_cpu_attn_ref rk_chk = kvarn_cpu_attn_resolve(k, packed, 0);
                                const kvarn_cpu_attn_ref rv_chk = kvarn_cpu_attn_resolve(v, packed, 0);
                                cached_dense_rec_ok = rk_chk.from_record && rv_chk.from_record &&
                                    rk_chk.position == dp && rv_chk.position == dp;
                                cached_k_grp = rk_chk.record_group;
                                cached_v_grp = rv_chk.record_group;
                            }
                            if (cached_dense_rec_ok && (dp & 7) == 0 && dp + 8 <= KVAR_N_GROUP) {
                                batch_ok = true;
                                k_rec_grp = cached_k_grp;
                                v_rec_grp = cached_v_grp;
                                k_pos0 = dp;
                                v_pos0 = dp;
                                if (use_int_rb && kvarn_int_qk > 0 && (dp & 15) == 0 && dp + 16 <= KVAR_N_GROUP && packed + 16 <= range_end) {
                                    batch_n = 16;
                                }
                                for (int b = 0; b < batch_n; ++b) {
                                    toks[b] = packed + b;
                                }
                            }
                        } else {
                            const int64_t t0 = fast_body_packed ? fast_desc[6 + tail_mask->ne[0] + packed] : packed;
                            const kvarn_cpu_attn_ref rk0 = kvarn_cpu_attn_resolve(k, t0, 0);
                            const kvarn_cpu_attn_ref rv0 = kvarn_cpu_attn_resolve(v, t0, 0);
                            if (rk0.from_record && rv0.from_record && (rk0.position & 7) == 0 && (rv0.position & 7) == 0) {
                                batch_ok = true;
                                toks[0] = t0;
                                k_rec_grp = rk0.record_group;
                                v_rec_grp = rv0.record_group;
                                k_pos0 = rk0.position;
                                v_pos0 = rv0.position;
                                for (int b = 1; b < 8; ++b) {
                                    const int64_t tb = fast_body_packed ? fast_desc[6 + tail_mask->ne[0] + packed + b] : packed + b;
                                    toks[b] = tb;
                                    const kvarn_cpu_attn_ref rkb = kvarn_cpu_attn_resolve(k, tb, 0);
                                    const kvarn_cpu_attn_ref rvb = kvarn_cpu_attn_resolve(v, tb, 0);
                                    if (!rkb.from_record || !rvb.from_record ||
                                        rkb.record_group != k_rec_grp || rkb.position != k_pos0 + b ||
                                        rvb.record_group != v_rec_grp || rvb.position != v_pos0 + b) {
                                        batch_ok = false;
                                        break;
                                    }
                                }
                                if (batch_ok && use_int_rb && kvarn_int_qk > 0 && (k_pos0 & 15) == 0 && (v_pos0 & 15) == 0 && packed + 16 <= range_end) {
                                    batch_n = 16;
                                    for (int b = 8; b < 16; ++b) {
                                        const int64_t tb = fast_body_packed ? fast_desc[6 + tail_mask->ne[0] + packed + b] : packed + b;
                                        toks[b] = tb;
                                        const kvarn_cpu_attn_ref rkb = kvarn_cpu_attn_resolve(k, tb, 0);
                                        const kvarn_cpu_attn_ref rvb = kvarn_cpu_attn_resolve(v, tb, 0);
                                        if (!rkb.from_record || !rvb.from_record ||
                                            rkb.record_group != k_rec_grp || rkb.position != k_pos0 + b ||
                                            rvb.record_group != v_rec_grp || rvb.position != v_pos0 + b) {
                                            batch_n = 8;
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        if (batch_ok) {
                            if (mp_shared) {
                                bool all_masked = true;
                                for (int b = 0; b < batch_n; ++b) {
                                    uint16_t mbits;
                                    memcpy(&mbits, (const char *) mp_shared + toks[b] * mask->nb[0], sizeof(mbits));
                                    if (mbits != 0xFC00u) {
                                        all_masked = false;
                                        break;
                                    }
                                }
                                if (all_masked) {
                                    packed += batch_n;
                                    continue;
                                }
                            }

                            if (cur_k_grp != k_rec_grp) {
                                cur_k_grp = k_rec_grp;
                                for (int s = 0; s < n_slices; ++s) {
                                    const uint8_t * rec_ks = (const uint8_t *) k.records->data +
                                        (kv_head * n_slices + s) * k.records->nb[1] + k_rec_grp * k.records->nb[2];
                                    const ggml_fp16_t * scp = (const ggml_fp16_t *) (rec_ks + k_layout_rb.scale_axis_off);
                                    const ggml_fp16_t * zpp = (const ggml_fp16_t *) (rec_ks + k_layout_rb.zp_axis_off);
                                    const ggml_fp16_t * othp = (const ggml_fp16_t *) (rec_ks + k_layout_rb.other_axis_off);
                                    for (int p = 0; p < KVAR_N_GROUP; p += 8) {
                                        wukong_store128_ps(tls_rb.k_other_rb[s] + p, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (othp + p))));
                                    }
                                    for (int64_t g = 0; g < gqa; ++g) {
                                        __m256 vbias = _mm256_setzero_ps();
                                        const float * qr = q_pre_rows[g] + s * rec_dim;
                                        float * qsc_out = tls_rb.Q_scaled_rb[g] + s * rec_dim;
                                        for (int d = 0; d < rec_dim; d += 8) {
                                            const __m256 vq  = _mm256_load_ps(qr + d);
                                            const __m256 vsc = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (scp + d)));
                                            const __m256 vzp = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (zpp + d)));
                                            wukong_store128_ps(qsc_out + d, _mm256_mul_ps(vq, vsc));
                                            vbias = _mm256_fmadd_ps(vq, vzp, vbias);
                                        }
                                        const __m128 hi = _mm256_extractf128_ps(vbias, 1);
                                        const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vbias), hi);
                                        const __m128 s2 = _mm_hadd_ps(s4, s4);
                                        const __m128 s1 = _mm_hadd_ps(s2, s2);
                                        k_bias_rb[g][s] = _mm_cvtss_f32(s1);

                                        if (use_int_rb && kvarn_int_qk > 0) {
                                            const int n_sub = rec_dim >> 5;
                                            const float qmax_target = (kvarn_int_qk == 2) ? 16256.0f : 127.0f;
                                            for (int sub = 0; sub < n_sub; ++sub) {
                                                const float * qs = qsc_out + sub * 32;
                                                float qmax = 0.0f;
                                                for (int j = 0; j < 32; ++j) {
                                                    const float ax = std::fabs(qs[j]);
                                                    if (ax > qmax) qmax = ax;
                                                }
                                                q_i8_scale_rb[g][s][sub] = qmax / qmax_target;
                                                const float inv_q = (qmax > 0.0f) ? (qmax_target / qmax) : 0.0f;
                                                int8_t q_hi_tmp[32];
                                                int8_t q_lo_tmp[32];
                                                if (kvarn_int_qk == 2) {
                                                    for (int j = 0; j < 32; ++j) {
                                                        int32_t q15 = (int32_t) lroundf(qs[j] * inv_q);
                                                        if (q15 > 16256) q15 = 16256;
                                                        if (q15 < -16256) q15 = -16256;
                                                        int32_t qh = q15 >> 7;
                                                        if (qh < -127) qh = -127;
                                                        if (qh > 127) qh = 127;
                                                        int32_t ql = q15 - (qh << 7);
                                                        q_hi_tmp[j] = (int8_t) qh;
                                                        q_lo_tmp[j] = (int8_t) ql;
                                                    }
                                                } else {
                                                    for (int j = 0; j < 32; ++j) {
                                                        int32_t q8 = (int32_t) lroundf(qs[j] * inv_q);
                                                        if (q8 > 127) q8 = 127;
                                                        if (q8 < -127) q8 = -127;
                                                        q_hi_tmp[j] = (int8_t) q8;
                                                    }
                                                }
                                                const int pbase = sub * 16;
                                                for (int p = 0; p < 16; ++p) {
                                                    const uint16_t p16_hi = (uint16_t) ((uint8_t) q_hi_tmp[2 * p] | ((uint16_t) (uint8_t) q_hi_tmp[2 * p + 1] << 8));
                                                    const uint32_t w32_hi = (uint32_t) p16_hi | ((uint32_t) p16_hi << 16);
                                                    memcpy(&tls_rb.qp32_hi_rb[g][s][pbase + p], &w32_hi, sizeof(w32_hi));
                                                    if (kvarn_int_qk == 2) {
                                                        const uint16_t p16_lo = (uint16_t) ((uint8_t) q_lo_tmp[2 * p] | ((uint16_t) (uint8_t) q_lo_tmp[2 * p + 1] << 8));
                                                        const uint32_t w32_lo = (uint32_t) p16_lo | ((uint32_t) p16_lo << 16);
                                                        memcpy(&tls_rb.qp32_lo_rb[g][s][pbase + p], &w32_lo, sizeof(w32_lo));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if (cur_v_grp != v_rec_grp) {
                                flush_v_rec();
                                cur_v_grp = v_rec_grp;
                                for (int s = 0; s < n_slices; ++s) {
                                    const uint8_t * rec_vs = (const uint8_t *) v.records->data +
                                        (kv_head * n_slices + s) * v.records->nb[1] + v_rec_grp * v.records->nb[2];
                                    const ggml_fp16_t * scp = (const ggml_fp16_t *) (rec_vs + v_layout_rb.scale_axis_off);
                                    const ggml_fp16_t * zpp = (const ggml_fp16_t *) (rec_vs + v_layout_rb.zp_axis_off);
                                    const ggml_fp16_t * othp = (const ggml_fp16_t *) (rec_vs + v_layout_rb.other_axis_off);
                                    for (int p = 0; p < KVAR_N_GROUP; p += 8) {
                                        wukong_store128_ps(tls_rb.v_scale_rb[s] + p, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (scp + p))));
                                        wukong_store128_ps(tls_rb.v_zp_rb[s]    + p, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (zpp + p))));
                                    }
                                    for (int d = 0; d < rec_dim; d += 8) {
                                        wukong_store128_ps(tls_rb.v_other_rb[s] + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (othp + d))));
                                    }
                                }
                                for (int64_t g = 0; g < gqa; ++g) {
                                    M_rec_rb[g] = -INFINITY;
                                    S_rec_rb[g] = 0.0f;
                                    for (int s = 0; s < n_slices; ++s) {
                                        zp_sum_rb[g][s] = 0.0f;
                                    }
                                    memset(tls_rb.acc_rec_rb[g], 0, (size_t) head_dim * sizeof(float));
                                }
                            }

                            if (!use_int_rb) {
                                __m256 raw_dot[16];
                                for (int64_t g = 0; g < gqa; ++g) {
                                    raw_dot[g] = _mm256_setzero_ps();
                                }
                                for (int s = 0; s < n_slices; ++s) {
                                    const uint8_t * rec_ks = (const uint8_t *) k.records->data +
                                        (kv_head * n_slices + s) * k.records->nb[1] + k_rec_grp * k.records->nb[2];
                                    if (k.bits == 4) {
                                        kvarn_cpu_rb_qk_slice_t<4>(rec_ks, rec_dim, int(k_pos0), gqa, s, tls_rb.Q_scaled_rb, k_bias_rb, tls_rb.k_other_rb[s], raw_dot);
                                    } else if (k.bits == 8) {
                                        kvarn_cpu_rb_qk_slice_t<8>(rec_ks, rec_dim, int(k_pos0), gqa, s, tls_rb.Q_scaled_rb, k_bias_rb, tls_rb.k_other_rb[s], raw_dot);
                                    } else if (k.bits == 2) {
                                        kvarn_cpu_rb_qk_slice_t<2>(rec_ks, rec_dim, int(k_pos0), gqa, s, tls_rb.Q_scaled_rb, k_bias_rb, tls_rb.k_other_rb[s], raw_dot);
                                    } else if (k.bits == 3) {
                                        kvarn_cpu_rb_qk_slice_t<3>(rec_ks, rec_dim, int(k_pos0), gqa, s, tls_rb.Q_scaled_rb, k_bias_rb, tls_rb.k_other_rb[s], raw_dot);
                                    } else if (k.bits == 5) {
                                        kvarn_cpu_rb_qk_slice_t<5>(rec_ks, rec_dim, int(k_pos0), gqa, s, tls_rb.Q_scaled_rb, k_bias_rb, tls_rb.k_other_rb[s], raw_dot);
                                    } else {
                                        kvarn_cpu_rb_qk_slice_t<6>(rec_ks, rec_dim, int(k_pos0), gqa, s, tls_rb.Q_scaled_rb, k_bias_rb, tls_rb.k_other_rb[s], raw_dot);
                                    }
                                }

                                uint8_t active_mask = 0;
                                for (int64_t g = 0; g < gqa; ++g) {
                                    alignas(32) float m_arr[8];
                                    if (mp_rows[g]) {
                                        for (int b = 0; b < 8; ++b) {
                                            uint16_t mbits;
                                            memcpy(&mbits, (const char *) mp_rows[g] + toks[b] * mask->nb[0], sizeof(mbits));
                                            m_arr[b] = (mbits == 0xFC00u) ? -INFINITY :
                                                slopes[g] * ggml_fp16_to_fp32(*(const ggml_fp16_t *) ((const char *) mp_rows[g] + toks[b] * mask->nb[0]));
                                        }
                                    } else {
                                        memset(m_arr, 0, sizeof(m_arr));
                                    }
                                    const __m256 sc8 = _mm256_add_ps(raw_dot[g], _mm256_load_ps(m_arr));

                                    __m128 mx4 = _mm_max_ps(_mm256_castps256_ps128(sc8), _mm256_extractf128_ps(sc8, 1));
                                    mx4 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
                                    mx4 = _mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 1));
                                    const float m_blk = _mm_cvtss_f32(mx4);
                                    if (m_blk == -INFINITY) {
                                        for (int s = 0; s < n_slices; ++s) {
                                            memset(tls_rb.w_sc_arr[s][g], 0, sizeof(tls_rb.w_sc_arr[s][g]));
                                        }
                                        continue;
                                    }

                                    const float next_m = std::max(M_rec_rb[g], m_blk);
                                    const __m128 vnm   = _mm_set1_ps(next_m);
                                    const __m128 w_lo  = wukong_vexp4_ps_fma(_mm_sub_ps(_mm256_castps256_ps128(sc8), vnm));
                                    const __m128 w_hi  = wukong_vexp4_ps_fma(_mm_sub_ps(_mm256_extractf128_ps(sc8, 1), vnm));
                                    const __m256 vw    = _mm256_set_m128(w_hi, w_lo);

                                    const float old_s = (M_rec_rb[g] == -INFINITY) ? 0.0f : expf(M_rec_rb[g] - next_m);
                                    if (old_s != 1.0f && M_rec_rb[g] != -INFINITY) {
                                        const __m256 vos = _mm256_set1_ps(old_s);
                                        for (int d = 0; d < (int) head_dim; d += 8) {
                                            wukong_store128_ps(tls_rb.acc_rec_rb[g] + d, _mm256_mul_ps(_mm256_load_ps(tls_rb.acc_rec_rb[g] + d), vos));
                                        }
                                        for (int s = 0; s < n_slices; ++s) {
                                            zp_sum_rb[g][s] *= old_s;
                                        }
                                        S_rec_rb[g] *= old_s;
                                    }
                                    M_rec_rb[g] = next_m;

                                    __m128 sw4 = _mm_add_ps(w_lo, w_hi);
                                    sw4 = _mm_hadd_ps(sw4, sw4);
                                    sw4 = _mm_hadd_ps(sw4, sw4);
                                    S_rec_rb[g] += _mm_cvtss_f32(sw4);

                                    for (int s = 0; s < n_slices; ++s) {
                                        const __m256 v_vzp8 = _mm256_load_ps(tls_rb.v_zp_rb[s] + v_pos0);
                                        const __m256 wzp    = _mm256_mul_ps(vw, v_vzp8);
                                        __m128 szp4 = _mm_add_ps(_mm256_castps256_ps128(wzp), _mm256_extractf128_ps(wzp, 1));
                                        szp4 = _mm_hadd_ps(szp4, szp4);
                                        szp4 = _mm_hadd_ps(szp4, szp4);
                                        zp_sum_rb[g][s] += _mm_cvtss_f32(szp4);

                                        const __m256 v_vsc8 = _mm256_load_ps(tls_rb.v_scale_rb[s] + v_pos0);
                                        wukong_store128_ps(tls_rb.w_sc_arr[s][g], _mm256_mul_ps(vw, v_vsc8));
                                    }
                                    alignas(16) float w_tmp[8];
                                    _mm_store_ps(w_tmp + 0, w_lo);
                                    _mm_store_ps(w_tmp + 4, w_hi);
                                    for (int b = 0; b < 8; ++b) {
                                        if (w_tmp[b] > 0.0f) active_mask |= uint8_t(1u << b);
                                    }
                                }

                                for (int s = 0; s < n_slices; ++s) {
                                    const uint8_t * rec_vs = (const uint8_t *) v.records->data +
                                        (kv_head * n_slices + s) * v.records->nb[1] + v_rec_grp * v.records->nb[2];
                                    if (v.bits == 4) {
                                        kvarn_cpu_rb_pv_slice_t<4>(rec_vs, rec_dim, int(v_pos0), gqa, s, active_mask, tls_rb.w_sc_arr[s], tls_rb.acc_rec_rb);
                                    } else if (v.bits == 8) {
                                        kvarn_cpu_rb_pv_slice_t<8>(rec_vs, rec_dim, int(v_pos0), gqa, s, active_mask, tls_rb.w_sc_arr[s], tls_rb.acc_rec_rb);
                                    } else if (v.bits == 2) {
                                        kvarn_cpu_rb_pv_slice_t<2>(rec_vs, rec_dim, int(v_pos0), gqa, s, active_mask, tls_rb.w_sc_arr[s], tls_rb.acc_rec_rb);
                                    } else if (v.bits == 3) {
                                        kvarn_cpu_rb_pv_slice_t<3>(rec_vs, rec_dim, int(v_pos0), gqa, s, active_mask, tls_rb.w_sc_arr[s], tls_rb.acc_rec_rb);
                                    } else if (v.bits == 5) {
                                        kvarn_cpu_rb_pv_slice_t<5>(rec_vs, rec_dim, int(v_pos0), gqa, s, active_mask, tls_rb.w_sc_arr[s], tls_rb.acc_rec_rb);
                                    } else {
                                        kvarn_cpu_rb_pv_slice_t<6>(rec_vs, rec_dim, int(v_pos0), gqa, s, active_mask, tls_rb.w_sc_arr[s], tls_rb.acc_rec_rb);
                                    }
                                }
                                packed += 8;
                                continue;
                            }

                            // 8-token / 16-token Integer QK/PV kernel across all GQA heads and head_slices
                            constexpr int k_row_bytes = KVAR_N_GROUP / 2;
                            const int byte_off = int(k_pos0 >> 1);
                            const __m128i m0f = _mm_set1_epi8(0x0F);
                            alignas(16) float raw_dot_16[8][16] = {};

                            if (kvarn_int_qk > 0) {
                                const int n_sub = rec_dim >> 5;
                                if (batch_n == 16) {
                                    for (int s = 0; s < n_slices; ++s) {
                                        const int64_t head = kv_head * n_slices + s;
                                        const uint8_t * rec_k_s = (const uint8_t *) k.records->data +
                                            head * k.records->nb[1] + k_rec_grp * k.records->nb[2];
                                        alignas(16) float f_dot[8][16] = {};
                                        if (gqa == 3 && kvarn_int_qk == 1) {
                                            for (int sub = 0; sub < n_sub; ++sub) {
                                                alignas(16) __m128i a32[3][4];
                                                for (int g = 0; g < 3; ++g) {
                                                    a32[g][0] = _mm_setzero_si128(); a32[g][1] = _mm_setzero_si128();
                                                    a32[g][2] = _mm_setzero_si128(); a32[g][3] = _mm_setzero_si128();
                                                }
                                                for (int h16 = 0; h16 < 2; ++h16) {
                                                    __m128i h_a0 = _mm_setzero_si128(), h_a1 = _mm_setzero_si128();
                                                    __m128i h_b0 = _mm_setzero_si128(), h_b1 = _mm_setzero_si128();
                                                    __m128i h_c0 = _mm_setzero_si128(), h_c1 = _mm_setzero_si128();
                                                    const int d_base = sub * 32 + h16 * 16;
                                                    for (int p = 0; p < 8; ++p) {
                                                        const int d = d_base + p * 2;
                                                        const __m128d d0 = _mm_load_sd((const double *) (rec_k_s + (d + 0) * k_row_bytes + byte_off));
                                                        const __m128d d1 = _mm_load_sd((const double *) (rec_k_s + (d + 1) * k_row_bytes + byte_off));
                                                        const __m128i w01 = _mm_castpd_si128(_mm_unpacklo_pd(d0, d1));
                                                        const __m128i ev = _mm_and_si128(w01, m0f);
                                                        const __m128i od = _mm_and_si128(_mm_srli_epi16(w01, 4), m0f);
                                                        const __m128i td0 = _mm_unpacklo_epi8(ev, od);
                                                        const __m128i td1 = _mm_unpackhi_epi8(ev, od);
                                                        const __m128i pair07  = _mm_unpacklo_epi8(td0, td1);
                                                        const __m128i pair815 = _mm_unpackhi_epi8(td0, td1);
                                                        const int pidx = d >> 1;
                                                        const __m128i q0 = _mm_castps_si128(_mm_broadcast_ss(&tls_rb.qp32_hi_rb[0][s][pidx]));
                                                        h_a0 = _mm_add_epi16(h_a0, _mm_maddubs_epi16(pair07,  q0));
                                                        h_a1 = _mm_add_epi16(h_a1, _mm_maddubs_epi16(pair815, q0));
                                                        const __m128i q1 = _mm_castps_si128(_mm_broadcast_ss(&tls_rb.qp32_hi_rb[1][s][pidx]));
                                                        h_b0 = _mm_add_epi16(h_b0, _mm_maddubs_epi16(pair07,  q1));
                                                        h_b1 = _mm_add_epi16(h_b1, _mm_maddubs_epi16(pair815, q1));
                                                        const __m128i q2 = _mm_castps_si128(_mm_broadcast_ss(&tls_rb.qp32_hi_rb[2][s][pidx]));
                                                        h_c0 = _mm_add_epi16(h_c0, _mm_maddubs_epi16(pair07,  q2));
                                                        h_c1 = _mm_add_epi16(h_c1, _mm_maddubs_epi16(pair815, q2));
                                                    }
                                                    a32[0][0] = _mm_add_epi32(a32[0][0], _mm_cvtepi16_epi32(h_a0));
                                                    a32[0][1] = _mm_add_epi32(a32[0][1], _mm_cvtepi16_epi32(_mm_srli_si128(h_a0, 8)));
                                                    a32[0][2] = _mm_add_epi32(a32[0][2], _mm_cvtepi16_epi32(h_a1));
                                                    a32[0][3] = _mm_add_epi32(a32[0][3], _mm_cvtepi16_epi32(_mm_srli_si128(h_a1, 8)));
                                                    a32[1][0] = _mm_add_epi32(a32[1][0], _mm_cvtepi16_epi32(h_b0));
                                                    a32[1][1] = _mm_add_epi32(a32[1][1], _mm_cvtepi16_epi32(_mm_srli_si128(h_b0, 8)));
                                                    a32[1][2] = _mm_add_epi32(a32[1][2], _mm_cvtepi16_epi32(h_b1));
                                                    a32[1][3] = _mm_add_epi32(a32[1][3], _mm_cvtepi16_epi32(_mm_srli_si128(h_b1, 8)));
                                                    a32[2][0] = _mm_add_epi32(a32[2][0], _mm_cvtepi16_epi32(h_c0));
                                                    a32[2][1] = _mm_add_epi32(a32[2][1], _mm_cvtepi16_epi32(_mm_srli_si128(h_c0, 8)));
                                                    a32[2][2] = _mm_add_epi32(a32[2][2], _mm_cvtepi16_epi32(h_c1));
                                                    a32[2][3] = _mm_add_epi32(a32[2][3], _mm_cvtepi16_epi32(_mm_srli_si128(h_c1, 8)));
                                                }
                                                for (int g = 0; g < 3; ++g) {
                                                    const __m128 vs = _mm_set1_ps(q_i8_scale_rb[g][s][sub]);
                                                    for (int k = 0; k < 4; ++k) {
                                                        _mm_store_ps(f_dot[g] + k * 4, _mm_fmadd_ps(_mm_cvtepi32_ps(a32[g][k]), vs, _mm_load_ps(f_dot[g] + k * 4)));
                                                    }
                                                }
                                            }
                                        } else {
                                            for (int sub = 0; sub < n_sub; ++sub) {
                                                alignas(16) __m128i a32_hi[8][4];
                                                alignas(16) __m128i a32_lo[8][4];
                                                for (int64_t g = 0; g < gqa; ++g) {
                                                    for (int k = 0; k < 4; ++k) {
                                                        a32_hi[g][k] = _mm_setzero_si128();
                                                        if (kvarn_int_qk == 2) a32_lo[g][k] = _mm_setzero_si128();
                                                    }
                                                }
                                                for (int h16 = 0; h16 < 2; ++h16) {
                                                    alignas(16) __m128i pairs07[8], pairs815[8];
                                                    const int d_base = sub * 32 + h16 * 16;
                                                    for (int p = 0; p < 8; ++p) {
                                                        const int d = d_base + p * 2;
                                                        const __m128d d0 = _mm_load_sd((const double *) (rec_k_s + (d + 0) * k_row_bytes + byte_off));
                                                        const __m128d d1 = _mm_load_sd((const double *) (rec_k_s + (d + 1) * k_row_bytes + byte_off));
                                                        const __m128i w01 = _mm_castpd_si128(_mm_unpacklo_pd(d0, d1));
                                                        const __m128i ev = _mm_and_si128(w01, m0f);
                                                        const __m128i od = _mm_and_si128(_mm_srli_epi16(w01, 4), m0f);
                                                        const __m128i td0 = _mm_unpacklo_epi8(ev, od);
                                                        const __m128i td1 = _mm_unpackhi_epi8(ev, od);
                                                        pairs07[p]  = _mm_unpacklo_epi8(td0, td1);
                                                        pairs815[p] = _mm_unpackhi_epi8(td0, td1);
                                                    }
                                                    const int pidx_base = d_base >> 1;
                                                    for (int64_t g = 0; g < gqa; ++g) {
                                                        __m128i ha0 = _mm_setzero_si128(), ha1 = _mm_setzero_si128();
                                                        __m128i hb0 = _mm_setzero_si128(), hb1 = _mm_setzero_si128();
                                                        for (int p = 0; p < 8; ++p) {
                                                            const __m128i qp_hi = _mm_castps_si128(_mm_broadcast_ss(&tls_rb.qp32_hi_rb[g][s][pidx_base + p]));
                                                            ha0 = _mm_add_epi16(ha0, _mm_maddubs_epi16(pairs07[p],  qp_hi));
                                                            ha1 = _mm_add_epi16(ha1, _mm_maddubs_epi16(pairs815[p], qp_hi));
                                                            if (kvarn_int_qk == 2) {
                                                                const __m128i qp_lo = _mm_castps_si128(_mm_broadcast_ss(&tls_rb.qp32_lo_rb[g][s][pidx_base + p]));
                                                                hb0 = _mm_add_epi16(hb0, _mm_maddubs_epi16(pairs07[p],  qp_lo));
                                                                hb1 = _mm_add_epi16(hb1, _mm_maddubs_epi16(pairs815[p], qp_lo));
                                                            }
                                                        }
                                                        a32_hi[g][0] = _mm_add_epi32(a32_hi[g][0], _mm_cvtepi16_epi32(ha0));
                                                        a32_hi[g][1] = _mm_add_epi32(a32_hi[g][1], _mm_cvtepi16_epi32(_mm_srli_si128(ha0, 8)));
                                                        a32_hi[g][2] = _mm_add_epi32(a32_hi[g][2], _mm_cvtepi16_epi32(ha1));
                                                        a32_hi[g][3] = _mm_add_epi32(a32_hi[g][3], _mm_cvtepi16_epi32(_mm_srli_si128(ha1, 8)));
                                                        if (kvarn_int_qk == 2) {
                                                            a32_lo[g][0] = _mm_add_epi32(a32_lo[g][0], _mm_cvtepi16_epi32(hb0));
                                                            a32_lo[g][1] = _mm_add_epi32(a32_lo[g][1], _mm_cvtepi16_epi32(_mm_srli_si128(hb0, 8)));
                                                            a32_lo[g][2] = _mm_add_epi32(a32_lo[g][2], _mm_cvtepi16_epi32(hb1));
                                                            a32_lo[g][3] = _mm_add_epi32(a32_lo[g][3], _mm_cvtepi16_epi32(_mm_srli_si128(hb1, 8)));
                                                        }
                                                    }
                                                }
                                                for (int64_t g = 0; g < gqa; ++g) {
                                                    const __m128 vs = _mm_set1_ps(q_i8_scale_rb[g][s][sub]);
                                                    for (int k = 0; k < 4; ++k) {
                                                        __m128i v32 = a32_hi[g][k];
                                                        if (kvarn_int_qk == 2) {
                                                            v32 = _mm_add_epi32(_mm_slli_epi32(v32, 7), a32_lo[g][k]);
                                                        }
                                                        _mm_store_ps(f_dot[g] + k * 4, _mm_fmadd_ps(_mm_cvtepi32_ps(v32), vs, _mm_load_ps(f_dot[g] + k * 4)));
                                                    }
                                                }
                                            }
                                        }
                                        const __m128 vk0 = _mm_load_ps(tls_rb.k_other_rb[s] + k_pos0 +  0);
                                        const __m128 vk1 = _mm_load_ps(tls_rb.k_other_rb[s] + k_pos0 +  4);
                                        const __m128 vk2 = _mm_load_ps(tls_rb.k_other_rb[s] + k_pos0 +  8);
                                        const __m128 vk3 = _mm_load_ps(tls_rb.k_other_rb[s] + k_pos0 + 12);
                                        for (int64_t g = 0; g < gqa; ++g) {
                                            const __m128 vb = _mm_set1_ps(k_bias_rb[g][s]);
                                            _mm_store_ps(raw_dot_16[g] +  0, _mm_fmadd_ps(_mm_add_ps(_mm_load_ps(f_dot[g] +  0), vb), vk0, _mm_load_ps(raw_dot_16[g] +  0)));
                                            _mm_store_ps(raw_dot_16[g] +  4, _mm_fmadd_ps(_mm_add_ps(_mm_load_ps(f_dot[g] +  4), vb), vk1, _mm_load_ps(raw_dot_16[g] +  4)));
                                            _mm_store_ps(raw_dot_16[g] +  8, _mm_fmadd_ps(_mm_add_ps(_mm_load_ps(f_dot[g] +  8), vb), vk2, _mm_load_ps(raw_dot_16[g] +  8)));
                                            _mm_store_ps(raw_dot_16[g] + 12, _mm_fmadd_ps(_mm_add_ps(_mm_load_ps(f_dot[g] + 12), vb), vk3, _mm_load_ps(raw_dot_16[g] + 12)));
                                        }
                                    }
                                } else {
                                    for (int s = 0; s < n_slices; ++s) {
                                        const int64_t head = kv_head * n_slices + s;
                                        const uint8_t * rec_k_s = (const uint8_t *) k.records->data +
                                            head * k.records->nb[1] + k_rec_grp * k.records->nb[2];
                                        alignas(16) float f_dot[8][8] = {};
                                        for (int sub = 0; sub < n_sub; ++sub) {
                                            alignas(16) __m128i a32_hi[8][2];
                                            alignas(16) __m128i a32_lo[8][2];
                                            for (int64_t g = 0; g < gqa; ++g) {
                                                a32_hi[g][0] = _mm_setzero_si128(); a32_hi[g][1] = _mm_setzero_si128();
                                                if (kvarn_int_qk == 2) {
                                                    a32_lo[g][0] = _mm_setzero_si128(); a32_lo[g][1] = _mm_setzero_si128();
                                                }
                                            }
                                            for (int h16 = 0; h16 < 2; ++h16) {
                                                alignas(16) __m128i pairs07[8];
                                                const int d_base = sub * 32 + h16 * 16;
                                                for (int p = 0; p < 8; ++p) {
                                                    const int d = d_base + p * 2;
                                                    const __m128 f0 = _mm_load_ss((const float *) (rec_k_s + (d + 0) * k_row_bytes + byte_off));
                                                    const __m128 f1 = _mm_load_ss((const float *) (rec_k_s + (d + 1) * k_row_bytes + byte_off));
                                                    const __m128i w01 = _mm_castps_si128(_mm_unpacklo_ps(f0, f1));
                                                    const __m128i ev = _mm_and_si128(w01, m0f);
                                                    const __m128i od = _mm_and_si128(_mm_srli_epi16(w01, 4), m0f);
                                                    const __m128i inter = _mm_unpacklo_epi8(ev, od);
                                                    pairs07[p] = _mm_unpacklo_epi8(inter, _mm_srli_si128(inter, 8));
                                                }
                                                const int pidx_base = d_base >> 1;
                                                for (int64_t g = 0; g < gqa; ++g) {
                                                    __m128i ha0 = _mm_setzero_si128();
                                                    __m128i hb0 = _mm_setzero_si128();
                                                    for (int p = 0; p < 8; ++p) {
                                                        ha0 = _mm_add_epi16(ha0, _mm_maddubs_epi16(pairs07[p], _mm_castps_si128(_mm_broadcast_ss(&tls_rb.qp32_hi_rb[g][s][pidx_base + p]))));
                                                        if (kvarn_int_qk == 2) {
                                                            hb0 = _mm_add_epi16(hb0, _mm_maddubs_epi16(pairs07[p], _mm_castps_si128(_mm_broadcast_ss(&tls_rb.qp32_lo_rb[g][s][pidx_base + p]))));
                                                        }
                                                    }
                                                    a32_hi[g][0] = _mm_add_epi32(a32_hi[g][0], _mm_cvtepi16_epi32(ha0));
                                                    a32_hi[g][1] = _mm_add_epi32(a32_hi[g][1], _mm_cvtepi16_epi32(_mm_srli_si128(ha0, 8)));
                                                    if (kvarn_int_qk == 2) {
                                                        a32_lo[g][0] = _mm_add_epi32(a32_lo[g][0], _mm_cvtepi16_epi32(hb0));
                                                        a32_lo[g][1] = _mm_add_epi32(a32_lo[g][1], _mm_cvtepi16_epi32(_mm_srli_si128(hb0, 8)));
                                                    }
                                                }
                                            }
                                            for (int64_t g = 0; g < gqa; ++g) {
                                                const __m128 vs = _mm_set1_ps(q_i8_scale_rb[g][s][sub]);
                                                for (int k = 0; k < 2; ++k) {
                                                    __m128i v32 = a32_hi[g][k];
                                                    if (kvarn_int_qk == 2) {
                                                        v32 = _mm_add_epi32(_mm_slli_epi32(v32, 7), a32_lo[g][k]);
                                                    }
                                                    _mm_store_ps(f_dot[g] + k * 4, _mm_fmadd_ps(_mm_cvtepi32_ps(v32), vs, _mm_load_ps(f_dot[g] + k * 4)));
                                                }
                                            }
                                        }
                                        const __m128 vk0 = _mm_load_ps(tls_rb.k_other_rb[s] + k_pos0 + 0);
                                        const __m128 vk1 = _mm_load_ps(tls_rb.k_other_rb[s] + k_pos0 + 4);
                                        for (int64_t g = 0; g < gqa; ++g) {
                                            const __m128 vb = _mm_set1_ps(k_bias_rb[g][s]);
                                            _mm_store_ps(raw_dot_16[g] + 0, _mm_fmadd_ps(_mm_add_ps(_mm_load_ps(f_dot[g] + 0), vb), vk0, _mm_load_ps(raw_dot_16[g] + 0)));
                                            _mm_store_ps(raw_dot_16[g] + 4, _mm_fmadd_ps(_mm_add_ps(_mm_load_ps(f_dot[g] + 4), vb), vk1, _mm_load_ps(raw_dot_16[g] + 4)));
                                        }
                                    }
                                }
                            } else {
                                __m256 raw_dot_fp[8];
                                for (int64_t g = 0; g < gqa; ++g) raw_dot_fp[g] = _mm256_setzero_ps();
                                for (int s = 0; s < n_slices; ++s) {
                                    const uint8_t * rec_ks = (const uint8_t *) k.records->data +
                                        (kv_head * n_slices + s) * k.records->nb[1] + k_rec_grp * k.records->nb[2];
                                    kvarn_cpu_rb_qk_slice_t<4>(rec_ks, rec_dim, int(k_pos0), gqa, s, tls_rb.Q_scaled_rb, k_bias_rb, tls_rb.k_other_rb[s], raw_dot_fp);
                                }
                                for (int64_t g = 0; g < gqa; ++g) {
                                    _mm_store_ps(raw_dot_16[g] + 0, _mm256_castps256_ps128(raw_dot_fp[g]));
                                    _mm_store_ps(raw_dot_16[g] + 4, _mm256_extractf128_ps(raw_dot_fp[g], 1));
                                }
                            }

                            for (int half = 0; half < batch_n; half += 8) {
                                const int v_pos = int(v_pos0) + half;
                                alignas(16) float w_arr[8][8];
                                bool any_tok[8] = {};

                                for (int64_t g = 0; g < gqa; ++g) {
                                    alignas(16) float m_arr[8];
                                    if (mp_rows[g]) {
                                        for (int b = 0; b < 8; ++b) {
                                            uint16_t mbits;
                                            memcpy(&mbits, (const char *) mp_rows[g] + toks[half + b] * mask->nb[0], sizeof(mbits));
                                            m_arr[b] = (mbits == 0xFC00u) ? -INFINITY :
                                                slopes[g] * ggml_fp16_to_fp32(*(const ggml_fp16_t *) ((const char *) mp_rows[g] + toks[half + b] * mask->nb[0]));
                                        }
                                    } else {
                                        memset(m_arr, 0, sizeof(m_arr));
                                    }
                                    const __m128 sc_lo = _mm_add_ps(_mm_load_ps(raw_dot_16[g] + half + 0), _mm_load_ps(m_arr + 0));
                                    const __m128 sc_hi = _mm_add_ps(_mm_load_ps(raw_dot_16[g] + half + 4), _mm_load_ps(m_arr + 4));
                                    __m128 mx4 = _mm_max_ps(sc_lo, sc_hi);
                                    mx4 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
                                    mx4 = _mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 1));
                                    const float m_blk = _mm_cvtss_f32(mx4);
                                    if (m_blk == -INFINITY) {
                                        memset(w_arr[g], 0, sizeof(w_arr[g]));
                                        continue;
                                    }

                                    const float next_m = std::max(M_rec_rb[g], m_blk);
                                    const __m128 vnm   = _mm_set1_ps(next_m);
                                    const __m128 w_lo  = wukong_vexp4_ps_fma(_mm_sub_ps(sc_lo, vnm));
                                    const __m128 w_hi  = wukong_vexp4_ps_fma(_mm_sub_ps(sc_hi, vnm));

                                    const float old_s = (M_rec_rb[g] == -INFINITY) ? 0.0f : expf(M_rec_rb[g] - next_m);
                                    if (old_s != 1.0f && M_rec_rb[g] != -INFINITY) {
                                        const __m128 vos = _mm_set1_ps(old_s);
                                        for (int s = 0; s < n_slices; ++s) {
                                            float * ar = tls_rb.acc_rec_rb[g] + s * rec_dim;
                                            for (int d = 0; d < rec_dim; d += 4) {
                                                _mm_store_ps(ar + d, _mm_mul_ps(_mm_load_ps(ar + d), vos));
                                            }
                                            zp_sum_rb[g][s] *= old_s;
                                        }
                                        S_rec_rb[g] *= old_s;
                                    }
                                    M_rec_rb[g] = next_m;

                                    __m128 sw4 = _mm_add_ps(w_lo, w_hi);
                                    sw4 = _mm_hadd_ps(sw4, sw4);
                                    sw4 = _mm_hadd_ps(sw4, sw4);
                                    S_rec_rb[g] += _mm_cvtss_f32(sw4);

                                    for (int s = 0; s < n_slices; ++s) {
                                        const __m128 vzp_lo = _mm_mul_ps(w_lo, _mm_load_ps(tls_rb.v_zp_rb[s] + v_pos + 0));
                                        const __m128 vzp_hi = _mm_mul_ps(w_hi, _mm_load_ps(tls_rb.v_zp_rb[s] + v_pos + 4));
                                        __m128 szp4 = _mm_add_ps(vzp_lo, vzp_hi);
                                        szp4 = _mm_hadd_ps(szp4, szp4);
                                        szp4 = _mm_hadd_ps(szp4, szp4);
                                        zp_sum_rb[g][s] += _mm_cvtss_f32(szp4);
                                    }

                                    _mm_store_ps(w_arr[g] + 0, w_lo);
                                    _mm_store_ps(w_arr[g] + 4, w_hi);
                                    for (int b = 0; b < 8; ++b) {
                                        if (w_arr[g][b] > 0.0f) any_tok[b] = true;
                                    }
                                }

                                const int v_row_bytes = rec_dim >> 1;
                                const int n_blk       = rec_dim >> 5;
                                for (int s = 0; s < n_slices; ++s) {
                                    const int64_t head = kv_head * n_slices + s;
                                    const uint8_t * rec_v_s = (const uint8_t *) v.records->data +
                                        head * v.records->nb[1] + v_rec_grp * v.records->nb[2];
                                    const __m128 v_vsc_lo = _mm_load_ps(tls_rb.v_scale_rb[s] + v_pos + 0);
                                    const __m128 v_vsc_hi = _mm_load_ps(tls_rb.v_scale_rb[s] + v_pos + 4);
                                    alignas(16) float w_sc_s[8][8];
                                    bool all_nonneg_s = true;
                                    for (int64_t g = 0; g < gqa; ++g) {
                                        const __m128 wl = _mm_mul_ps(_mm_load_ps(w_arr[g] + 0), v_vsc_lo);
                                        const __m128 wh = _mm_mul_ps(_mm_load_ps(w_arr[g] + 4), v_vsc_hi);
                                        _mm_store_ps(w_sc_s[g] + 0, wl);
                                        _mm_store_ps(w_sc_s[g] + 4, wh);
                                    }
                                    if (kvarn_int_pv > 0) {
                                        for (int b = 0; b < 8; ++b) {
                                            if (tls_rb.v_scale_rb[s][v_pos + b] < 0.0f) {
                                                all_nonneg_s = false;
                                                break;
                                            }
                                        }
                                    }
                                    if (kvarn_int_pv > 0 && all_nonneg_s) {
                                        alignas(16) float wp32_s[8][4] = {};
                                        float wscale_s[8] = {};
                                        const float qmax_w = (kvarn_int_pv == 2) ? 32767.0f : 255.0f;
                                        for (int64_t g = 0; g < gqa; ++g) {
                                            float wmax = 0.0f;
                                            for (int b = 0; b < 8; ++b) {
                                                if (w_sc_s[g][b] > wmax) wmax = w_sc_s[g][b];
                                            }
                                            if (wmax > 0.0f) {
                                                wscale_s[g] = wmax / qmax_w;
                                                const float inv_ws = qmax_w / wmax;
                                                if (kvarn_int_pv == 2) {
                                                    uint16_t wq15[8];
                                                    for (int b = 0; b < 8; ++b) {
                                                        wq15[b] = (uint16_t) lroundf(w_sc_s[g][b] * inv_ws);
                                                    }
                                                    for (int p = 0; p < 4; ++p) {
                                                        const uint32_t w32 = (uint32_t) wq15[2 * p] | ((uint32_t) wq15[2 * p + 1] << 16);
                                                        memcpy(&wp32_s[g][p], &w32, sizeof(w32));
                                                    }
                                                } else {
                                                    uint8_t wq8[8];
                                                    for (int b = 0; b < 8; ++b) {
                                                        wq8[b] = (uint8_t) lroundf(w_sc_s[g][b] * inv_ws);
                                                    }
                                                    for (int p = 0; p < 4; ++p) {
                                                        const uint16_t p16 = (uint16_t) wq8[2 * p] | ((uint16_t) wq8[2 * p + 1] << 8);
                                                        const uint32_t w32 = (uint32_t) p16 | ((uint32_t) p16 << 16);
                                                        memcpy(&wp32_s[g][p], &w32, sizeof(w32));
                                                    }
                                                }
                                            }
                                        }
                                        for (int blk = 0; blk < n_blk; ++blk) {
                                            if (kvarn_int_pv == 2) {
                                                __m128i acc32[8][8];
                                                for (int64_t g = 0; g < gqa; ++g) {
                                                    for (int k = 0; k < 8; ++k) acc32[g][k] = _mm_setzero_si128();
                                                }
                                                for (int p = 0; p < 4; ++p) {
                                                    const int t0 = 2 * p;
                                                    const int t1 = 2 * p + 1;
                                                    if (!any_tok[t0] && !any_tok[t1]) continue;
                                                    const __m128i raw0 = any_tok[t0] ? _mm_loadu_si128((const __m128i *) (rec_v_s + (v_pos + t0) * v_row_bytes + blk * 16)) : _mm_setzero_si128();
                                                    const __m128i raw1 = any_tok[t1] ? _mm_loadu_si128((const __m128i *) (rec_v_s + (v_pos + t1) * v_row_bytes + blk * 16)) : _mm_setzero_si128();
                                                    const __m128i ev0 = _mm_and_si128(raw0, m0f);
                                                    const __m128i od0 = _mm_and_si128(_mm_srli_epi16(raw0, 4), m0f);
                                                    const __m128i lo0 = _mm_unpacklo_epi8(ev0, od0);
                                                    const __m128i hi0 = _mm_unpackhi_epi8(ev0, od0);
                                                    const __m128i ev1 = _mm_and_si128(raw1, m0f);
                                                    const __m128i od1 = _mm_and_si128(_mm_srli_epi16(raw1, 4), m0f);
                                                    const __m128i lo1 = _mm_unpacklo_epi8(ev1, od1);
                                                    const __m128i hi1 = _mm_unpackhi_epi8(ev1, od1);
                                                    const __m128i v_0 = _mm_unpacklo_epi8(lo0, lo1);
                                                    const __m128i v_1 = _mm_unpackhi_epi8(lo0, lo1);
                                                    const __m128i v_2 = _mm_unpacklo_epi8(hi0, hi1);
                                                    const __m128i v_3 = _mm_unpackhi_epi8(hi0, hi1);
                                                    const __m128i vs[8] = {
                                                        _mm_cvtepu8_epi16(v_0), _mm_cvtepu8_epi16(_mm_srli_si128(v_0, 8)),
                                                        _mm_cvtepu8_epi16(v_1), _mm_cvtepu8_epi16(_mm_srli_si128(v_1, 8)),
                                                        _mm_cvtepu8_epi16(v_2), _mm_cvtepu8_epi16(_mm_srli_si128(v_2, 8)),
                                                        _mm_cvtepu8_epi16(v_3), _mm_cvtepu8_epi16(_mm_srli_si128(v_3, 8))
                                                    };
                                                    for (int64_t g = 0; g < gqa; ++g) {
                                                        if (wscale_s[g] == 0.0f) continue;
                                                        const __m128i wp = _mm_castps_si128(_mm_broadcast_ss(&wp32_s[g][p]));
                                                        for (int k = 0; k < 8; ++k) {
#if defined(__XOP__) && !defined(GGML_WUKONG_NO_XOP)
                                                            acc32[g][k] = _mm_maddd_epi16(vs[k], wp, acc32[g][k]);
#else
                                                            acc32[g][k] = _mm_add_epi32(acc32[g][k], _mm_madd_epi16(vs[k], wp));
#endif
                                                        }
                                                    }
                                                }
                                                const int off = blk * 32;
                                                for (int64_t g = 0; g < gqa; ++g) {
                                                    if (wscale_s[g] == 0.0f) continue;
                                                    const __m128 vws = _mm_set1_ps(wscale_s[g]);
                                                    float * ar = tls_rb.acc_rec_rb[g] + s * rec_dim + off;
                                                    for (int k = 0; k < 8; ++k) {
                                                        _mm_store_ps(ar + k * 4, _mm_fmadd_ps(_mm_cvtepi32_ps(acc32[g][k]), vws, _mm_load_ps(ar + k * 4)));
                                                    }
                                                }
                                            } else {
                                                __m128i acc16[8][4];
                                                for (int64_t g = 0; g < gqa; ++g) {
                                                    for (int k = 0; k < 4; ++k) acc16[g][k] = _mm_setzero_si128();
                                                }
                                                for (int p = 0; p < 4; ++p) {
                                                    const int t0 = 2 * p;
                                                    const int t1 = 2 * p + 1;
                                                    if (!any_tok[t0] && !any_tok[t1]) continue;
                                                    const __m128i raw0 = any_tok[t0] ? _mm_loadu_si128((const __m128i *) (rec_v_s + (v_pos + t0) * v_row_bytes + blk * 16)) : _mm_setzero_si128();
                                                    const __m128i raw1 = any_tok[t1] ? _mm_loadu_si128((const __m128i *) (rec_v_s + (v_pos + t1) * v_row_bytes + blk * 16)) : _mm_setzero_si128();
                                                    const __m128i ev0 = _mm_and_si128(raw0, m0f);
                                                    const __m128i od0 = _mm_and_si128(_mm_srli_epi16(raw0, 4), m0f);
                                                    const __m128i lo0 = _mm_unpacklo_epi8(ev0, od0);
                                                    const __m128i hi0 = _mm_unpackhi_epi8(ev0, od0);
                                                    const __m128i ev1 = _mm_and_si128(raw1, m0f);
                                                    const __m128i od1 = _mm_and_si128(_mm_srli_epi16(raw1, 4), m0f);
                                                    const __m128i lo1 = _mm_unpacklo_epi8(ev1, od1);
                                                    const __m128i hi1 = _mm_unpackhi_epi8(ev1, od1);
                                                    const __m128i v_0 = _mm_unpacklo_epi8(lo0, lo1);
                                                    const __m128i v_1 = _mm_unpackhi_epi8(lo0, lo1);
                                                    const __m128i v_2 = _mm_unpacklo_epi8(hi0, hi1);
                                                    const __m128i v_3 = _mm_unpackhi_epi8(hi0, hi1);
                                                    for (int64_t g = 0; g < gqa; ++g) {
                                                        if (wscale_s[g] == 0.0f) continue;
                                                        const __m128i wp = _mm_castps_si128(_mm_broadcast_ss(&wp32_s[g][p]));
                                                        acc16[g][0] = _mm_add_epi16(acc16[g][0], _mm_maddubs_epi16(wp, v_0));
                                                        acc16[g][1] = _mm_add_epi16(acc16[g][1], _mm_maddubs_epi16(wp, v_1));
                                                        acc16[g][2] = _mm_add_epi16(acc16[g][2], _mm_maddubs_epi16(wp, v_2));
                                                        acc16[g][3] = _mm_add_epi16(acc16[g][3], _mm_maddubs_epi16(wp, v_3));
                                                    }
                                                }
                                                const int off = blk * 32;
                                                for (int64_t g = 0; g < gqa; ++g) {
                                                    if (wscale_s[g] == 0.0f) continue;
                                                    const __m128 vws = _mm_set1_ps(wscale_s[g]);
                                                    float * ar = tls_rb.acc_rec_rb[g] + s * rec_dim + off;
                                                    for (int k = 0; k < 4; ++k) {
                                                        const __m128 f_lo = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(acc16[g][k]));
                                                        const __m128 f_hi = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128(acc16[g][k], 8)));
                                                        _mm_store_ps(ar + k * 8 + 0, _mm_fmadd_ps(f_lo, vws, _mm_load_ps(ar + k * 8 + 0)));
                                                        _mm_store_ps(ar + k * 8 + 4, _mm_fmadd_ps(f_hi, vws, _mm_load_ps(ar + k * 8 + 4)));
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        for (int b = 0; b < 8; ++b) {
                                            if (!any_tok[b]) continue;
                                            const uint8_t * pay = rec_v_s + (v_pos + b) * v_row_bytes;
                                            for (int blk = 0; blk < n_blk; ++blk) {
                                                const __m128i raw = _mm_loadu_si128((const __m128i *) (pay + blk * 16));
                                                const __m128i ev  = _mm_and_si128(raw, m0f);
                                                const __m128i od  = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                                                const __m128i b0  = _mm_unpacklo_epi8(ev, od);
                                                const __m128i b1  = _mm_unpackhi_epi8(ev, od);
                                                const __m128 q[8] = {
                                                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(b0)),
                                                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b0, 4))),
                                                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b0, 8))),
                                                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b0, 12))),
                                                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(b1)),
                                                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b1, 4))),
                                                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b1, 8))),
                                                    _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b1, 12))),
                                                };
                                                const int off = blk * 32;
                                                for (int64_t g = 0; g < gqa; ++g) {
                                                    const float wsc = w_sc_s[g][b];
                                                    if (wsc > 0.0f) {
                                                        const __m128 vw = _mm_set1_ps(wsc);
                                                        float * ar = tls_rb.acc_rec_rb[g] + s * rec_dim + off;
                                                        for (int k = 0; k < 8; ++k) {
                                                            _mm_store_ps(ar + k * 4, _mm_fmadd_ps(vw, q[k], _mm_load_ps(ar + k * 4)));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            packed += batch_n;
                            continue;
                        }
                    }
                    flush_v_rec();
#endif
                    const int64_t token = fast_body_packed ? fast_desc[6 + tail_mask->ne[0] + packed] : packed;
                    ++packed;
                    if (mp_shared) {
                        uint16_t mbits;
                        memcpy(&mbits, (const char *) mp_shared + token * mask->nb[0], sizeof(mbits));
                        if (mbits == 0xFC00u) {
                            continue;
                        }
                    }

                    alignas(32) float k_values[4 * KVAR_N_GROUP];
                    alignas(32) float v_values[4 * KVAR_N_GROUP];
                    kvarn_cpu_attn_load_row(k, token, kv_head, 0, k_values);

                    float ws[16] = {};
                    bool any_active = false;
                    for (int64_t g = 0; g < gqa; ++g) {
                        float mask_val = 0.0f;
                        if (mp_rows[g]) {
                            uint16_t mbits;
                            memcpy(&mbits, (const char *) mp_rows[g] + token * mask->nb[0], sizeof(mbits));
                            if (mbits == 0xFC00u) {
                                continue;
                            }
                            mask_val = slopes[g] * ggml_fp16_to_fp32(*(const ggml_fp16_t *) ((const char *) mp_rows[g] + token * mask->nb[0]));
                            if (mask_val == -INFINITY) {
                                continue;
                            }
                        }

                        float dot = 0.0f;
                        ggml_vec_dot_f32((int) head_dim, &dot, 0, q_pre_rows[g], 0, k_values, 0, 1);
                        float score = dot;
                        if (logit_softcap != 0.0f) {
                            score = logit_softcap * tanhf(score * scale);
                        }
                        score += mask_val;

                        const float next_m = std::max(M[g], score);
                        const float old_s  = (M[g] == -INFINITY) ? 0.0f : expf(M[g] - next_m);
                        const float wt     = expf(score - next_m);
                        if (old_s != 1.0f) {
                            ggml_vec_scale_f32((int) head_dim, acc_base + g * head_dim, old_s);
                        }
                        S[g] = S[g] * old_s + wt;
                        M[g] = next_m;
                        ws[g] = wt;
                        if (wt > 0.0f) any_active = true;
                    }

                    if (any_active) {
                        kvarn_cpu_attn_load_row(v, token, kv_head, 0, v_values);
                        for (int64_t g = 0; g < gqa; ++g) {
                            if (ws[g] > 0.0f) {
                                ggml_vec_mad_f32((int) head_dim, acc_base + g * head_dim, v_values, ws[g]);
                            }
                        }
                    }
                }
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                flush_v_rec();
#endif
            }

            if (k_tail != nullptr) {
                const int64_t n_tail = fast_desc[4];
                const int64_t tail_start = use_kvarn_split ? (n_tail * params->ith) / params->nth : 0;
                const int64_t tail_end   = use_kvarn_split ? (n_tail * (params->ith + 1)) / params->nth : n_tail;
                const auto load_tail_row = [](const ggml_tensor * tensor, int64_t source_row, int64_t kv_h, int64_t dim_n, float * out) {
                    const char * base = (const char *) tensor->data + source_row * tensor->nb[1] + kv_h * tensor->nb[2];
                    if (tensor->type == GGML_TYPE_F16 && tensor->nb[0] == sizeof(ggml_fp16_t)) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                        const ggml_fp16_t * sp = (const ggml_fp16_t *) base;
                        for (int64_t d = 0; d < dim_n; d += 8) {
                            wukong_storeu128_ps(out + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (sp + d))));
                        }
                        return;
#endif
                    }
                    for (int64_t d = 0; d < dim_n; ++d) {
                        const char * ptr = base + d * tensor->nb[0];
                        out[d] = tensor->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(*(const ggml_fp16_t *) ptr) : ggml_bf16_to_fp32(*(const ggml_bf16_t *) ptr);
                    }
                };
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                const bool simd_f16_tail = (k_tail->type == GGML_TYPE_F16 && v_tail->type == GGML_TYPE_F16 &&
                    k_tail->nb[0] == sizeof(ggml_fp16_t) && v_tail->nb[0] == sizeof(ggml_fp16_t) &&
                    (k_tail_current == nullptr || (k_tail_current->type == GGML_TYPE_F16 && v_tail_current->type == GGML_TYPE_F16 &&
                        k_tail_current->nb[0] == sizeof(ggml_fp16_t) && v_tail_current->nb[0] == sizeof(ggml_fp16_t))) &&
                    logit_softcap == 0.0f);
                const ggml_fp16_t * batch_kt[8];
                const ggml_fp16_t * batch_vt[8];
                float batch_mask[8];
                int batch_cnt = 0;
                const auto flush_tail_batch = [&]() {
                    if (batch_cnt == 0) return;
                    if (batch_cnt == 8) {
                        alignas(32) float dots[16][8];
                        for (int64_t g = 0; g < gqa; ++g) {
                            for (int b = 0; b < 8; ++b) dots[g][b] = 0.0f;
                        }
                        for (int b = 0; b < 8; ++b) {
                            const ggml_fp16_t * kp = batch_kt[b];
                            for (int64_t g0 = 0; g0 < gqa; g0 += 4) {
                                const int64_t gn = std::min<int64_t>(4, gqa - g0);
                                __m256 sum[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
                                for (int64_t d = 0; d < head_dim; d += 8) {
                                    const __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (kp + d)));
                                    for (int64_t j = 0; j < gn; ++j) {
                                        sum[j] = _mm256_fmadd_ps(_mm256_load_ps(q_pre_rows[g0 + j] + d), vk, sum[j]);
                                    }
                                }
                                for (int64_t j = 0; j < gn; ++j) {
                                    const __m128 hi = _mm256_extractf128_ps(sum[j], 1);
                                    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(sum[j]), hi);
                                    const __m128 s2 = _mm_hadd_ps(s4, s4);
                                    const __m128 s1 = _mm_hadd_ps(s2, s2);
                                    dots[g0 + j][b] = _mm_cvtss_f32(s1);
                                }
                            }
                        }
                        alignas(32) float wts[16][8];
                        const __m256 vbm = _mm256_loadu_ps(batch_mask);
                        for (int64_t g = 0; g < gqa; ++g) {
                            const __m256 sc8 = _mm256_fmadd_ps(_mm256_set1_ps(slopes[g]), vbm, _mm256_load_ps(dots[g]));
                            __m128 mx4 = _mm_max_ps(_mm256_castps256_ps128(sc8), _mm256_extractf128_ps(sc8, 1));
                            mx4 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
                            mx4 = _mm_max_ss(mx4, _mm_shuffle_ps(mx4, mx4, 1));
                            const float next_m = std::max(M[g], _mm_cvtss_f32(mx4));
                            const __m128 vnm   = _mm_set1_ps(next_m);
                            const __m128 w_lo  = wukong_vexp4_ps_fma(_mm_sub_ps(_mm256_castps256_ps128(sc8), vnm));
                            const __m128 w_hi  = wukong_vexp4_ps_fma(_mm_sub_ps(_mm256_extractf128_ps(sc8, 1), vnm));
                            const float old_s  = (M[g] == -INFINITY) ? 0.0f : expf(M[g] - next_m);
                            if (old_s != 1.0f && M[g] != -INFINITY) {
                                const __m256 vos = _mm256_set1_ps(old_s);
                                float * ag = acc_base + g * head_dim;
                                for (int64_t d = 0; d < head_dim; d += 8) {
                                    wukong_storeu128_ps(ag + d, _mm256_mul_ps(_mm256_loadu_ps(ag + d), vos));
                                }
                            }
                            __m128 sw4 = _mm_add_ps(w_lo, w_hi);
                            sw4 = _mm_hadd_ps(sw4, sw4);
                            sw4 = _mm_hadd_ps(sw4, sw4);
                            S[g] = S[g] * old_s + _mm_cvtss_f32(sw4);
                            M[g] = next_m;
                            _mm_store_ps(wts[g] + 0, w_lo);
                            _mm_store_ps(wts[g] + 4, w_hi);
                        }
                        for (int64_t g0 = 0; g0 < gqa; g0 += 4) {
                            const int64_t gn = std::min<int64_t>(4, gqa - g0);
                            for (int64_t d = 0; d < head_dim; d += 8) {
                                __m128 a_lo[4], a_hi[4];
                                for (int64_t j = 0; j < gn; ++j) {
                                    float * ag = acc_base + (g0 + j) * head_dim + d;
                                    a_lo[j] = _mm_loadu_ps(ag + 0);
                                    a_hi[j] = _mm_loadu_ps(ag + 4);
                                }
                                for (int b = 0; b < 8; ++b) {
                                    const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (batch_vt[b] + d)));
                                    const __m128 vlo = _mm256_castps256_ps128(vv);
                                    const __m128 vhi = _mm256_extractf128_ps(vv, 1);
                                    for (int64_t j = 0; j < gn; ++j) {
                                        const __m128 vw = _mm_set1_ps(wts[g0 + j][b]);
                                        a_lo[j] = _mm_fmadd_ps(vw, vlo, a_lo[j]);
                                        a_hi[j] = _mm_fmadd_ps(vw, vhi, a_hi[j]);
                                    }
                                }
                                for (int64_t j = 0; j < gn; ++j) {
                                    float * ag = acc_base + (g0 + j) * head_dim + d;
                                    _mm_storeu_ps(ag + 0, a_lo[j]);
                                    _mm_storeu_ps(ag + 4, a_hi[j]);
                                }
                            }
                        }
                    } else {
                        alignas(32) float kt_val[4 * KVAR_N_GROUP];
                        alignas(32) float vt_val[4 * KVAR_N_GROUP];
                        for (int b = 0; b < batch_cnt; ++b) {
                            const ggml_fp16_t * kp = batch_kt[b];
                            const ggml_fp16_t * vp = batch_vt[b];
                            for (int64_t d = 0; d < head_dim; d += 8) {
                                wukong_store128_ps(kt_val + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (kp + d))));
                                wukong_store128_ps(vt_val + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (vp + d))));
                            }
                            for (int64_t g = 0; g < gqa; ++g) {
                                const float mask_val = slopes[g] * batch_mask[b];
                                float dot = 0.0f;
                                ggml_vec_dot_f32((int) head_dim, &dot, 0, q_pre_rows[g], 0, kt_val, 0, 1);
                                const float score = dot + mask_val;
                                const float next_m = std::max(M[g], score);
                                const float old_s  = (M[g] == -INFINITY) ? 0.0f : expf(M[g] - next_m);
                                const float wt     = expf(score - next_m);
                                if (old_s != 1.0f) ggml_vec_scale_f32((int) head_dim, acc_base + g * head_dim, old_s);
                                S[g] = S[g] * old_s + wt;
                                M[g] = next_m;
                                ggml_vec_mad_f32((int) head_dim, acc_base + g * head_dim, vt_val, wt);
                            }
                        }
                    }
                    batch_cnt = 0;
                };
#endif
                for (int64_t t_idx = tail_start; t_idx < tail_end; ++t_idx) {
                    const int64_t slot = fast_desc[6 + t_idx];
                    const bool from_current = k_tail_current != nullptr && slot >= k_tail->ne[1];
                    const ggml_tensor * tail_k_source = from_current ? k_tail_current : k_tail;
                    const ggml_tensor * tail_v_source = from_current ? v_tail_current : v_tail;
                    const int64_t source_row = from_current ? slot - k_tail->ne[1] : slot;
                    const float base_mask = ggml_fp16_to_fp32(*(const ggml_fp16_t *) ((const char *) tail_mask->data + t_idx * tail_mask->nb[0]));
                    if (base_mask == -INFINITY) continue;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                    if (simd_f16_tail) {
                        batch_kt[batch_cnt] = (const ggml_fp16_t *) ((const char *) tail_k_source->data + source_row * tail_k_source->nb[1] + kv_head * tail_k_source->nb[2]);
                        batch_vt[batch_cnt] = (const ggml_fp16_t *) ((const char *) tail_v_source->data + source_row * tail_v_source->nb[1] + kv_head * tail_v_source->nb[2]);
                        batch_mask[batch_cnt] = base_mask;
                        ++batch_cnt;
                        if (batch_cnt == 8) flush_tail_batch();
                        continue;
                    }
#endif
                    alignas(32) float kt_val[4 * KVAR_N_GROUP];
                    alignas(32) float vt_val[4 * KVAR_N_GROUP];
                    load_tail_row(tail_k_source, source_row, kv_head, head_dim, kt_val);
                    load_tail_row(tail_v_source, source_row, kv_head, head_dim, vt_val);
                    for (int64_t g = 0; g < gqa; ++g) {
                        const float mask_val = slopes[g] * base_mask;
                        float dot = 0.0f;
                        ggml_vec_dot_f32((int) head_dim, &dot, 0, q_pre_rows[g], 0, kt_val, 0, 1);
                        float score = dot;
                        if (logit_softcap != 0.0f) score = logit_softcap * tanhf(score * scale);
                        score += mask_val;
                        const float next_m = std::max(M[g], score);
                        const float old_s  = (M[g] == -INFINITY) ? 0.0f : expf(M[g] - next_m);
                        const float wt     = expf(score - next_m);
                        if (old_s != 1.0f) ggml_vec_scale_f32((int) head_dim, acc_base + g * head_dim, old_s);
                        S[g] = S[g] * old_s + wt;
                        M[g] = next_m;
                        ggml_vec_mad_f32((int) head_dim, acc_base + g * head_dim, vt_val, wt);
                    }
                }
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                flush_tail_batch();
#endif
            }

            for (int64_t g = 0; g < gqa; ++g) {
                const int64_t qh = kv_head * gqa + g;
                float * acc = acc_base + g * head_dim;
                if (sinks != nullptr && (!use_kvarn_split || params->ith == 0)) {
                    const float score = ((const float *) sinks->data)[qh];
                    const float next_m = std::max(M[g], score);
                    const float old_s  = (M[g] == -INFINITY) ? 0.0f : expf(M[g] - next_m);
                    const float wt     = expf(score - next_m);
                    ggml_vec_scale_f32((int) head_dim, acc, old_s);
                    S[g] = S[g] * old_s + wt;
                    M[g] = next_m;
                }
                if (use_kvarn_split) {
                    float * p = chunk_partials + qh * partial_stride;
                    p[0] = M[g];
                    p[1] = S[g];
                    memcpy(p + 2, acc, (size_t) head_dim * sizeof(float));
                } else {
                    const float inv_sum = S[g] > 0.0f ? 1.0f / S[g] : 0.0f;
                    ggml_vec_scale_f32((int) head_dim, acc, inv_sum);
                    memcpy((char *) dst->data + qh * dst->nb[1], acc, (size_t) head_dim * sizeof(float));
                }
            }
        }

        if (use_kvarn_split) {
            ggml_barrier(params->threadpool);
            for (int64_t qh = params->ith; qh < n_query_heads; qh += params->nth) {
                float M_tot = -INFINITY;
                for (int c = 0; c < params->nth; ++c) {
                    const float * p = partials_base + (qh * params->nth + c) * partial_size;
                    if (p[1] > 0.0f && p[0] > M_tot) {
                        M_tot = p[0];
                    }
                }
                static thread_local std::vector<float> tls_out;
                if (tls_out.size() < (size_t) head_dim) tls_out.resize((size_t) head_dim);
                memset(tls_out.data(), 0, (size_t) head_dim * sizeof(float));
                float S_tot = 0.0f;
                for (int c = 0; c < params->nth; ++c) {
                    const float * p = partials_base + (qh * params->nth + c) * partial_size;
                    if (p[1] == 0.0f) continue;
                    const float sc = expf(p[0] - M_tot);
                    S_tot += p[1] * sc;
                    ggml_vec_mad_f32((int) head_dim, tls_out.data(), p + 2, sc);
                }
                const float inv_s = S_tot > 0.0f ? 1.0f / S_tot : 0.0f;
                ggml_vec_scale_f32((int) head_dim, tls_out.data(), inv_s);
                memcpy((char *) dst->data + qh * dst->nb[1], tls_out.data(), (size_t) head_dim * sizeof(float));
            }
        }
        return true;
    }

    // L2-Tiled GQA Prefill for KVarN (n_query > 1, n_stream == 1)
    if (!params->use_ref && !(kvarn_fast_env && kvarn_fast_env[0] == '0') &&
        n_query > 1 && n_stream == 1 && gqa >= 1 && gqa <= 16) {
        static constexpr int64_t KVARN_PREFILL_BQ  = 8;
        static constexpr int64_t KVARN_PREFILL_BKV = 64;

        std::vector<int64_t> query_active(size_t(n_query), 0);
        if (k_tail != nullptr) {
            std::fill(query_active.begin(), query_active.end(), -1);
            const int32_t * order = (const int32_t *) query_order->data;
            const int64_t n_ord = ggml_nelements(query_order);
            for (int64_t packed = 0; packed < n_ord; ++packed) {
                const int32_t qid = order[packed];
                if (qid >= 0 && qid < n_query) {
                    query_active[size_t(qid)] = packed / query_order->ne[0];
                }
            }
            for (int64_t qid = 0; qid < n_query; ++qid) {
                GGML_ASSERT(query_active[size_t(qid)] >= 0 && query_active[size_t(qid)] < run_desc->ne[1]);
            }
        }

        struct kvarn_q_tile {
            int64_t kv_head;
            int64_t q0;
            int64_t q1;
            int64_t active;
        };
        std::vector<kvarn_q_tile> tiles;
        // Build query runs sharing the same active descriptor, chunked by KVARN_PREFILL_BQ
        std::vector<std::pair<int64_t, int64_t>> q_ranges;
        std::vector<int64_t> q_actives;
        for (int64_t q0 = 0; q0 < n_query; ) {
            const int64_t act = query_active[size_t(q0)];
            int64_t q1 = q0 + 1;
            while (q1 < n_query && (q1 - q0) < KVARN_PREFILL_BQ && query_active[size_t(q1)] == act) {
                ++q1;
            }
            q_ranges.emplace_back(q0, q1);
            q_actives.push_back(act);
            q0 = q1;
        }
        tiles.reserve(size_t(n_kv_heads) * q_ranges.size());
        for (int64_t kv_head = 0; kv_head < n_kv_heads; ++kv_head) {
            for (size_t r = 0; r < q_ranges.size(); ++r) {
                tiles.push_back({ kv_head, q_ranges[r].first, q_ranges[r].second, q_actives[r] });
            }
        }

        const int64_t n_tiles = int64_t(tiles.size());
        const int64_t t_begin = (n_tiles * params->ith) / params->nth;
        const int64_t t_end   = (n_tiles * (params->ith + 1)) / params->nth;

        static thread_local std::vector<float> tls_pf_acc;
        static thread_local std::vector<float> tls_pf_k;
        static thread_local std::vector<float> tls_pf_v;
        static thread_local std::vector<float> tls_pf_qsc;
        static thread_local std::vector<float> tls_pf_accrec;
        if (tls_pf_acc.size() < size_t(KVARN_PREFILL_BQ * gqa * head_dim)) {
            tls_pf_acc.resize(size_t(KVARN_PREFILL_BQ * gqa * head_dim));
        }
        if (tls_pf_k.size() < size_t(KVARN_PREFILL_BKV * head_dim)) {
            tls_pf_k.resize(size_t(KVARN_PREFILL_BKV * head_dim));
            tls_pf_v.resize(size_t(KVARN_PREFILL_BKV * head_dim));
        }
        if (tls_pf_qsc.size() < size_t(KVARN_PREFILL_BQ * gqa * head_dim)) {
            tls_pf_qsc.resize(size_t(KVARN_PREFILL_BQ * gqa * head_dim));
        }
        if (tls_pf_accrec.size() < size_t(KVARN_PREFILL_BQ * gqa * head_dim)) {
            tls_pf_accrec.resize(size_t(KVARN_PREFILL_BQ * gqa * head_dim));
        }
        float * k_tile = tls_pf_k.data();
        float * v_tile = tls_pf_v.data();

        const bool body_packed = k_tail != nullptr && run_desc->ne[0] > 6 + tail_mask->ne[0];
        const bool can_pf_rb = rb_slice_en && !body_packed && !k.read_indirect && !v.read_indirect &&
            !k.swa && !v.swa && logit_softcap == 0.0f &&
            k.head_slices == v.head_slices &&
            (k.head_slices == 1 || k.head_slices == 2 || k.head_slices == 4) &&
            (k.record_dim == 64 || k.record_dim == KVAR_N_GROUP);
        const auto pf_k_layout = kvarn_cpu_make_record_layout(k.record_dim, k.bits, false);
        const auto pf_v_layout = kvarn_cpu_make_record_layout(v.record_dim, v.bits, true);

        for (int64_t ti = t_begin; ti < t_end; ++ti) {
            const kvarn_q_tile & tl = tiles[size_t(ti)];
            const int64_t kv_head = tl.kv_head;
            const int64_t q0      = tl.q0;
            const int64_t nq      = tl.q1 - tl.q0;
            const int32_t * desc  = k_tail != nullptr ? ((const int32_t *) run_desc->data + tl.active * run_desc->ne[0]) : nullptr;
            const int64_t n_body  = body_packed ? desc[5] : n_kv;
            GGML_ASSERT(n_body >= 0 && n_body <= n_kv);

            float M[KVARN_PREFILL_BQ][16];
            float S[KVARN_PREFILL_BQ][16];
            float slopes[16];
            const float * q_ptrs[KVARN_PREFILL_BQ][16];
            float * acc_base = tls_pf_acc.data();
            memset(acc_base, 0, size_t(nq * gqa * head_dim) * sizeof(float));

            for (int64_t g = 0; g < gqa; ++g) {
                const uint32_t h = uint32_t(kv_head * gqa + g);
                slopes[g] = max_bias > 0.0f ?
                    (h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2 * (h - n_head_log2) + 1)) : 1.0f;
                for (int64_t qi = 0; qi < nq; ++qi) {
                    M[qi][g] = -INFINITY;
                    S[qi][g] = 0.0f;
                    q_ptrs[qi][g] = (const float *) ((const char *) q->data +
                        (q0 + qi) * q->nb[1] + h * q->nb[2]);
                }
            }

#if GGML_WUKONG_FA_AVX1_F16C_FMA
            const int64_t n_qg = nq * gqa;
            int64_t pf_k_grp = -1;
            int64_t pf_v_grp = -1;
            float pf_k_bias[4][128] = {};
            alignas(32) float pf_k_other[4][KVAR_N_GROUP];
            alignas(32) float pf_v_scale[4][KVAR_N_GROUP];
            alignas(32) float pf_v_zp[4][KVAR_N_GROUP];
            alignas(32) float pf_v_other[4][KVAR_N_GROUP];
            float pf_M_rec[128];
            float pf_S_rec[128];
            float pf_zp_sum[4][128] = {};
            for (int64_t qg = 0; qg < n_qg; ++qg) {
                pf_M_rec[qg] = -INFINITY;
                pf_S_rec[qg] = 0.0f;
            }
            const int pf_slices = k.head_slices;
            const int pf_rdim   = k.record_dim;
            const auto pf_flush_v_rec = [&]() {
                if (pf_v_grp < 0) return;
                for (int64_t qg = 0; qg < n_qg; ++qg) {
                    if (pf_S_rec[qg] <= 0.0f) continue;
                    const int64_t qi = qg / gqa;
                    const int64_t g  = qg % gqa;
                    const float next_m = std::max(M[qi][g], pf_M_rec[qg]);
                    const float s_old  = (M[qi][g] == -INFINITY) ? 0.0f : expf(M[qi][g] - next_m);
                    const float s_new  = expf(pf_M_rec[qg] - next_m);
                    const __m256 vsold = _mm256_set1_ps(s_old);
                    const __m256 vsnew = _mm256_set1_ps(s_new);
                    float * acc_g = acc_base + qg * head_dim;
                    for (int s = 0; s < pf_slices; ++s) {
                        const __m256 vzp = _mm256_set1_ps(pf_zp_sum[s][qg]);
                        const float * vo_p = pf_v_other[s];
                        const float * ar_p = tls_pf_accrec.data() + (s * n_qg + qg) * pf_rdim;
                        float * ag_p = acc_g + s * pf_rdim;
                        for (int d = 0; d < pf_rdim; d += 8) {
                            const __m256 vo = _mm256_load_ps(vo_p + d);
                            const __m256 vr = _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(ar_p + d), vzp), vo);
                            const __m256 va = _mm256_loadu_ps(ag_p + d);
                            wukong_storeu128_ps(ag_p + d, _mm256_fmadd_ps(vr, vsnew, _mm256_mul_ps(va, vsold)));
                        }
                    }
                    S[qi][g] = S[qi][g] * s_old + pf_S_rec[qg] * s_new;
                    M[qi][g] = next_m;
                }
                pf_v_grp = -1;
            };
#endif

            // Tile body in chunks of KVARN_PREFILL_BKV
            for (int64_t p0 = 0; p0 < n_body; p0 += KVARN_PREFILL_BKV) {
                const int64_t p1 = std::min(p0 + KVARN_PREFILL_BKV, n_body);
                const int64_t nb = p1 - p0;
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                if (can_pf_rb && (nb & 7) == 0 && (p0 & (KVAR_N_GROUP - 1)) + nb <= KVAR_N_GROUP) {
                    const kvarn_cpu_attn_ref rk = kvarn_cpu_attn_resolve(k, p0, 0);
                    const kvarn_cpu_attn_ref rv = kvarn_cpu_attn_resolve(v, p0, 0);
                    const int64_t pos_in_grp = p0 & (KVAR_N_GROUP - 1);
                    if (rk.from_record && rv.from_record && rk.position == pos_in_grp && rv.position == pos_in_grp) {
                        bool any_unmasked = (mask == nullptr);
                        if (!any_unmasked) {
                            const int64_t n_mh = mask->ne[2] == 1 ? 1 : gqa;
                            for (int64_t b = 0; b < nb && !any_unmasked; ++b) {
                                const int64_t flat = p0 + b;
                                for (int64_t qi = 0; qi < nq && !any_unmasked; ++qi) {
                                    for (int64_t mh = 0; mh < n_mh; ++mh) {
                                        const int64_t qh_idx = mask->ne[2] == 1 ? 0 : ((kv_head * gqa + mh) % mask->ne[2]);
                                        uint16_t mbits;
                                        memcpy(&mbits, (const char *) mask->data + flat * mask->nb[0] + (q0 + qi) * mask->nb[1] + qh_idx * mask->nb[2], sizeof(mbits));
                                        if (mbits != 0xFC00u) {
                                            any_unmasked = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if (!any_unmasked) {
                            continue;
                        }

                        if (pf_k_grp != rk.record_group) {
                            pf_k_grp = rk.record_group;
                            const __m256 vscale = _mm256_set1_ps(scale);
                            for (int s = 0; s < pf_slices; ++s) {
                                const uint8_t * rec_ks = (const uint8_t *) k.records->data +
                                    (kv_head * pf_slices + s) * k.records->nb[1] + rk.record_group * k.records->nb[2];
                                const ggml_fp16_t * scp = (const ggml_fp16_t *) (rec_ks + pf_k_layout.scale_axis_off);
                                const ggml_fp16_t * zpp = (const ggml_fp16_t *) (rec_ks + pf_k_layout.zp_axis_off);
                                const ggml_fp16_t * othp = (const ggml_fp16_t *) (rec_ks + pf_k_layout.other_axis_off);
                                for (int p = 0; p < KVAR_N_GROUP; p += 8) {
                                    wukong_store128_ps(pf_k_other[s] + p, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (othp + p))));
                                }
                                for (int64_t qg = 0; qg < n_qg; ++qg) {
                                    const int64_t qi = qg / gqa;
                                    const int64_t g  = qg % gqa;
                                    __m256 vbias = _mm256_setzero_ps();
                                    const float * qr = q_ptrs[qi][g] + s * pf_rdim;
                                    float * qsc_out = tls_pf_qsc.data() + (s * n_qg + qg) * pf_rdim;
                                    for (int d = 0; d < pf_rdim; d += 8) {
                                        const __m256 vq  = _mm256_mul_ps(_mm256_loadu_ps(qr + d), vscale);
                                        const __m256 vsc = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (scp + d)));
                                        const __m256 vzp = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (zpp + d)));
                                        wukong_storeu128_ps(qsc_out + d, _mm256_mul_ps(vq, vsc));
                                        vbias = _mm256_fmadd_ps(vq, vzp, vbias);
                                    }
                                    const __m128 hi = _mm256_extractf128_ps(vbias, 1);
                                    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(vbias), hi);
                                    const __m128 s2 = _mm_hadd_ps(s4, s4);
                                    const __m128 s1 = _mm_hadd_ps(s2, s2);
                                    pf_k_bias[s][qg] = _mm_cvtss_f32(s1);
                                }
                            }
                        }

                        if (pf_v_grp != rv.record_group) {
                            pf_flush_v_rec();
                            pf_v_grp = rv.record_group;
                            for (int s = 0; s < pf_slices; ++s) {
                                const uint8_t * rec_vs = (const uint8_t *) v.records->data +
                                    (kv_head * pf_slices + s) * v.records->nb[1] + rv.record_group * v.records->nb[2];
                                const ggml_fp16_t * scp = (const ggml_fp16_t *) (rec_vs + pf_v_layout.scale_axis_off);
                                const ggml_fp16_t * zpp = (const ggml_fp16_t *) (rec_vs + pf_v_layout.zp_axis_off);
                                const ggml_fp16_t * othp = (const ggml_fp16_t *) (rec_vs + pf_v_layout.other_axis_off);
                                for (int p = 0; p < KVAR_N_GROUP; p += 8) {
                                    wukong_store128_ps(pf_v_scale[s] + p, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (scp + p))));
                                    wukong_store128_ps(pf_v_zp[s]    + p, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (zpp + p))));
                                }
                                for (int d = 0; d < pf_rdim; d += 8) {
                                    wukong_store128_ps(pf_v_other[s] + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (othp + d))));
                                }
                            }
                            for (int64_t qg = 0; qg < n_qg; ++qg) {
                                pf_M_rec[qg] = -INFINITY;
                                pf_S_rec[qg] = 0.0f;
                            }
                            for (int s = 0; s < pf_slices; ++s) {
                                memset(pf_zp_sum[s], 0, size_t(n_qg) * sizeof(float));
                            }
                            memset(tls_pf_accrec.data(), 0, size_t(nq * gqa * head_dim) * sizeof(float));
                        }

                        if (k.bits == 4 && v.bits == 4) {
                            kvarn_cpu_pf_rb_chunk_t<4, 4>(
                                k, v, rk, rv, kv_head, q0, nq, gqa, pf_slices, pf_rdim, p0, nb, pos_in_grp,
                                mask, slopes, pf_k_other, pf_k_bias, pf_v_scale, pf_v_zp,
                                tls_pf_qsc.data(), tls_pf_accrec.data(), pf_M_rec, pf_S_rec, pf_zp_sum);
                        } else if (k.bits == 4 && v.bits == 2) {
                            kvarn_cpu_pf_rb_chunk_t<4, 2>(
                                k, v, rk, rv, kv_head, q0, nq, gqa, pf_slices, pf_rdim, p0, nb, pos_in_grp,
                                mask, slopes, pf_k_other, pf_k_bias, pf_v_scale, pf_v_zp,
                                tls_pf_qsc.data(), tls_pf_accrec.data(), pf_M_rec, pf_S_rec, pf_zp_sum);
                        } else if (k.bits == 4 && v.bits == 3) {
                            kvarn_cpu_pf_rb_chunk_t<4, 3>(
                                k, v, rk, rv, kv_head, q0, nq, gqa, pf_slices, pf_rdim, p0, nb, pos_in_grp,
                                mask, slopes, pf_k_other, pf_k_bias, pf_v_scale, pf_v_zp,
                                tls_pf_qsc.data(), tls_pf_accrec.data(), pf_M_rec, pf_S_rec, pf_zp_sum);
                        } else if (k.bits == 8 && v.bits == 3) {
                            kvarn_cpu_pf_rb_chunk_t<8, 3>(
                                k, v, rk, rv, kv_head, q0, nq, gqa, pf_slices, pf_rdim, p0, nb, pos_in_grp,
                                mask, slopes, pf_k_other, pf_k_bias, pf_v_scale, pf_v_zp,
                                tls_pf_qsc.data(), tls_pf_accrec.data(), pf_M_rec, pf_S_rec, pf_zp_sum);
                        } else if (k.bits == 8 && v.bits == 8) {
                            kvarn_cpu_pf_rb_chunk_t<8, 8>(
                                k, v, rk, rv, kv_head, q0, nq, gqa, pf_slices, pf_rdim, p0, nb, pos_in_grp,
                                mask, slopes, pf_k_other, pf_k_bias, pf_v_scale, pf_v_zp,
                                tls_pf_qsc.data(), tls_pf_accrec.data(), pf_M_rec, pf_S_rec, pf_zp_sum);
                        } else {
                            // Remaining non-(4,4)/(4,2)/(4,3)/(8,3)/(8,8) asymmetric pairs reuse the fast load-row tile below
                            goto pf_fallback_tile;
                        }
                        continue;
                    }
                }
            pf_fallback_tile:
                pf_flush_v_rec();
#endif
                uint64_t active_mask = 0;
                int64_t tok_arr[KVARN_PREFILL_BKV];

                for (int64_t b = 0; b < nb; ++b) {
                    const int64_t flat = body_packed ? desc[6 + tail_mask->ne[0] + p0 + b] : (p0 + b);
                    GGML_ASSERT(flat >= 0 && flat < n_kv);
                    tok_arr[b] = flat;
                    bool any = (mask == nullptr);
                    if (!any) {
                        const int64_t n_mh = mask->ne[2] == 1 ? 1 : gqa;
                        for (int64_t qi = 0; qi < nq && !any; ++qi) {
                            for (int64_t mh = 0; mh < n_mh; ++mh) {
                                const int64_t qh_idx = mask->ne[2] == 1 ? 0 : ((kv_head * gqa + mh) % mask->ne[2]);
                                uint16_t mbits;
                                memcpy(&mbits, (const char *) mask->data + flat * mask->nb[0] + (q0 + qi) * mask->nb[1] + qh_idx * mask->nb[2], sizeof(mbits));
                                if (mbits != 0xFC00u) {
                                    any = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (any) {
                        active_mask |= (uint64_t(1) << b);
                        kvarn_cpu_attn_load_row(k, flat, kv_head, 0, k_tile + b * head_dim);
                        kvarn_cpu_attn_load_row(v, flat, kv_head, 0, v_tile + b * head_dim);
                    }
                }

                for (int64_t b = 0; b < nb; ++b) {
                    if ((active_mask & (uint64_t(1) << b)) == 0) continue;
                    const int64_t token = tok_arr[b];
                    const float * kr = k_tile + b * head_dim;
                    const float * vr = v_tile + b * head_dim;
                    for (int64_t qi = 0; qi < nq; ++qi) {
                        for (int64_t g = 0; g < gqa; ++g) {
                            float mask_val = 0.0f;
                            if (mask != nullptr) {
                                const int64_t qh = kv_head * gqa + g;
                                const char * mptr = (const char *) mask->data + token * mask->nb[0] +
                                    (q0 + qi) * mask->nb[1] + (qh % mask->ne[2]) * mask->nb[2];
                                uint16_t mbits;
                                memcpy(&mbits, mptr, sizeof(mbits));
                                if (mbits == 0xFC00u) continue;
                                mask_val = slopes[g] * ggml_fp16_to_fp32(*(const ggml_fp16_t *) mptr);
                                if (mask_val == -INFINITY) continue;
                            }
                            float dot = 0.0f;
                            ggml_vec_dot_f32((int) head_dim, &dot, 0, q_ptrs[qi][g], 0, kr, 0, 1);
                            float score = dot * scale;
                            if (logit_softcap != 0.0f) score = logit_softcap * tanhf(score);
                            score += mask_val;

                            const float next_m = std::max(M[qi][g], score);
                            const float old_s  = (M[qi][g] == -INFINITY) ? 0.0f : expf(M[qi][g] - next_m);
                            const float wt     = expf(score - next_m);
                            float * acc = acc_base + (qi * gqa + g) * head_dim;
                            if (old_s != 1.0f) {
                                ggml_vec_scale_f32((int) head_dim, acc, old_s);
                            }
                            ggml_vec_mad_f32((int) head_dim, acc, vr, wt);
                            S[qi][g] = S[qi][g] * old_s + wt;
                            M[qi][g] = next_m;
                        }
                    }
                }
            }
#if GGML_WUKONG_FA_AVX1_F16C_FMA
            pf_flush_v_rec();
#endif

            if (k_tail != nullptr) {
                const int64_t n_tail = desc[4];
                GGML_ASSERT(n_tail >= 0 && n_tail <= tail_mask->ne[0]);
                const auto load_tail_vec = [](const ggml_tensor * tensor, int64_t source_row, int64_t kv_h, int64_t dim_n, float * out) {
                    const char * row_ptr = (const char *) tensor->data + source_row * tensor->nb[1] + kv_h * tensor->nb[2];
                    if (tensor->type == GGML_TYPE_F16 && tensor->nb[0] == sizeof(ggml_fp16_t)) {
#if GGML_WUKONG_FA_AVX1_F16C_FMA
                        const ggml_fp16_t * sp = (const ggml_fp16_t *) row_ptr;
                        for (int64_t d = 0; d < dim_n; d += 8) {
                            wukong_storeu128_ps(out + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (sp + d))));
                        }
                        return;
#endif
                    }
                    for (int64_t d = 0; d < dim_n; ++d) {
                        const char * ptr = row_ptr + d * tensor->nb[0];
                        out[d] = tensor->type == GGML_TYPE_F16 ?
                            ggml_fp16_to_fp32(*(const ggml_fp16_t *) ptr) :
                            ggml_bf16_to_fp32(*(const ggml_bf16_t *) ptr);
                    }
                };

                for (int64_t t0 = 0; t0 < n_tail; t0 += KVARN_PREFILL_BKV) {
                    const int64_t t1 = std::min(t0 + KVARN_PREFILL_BKV, n_tail);
                    const int64_t nt = t1 - t0;
                    uint64_t active_mask = 0;

                    for (int64_t b = 0; b < nt; ++b) {
                        const int64_t t_idx = t0 + b;
                        bool any = false;
                        for (int64_t qi = 0; qi < nq; ++qi) {
                            uint16_t mbits;
                            memcpy(&mbits, (const char *) tail_mask->data + t_idx * tail_mask->nb[0] + (q0 + qi) * tail_mask->nb[1], sizeof(mbits));
                            if (mbits != 0xFC00u) {
                                any = true;
                                break;
                            }
                        }
                        if (any) {
                            active_mask |= (uint64_t(1) << b);
                            const int64_t slot = desc[6 + t_idx];
                            const bool from_current = k_tail_current != nullptr && slot >= k_tail->ne[1];
                            const ggml_tensor * tail_k_source = from_current ? k_tail_current : k_tail;
                            const ggml_tensor * tail_v_source = from_current ? v_tail_current : v_tail;
                            const int64_t source_row = from_current ? slot - k_tail->ne[1] : slot;
                            GGML_ASSERT(source_row >= 0 && source_row < tail_k_source->ne[1] &&
                                source_row < tail_v_source->ne[1]);
                            load_tail_vec(tail_k_source, source_row, kv_head, head_dim, k_tile + b * head_dim);
                            load_tail_vec(tail_v_source, source_row, kv_head, head_dim, v_tile + b * head_dim);
                        }
                    }

                    for (int64_t b = 0; b < nt; ++b) {
                        if ((active_mask & (uint64_t(1) << b)) == 0) continue;
                        const int64_t t_idx = t0 + b;
                        const float * kr = k_tile + b * head_dim;
                        const float * vr = v_tile + b * head_dim;
                        for (int64_t qi = 0; qi < nq; ++qi) {
                            const char * tmptr = (const char *) tail_mask->data + t_idx * tail_mask->nb[0] + (q0 + qi) * tail_mask->nb[1];
                            uint16_t mbits;
                            memcpy(&mbits, tmptr, sizeof(mbits));
                            if (mbits == 0xFC00u) continue;
                            const float base_mask = ggml_fp16_to_fp32(*(const ggml_fp16_t *) tmptr);
                            if (base_mask == -INFINITY) continue;
                            for (int64_t g = 0; g < gqa; ++g) {
                                const float mask_val = slopes[g] * base_mask;
                                float dot = 0.0f;
                                ggml_vec_dot_f32((int) head_dim, &dot, 0, q_ptrs[qi][g], 0, kr, 0, 1);
                                float score = dot * scale;
                                if (logit_softcap != 0.0f) score = logit_softcap * tanhf(score);
                                score += mask_val;

                                const float next_m = std::max(M[qi][g], score);
                                const float old_s  = (M[qi][g] == -INFINITY) ? 0.0f : expf(M[qi][g] - next_m);
                                const float wt     = expf(score - next_m);
                                float * acc = acc_base + (qi * gqa + g) * head_dim;
                                if (old_s != 1.0f) {
                                    ggml_vec_scale_f32((int) head_dim, acc, old_s);
                                }
                                ggml_vec_mad_f32((int) head_dim, acc, vr, wt);
                                S[qi][g] = S[qi][g] * old_s + wt;
                                M[qi][g] = next_m;
                            }
                        }
                    }
                }
            }

            for (int64_t qi = 0; qi < nq; ++qi) {
                for (int64_t g = 0; g < gqa; ++g) {
                    const int64_t qh = kv_head * gqa + g;
                    float * acc = acc_base + (qi * gqa + g) * head_dim;
                    if (sinks != nullptr) {
                        const float score = ((const float *) sinks->data)[qh];
                        const float next_m = std::max(M[qi][g], score);
                        const float old_s  = (M[qi][g] == -INFINITY) ? 0.0f : expf(M[qi][g] - next_m);
                        const float wt     = expf(score - next_m);
                        ggml_vec_scale_f32((int) head_dim, acc, old_s);
                        S[qi][g] = S[qi][g] * old_s + wt;
                        M[qi][g] = next_m;
                    }
                    const float inv_sum = S[qi][g] > 0.0f ? 1.0f / S[qi][g] : 0.0f;
                    ggml_vec_scale_f32((int) head_dim, acc, inv_sum);
                    float * output = (float *) ((char *) dst->data + qh * dst->nb[1] + (q0 + qi) * dst->nb[2]);
                    memcpy(output, acc, size_t(head_dim) * sizeof(float));
                }
            }
        }
        return true;
    }

    const int64_t n_rows = n_query * n_query_heads * n_stream;
    const int64_t row_begin = n_rows * params->ith / params->nth;
    const int64_t row_end = n_rows * (params->ith + 1) / params->nth;
    float * accumulator = (float *) params->wdata +
        params->ith * (head_dim + CACHE_LINE_SIZE_F32);

    for (int64_t row = row_begin; row < row_end; ++row) {
        const int64_t stream = row / (n_query_heads * n_query);
        const int64_t rem = row - stream * n_query_heads * n_query;
        const int64_t query_head = rem / n_query;
        const int64_t query = rem - query_head * n_query;
        const int64_t kv_head = query_head / gqa;
        const uint32_t h = uint32_t(query_head);
        const float slope = max_bias > 0.0f ?
            (h < n_head_log2 ? powf(m0, h + 1) :
             powf(m1, 2 * (h - n_head_log2) + 1)) : 1.0f;
        const float * q_row = (const float *) ((const char *) q->data +
            query * q->nb[1] + query_head * q->nb[2] + stream * q->nb[3]);

        std::fill(accumulator, accumulator + head_dim, 0.0f);
        float maximum = -INFINITY;
        float sum = 0.0f;

        const int32_t * desc = nullptr;
        bool body_packed = false;
        int64_t n_body = kv_rows ? kv_rows->ne[0] : n_kv;
        if (k_tail != nullptr) {
            const int64_t query_id = stream * n_query + query;
            int64_t active = -1;
            const int32_t * order = (const int32_t *) query_order->data;
            for (int64_t packed = 0; packed < ggml_nelements(query_order); ++packed) {
                if (order[packed] == query_id) {
                    active = packed / query_order->ne[0];
                    break;
                }
            }
            GGML_ASSERT(active >= 0 && active < run_desc->ne[1]);
            desc = (const int32_t *) run_desc->data + active * run_desc->ne[0];
            body_packed = !kv_rows && run_desc->ne[0] > 6 + tail_mask->ne[0];
            n_body = kv_rows ? kv_rows->ne[0] : (body_packed ? desc[5] : n_kv);
            GGML_ASSERT(n_body >= 0 && (kv_rows || n_body <= n_kv * n_stream));
        }

        auto consume = [&](float mask_value, auto && load_k, auto && load_v) {
            if (mask_value == -INFINITY) {
                return;
            }

            double dot = 0.0;
            for (int64_t dim = 0; dim < head_dim; ++dim) {
                dot += double(q_row[dim]) * load_k(dim);
            }
            float score = float(dot) * scale;
            if (logit_softcap != 0.0f) {
                score = logit_softcap * tanhf(score);
            }
            score += mask_value;

            const float next_maximum = std::max(maximum, score);
            const float old_scale = maximum == -INFINITY ?
                0.0f : expf(maximum - next_maximum);
            const float weight = expf(score - next_maximum);
            for (int64_t dim = 0; dim < head_dim; ++dim) {
                accumulator[dim] = accumulator[dim] * old_scale +
                    load_v(dim) * weight;
            }
            sum = sum * old_scale + weight;
            maximum = next_maximum;
        };

        const int32_t * kvarn_rows = kv_rows ?
            (const int32_t *) ((const char *) kv_rows->data + stream * kv_rows->nb[1]) : nullptr;
        for (int64_t packed = 0; packed < n_body; ++packed) {
            int64_t body_stream = stream;
            int64_t token = packed;
            int64_t mask_stream = stream;
            int64_t mask_token = packed;
            if (kvarn_rows != nullptr) {
                token = kvarn_rows[packed];
                if (token < 0) {
                    continue;
                }
                GGML_ASSERT(token < n_kv);
                body_stream = 0;
                mask_stream = stream;
                mask_token = packed;
            } else {
                const int64_t flat = body_packed ?
                    desc[6 + tail_mask->ne[0] + packed] : stream * n_kv + packed;
                GGML_ASSERT(flat >= 0 && flat < n_kv * n_stream);
                body_stream = flat / n_kv;
                token = flat - body_stream * n_kv;
                mask_stream = body_stream;
                mask_token = token;
            }
            const ggml_fp16_t * body_mask_row = mask ?
                (const ggml_fp16_t *) ((const char *) mask->data +
                    query * mask->nb[1] +
                    (query_head % mask->ne[2]) * mask->nb[2] +
                    (mask_stream % mask->ne[3]) * mask->nb[3]) : nullptr;
            const float mask_value = body_mask_row ?
                slope * ggml_fp16_to_fp32(*(const ggml_fp16_t *)
                    ((const char *) body_mask_row + mask_token * mask->nb[0])) : 0.0f;
            if (mask_value == -INFINITY) {
                continue;
            }
            alignas(32) float k_values[4 * KVAR_N_GROUP];
            alignas(32) float v_values[4 * KVAR_N_GROUP];
            kvarn_cpu_attn_load_row(k, token, kv_head, body_stream, k_values);
            kvarn_cpu_attn_load_row(v, token, kv_head, body_stream, v_values);
            float dot = 0.0f;
            ggml_vec_dot_f32((int) head_dim, &dot, 0, q_row, 0, k_values, 0, 1);
            float score = dot * scale;
            if (logit_softcap != 0.0f) {
                score = logit_softcap * tanhf(score);
            }
            score += mask_value;
            const float next_maximum = std::max(maximum, score);
            const float old_scale = maximum == -INFINITY ? 0.0f : expf(maximum - next_maximum);
            const float weight = expf(score - next_maximum);
            if (old_scale != 1.0f) {
                ggml_vec_scale_f32((int) head_dim, accumulator, old_scale);
            }
            ggml_vec_mad_f32((int) head_dim, accumulator, v_values, weight);
            sum = sum * old_scale + weight;
            maximum = next_maximum;
        }

        if (k_tail != nullptr) {
            const int64_t n_tail = desc[4];
            GGML_ASSERT(n_tail >= 0 && n_tail <= tail_mask->ne[0]);
            const auto load_tail = [](const ggml_tensor * tensor, const char * ptr) {
                return tensor->type == GGML_TYPE_F16 ?
                    ggml_fp16_to_fp32(*(const ggml_fp16_t *) ptr) :
                    ggml_bf16_to_fp32(*(const ggml_bf16_t *) ptr);
            };
            for (int64_t token = 0; token < n_tail; ++token) {
                const int64_t slot = desc[6 + token];
                const bool from_current = k_tail_current != nullptr && slot >= k_tail->ne[1];
                const ggml_tensor * tail_k_source = from_current ? k_tail_current : k_tail;
                const ggml_tensor * tail_v_source = from_current ? v_tail_current : v_tail;
                const int64_t source_row = from_current ? slot - k_tail->ne[1] : slot;
                GGML_ASSERT(source_row >= 0 && source_row < tail_k_source->ne[1] &&
                        source_row < tail_v_source->ne[1]);
                const float mask_value = slope * ggml_fp16_to_fp32(
                    *(const ggml_fp16_t *) ((const char *) tail_mask->data +
                        token * tail_mask->nb[0] + query * tail_mask->nb[1] +
                        stream * tail_mask->nb[3]));
                consume(mask_value,
                    [&](int64_t dim) {
                        const char * ptr = (const char *) tail_k_source->data +
                            dim * tail_k_source->nb[0] + source_row * tail_k_source->nb[1] +
                            kv_head * tail_k_source->nb[2];
                        return load_tail(tail_k_source, ptr);
                    },
                    [&](int64_t dim) {
                        const char * ptr = (const char *) tail_v_source->data +
                            dim * tail_v_source->nb[0] + source_row * tail_v_source->nb[1] +
                            kv_head * tail_v_source->nb[2];
                        return load_tail(tail_v_source, ptr);
                    });
            }
        }

        if (sinks != nullptr) {
            const float score = ((const float *) sinks->data)[query_head];
            const float next_maximum = std::max(maximum, score);
            const float old_scale = maximum == -INFINITY ?
                0.0f : expf(maximum - next_maximum);
            const float weight = expf(score - next_maximum);
            for (int64_t dim = 0; dim < head_dim; ++dim) {
                accumulator[dim] *= old_scale;
            }
            sum = sum * old_scale + weight;
            maximum = next_maximum;
        }

        const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
        float * output = (float *) ((char *) dst->data +
            query_head * dst->nb[1] + query * dst->nb[2] + stream * dst->nb[3]);
        for (int64_t dim = 0; dim < head_dim; ++dim) {
            output[dim] = accumulator[dim] * inv_sum;
        }
    }
    return true;
}

// ggml_compute_forward_top_k_mask

static void ggml_compute_forward_top_k_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t n_kv = ggml_get_op_params_i32(dst, 1);
    const int32_t flags = ggml_get_op_params_i32(dst, 2);
    const ggml_tensor * top_k = dst->src[0];
    int idx = 1;
    const ggml_tensor * score  = (flags & 1) ? dst->src[idx++] : nullptr;
    const ggml_tensor * blocks = (flags & 2) ? dst->src[idx++] : nullptr;
    const ggml_tensor * extra  = (flags & 4) ? dst->src[idx++] : nullptr;

    const int64_t n_kv_rows = dst->ne[0];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    const int64_t n_pool_cells = n_top * n_blk;

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t nr = ggml_nrows(dst);

    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % dst->ne[1];
        const int64_t i2 = (ir / dst->ne[1]) % dst->ne[2];
        const int64_t i3 = ir / (dst->ne[1] * dst->ne[2]);

        int32_t       * dst_row   = (int32_t *)       ((char *)       dst->data   + i1 * dst->nb[1]   + i2 * dst->nb[2]   + i3 * dst->nb[3]);
        const int32_t * top_k_row = (const int32_t *) ((const char *) top_k->data + i1 * top_k->nb[1] + i2 * top_k->nb[2] + i3 * top_k->nb[3]);
        const char    * score_row = score ? ((const char *) score->data + i1 * score->nb[1] + i2 * score->nb[2] + i3 * score->nb[3]) : nullptr;
        const char    * extra_row = extra ? ((const char *) extra->data + i1 * extra->nb[1] + i2 * extra->nb[2] + i3 * extra->nb[3]) : nullptr;

        for (int64_t r = 0; r < n_kv_rows; ++r) {
            int32_t out = -1;
            if (r < n_pool_cells) {
                const int64_t it = r / n_blk;
                const int64_t k  = r - it * n_blk;
                const int32_t p  = *(const int32_t *) ((const char *) top_k_row + it * top_k->nb[0]);
                const bool live = p >= 0 && p < n_pick &&
                    (!score_row || (*(const float *) (score_row + p * score->nb[0]) > -INFINITY));
                if (live) {
                    const int32_t c = blocks ? *(const int32_t *) ((const char *) blocks->data + k * blocks->nb[0] + p * blocks->nb[1]) : p;
                    if (c >= 0 && c < n_kv) {
                        out = c;
                    }
                }
            } else if (r < n_pool_cells + n_extra) {
                const int32_t c = *(const int32_t *) (extra_row + (r - n_pool_cells) * extra->nb[0]);
                if (c >= 0 && c < n_kv) {
                    out = c;
                }
            }
            dst_row[r] = out;
        }
    }
}

static void ggml_compute_forward_kv_rows_mask(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t n_kv         = ggml_get_op_params_i32(dst, 1);
    const int32_t exclude_tail = ggml_get_op_params_i32(dst, 2);
    const ggml_tensor * kv_rows = dst->src[0];
    const int64_t n_kv_rows = dst->ne[0];

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_fp16_t zero = GGML_CPU_FP32_TO_FP16(0.0f);
    const ggml_fp16_t ninf = GGML_CPU_FP32_TO_FP16(-INFINITY);

    if (exclude_tail == 1) {
        const ggml_tensor * kq_mask_tail = dst->src[1];
        const ggml_tensor * bias_idxs    = dst->src[2];
        const int64_t tail_stride = kq_mask_tail->ne[0];
        const int64_t n_tokens    = dst->ne[1];
        for (int64_t t = ith; t < n_tokens; t += nth) {
            const int32_t     * rows_row = (const int32_t *)     ((const char *) kv_rows->data      + t * kv_rows->nb[1]);
            const ggml_fp16_t * mask_row = (const ggml_fp16_t *) ((const char *) kq_mask_tail->data + t * kq_mask_tail->nb[1]);
            const int32_t     * bias_row = (const int32_t *)     ((const char *) bias_idxs->data    + t * bias_idxs->nb[1]);
            ggml_fp16_t       * dst_row  = (ggml_fp16_t *)       ((char *)       dst->data          + t * dst->nb[1]);

            for (int64_t r = 0; r < n_kv_rows; ++r) {
                const int32_t c = rows_row[r];
                ggml_fp16_t out = ninf;
                if (c >= 0 && c < n_kv) {
                    bool excluded = false;
                    for (int64_t s = 0; s < tail_stride; ++s) {
                        if (GGML_CPU_FP16_TO_FP32(mask_row[s]) > -INFINITY &&
                                int64_t(bias_row[s]) - t * n_kv == int64_t(c)) {
                            excluded = true;
                            break;
                        }
                    }
                    out = excluded ? ninf : zero;
                }
                dst_row[r] = out;
            }
        }
        return;
    }

    const ggml_tensor * causal_mask = dst->src[1];
    const int64_t nr = ggml_nrows(dst);

    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % dst->ne[1];
        const int64_t i2 = (ir / dst->ne[1]) % dst->ne[2];
        const int64_t i3 = ir / (dst->ne[1] * dst->ne[2]);

        const int32_t * rows_row   = (const int32_t *) ((const char *) kv_rows->data + i1 * kv_rows->nb[1] + i2 * kv_rows->nb[2] + i3 * kv_rows->nb[3]);
        const char    * causal_row = causal_mask ? ((const char *) causal_mask->data + i1 * causal_mask->nb[1] + i2 * causal_mask->nb[2] + i3 * causal_mask->nb[3]) : nullptr;
        ggml_fp16_t   * dst_row    = (ggml_fp16_t *)   ((char *)       dst->data     + i1 * dst->nb[1]     + i2 * dst->nb[2]     + i3 * dst->nb[3]);

        for (int64_t r = 0; r < n_kv_rows; ++r) {
            const int32_t c = rows_row[r];
            ggml_fp16_t out = ninf;
            if (c >= 0 && c < n_kv) {
                if (causal_row) {
                    const float mv = causal_mask->type == GGML_TYPE_F16
                        ? GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) causal_row)[c])
                        : ((const float *) causal_row)[c];
                    out = (mv > -INFINITY) ? GGML_CPU_FP32_TO_FP16(mv) : ninf;
                } else {
                    out = zero;
                }
            }
            dst_row[r] = out;
        }
    }
}

static void ggml_compute_forward_kv_rows_tail_mask(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t n_kv = ggml_get_op_params_i32(dst, 1);
    const ggml_tensor * kq_mask_tail = dst->src[0];
    const ggml_tensor * kv_rows      = dst->src[1];
    const ggml_tensor * bias_idxs    = dst->src[2];
    const int64_t tail_stride = dst->ne[0];
    const int64_t n_kv_rows   = kv_rows->ne[0];
    const int64_t n_tokens    = dst->ne[1];

    const int ith = params->ith;
    const int nth = params->nth;
    const ggml_fp16_t ninf = GGML_CPU_FP32_TO_FP16(-INFINITY);

    for (int64_t t = ith; t < n_tokens; t += nth) {
        const ggml_fp16_t * mask_row = (const ggml_fp16_t *) ((const char *) kq_mask_tail->data + t * kq_mask_tail->nb[1]);
        const int32_t     * rows_row = (const int32_t *)     ((const char *) kv_rows->data      + t * kv_rows->nb[1]);
        const int32_t     * bias_row = (const int32_t *)     ((const char *) bias_idxs->data    + t * bias_idxs->nb[1]);
        ggml_fp16_t       * dst_row  = (ggml_fp16_t *)       ((char *)       dst->data          + t * dst->nb[1]);

        for (int64_t s = 0; s < tail_stride; ++s) {
            const float mv = GGML_CPU_FP16_TO_FP32(mask_row[s]);
            if (!(mv > -INFINITY)) {
                dst_row[s] = ninf;
                continue;
            }
            const int64_t target = int64_t(bias_row[s]) - t * n_kv;
            bool found = false;
            if (target >= 0 && target < n_kv) {
                for (int64_t r = 0; r < n_kv_rows; ++r) {
                    if (rows_row[r] == int32_t(target)) {
                        found = true;
                        break;
                    }
                }
            }
            dst_row[s] = found ? mask_row[s] : ninf;
        }
    }
}

static void ggml_compute_forward_kv_tier_resolve(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    if (params->ith != 0) {
        return;
    }
    const int32_t submode   = ggml_get_op_params_i32(dst, 1);
    const int32_t page_size = ggml_get_op_params_i32(dst, 2);
    const int32_t flags     = ggml_get_op_params_i32(dst, 3);

    uint64_t host_k_addr = 0;
    uint64_t host_v_addr = 0;
    int64_t  kv_size     = 0;
    int64_t  host_k_nb1  = 0;
    int64_t  host_v_nb1  = 0;
    uint64_t plan_addr   = 0;
    std::memcpy(&host_k_addr, &dst->op_params[4],  sizeof(uint64_t));
    std::memcpy(&host_v_addr, &dst->op_params[6],  sizeof(uint64_t));
    std::memcpy(&kv_size,     &dst->op_params[8],  sizeof(int64_t));
    std::memcpy(&host_k_nb1,  &dst->op_params[10], sizeof(int64_t));
    std::memcpy(&host_v_nb1,  &dst->op_params[12], sizeof(int64_t));
    std::memcpy(&plan_addr,   &dst->op_params[14], sizeof(uint64_t));

    const ggml_tensor * in_idxs = dst->src[0];
    const ggml_tensor * vram_k  = dst->src[1];
    const ggml_tensor * vram_v  = dst->src[2];
    ggml_tensor       * meta_t  = dst->src[3];

    uint8_t       * host_k_ptr = (uint8_t *) (uintptr_t) host_k_addr;
    uint8_t       * host_v_ptr = (uint8_t *) (uintptr_t) host_v_addr;
    uint8_t       * vram_k_ptr = (uint8_t *) vram_k->data;
    uint8_t       * vram_v_ptr = (vram_v && vram_v != vram_k) ? (uint8_t *) vram_v->data : nullptr;
    const int64_t k_row_bytes  = ggml_row_size(vram_k->type, vram_k->ne[0]);
    const bool    has_v        = (vram_v_ptr != nullptr && host_v_ptr != nullptr);
    const int64_t v_row_bytes  = has_v ? ggml_row_size(vram_v->type, vram_v->ne[0]) : 0;

    if (submode == 1) {
        const ggml_tensor * slot_idxs = dst->src[4];
        const int64_t n_tokens = ggml_nelements(in_idxs);
        GGML_ASSERT(in_idxs->type == GGML_TYPE_I64 && slot_idxs->type == GGML_TYPE_I64);
        const int64_t * h_cells = (const int64_t *) in_idxs->data;
        const int64_t * v_slots = (const int64_t *) slot_idxs->data;
        const bool use_stage = ((flags >> 16) & 1) != 0;
        int32_t * meta         = (int32_t *) meta_t->data;
        const int32_t n_pages  = meta[0];
        const int32_t n_slots  = meta[1];
        int32_t * page_to_slot = meta + 8;
        int32_t * slot_to_page = page_to_slot + n_pages;
        int32_t * slot_ref     = slot_to_page + n_slots;
        int32_t * slot_epoch   = slot_ref + n_slots;

        for (int64_t t = 0; t < n_tokens; ++t) {
            const int64_t h_row = h_cells[t];
            const int64_t v_row = v_slots[t];
            if (h_row < 0 || h_row >= kv_size || v_row < 0) {
                continue;
            }
            if (host_k_ptr && k_row_bytes > 0) {
                std::memcpy(host_k_ptr + h_row * host_k_nb1, vram_k_ptr + v_row * (int64_t) vram_k->nb[1], (size_t) k_row_bytes);
            }
            if (has_v && v_row_bytes > 0) {
                std::memcpy(host_v_ptr + h_row * host_v_nb1, vram_v_ptr + v_row * (int64_t) vram_v->nb[1], (size_t) v_row_bytes);
            }
            if (use_stage && page_size > 0) {
                const int64_t p64 = h_row / page_size;
                if (p64 >= 0 && p64 < n_pages) {
                    const int32_t s = page_to_slot[p64];
                    if (s >= 0 && s < n_slots) {
                        page_to_slot[p64] = -1;
                        slot_to_page[s]   = -1;
                        slot_ref[s]       = 0;
                        slot_epoch[s]     = 0;
                    }
                }
            }
        }
        ((int32_t *) dst->data)[0] = 1;
        return;
    }

    if (submode == 3) {
        const int64_t n_elem = ggml_nelements(in_idxs);
        if (n_elem <= 0) {
            return;
        }
        GGML_ASSERT(in_idxs->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_I32);
        const ggml_type type_k = (ggml_type) (flags & 0xFF);
        const ggml_type type_v = (ggml_type) ((flags >> 8) & 0xFF);
        const bool staged      = ((flags >> 16) & 1) != 0;
        const ggml_tensor * stage_k = staged ? dst->src[4] : nullptr;
        const ggml_tensor * stage_v = staged ? dst->src[6] : nullptr;

        struct kv_tier_plan_hdr_cpu {
            int64_t magic;
            int64_t n_tokens;
            int64_t is_contig;
            int64_t contig_host_start;
            int64_t n_runs;
            int64_t runs_ptr;
        };
        const kv_tier_plan_hdr_cpu * plan_hdr = (const kv_tier_plan_hdr_cpu *) (uintptr_t) plan_addr;
        int64_t contig_start   = -1;
        int64_t n_stage_tokens = 0;
        if (staged && plan_hdr && plan_hdr->magic == 0x4B5654504C414E31LL &&
                plan_hdr->is_contig == 1 && plan_hdr->contig_host_start >= 0 && plan_hdr->n_tokens > 0) {
            contig_start   = plan_hdr->contig_host_start;
            n_stage_tokens = plan_hdr->n_tokens;
        } else {
            stage_k = nullptr;
            stage_v = nullptr;
        }

        const int32_t n_pages         = (int32_t) ((kv_size + page_size - 1) / page_size);
        const int32_t max_gather_rows = (int32_t) vram_k->ne[1];
        const int32_t max_emit_pages  = std::max<int32_t>(0, (max_gather_rows - 1) / page_size);

        const int32_t * in_ptr = (const int32_t *) in_idxs->data;
        int32_t * out_ptr      = (int32_t *) dst->data;

        std::vector<uint8_t> page_seen((size_t) n_pages, 0);
        std::vector<int32_t> unique_pages;
        unique_pages.reserve(std::min<int64_t>(n_pages, n_elem));
        for (int64_t i = 0; i < n_elem; ++i) {
            const int32_t cell = in_ptr[i];
            if (cell < 0 || (int64_t) cell >= kv_size) {
                continue;
            }
            const int32_t p = cell / page_size;
            if (p >= 0 && p < n_pages && !page_seen[p]) {
                page_seen[p] = 1;
                unique_pages.push_back(p);
            }
        }
        std::sort(unique_pages.begin(), unique_pages.end());
        const int32_t n_emit_pages = std::min<int32_t>((int32_t) unique_pages.size(), max_emit_pages);

        std::vector<int32_t> page_to_compact((size_t) n_pages, -1);
        for (int32_t u = 0; u < n_emit_pages; ++u) {
            page_to_compact[unique_pages[u]] = 1 + u * page_size;
        }

        for (int64_t i = 0; i < n_elem; ++i) {
            const int32_t cell = in_ptr[i];
            if (cell < 0 || (int64_t) cell >= kv_size) {
                out_ptr[i] = -1;
                continue;
            }
            const int32_t p    = cell / page_size;
            const int32_t off  = cell - p * page_size;
            const int32_t base = (p >= 0 && p < n_pages) ? page_to_compact[p] : -1;
            out_ptr[i] = (base > 0 && (base + off) < max_gather_rows) ? (base + off) : -1;
        }

        const int64_t ne0_k = vram_k->ne[0];
        const int64_t ne0_v = has_v ? vram_v->ne[0] : 0;
        std::vector<float> tmp_f32((size_t) std::max(ne0_k, ne0_v), 0.0f);

        auto dequant_row = [&](ggml_fp16_t * dst_row, const uint8_t * src_row, int64_t ne0, ggml_type src_type) {
            if (src_type == GGML_TYPE_F16) {
                std::memcpy(dst_row, src_row, (size_t) ne0 * sizeof(ggml_fp16_t));
            } else {
                const auto * traits = ggml_get_type_traits(src_type);
                GGML_ASSERT(traits && traits->to_float != nullptr);
                traits->to_float(src_row, tmp_f32.data(), ne0);
                ggml_fp32_to_fp16_row(tmp_f32.data(), dst_row, ne0);
            }
        };

        // Row 0 is reserved zero-padding
        if (ne0_k > 0) {
            std::memset(vram_k_ptr, 0, (size_t) ne0_k * sizeof(ggml_fp16_t));
        }
        if (has_v && ne0_v > 0) {
            std::memset(vram_v_ptr, 0, (size_t) ne0_v * sizeof(ggml_fp16_t));
        }

        for (int32_t u = 0; u < n_emit_pages; ++u) {
            const int32_t p = unique_pages[u];
            for (int32_t off = 0; off < page_size; ++off) {
                const int64_t cell    = (int64_t) p * page_size + off;
                const int64_t dst_row = 1 + (int64_t) u * page_size + off;
                ggml_fp16_t * dst_k = (ggml_fp16_t *) (vram_k_ptr + dst_row * (int64_t) vram_k->nb[1]);
                ggml_fp16_t * dst_v = has_v ? (ggml_fp16_t *) (vram_v_ptr + dst_row * (int64_t) vram_v->nb[1]) : nullptr;

                if (cell < 0 || cell >= kv_size) {
                    if (ne0_k > 0) { std::memset(dst_k, 0, (size_t) ne0_k * sizeof(ggml_fp16_t)); }
                    if (dst_v && ne0_v > 0) { std::memset(dst_v, 0, (size_t) ne0_v * sizeof(ggml_fp16_t)); }
                    continue;
                }

                int64_t stage_row = -1;
                if (stage_k && contig_start >= 0 && n_stage_tokens > 0 &&
                        cell >= contig_start && cell < contig_start + n_stage_tokens) {
                    stage_row = cell - contig_start;
                }

                if (ne0_k > 0) {
                    const uint8_t * src_k = (stage_row >= 0)
                            ? ((const uint8_t *) stage_k->data + stage_row * (int64_t) stage_k->nb[1])
                            : (host_k_ptr + cell * host_k_nb1);
                    dequant_row(dst_k, src_k, ne0_k, type_k);
                }
                if (dst_v && ne0_v > 0) {
                    const uint8_t * src_v = (stage_row >= 0 && stage_v)
                            ? ((const uint8_t *) stage_v->data + stage_row * (int64_t) stage_v->nb[1])
                            : (host_v_ptr + cell * host_v_nb1);
                    dequant_row(dst_v, src_v, ne0_v, type_v);
                }
            }
        }
        return;
    }

    int32_t * meta         = (int32_t *) meta_t->data;
    const int32_t n_pages  = meta[0];
    const int32_t n_slots  = meta[1];
    int32_t * page_to_slot = meta + 8;
    int32_t * slot_to_page = page_to_slot + n_pages;
    int32_t * slot_ref     = slot_to_page + n_slots;
    int32_t * slot_epoch   = slot_ref + n_slots;

    int32_t ep = meta[3] + 1;
    if (ep <= 0 || ep >= 0x7FFFFFF0) {
        std::memset(slot_epoch, 0, (size_t) n_slots * sizeof(int32_t));
        ep = 1;
    }
    meta[3] = ep;
    meta[4] = 0;

    const int64_t n_elem = ggml_nelements(in_idxs);
    std::vector<int32_t> misses;

    auto scan_idx = [&](int64_t cell) {
        if (cell < 0) {
            return;
        }
        const int64_t p64 = cell / page_size;
        if (p64 < 0 || p64 >= n_pages) {
            return;
        }
        const int32_t p = (int32_t) p64;
        const int32_t s = page_to_slot[p];
        if (s >= 0) {
            slot_ref[s]   = 1;
            slot_epoch[s] = ep;
        } else if (s == -1) {
            page_to_slot[p] = -2;
            misses.push_back(p);
        }
    };

    if (in_idxs->type == GGML_TYPE_I64) {
        const int64_t * p_in = (const int64_t *) in_idxs->data;
        for (int64_t i = 0; i < n_elem; ++i) {
            scan_idx(p_in[i]);
        }
    } else {
        const int32_t * p_in = (const int32_t *) in_idxs->data;
        for (int64_t i = 0; i < n_elem; ++i) {
            scan_idx(p_in[i]);
        }
    }

    for (int32_t p : misses) {
        int32_t chosen = -1;
        const uint32_t max_probes = (uint32_t) n_slots * 4u + 16u;
        for (uint32_t probe = 0; probe < max_probes; ++probe) {
            const uint32_t h = ((uint32_t) meta[2]++) % (uint32_t) n_slots;
            if (slot_epoch[h] == ep) {
                continue;
            }
            if (slot_ref[h] == 1) {
                slot_ref[h] = 0;
                continue;
            }
            chosen = (int32_t) h;
            const int32_t old_p = slot_to_page[chosen];
            if (old_p >= 0 && old_p < n_pages) {
                page_to_slot[old_p] = -1;
            }
            slot_to_page[chosen] = p;
            slot_ref[chosen]     = 1;
            slot_epoch[chosen]   = ep;
            page_to_slot[p]      = chosen;
            break;
        }
        if (chosen < 0) {
            page_to_slot[p] = -1;
            continue;
        }
        const int64_t h_base = (int64_t) p * page_size;
        const int64_t v_base = (int64_t) chosen * page_size;
        for (int32_t off = 0; off < page_size; ++off) {
            const int64_t h_row = h_base + off;
            if (h_row >= kv_size) {
                break;
            }
            const int64_t v_row = v_base + off;
            if (host_k_ptr && k_row_bytes > 0) {
                std::memcpy(vram_k_ptr + v_row * (int64_t) vram_k->nb[1], host_k_ptr + h_row * host_k_nb1, (size_t) k_row_bytes);
            }
            if (has_v && v_row_bytes > 0) {
                std::memcpy(vram_v_ptr + v_row * (int64_t) vram_v->nb[1], host_v_ptr + h_row * host_v_nb1, (size_t) v_row_bytes);
            }
        }
    }

    if (in_idxs->type == GGML_TYPE_I64) {
        const int64_t * p_in  = (const int64_t *) in_idxs->data;
        int64_t       * p_out = (int64_t *) dst->data;
        for (int64_t i = 0; i < n_elem; ++i) {
            const int64_t cell = p_in[i];
            if (cell < 0) {
                p_out[i] = -1;
                continue;
            }
            const int64_t p64 = cell / page_size;
            const int32_t s   = (p64 >= 0 && p64 < n_pages) ? page_to_slot[p64] : -1;
            p_out[i] = s >= 0 ? (int64_t) s * page_size + (cell - p64 * page_size) : -1;
        }
    } else {
        const int32_t * p_in  = (const int32_t *) in_idxs->data;
        int32_t       * p_out = (int32_t *) dst->data;
        for (int64_t i = 0; i < n_elem; ++i) {
            const int32_t cell = p_in[i];
            if (cell < 0) {
                p_out[i] = -1;
                continue;
            }
            const int32_t p32 = cell / page_size;
            const int32_t s   = (p32 >= 0 && p32 < n_pages) ? page_to_slot[p32] : -1;
            p_out[i] = s >= 0 ? s * page_size + (cell - p32 * page_size) : -1;
        }
    }
}

void ggml_compute_forward_top_k_mask(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int32_t mode = ggml_get_op_params_i32(dst, 0);
    if (mode == 1) {
        ggml_compute_forward_top_k_rows(params, dst);
        return;
    }
    if (mode == 2) {
        ggml_compute_forward_kv_rows_mask(params, dst);
        return;
    }
    if (mode == 3) {
        ggml_compute_forward_kv_rows_tail_mask(params, dst);
        return;
    }
    if (mode == 4) {
        ggml_compute_forward_kv_tier_resolve(params, dst);
        return;
    }
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    GGML_ASSERT(dst->type == mask->type);
    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    const int64_t n_kv    = mask->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    const size_t ts = ggml_type_size(dst->type);

    const int ith = params->ith;
    const int nth = params->nth;

    for (int64_t ir = ith; ir < n_rows; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1*ne2);

        const char * mask_row = (const char *) mask->data
            + (i1 % mask->ne[1])*mask->nb[1] + (i2 % mask->ne[2])*mask->nb[2] + (i3 % mask->ne[3])*mask->nb[3];
        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];

        if (dst->type == GGML_TYPE_F16) {
            const ggml_fp16_t ninf = GGML_CPU_FP32_TO_FP16(-INFINITY);
            for (int64_t c = 0; c < n_kv; ++c) {
                ((ggml_fp16_t *) dst_row)[c] = ninf;
            }
        } else {
            for (int64_t c = 0; c < n_kv; ++c) {
                ((float *) dst_row)[c] = -INFINITY;
            }
        }

        auto keep = [&](int32_t c) {
            if (c >= 0 && c < n_kv) {
                memcpy(dst_row + c*ts, mask_row + c*ts, ts);
            }
        };

        const char * top_k_row = (const char *) top_k->data + i1*top_k->nb[1] + i2*top_k->nb[2] + i3*top_k->nb[3];

        for (int64_t j = 0; j < n_top; ++j) {
            const int32_t p = *(const int32_t *) (top_k_row + j*top_k->nb[0]);
            if (p < 0 || p >= n_pick) {
                continue;
            }
            if (score) {
                const float s = *(const float *) ((const char *) score->data
                    + p*score->nb[0] + i1*score->nb[1] + i2*score->nb[2] + i3*score->nb[3]);
                if (!(s > -INFINITY)) {
                    continue;
                }
            }
            if (!blocks) {
                keep(p);
                continue;
            }
            for (int64_t k = 0; k < n_blk; ++k) {
                keep(*(const int32_t *) ((const char *) blocks->data + k*blocks->nb[0] + p*blocks->nb[1]));
            }
        }

        if (extra) {
            const char * extra_row = (const char *) extra->data + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3];
            for (int64_t j = 0; j < n_extra; ++j) {
                keep(*(const int32_t *) (extra_row + j*extra->nb[0]));
            }
        }
    }
}

// ggml_compute_forward_rwkv_wkv7

static void ggml_compute_forward_rwkv_wkv7_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[6]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * r = (float *) dst->src[0]->data;
    float * w = (float *) dst->src[1]->data;
    float * k = (float *) dst->src[2]->data;
    float * v = (float *) dst->src[3]->data;
    float * a = (float *) dst->src[4]->data;
    float * b = (float *) dst->src[5]->data;

    int64_t t_stride = HEADS * head_size; // Same to C

    int64_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    int64_t h_stride_2d = head_size * head_size;

    #if defined(GGML_SIMD)
        #if defined(__ARM_FEATURE_SVE) || defined(__riscv_v_intrinsic)
            // scalar Route to scalar implementation       //TODO: Write SVE code and RVV code
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t i = 0; i < head_size; i++) {
                        int64_t t_h_i_offset = t_h_offset + i;
                        int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                        float v_val = v[t_h_i_offset];

                        float sa = 0, result = 0;
                        for (int64_t j = 0; j < head_size; j++) {
                            sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                        }

                        for (int64_t j = 0; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v_val * k_val;
                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            result += state_cur[h_2d_i_j_offset] * r_val;
                        }
                        dst_data[t_h_i_offset] = result;
                    }
                }
            }
        #else
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t ii = 0; ii < head_size; ii++) {
                        int64_t t_h_i_offset = t_h_offset + ii;
                        int64_t h_2d_i_offset = h_2d_offset + ii * h_stride;

                        GGML_F32_VEC v_vec = GGML_F32_VEC_SET1(v[t_h_i_offset]);

                        float sa = 0;
                        {
                            GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                            GGML_F32_VEC ax[GGML_F32_ARR];
                            GGML_F32_VEC ay[GGML_F32_ARR];
                            for (int64_t j = 0; j < head_size; j += GGML_F32_STEP) {
                                for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                    ax[kk] = GGML_F32_VEC_LOAD(&a[t_h_offset + j + kk * GGML_F32_EPR]);
                                    ay[kk] = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_offset + j + kk * GGML_F32_EPR]);
                                    sum[kk] = GGML_F32_VEC_FMA(sum[kk], ax[kk], ay[kk]);
                                }
                            }
                            GGML_F32_VEC_REDUCE(sa, sum);
                        }

                        GGML_F32_VEC sa_vec = GGML_F32_VEC_SET1(sa);

                        int64_t j = 0;
                        GGML_F32_VEC result_vec[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                        for (; j < head_size; j += GGML_F32_STEP) {
                            for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                int64_t t_h_j_offset = t_h_offset + j + kk * GGML_F32_EPR;
                                int64_t h_2d_i_j_offset = h_2d_i_offset + j + kk * GGML_F32_EPR;

                                GGML_F32_VEC r_vec = GGML_F32_VEC_LOAD(&r[t_h_j_offset]);
                                GGML_F32_VEC w_vec = GGML_F32_VEC_LOAD(&w[t_h_j_offset]);
                                GGML_F32_VEC k_vec = GGML_F32_VEC_LOAD(&k[t_h_j_offset]);
                                GGML_F32_VEC b_vec = GGML_F32_VEC_LOAD(&b[t_h_j_offset]);

                                k_vec = GGML_F32_VEC_MUL(v_vec, k_vec);

                                GGML_F32_VEC state_vec = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_j_offset]);
                                // kv + s * decay + sa * b
                                state_vec = GGML_F32_VEC_FMA(k_vec, state_vec, w_vec);
                                state_vec = GGML_F32_VEC_FMA(state_vec, sa_vec, b_vec);
                                GGML_F32_VEC_STORE(&state_cur[h_2d_i_j_offset], state_vec);

                                result_vec[kk] = GGML_F32_VEC_FMA(result_vec[kk], state_vec, r_vec);
                            }
                        }
                        GGML_F32_VEC_REDUCE(dst_data[t_h_i_offset], result_vec);

                        // There shouldn't be left-overs though.
                        for (; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v[t_h_i_offset] * k_val;

                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            dst_data[t_h_i_offset] += state_cur[h_2d_i_j_offset] * r_val;
                        }
                    }
                }
            }
        #endif
    #else
        for (int64_t t = 0; t < T; t++) {
            int64_t t_offset = t * t_stride;
            int64_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                int64_t h_offset = h * h_stride;
                int64_t t_h_offset = t_offset + h_offset;
                int64_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    int64_t t_h_i_offset = t_h_offset + i;
                    int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float v_val = v[t_h_i_offset];

                    float sa = 0, result = 0;
                    for (int64_t j = 0; j < head_size; j++) {
                        sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                    }

                    for (int64_t j = 0; j < head_size; j++) {
                        int64_t t_h_j_offset = t_h_offset + j;
                        int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float r_val = r[t_h_j_offset];
                        float w_val = w[t_h_j_offset];
                        float k_val = k[t_h_j_offset];
                        float b_val = b[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                        result += state_cur[h_2d_i_j_offset] * r_val;
                    }
                    dst_data[t_h_i_offset] = result;
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv7(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv7_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_map_custom1

void ggml_compute_forward_map_custom1(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];

    struct ggml_map_custom1_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom2

void ggml_compute_forward_map_custom2(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];

    struct ggml_map_custom2_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom3

void ggml_compute_forward_map_custom3(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    const ggml_tensor * c = dst->src[2];

    struct ggml_map_custom3_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, c, params->ith, params->nth, p.userdata);
}

// internal ops (custom ops without a function, see ggml_custom_4d)

// dst = a*x + y
static void ggml_compute_forward_internal_saxpy(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(x, dst) && ggml_are_same_shape(y, dst));
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(dst));

    const float a = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS);

    const float * x_d   = (const float *) x->data;
    const float * y_d   = (const float *) y->data;
    float       * dst_d = (float *) dst->data;

    const int64_t n  = ggml_nelements(dst);
    const int64_t i0 = n*params->ith/params->nth;
    const int64_t i1 = n*(params->ith + 1)/params->nth;

    for (int64_t i = i0; i < i1; i++) {
        dst_d[i] = a*x_d[i] + y_d[i];
    }
}

typedef void (*ggml_internal_op_fun)(const ggml_compute_params * params, ggml_tensor * dst);

static const struct {
    const char         * id;
    ggml_internal_op_fun fun;
} ggml_internal_ops[] = {
    { "ggml_internal_saxpy", ggml_compute_forward_internal_saxpy },
};

static ggml_internal_op_fun ggml_internal_op_find(const char * id) {
    for (const auto & op : ggml_internal_ops) {
        if (strcmp(op.id, id) == 0) {
            return op.fun;
        }
    }
    return nullptr;
}

bool ggml_cpu_internal_op_supported(const char * id) {
    return ggml_internal_op_find(id) != nullptr;
}

// ggml_compute_forward_custom

void ggml_compute_forward_custom(
    const struct ggml_compute_params * params,
          struct ggml_tensor * dst) {

    struct ggml_custom_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    if (p.fun == NULL) {
        const char * id = (const char *) p.userdata;
        const ggml_internal_op_fun fun = ggml_internal_op_find(id);
        if (fun == nullptr) {
            GGML_ABORT("%s: unknown internal op '%s'", __func__, id);
        }
        fun(params, dst);
        return;
    }

    p.fun(dst, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_cross_entropy_loss

static void ggml_compute_forward_cross_entropy_loss_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type));
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    // TODO: handle transposed/permuted matrices
    const int64_t nc = src0->ne[0];
    const int64_t nr = ggml_nrows(src0);

    const int ith = params->ith;
    const int nth = params->nth;

    float * sums =  (float *) params->wdata;
    float * st   = ((float *) params->wdata) + nth + ith*nc;
    float sum_thread = 0.0f;

    GGML_ASSERT(params->wsize >= sizeof(float) * (nth + nth * nc));

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t i1 = ir0; i1 < ir1; ++i1) {
        const float * s0 = (const float *)((const char *) src0->data + i1*src0->nb[1]);
        const float * s1 = (const float *)((const char *) src1->data + i1*src1->nb[1]);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum_softmax = ggml_vec_log_soft_max_f32(nc, st, s0, max);
        assert(sum_softmax >= 0.0);

        ggml_vec_add1_f32(nc, st, st, -sum_softmax);
        ggml_vec_mul_f32(nc, st, st, s1);

        float sum_st = 0.0f;
        ggml_vec_sum_f32(nc, &sum_st, st);
        sum_thread += sum_st;

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(st[i]));
            assert(!isinf(st[i]));
        }
#endif // NDEBUG
    }
    sums[ith] = sum_thread;
    ggml_barrier(params->threadpool);

    if (ith == 0) {
        float * dp = (float *) dst->data;
        ggml_vec_sum_f32(nth, dp, sums);
        dp[0] *= -1.0f / (float) nr;
    }
}

void ggml_compute_forward_cross_entropy_loss(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cross_entropy_loss_back

static void ggml_compute_forward_cross_entropy_loss_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad  = dst->src[0]; // gradient of forward pass output
    const ggml_tensor * src0f = dst->src[1]; // src0 of forward pass
    const ggml_tensor * src1f = dst->src[2]; // src1 of forward pass

    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_is_contiguous(src0f));
    GGML_ASSERT(ggml_is_contiguous(src1f));
    GGML_ASSERT(ggml_is_contiguous(grad));
    GGML_ASSERT(ggml_are_same_shape(src0f, src1f) && ggml_are_same_shape(src0f, dst));

    const int64_t ith = params->ith;
    const int64_t nth = params->nth;

    // TODO: handle transposed/permuted matrices
    const int64_t nc = src0f->ne[0];
    const int64_t nr = ggml_nrows(src0f);

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float d_by_nr = ((const float *) grad->data)[0] / (float) nr;

    for (int64_t i1 = ir0; i1 < ir1; i1++) {
        float       * ds0 = (float       *)((char       *) dst->data   + i1*dst->nb[1]);
        const float * s0  = (const float *)((const char *) src0f->data + i1*src0f->nb[1]);
        const float * s1  = (const float *)((const char *) src1f->data + i1*src1f->nb[1]);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        // soft_max
        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum = ggml_vec_soft_max_f32(nc, ds0, s0, max);
        assert(sum > 0.0);
        ggml_vec_scale_f32(nc, ds0, 1.0/sum);

        // grad(src0f) = (softmax(src0f) - src1f) * grad(cross_entropy_loss(src0f, src1f)) / nr
        ggml_vec_sub_f32(nc, ds0, ds0, s1);
        ggml_vec_scale_f32(nc, ds0, d_by_nr);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(ds0[i]));
            assert(!isinf(ds0[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_cross_entropy_loss_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_opt_step_adamw_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0         = dst->src[0];
    const ggml_tensor * src0_grad    = dst->src[1];
    const ggml_tensor * src0_grad_m  = dst->src[2];
    const ggml_tensor * src0_grad_v  = dst->src[3];
    const ggml_tensor * adamw_params = dst->src[4];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_m));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_v));
    GGML_ASSERT(ggml_nelements(adamw_params) == 7);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const float * adamw_params_ptr = ggml_get_data_f32(adamw_params);

    const float alpha  = adamw_params_ptr[0];
    const float beta1  = adamw_params_ptr[1];
    const float beta2  = adamw_params_ptr[2];
    const float eps    = adamw_params_ptr[3];
    const float wd     = adamw_params_ptr[4];
    const float beta1h = adamw_params_ptr[5];
    const float beta2h = adamw_params_ptr[6];
    const float keep   = 1.f - alpha * wd;
    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const size_t offset = i03*nb03 + i02*nb02 + i01*nb01;

        float       * w = (float       *) ((char       *) src0->data        + offset); // weight
        const float * g = (const float *) ((const char *) src0_grad->data   + offset); // grad
        float       * m = (float       *) ((char       *) src0_grad_m->data + offset);
        float       * v = (float       *) ((char       *) src0_grad_v->data + offset);

        for (int i00 = 0; i00 < ne00; ++i00) {
            m[i00] = m[i00]*beta1 +        g[i00]*(1.0f - beta1);
            v[i00] = v[i00]*beta2 + g[i00]*g[i00]*(1.0f - beta2);

            const float mh =       m[i00]*beta1h;
            const float vh = sqrtf(v[i00]*beta2h) + eps;

            // The weight decay is applied independently of the Adam momenta m and v.
            // This is NOT equivalent to l2 regularization that adds w[i00]*w[i00] to the loss.
            // See: https://arxiv.org/pdf/1711.05101v3.pdf
            w[i00] = w[i00] * keep - alpha * mh / vh;
        }
    }
}

void ggml_compute_forward_opt_step_adamw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_adamw_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_opt_step_sgd_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0       = dst->src[0];
    const ggml_tensor * src0_grad  = dst->src[1];
    const ggml_tensor * sgd_params = dst->src[2];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_nelements(sgd_params) == 2);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1) / nth;

    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // using adamw param subset we care about - alpha, wd - could have a separate struct
    const float * sgd_params_ptr   = ggml_get_data_f32(sgd_params);
    const float   alpha            = sgd_params_ptr[0];
    const float   keep             = 1.f - alpha * sgd_params_ptr[1];

    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = (ir - i03 * ne02 * ne01 - i02 * ne01);

        const size_t offset = i03 * nb03 + i02 * nb02 + i01 * nb01;

        float *       w = (float *) ((char *) src0->data + offset);                   // weight
        const float * g = (const float *) ((const char *) src0_grad->data + offset);  // grad

        for (int i00 = 0; i00 < ne00; ++i00) {
            w[i00] = w[i00] * keep - alpha * g[i00];
        }
    }
}

void ggml_compute_forward_opt_step_sgd(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_sgd_f32(params, dst);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - sgd is F32 only");
            }
    }
}

static inline float ggml_fwht_load(const float value) {
    return value;
}

static inline float ggml_fwht_load(const ggml_fp16_t value) {
    return ggml_fp16_to_fp32(value);
}

#if defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64) || defined(_M_AMD64) || defined(_M_X64)
namespace {
static inline void fwht_resolve_signs(
        const ggml_tensor * signs,
        const uint32_t * & out_xor_masks,
        const float *    & out_f32_signs,
        int64_t          & out_width) {
    out_xor_masks = nullptr;
    out_f32_signs = nullptr;
    out_width     = 0;
    if (!signs) {
        return;
    }
    out_width = signs->ne[0];
    if (signs->type == GGML_TYPE_I32) {
        out_xor_masks = (const uint32_t *) signs->data;
        return;
    }
    if (signs->type == GGML_TYPE_F32) {
        out_f32_signs = (const float *) signs->data;
    }
}

static inline void fwht_load_32_f32(
        const float * src,
        __m128 v[8]) {
    v[0] = _mm_loadu_ps(src + 0);
    v[1] = _mm_loadu_ps(src + 4);
    v[2] = _mm_loadu_ps(src + 8);
    v[3] = _mm_loadu_ps(src + 12);
    v[4] = _mm_loadu_ps(src + 16);
    v[5] = _mm_loadu_ps(src + 20);
    v[6] = _mm_loadu_ps(src + 24);
    v[7] = _mm_loadu_ps(src + 28);
}

static inline void fwht_load_32_f16(
        const ggml_fp16_t * src,
        __m128 v[8]) {
#if defined(__F16C__)
    v[0] = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(src + 0)));
    v[1] = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(src + 4)));
    v[2] = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(src + 8)));
    v[3] = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(src + 12)));
    v[4] = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(src + 16)));
    v[5] = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(src + 20)));
    v[6] = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(src + 24)));
    v[7] = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(src + 28)));
#else
    alignas(16) float buf[32];
    for (int i = 0; i < 32; ++i) {
        buf[i] = ggml_fp16_to_fp32(src[i]);
    }
    fwht_load_32_f32(buf, v);
#endif
}

static inline void fwht_apply_signs_32(
        __m128 v[8],
        const uint32_t * xor_masks,
        const float * f32_signs,
        int64_t off) {
    if (xor_masks) {
        const uint32_t * m = xor_masks + off;
        for (int k = 0; k < 8; ++k) {
            v[k] = _mm_xor_ps(v[k], _mm_castsi128_ps(_mm_loadu_si128((const __m128i *)(m + k * 4))));
        }
    } else if (f32_signs) {
        const float * s = f32_signs + off;
        for (int k = 0; k < 8; ++k) {
            v[k] = _mm_mul_ps(v[k], _mm_loadu_ps(s + k * 4));
        }
    }
}

static inline void fwht_h32_xmm(__m128 v[8], __m128 m13, __m128 m23) {
    // len = 1: [a, b, c, d] -> [a+b, a-b, c+d, c-d]
    for (int k = 0; k < 8; ++k) {
        const __m128 s = _mm_shuffle_ps(v[k], v[k], 0xB1);
        const __m128 t = _mm_xor_ps(v[k], m13);
        v[k] = _mm_add_ps(t, s);
    }
    // len = 2: [x0, x1, x2, x3] -> [x0+x2, x1+x3, x0-x2, x1-x3]
    for (int k = 0; k < 8; ++k) {
        const __m128 s = _mm_shuffle_ps(v[k], v[k], 0x4E);
        const __m128 t = _mm_xor_ps(v[k], m23);
        v[k] = _mm_add_ps(t, s);
    }
    // len = 4
    for (int k = 0; k < 8; k += 2) {
        const __m128 a = v[k], b = v[k + 1];
        v[k]     = _mm_add_ps(a, b);
        v[k + 1] = _mm_sub_ps(a, b);
    }
    // len = 8
    for (int k = 0; k < 8; k += 4) {
        const __m128 a0 = v[k + 0], b0 = v[k + 2];
        const __m128 a1 = v[k + 1], b1 = v[k + 3];
        v[k + 0] = _mm_add_ps(a0, b0);
        v[k + 2] = _mm_sub_ps(a0, b0);
        v[k + 1] = _mm_add_ps(a1, b1);
        v[k + 3] = _mm_sub_ps(a1, b1);
    }
    // len = 16
    for (int k = 0; k < 4; ++k) {
        const __m128 a = v[k], b = v[k + 4];
        v[k]     = _mm_add_ps(a, b);
        v[k + 4] = _mm_sub_ps(a, b);
    }
}

static inline float hmax_xmm(__m128 v) {
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    v = _mm_max_ss(v, _mm_shuffle_ps(v, v, 0x55));
    return _mm_cvtss_f32(v);
}

static inline void quantize_32_xmm(
        const float * x,
        __m128 vmax,
        float inv_scale_d,
        block_q8_0 * dst_blk) {
    const float amax = hmax_xmm(vmax);
    const float d    = (amax * inv_scale_d) / 127.0f;
    const float id   = (amax != 0.0f) ? (127.0f / amax) : 0.0f;

    dst_blk->d = GGML_CPU_FP32_TO_FP16(d);

    const __m128 vid = _mm_set1_ps(id);
    for (int g = 0; g < 8; g += 4) {
        const __m128i q0 = _mm_cvtps_epi32(_mm_mul_ps(_mm_load_ps(x + (g + 0) * 4), vid));
        const __m128i q1 = _mm_cvtps_epi32(_mm_mul_ps(_mm_load_ps(x + (g + 1) * 4), vid));
        const __m128i q2 = _mm_cvtps_epi32(_mm_mul_ps(_mm_load_ps(x + (g + 2) * 4), vid));
        const __m128i q3 = _mm_cvtps_epi32(_mm_mul_ps(_mm_load_ps(x + (g + 3) * 4), vid));
        const __m128i p01 = _mm_packs_epi32(q0, q1);
        const __m128i p23 = _mm_packs_epi32(q2, q3);
        const __m128i p0123 = _mm_packs_epi16(p01, p23);
        _mm_storeu_si128((__m128i *)(dst_blk->qs + g * 4), p0123);
    }
}

template <typename src_t, bool HasPerm>
static void fwht_512_xmm_block_impl(
        const src_t * src_row,
        const ggml_tensor * perm_src,
        int64_t r_block,
        int64_t row_blocks,
        const uint32_t * xor_masks,
        const float * f32_signs,
        int64_t sign_width,
        bool post_signs,
        float * dst_row,
        block_q8_0 * dst_q8) {
    alignas(64) float tmp[512];
    GGML_UNUSED(row_blocks);
    const __m128 m13 = _mm_castsi128_ps(_mm_set_epi32(0x80000000u, 0, 0x80000000u, 0));
    const __m128 m23 = _mm_castsi128_ps(_mm_set_epi32(0x80000000u, 0x80000000u, 0, 0));

    const int64_t b_in_row = (sign_width > 0 && sign_width >= 512)
        ? (r_block % (sign_width / 512))
        : 0;
    const int64_t sign_row_off = b_in_row * 512;

    const char * perm_base = nullptr;
    int64_t p_hd = 0, p_rep = 0, p_nk = 0, tok_idx = 0, b_in_tok = 0;
    size_t p_nb1 = 0, p_nb2 = 0, p_nb3 = 0;
    if constexpr (HasPerm) {
        perm_base = (const char *) perm_src->data;
        p_hd  = perm_src->ne[0];
        p_rep = perm_src->ne[1];
        p_nk  = perm_src->ne[2];
        p_nb1 = perm_src->nb[1];
        p_nb2 = perm_src->nb[2];
        p_nb3 = perm_src->nb[3];
        const int64_t blocks_per_tok = (p_hd * p_rep * p_nk) / 512;
        tok_idx   = r_block / blocks_per_tok;
        b_in_tok  = r_block % blocks_per_tok;
    }

    // Stage 1: H_32 on 16 blocks of 32 floats (8 XMMs + 2 mask + 2 scratch = 12 XMMs, zero spills)
    for (int64_t b = 0; b < 16; ++b) {
        __m128 v[8];
        if constexpr (HasPerm) {
            const int64_t elem_out  = b_in_tok * 512 + b * 32;
            const int64_t h_out     = (p_hd == 128) ? (elem_out >> 7) : (elem_out / p_hd);
            const int64_t d_in_head = (p_hd == 128) ? (elem_out & 127) : (elem_out % p_hd);
            const int64_t ir        = (p_rep == 2) ? (h_out & 1) : (h_out % p_rep);
            const int64_t ik        = (p_rep == 2) ? (h_out >> 1) : (h_out / p_rep);
            const src_t * p_ptr = (const src_t *)(perm_base + d_in_head * sizeof(src_t) + ir * p_nb1 + ik * p_nb2 + tok_idx * p_nb3);
            if constexpr (std::is_same_v<src_t, float>) {
                fwht_load_32_f32(p_ptr, v);
            } else {
                fwht_load_32_f16(p_ptr, v);
            }
        } else {
            if constexpr (std::is_same_v<src_t, float>) {
                fwht_load_32_f32(src_row + b * 32, v);
            } else {
                fwht_load_32_f16(src_row + b * 32, v);
            }
        }
        if (!post_signs && (xor_masks || f32_signs)) {
            fwht_apply_signs_32(v, xor_masks, f32_signs, sign_row_off + b * 32);
        }
        fwht_h32_xmm(v, m13, m23);
        for (int k = 0; k < 8; ++k) {
            _mm_store_ps(tmp + b * 32 + k * 4, v[k]);
        }
    }

    // Stage 2A: H_4 (len = 32, 64) on {0..3}, {4..7}, {8..11}, {12..15}
    for (int q = 0; q < 16; q += 4) {
        float * t0 = tmp + (q + 0) * 32;
        float * t1 = tmp + (q + 1) * 32;
        float * t2 = tmp + (q + 2) * 32;
        float * t3 = tmp + (q + 3) * 32;
        for (int g = 0; g < 8; ++g) {
            const __m128 a0 = _mm_load_ps(t0 + g * 4);
            const __m128 a1 = _mm_load_ps(t1 + g * 4);
            const __m128 a2 = _mm_load_ps(t2 + g * 4);
            const __m128 a3 = _mm_load_ps(t3 + g * 4);
            const __m128 u0 = _mm_add_ps(a0, a1);
            const __m128 u1 = _mm_sub_ps(a0, a1);
            const __m128 u2 = _mm_add_ps(a2, a3);
            const __m128 u3 = _mm_sub_ps(a2, a3);
            _mm_store_ps(t0 + g * 4, _mm_add_ps(u0, u2));
            _mm_store_ps(t1 + g * 4, _mm_add_ps(u1, u3));
            _mm_store_ps(t2 + g * 4, _mm_sub_ps(u0, u2));
            _mm_store_ps(t3 + g * 4, _mm_sub_ps(u1, u3));
        }
    }

    // Stage 2B: H_4 (len = 128, 256) on {b0, b0+4, b0+8, b0+12} -> Q8_0 or F32
    constexpr float kInvSqrt512 = 0.044194173824159216f;
    if (dst_q8) {
        const __m128 signbit = _mm_castsi128_ps(_mm_set1_epi32(0x80000000u));
        alignas(64) float qbuf[4][32];
        for (int b0 = 0; b0 < 4; ++b0) {
            const float * t0 = tmp + (b0 + 0) * 32;
            const float * t1 = tmp + (b0 + 4) * 32;
            const float * t2 = tmp + (b0 + 8) * 32;
            const float * t3 = tmp + (b0 + 12) * 32;
            __m128 max0 = _mm_setzero_ps();
            __m128 max1 = _mm_setzero_ps();
            __m128 max2 = _mm_setzero_ps();
            __m128 max3 = _mm_setzero_ps();
            for (int g = 0; g < 8; ++g) {
                const __m128 a0 = _mm_load_ps(t0 + g * 4);
                const __m128 a1 = _mm_load_ps(t1 + g * 4);
                const __m128 a2 = _mm_load_ps(t2 + g * 4);
                const __m128 a3 = _mm_load_ps(t3 + g * 4);
                const __m128 u0 = _mm_add_ps(a0, a1);
                const __m128 u1 = _mm_sub_ps(a0, a1);
                const __m128 u2 = _mm_add_ps(a2, a3);
                const __m128 u3 = _mm_sub_ps(a2, a3);
                const __m128 y0 = _mm_add_ps(u0, u2);
                const __m128 y1 = _mm_add_ps(u1, u3);
                const __m128 y2 = _mm_sub_ps(u0, u2);
                const __m128 y3 = _mm_sub_ps(u1, u3);
                max0 = _mm_max_ps(max0, _mm_andnot_ps(signbit, y0));
                max1 = _mm_max_ps(max1, _mm_andnot_ps(signbit, y1));
                max2 = _mm_max_ps(max2, _mm_andnot_ps(signbit, y2));
                max3 = _mm_max_ps(max3, _mm_andnot_ps(signbit, y3));
                _mm_store_ps(qbuf[0] + g * 4, y0);
                _mm_store_ps(qbuf[1] + g * 4, y1);
                _mm_store_ps(qbuf[2] + g * 4, y2);
                _mm_store_ps(qbuf[3] + g * 4, y3);
            }
            quantize_32_xmm(qbuf[0], max0, kInvSqrt512, dst_q8 + b0 + 0);
            quantize_32_xmm(qbuf[1], max1, kInvSqrt512, dst_q8 + b0 + 4);
            quantize_32_xmm(qbuf[2], max2, kInvSqrt512, dst_q8 + b0 + 8);
            quantize_32_xmm(qbuf[3], max3, kInvSqrt512, dst_q8 + b0 + 12);
        }
    } else {
        const __m128 vscale = _mm_set1_ps(kInvSqrt512);
        for (int b0 = 0; b0 < 4; ++b0) {
            const float * t0 = tmp + (b0 + 0) * 32;
            const float * t1 = tmp + (b0 + 4) * 32;
            const float * t2 = tmp + (b0 + 8) * 32;
            const float * t3 = tmp + (b0 + 12) * 32;
            float * d0 = dst_row + (b0 + 0) * 32;
            float * d1 = dst_row + (b0 + 4) * 32;
            float * d2 = dst_row + (b0 + 8) * 32;
            float * d3 = dst_row + (b0 + 12) * 32;
            for (int g = 0; g < 8; ++g) {
                const __m128 a0 = _mm_load_ps(t0 + g * 4);
                const __m128 a1 = _mm_load_ps(t1 + g * 4);
                const __m128 a2 = _mm_load_ps(t2 + g * 4);
                const __m128 a3 = _mm_load_ps(t3 + g * 4);
                const __m128 u0 = _mm_add_ps(a0, a1);
                const __m128 u1 = _mm_sub_ps(a0, a1);
                const __m128 u2 = _mm_add_ps(a2, a3);
                const __m128 u3 = _mm_sub_ps(a2, a3);
                __m128 y0 = _mm_mul_ps(_mm_add_ps(u0, u2), vscale);
                __m128 y1 = _mm_mul_ps(_mm_add_ps(u1, u3), vscale);
                __m128 y2 = _mm_mul_ps(_mm_sub_ps(u0, u2), vscale);
                __m128 y3 = _mm_mul_ps(_mm_sub_ps(u1, u3), vscale);
                if (post_signs) {
                    if (xor_masks) {
                        y0 = _mm_xor_ps(y0, _mm_castsi128_ps(_mm_loadu_si128((const __m128i *)(xor_masks + sign_row_off + (b0 + 0) * 32 + g * 4))));
                        y1 = _mm_xor_ps(y1, _mm_castsi128_ps(_mm_loadu_si128((const __m128i *)(xor_masks + sign_row_off + (b0 + 4) * 32 + g * 4))));
                        y2 = _mm_xor_ps(y2, _mm_castsi128_ps(_mm_loadu_si128((const __m128i *)(xor_masks + sign_row_off + (b0 + 8) * 32 + g * 4))));
                        y3 = _mm_xor_ps(y3, _mm_castsi128_ps(_mm_loadu_si128((const __m128i *)(xor_masks + sign_row_off + (b0 + 12) * 32 + g * 4))));
                    } else if (f32_signs) {
                        y0 = _mm_mul_ps(y0, _mm_loadu_ps(f32_signs + sign_row_off + (b0 + 0) * 32 + g * 4));
                        y1 = _mm_mul_ps(y1, _mm_loadu_ps(f32_signs + sign_row_off + (b0 + 4) * 32 + g * 4));
                        y2 = _mm_mul_ps(y2, _mm_loadu_ps(f32_signs + sign_row_off + (b0 + 8) * 32 + g * 4));
                        y3 = _mm_mul_ps(y3, _mm_loadu_ps(f32_signs + sign_row_off + (b0 + 12) * 32 + g * 4));
                    }
                }
                _mm_storeu_ps(d0 + g * 4, y0);
                _mm_storeu_ps(d1 + g * 4, y1);
                _mm_storeu_ps(d2 + g * 4, y2);
                _mm_storeu_ps(d3 + g * 4, y3);
            }
        }
    }
}

template <typename src_t>
static inline void fwht_512_xmm_block(
        const src_t * src_row,
        const ggml_tensor * perm_src,
        int64_t r_block,
        int64_t row_blocks,
        const uint32_t * xor_masks,
        const float * f32_signs,
        int64_t sign_width,
        bool post_signs,
        float * dst_row,
        block_q8_0 * dst_q8) {
    if (perm_src) {
        fwht_512_xmm_block_impl<src_t, true>(
                src_row, perm_src, r_block, row_blocks,
                xor_masks, f32_signs, sign_width, post_signs,
                dst_row, dst_q8);
    } else {
        fwht_512_xmm_block_impl<src_t, false>(
                src_row, nullptr, r_block, row_blocks,
                xor_masks, f32_signs, sign_width, post_signs,
                dst_row, dst_q8);
    }
}
} // namespace
#endif // __SSE2__

template<typename src_t>
static void ggml_compute_forward_fwht_impl(
        const ggml_compute_params * params,
        ggml_tensor * dst_fwht,
        ggml_tensor * dst_out,
        const ggml_tensor * src1_override,
        const ggml_tensor * perm_src,
        const ggml_tensor * signs,
        bool post_signs,
        void * dst_q8_0,
        bool to_q8_0,
        bool ith0_only) {
    const ggml_tensor * src1 = src1_override ? src1_override : dst_fwht->src[1];
    char * dst_base = (char *) (dst_out ? dst_out->data : dst_fwht->data);

    GGML_ASSERT(src1->type == (std::is_same_v<src_t, float> ? GGML_TYPE_F32 : GGML_TYPE_F16));
    GGML_ASSERT(dst_fwht->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    if (ith0_only && ith != 0) {
        return;
    }

    const int64_t n = dst_fwht->src[1]->ne[0];
    GGML_ASSERT((n & (n - 1)) == 0); // must be power of 2

    const int64_t ne10 = n;
    const int64_t ne11 = dst_fwht->src[1]->ne[1];
    const int64_t ne12 = dst_fwht->src[1]->ne[2];
    const int64_t ne13 = dst_fwht->src[1]->ne[3];
    const size_t  nb11 = perm_src ? (size_t) ne10 * sizeof(src_t) : dst_fwht->src[1]->nb[1];
    const size_t  nb12 = perm_src ? (size_t) ne10 * ne11 * sizeof(src_t) : dst_fwht->src[1]->nb[2];
    const size_t  nb13 = perm_src ? (size_t) ne10 * ne11 * ne12 * sizeof(src_t) : dst_fwht->src[1]->nb[3];
    const size_t  nb1  = dst_fwht->nb[1];
    const size_t  nb2  = dst_fwht->nb[2];
    const size_t  nb3  = dst_fwht->nb[3];

    const int64_t nr = ne11 * ne12 * ne13;
    const int64_t start_row = ith0_only ? 0 : (ith * ((nr + nth - 1) / nth));
    const int64_t end_row   = ith0_only ? nr : MIN(start_row + ((nr + nth - 1) / nth), nr);

    if (start_row >= end_row) {
        return;
    }

#if defined(__SSE2__) || defined(_M_AMD64) || defined(_M_X64) || defined(_M_AMD64) || defined(_M_X64)
    if (!params->use_ref && n == 512) {
        const uint32_t * xor_masks = nullptr;
        const float    * f32_signs = nullptr;
        int64_t          sign_width = 0;
        fwht_resolve_signs(signs, xor_masks, f32_signs, sign_width);

        block_q8_0 * q8_base = to_q8_0 ? (block_q8_0 *) dst_q8_0 : nullptr;
        const bool fast_contig = !perm_src && ne12 == 1 && ne13 == 1 &&
                                 nb11 == (size_t) 512 * sizeof(src_t) &&
                                 (to_q8_0 || nb1 == (size_t) 512 * sizeof(float));
        if (fast_contig) {
            const src_t * src_base_ptr = (const src_t *) src1->data;
            float       * dst_f_ptr    = to_q8_0 ? nullptr : (float *) dst_base;
            for (int64_t r = start_row; r < end_row; ++r) {
                fwht_512_xmm_block_impl<src_t, false>(
                        src_base_ptr + r * 512, nullptr, r, nr,
                        xor_masks, f32_signs, sign_width, post_signs,
                        dst_f_ptr ? (dst_f_ptr + r * 512) : nullptr,
                        q8_base ? (q8_base + r * (512 / QK8_0)) : nullptr);
            }
        } else {
            for (int64_t r = start_row; r < end_row; ++r) {
                const int64_t i13 = r / (ne11 * ne12);
                const int64_t i12 = (r - i13 * ne11 * ne12) / ne11;
                const int64_t i11 = r - i13 * ne11 * ne12 - i12 * ne11;

                const src_t * src_row = perm_src ? nullptr : (const src_t *) ((const char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13);
                float * dst_row = to_q8_0 ? nullptr : (float *) (dst_base + i11 * nb1 + i12 * nb2 + i13 * nb3);
                block_q8_0 * dst_q8_blk = q8_base ? (q8_base + r * (512 / QK8_0)) : nullptr;

                fwht_512_xmm_block<src_t>(
                        src_row, perm_src, r, nr,
                        xor_masks, f32_signs, sign_width, post_signs,
                        dst_row, dst_q8_blk);
            }
        }
        return;
    }

    if (!params->use_ref && n >= 4 && !to_q8_0 && !perm_src) {
        const uint32_t * xor_masks = nullptr;
        const float    * f32_signs = nullptr;
        int64_t          sign_width = 0;
        fwht_resolve_signs(signs, xor_masks, f32_signs, sign_width);

        const float scale = 1.0f / sqrtf((float) n);
        const __m128 vscale = _mm_set1_ps(scale);
        const __m128 m13 = _mm_castsi128_ps(_mm_set_epi32(0x80000000u, 0, 0x80000000u, 0));
        const __m128 m23 = _mm_castsi128_ps(_mm_set_epi32(0x80000000u, 0x80000000u, 0, 0));
        const int64_t blocks_per_sign_row = (sign_width >= n) ? (sign_width / n) : 0;

        for (int64_t r = start_row; r < end_row; ++r) {
            const int64_t i13 = r / (ne11 * ne12);
            const int64_t i12 = (r - i13 * ne11 * ne12) / ne11;
            const int64_t i11 = r - i13 * ne11 * ne12 - i12 * ne11;
            const int64_t sign_off = blocks_per_sign_row > 0 ? (r % blocks_per_sign_row) * n : 0;

            const src_t * src_row = (const src_t *) ((const char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13);
            float * dst_row = (float *) (dst_base + i11 * nb1 + i12 * nb2 + i13 * nb3);

            // Fused load + scale + optional pre-signs + len=1,2 in-XMM butterflies
            for (int64_t j = 0; j < n; j += 4) {
                __m128 v;
                if constexpr (std::is_same_v<src_t, float>) {
                    v = _mm_loadu_ps(src_row + j);
                } else {
                    alignas(16) float fb[4] = {
                        ggml_fp16_to_fp32(src_row[j + 0]), ggml_fp16_to_fp32(src_row[j + 1]),
                        ggml_fp16_to_fp32(src_row[j + 2]), ggml_fp16_to_fp32(src_row[j + 3])
                    };
                    v = _mm_load_ps(fb);
                }
                if (!post_signs) {
                    if (xor_masks) {
                        v = _mm_xor_ps(v, _mm_castsi128_ps(_mm_loadu_si128((const __m128i *)(xor_masks + sign_off + j))));
                    } else if (f32_signs) {
                        v = _mm_mul_ps(v, _mm_loadu_ps(f32_signs + sign_off + j));
                    }
                }
                v = _mm_mul_ps(v, vscale);
                {
                    const __m128 s = _mm_shuffle_ps(v, v, 0xB1);
                    const __m128 t = _mm_xor_ps(v, m13);
                    v = _mm_add_ps(t, s);
                }
                {
                    const __m128 s = _mm_shuffle_ps(v, v, 0x4E);
                    const __m128 t = _mm_xor_ps(v, m23);
                    v = _mm_add_ps(t, s);
                }
                _mm_storeu_ps(dst_row + j, v);
            }

            for (int64_t len = 4; len < n; len <<= 1) {
                for (int64_t i = 0; i < n; i += 2 * len) {
                    for (int64_t j = 0; j < len; j += 4) {
                        const __m128 u = _mm_loadu_ps(dst_row + i + j);
                        const __m128 v = _mm_loadu_ps(dst_row + i + len + j);
                        _mm_storeu_ps(dst_row + i + j,       _mm_add_ps(u, v));
                        _mm_storeu_ps(dst_row + i + len + j, _mm_sub_ps(u, v));
                    }
                }
            }

            if (post_signs && (xor_masks || f32_signs)) {
                for (int64_t j = 0; j < n; j += 4) {
                    __m128 v = _mm_loadu_ps(dst_row + j);
                    if (xor_masks) {
                        v = _mm_xor_ps(v, _mm_castsi128_ps(_mm_loadu_si128((const __m128i *)(xor_masks + sign_off + j))));
                    } else {
                        v = _mm_mul_ps(v, _mm_loadu_ps(f32_signs + sign_off + j));
                    }
                    _mm_storeu_ps(dst_row + j, v);
                }
            }
        }
        return;
    }
#endif

    // Generic / reference fallback
    GGML_ASSERT(!to_q8_0 && !perm_src && !signs);
    const float scale = 1.0f / sqrtf((float) n);
    for (int64_t r = start_row; r < end_row; r++) {
        const int64_t i13 = r / (ne11 * ne12);
        const int64_t i12 = (r - i13 * ne11 * ne12) / ne11;
        const int64_t i11 = r - i13 * ne11 * ne12 - i12 * ne11;

        const src_t * src_row = (const src_t *) ((const char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13);
        float * dst_row = (float *) (dst_base + i11 * nb1 + i12 * nb2 + i13 * nb3);

        for (int64_t j = 0; j < n; j++) {
            dst_row[j] = ggml_fwht_load(src_row[j]) * scale;
        }

        for (int64_t len = 1; len < n; len <<= 1) {
            for (int64_t i = 0; i < n; i += 2 * len) {
                for (int64_t j = 0; j < len; j++) {
                    float u = dst_row[i + j];
                    float v = dst_row[i + len + j];
                    dst_row[i + j] = u + v;
                    dst_row[i + len + j] = u - v;
                }
            }
        }
    }
}

void ggml_compute_forward_fwht(const ggml_compute_params * params, ggml_tensor * dst) {
    ggml_compute_forward_fwht_fused(params, dst, dst, dst->src[1], nullptr, nullptr, false, nullptr, false, false);
}

void ggml_compute_forward_fwht_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_fwht,
        ggml_tensor * dst_out,
        const ggml_tensor * src_in,
        const ggml_tensor * perm_src,
        const ggml_tensor * signs,
        bool post_signs,
        void * dst_q8_0,
        bool to_q8_0,
        bool ith0_only) {
    const ggml_tensor * src1 = src_in ? src_in : dst_fwht->src[1];

    switch (src1->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fwht_impl<float>(params, dst_fwht, dst_out, src1, perm_src, signs, post_signs, dst_q8_0, to_q8_0, ith0_only);
            }
            break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_fwht_impl<ggml_fp16_t>(params, dst_fwht, dst_out, src1, perm_src, signs, post_signs, dst_q8_0, to_q8_0, ith0_only);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - fwht supports F32 and F16 input");
            }
    }
}

// ggml_compute_forward_lightning_indexer

void ggml_compute_forward_lightning_indexer(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(   q->type == GGML_TYPE_F32);
    GGML_ASSERT(   w->type == GGML_TYPE_F32);
    GGML_ASSERT(   m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    GGML_ASSERT( nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nbq0 == ggml_type_size(  q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(  k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(  w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(  m->type));

    const int n_embd    = q->ne[0];
    const int n_head    = q->ne[1];
    const int n_tokens  = q->ne[2];
    const int n_stream  = q->ne[3];
    const int n_kv      = k->ne[2];

    ggml_to_float_t const k_to_float = ggml_get_type_traits(k->type)->to_float;
    GGML_ASSERT((k->type == GGML_TYPE_F32 || k_to_float) && "lightning indexer: unsupported K-type");

    const int nr  = n_kv;
    const int ith = params->ith;
    const int nth = params->nth;

    // (temporary) buffer for K converted to float
    float * k_row_f32 = (float *) params->wdata + ith*(1*n_embd + CACHE_LINE_SIZE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int s = 0; s < n_stream; ++s) {
        for (int t = 0; t < n_tokens; ++t) {
            const float       *   w_row =       (float *) ((char *)   w->data + t*nbw1 +        s*nbw3);
            const ggml_fp16_t *   m_row = (ggml_fp16_t *) ((char *)   m->data + t*nbm1 + (s%nem3)*nbm3);
            float             * dst_row =       (float *) ((char *) dst->data + t*nb1  +        s*nb3 );
            for (int ik = ir0; ik < ir1; ++ik) {
                char * k_row = (char *) k->data + ik*nbk2 + s*nbk3;
                if (k_to_float) {
                    k_to_float(k_row, k_row_f32, n_embd);
                } else {
                    k_row_f32 = (float *) k_row;
                }
                float score = 0.0f;
                for (int h = 0; h < n_head; ++h) {
                    // dot product of q and k for head h
                    float qk = 0.0f;
                    const float * q_row = (float *) ((char *) q->data + h*nbq1 + t*nbq2 + s*nbq3);
                    ggml_vec_dot_f32(n_embd, &qk, 0, q_row, 0, k_row_f32, 0, 1);
                    // ReLU and weights (prescaled)
                    score += MAX(qk, 0.0f) * w_row[h];
                }
                // apply mask
                dst_row[ik] = score + GGML_CPU_FP16_TO_FP32(m_row[ik]);
            }
        }
    }
}
