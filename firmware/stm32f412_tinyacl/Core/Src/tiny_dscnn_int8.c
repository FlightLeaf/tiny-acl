/*
 * TinyACL v3.0 — Phase P3 Stage 2: Zero-Dependency Pure C99 INT8 Tiny-DSCNN Backbone
 * Strictly ISO C99, ZERO malloc, 30,720 B (30.00 KB) exact peak activation arena.
 */
#include "tiny_dscnn_int8.h"
#include "tiny_dscnn_weights.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline uint8_t relu_quant_u8(float y) {
    if (y <= 0.0f) {
        return 0u;
    }
    if (y >= 254.5f) {
        return 255u;
    }
    return (uint8_t)((int)(y + 0.5f));
}

/* Layer 0: Stem Conv 3x3, stride=1, pad=1, input int8_t [32,32,3] -> uint8_t [32,32,24] */
static void conv3x3_stem_i8_to_u8(
    const int8_t *in_hwc,
    uint8_t *out_hwc,
    const int8_t *w_o33i,
    const float *m_c,
    const float *b_c
) {
    const int H = 32, W = 32, CI = 3, CO = 24;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            uint8_t *dst = &out_hwc[(y * W + x) * CO];
            for (int o = 0; o < CO; ++o) {
                const int8_t *wo = &w_o33i[o * 27];
                int32_t acc = 0;
                for (int ky = -1; ky <= 1; ++ky) {
                    int iy = y + ky;
                    if (iy < 0 || iy >= H) continue;
                    const int8_t *w_row = &wo[(ky + 1) * 9];
                    for (int kx = -1; kx <= 1; ++kx) {
                        int ix = x + kx;
                        if (ix < 0 || ix >= W) continue;
                        const int8_t *src = &in_hwc[(iy * W + ix) * CI];
                        const int8_t *wk  = &w_row[(kx + 1) * 3];
                        acc += (int32_t)src[0] * (int32_t)wk[0]
                             + (int32_t)src[1] * (int32_t)wk[1]
                             + (int32_t)src[2] * (int32_t)wk[2];
                    }
                }
                dst[o] = relu_quant_u8((float)acc * m_c[o] + b_c[o]);
            }
        }
    }
}

/* Depthwise Conv 3x3, pad=1, stride in {1,2}, uint8_t HWC -> uint8_t HWC */
static void dw3x3_u8(
    const uint8_t *in_hwc,
    uint8_t *out_hwc,
    int in_h,
    int in_w,
    int ch,
    int stride,
    const int8_t *w_c33,
    const float *m_c,
    const float *b_c
) {
    const int out_h = in_h / stride;
    const int out_w = in_w / stride;
    for (int oy = 0; oy < out_h; ++oy) {
        const int iy0 = oy * stride;
        for (int ox = 0; ox < out_w; ++ox) {
            const int ix0 = ox * stride;
            uint8_t *dst = &out_hwc[(oy * out_w + ox) * ch];

            /* Fast interior path (zero boundary checks) */
            if (iy0 >= 1 && iy0 < (in_h - 1) && ix0 >= 1 && ix0 < (in_w - 1)) {
                const uint8_t *p00 = &in_hwc[((iy0 - 1) * in_w + (ix0 - 1)) * ch];
                const uint8_t *p01 = p00 + ch;
                const uint8_t *p02 = p01 + ch;
                const uint8_t *p10 = &in_hwc[(iy0 * in_w + (ix0 - 1)) * ch];
                const uint8_t *p11 = p10 + ch;
                const uint8_t *p12 = p11 + ch;
                const uint8_t *p20 = &in_hwc[((iy0 + 1) * in_w + (ix0 - 1)) * ch];
                const uint8_t *p21 = p20 + ch;
                const uint8_t *p22 = p21 + ch;

                for (int c = 0; c < ch; ++c) {
                    const int8_t *wc = &w_c33[c * 9];
                    int32_t acc = (int32_t)p00[c] * (int32_t)wc[0]
                                + (int32_t)p01[c] * (int32_t)wc[1]
                                + (int32_t)p02[c] * (int32_t)wc[2]
                                + (int32_t)p10[c] * (int32_t)wc[3]
                                + (int32_t)p11[c] * (int32_t)wc[4]
                                + (int32_t)p12[c] * (int32_t)wc[5]
                                + (int32_t)p20[c] * (int32_t)wc[6]
                                + (int32_t)p21[c] * (int32_t)wc[7]
                                + (int32_t)p22[c] * (int32_t)wc[8];
                    dst[c] = relu_quant_u8((float)acc * m_c[c] + b_c[c]);
                }
            } else {
                for (int c = 0; c < ch; ++c) {
                    const int8_t *wc = &w_c33[c * 9];
                    int32_t acc = 0;
                    for (int ky = -1; ky <= 1; ++ky) {
                        int iy = iy0 + ky;
                        if (iy < 0 || iy >= in_h) continue;
                        const int8_t *wr = &wc[(ky + 1) * 3];
                        for (int kx = -1; kx <= 1; ++kx) {
                            int ix = ix0 + kx;
                            if (ix < 0 || ix >= in_w) continue;
                            acc += (int32_t)in_hwc[(iy * in_w + ix) * ch + c] * (int32_t)wr[kx + 1];
                        }
                    }
                    dst[c] = relu_quant_u8((float)acc * m_c[c] + b_c[c]);
                }
            }
        }
    }
}

/* Pointwise Conv 1x1, uint8_t HWC -> uint8_t HWC (4x unrolled contiguous MAC) */
static void pw1x1_u8(
    const uint8_t *in_hwc,
    uint8_t *out_hwc,
    int hw,
    int ci,
    int co,
    const int8_t *w_oi,
    const float *m_c,
    const float *b_c
) {
    for (int p = 0; p < hw; ++p) {
        const uint8_t *src = &in_hwc[p * ci];
        uint8_t *dst = &out_hwc[p * co];
        for (int o = 0; o < co; ++o) {
            const int8_t *wo = &w_oi[o * ci];
            int32_t acc = 0;
            int i = 0;
            for (; i <= ci - 4; i += 4) {
                acc += (int32_t)src[i]     * (int32_t)wo[i]
                     + (int32_t)src[i + 1] * (int32_t)wo[i + 1]
                     + (int32_t)src[i + 2] * (int32_t)wo[i + 2]
                     + (int32_t)src[i + 3] * (int32_t)wo[i + 3];
            }
            for (; i < ci; ++i) {
                acc += (int32_t)src[i] * (int32_t)wo[i];
            }
            dst[o] = relu_quant_u8((float)acc * m_c[o] + b_c[o]);
        }
    }
}

/* Final Pointwise Conv 1x1 (4x4x160 -> 4x4x192) fused with ReLU + GlobalAvgPool + L2-Norm */
static void pw1x1_final_gap_l2(
    const uint8_t *in_hwc,
    float *feat_out,
    const int8_t *w_oi,
    const float *m_c,
    const float *b_c
) {
    const int hw = 16; /* 4 x 4 */
    const int ci = 160;
    const int co = 192;
    float norm_sq = 0.0f;

    for (int o = 0; o < co; ++o) {
        const int8_t *wo = &w_oi[o * ci];
        const float mo = m_c[o];
        const float bo = b_c[o];
        float sum_o = 0.0f;
        for (int p = 0; p < hw; ++p) {
            const uint8_t *src = &in_hwc[p * ci];
            int32_t acc = 0;
            for (int i = 0; i < ci; i += 4) {
                acc += (int32_t)src[i]     * (int32_t)wo[i]
                     + (int32_t)src[i + 1] * (int32_t)wo[i + 1]
                     + (int32_t)src[i + 2] * (int32_t)wo[i + 2]
                     + (int32_t)src[i + 3] * (int32_t)wo[i + 3];
            }
            float y = (float)acc * mo + bo;
            if (y > 0.0f) {
                sum_o += y;
            }
        }
        float avg_o = sum_o * (1.0f / 16.0f);
        feat_out[o] = avg_o;
        norm_sq += avg_o * avg_o;
    }

    float inv_norm = 1.0f / sqrtf(norm_sq > 1.0e-24f ? norm_sq : 1.0e-24f);
    for (int o = 0; o < co; ++o) {
        feat_out[o] *= inv_norm;
    }
}

void tiny_dscnn_forward_i8(
    const int8_t *input_hwc_i8,
    uint8_t *arena_30kb,
    float *feat_out_192
) {
    /* Exact disjoint ping-pong layout inside TINY_DSCNN_ARENA_BYTES = 30,720 B (30.00 KB):
     *   Low buffer  starts at offset 0.
     *   High buffer ends at offset 30,720 (starts at 30,720 - bytes).
     *   Every adjacent pair satisfies low_bytes + high_bytes <= 30,720 B! */

    /* Stem: [32,32,3] -> low[0..24575] (24,576 B) */
    conv3x3_stem_i8_to_u8(input_hwc_i8, &arena_30kb[0],
                          tiny_dscnn_stem_w, tiny_dscnn_stem_m, tiny_dscnn_stem_b);

    /* Block 0: DW s=2 [24,576 -> 6,144 @ 24576], PW [6,144 -> 12,288 @ 0] */
    dw3x3_u8(&arena_30kb[0],     &arena_30kb[24576], 32, 32,  24, 2,
             tiny_dscnn_b0_dw_w, tiny_dscnn_b0_dw_m, tiny_dscnn_b0_dw_b);
    pw1x1_u8(&arena_30kb[24576], &arena_30kb[0],     256, 24,  48,
             tiny_dscnn_b0_pw_w, tiny_dscnn_b0_pw_m, tiny_dscnn_b0_pw_b);

    /* Block 1: DW s=1 [12,288 -> 12,288 @ 18432], PW [12,288 -> 16,384 @ 0] */
    dw3x3_u8(&arena_30kb[0],     &arena_30kb[18432], 16, 16,  48, 1,
             tiny_dscnn_b1_dw_w, tiny_dscnn_b1_dw_m, tiny_dscnn_b1_dw_b);
    pw1x1_u8(&arena_30kb[18432], &arena_30kb[0],     256, 48,  64,
             tiny_dscnn_b1_pw_w, tiny_dscnn_b1_pw_m, tiny_dscnn_b1_pw_b);

    /* Block 2: DW s=2 [16,384 -> 4,096 @ 26624], PW [4,096 -> 6,144 @ 0] */
    dw3x3_u8(&arena_30kb[0],     &arena_30kb[26624], 16, 16,  64, 2,
             tiny_dscnn_b2_dw_w, tiny_dscnn_b2_dw_m, tiny_dscnn_b2_dw_b);
    pw1x1_u8(&arena_30kb[26624], &arena_30kb[0],      64, 64,  96,
             tiny_dscnn_b2_pw_w, tiny_dscnn_b2_pw_m, tiny_dscnn_b2_pw_b);

    /* Block 3: DW s=1 [6,144 -> 6,144 @ 24576], PW [6,144 -> 8,192 @ 0] */
    dw3x3_u8(&arena_30kb[0],     &arena_30kb[24576],  8,  8,  96, 1,
             tiny_dscnn_b3_dw_w, tiny_dscnn_b3_dw_m, tiny_dscnn_b3_dw_b);
    pw1x1_u8(&arena_30kb[24576], &arena_30kb[0],      64, 96, 128,
             tiny_dscnn_b3_pw_w, tiny_dscnn_b3_pw_m, tiny_dscnn_b3_pw_b);

    /* Block 4: DW s=2 [8,192 -> 2,048 @ 28672], PW [2,048 -> 2,560 @ 0] */
    dw3x3_u8(&arena_30kb[0],     &arena_30kb[28672],  8,  8, 128, 2,
             tiny_dscnn_b4_dw_w, tiny_dscnn_b4_dw_m, tiny_dscnn_b4_dw_b);
    pw1x1_u8(&arena_30kb[28672], &arena_30kb[0],      16, 128, 160,
             tiny_dscnn_b4_pw_w, tiny_dscnn_b4_pw_m, tiny_dscnn_b4_pw_b);

    /* Block 5: DW s=1 [2,560 -> 2,560 @ 28160], Final PW + GAP + L2-Norm -> feat_out[192] */
    dw3x3_u8(&arena_30kb[0],     &arena_30kb[28160],  4,  4, 160, 1,
             tiny_dscnn_b5_dw_w, tiny_dscnn_b5_dw_m, tiny_dscnn_b5_dw_b);
    pw1x1_final_gap_l2(&arena_30kb[28160], feat_out_192,
                       tiny_dscnn_b5_pw_w, tiny_dscnn_b5_pw_m, tiny_dscnn_b5_pw_b);
}
