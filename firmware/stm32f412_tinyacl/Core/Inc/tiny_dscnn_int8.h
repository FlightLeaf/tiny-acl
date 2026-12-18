/*
 * TinyACL v3.0 — Phase P3 Stage 2: Zero-Dependency Pure C99 INT8 Tiny-DSCNN Backbone
 *
 * Architecture: TinyConvBackbone (width_mult=1.0, D=192, 13 Conv+BN-folded layers)
 *   - Input : 32x32x3 HWC symmetric INT8 (3,072 B raw RGB image or 3-ch Log-Mel/Delta/Delta2)
 *   - Weights: 78,840 B INT8 + 11,264 B FP32 per-channel scale/bias = 90,104 B (87.99 KB) Flash
 *   - Activation Arena: EXACTLY 30,720 B (30.00 KB) tight ping-pong buffer!
 *     Overlays `tinyacl_workspace_t.L_packed` (74.62 KB at D=192) -> 0 B extra MCU SRAM!
 *   - Output: 192-d L2-normalized FP32 feature vector ready for TinyACL v3.0 update/predict.
 */
#ifndef TINY_DSCNN_INT8_H
#define TINY_DSCNN_INT8_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TINY_DSCNN_IN_H          (32u)
#define TINY_DSCNN_IN_W          (32u)
#define TINY_DSCNN_IN_C          (3u)
#define TINY_DSCNN_IN_BYTES      (32u * 32u * 3u)   /* 3,072 B (3.00 KB) */
#define TINY_DSCNN_FEAT_DIM      (192u)
#define TINY_DSCNN_ARENA_BYTES   (30720u)           /* 30.00 KB exact peak ping-pong arena */

/* Execute full 13-layer INT8 Tiny-DSCNN forward pass + GlobalAvgPool + L2-Norm.
 *
 * Parameters:
 *   input_hwc_i8 : [32 * 32 * 3] symmetric INT8 input tensor in HWC layout
 *   arena_30kb   : caller-provided >= 30,720 B transient scratch buffer
 *                  (in TinyACL v3.0, pass `(uint8_t *)ws->L_packed` -> 0 B extra SRAM!)
 *   feat_out_192 : output 192-d L2-normalized FP32 feature vector
 */
void tiny_dscnn_forward_i8(
    const int8_t *input_hwc_i8,
    uint8_t *arena_30kb,
    float *feat_out_192
);

#ifdef __cplusplus
}
#endif

#endif /* TINY_DSCNN_INT8_H */
