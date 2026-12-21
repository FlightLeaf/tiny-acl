/*
 * TinyACL v3.0 — Auto-Dispatcher for Committed Multi-Config Golden Headers
 * Dispatches strictly based on compile-time (TINYACL_MAX_D, TINYACL_COV_BITS, TINYACL_PROTO_BITS)
 * and relies on tinyacl_stm32_bench.c #error guards to prevent any mismatch.
 */
#ifndef TINYACL_V3_GOLDEN_DISPATCH_H
#define TINYACL_V3_GOLDEN_DISPATCH_H

#include "tinyacl_v3.h"

#if (TINYACL_MAX_D == 179) && (TINYACL_COV_BITS == 15) && (TINYACL_PROTO_BITS == 7)
#include "tinyacl_v3_golden_d179_q7.h"
#elif (TINYACL_MAX_D == 192) && (TINYACL_COV_BITS == 15) && (TINYACL_PROTO_BITS == 7)
#include "tinyacl_v3_golden_d192_q7.h"
#elif (TINYACL_MAX_D == 192) && (TINYACL_COV_BITS == 15) && (TINYACL_PROTO_BITS == 15)
#include "tinyacl_v3_golden_d192_q15.h"
#elif (TINYACL_MAX_D == 192) && (TINYACL_COV_BITS == 7) && (TINYACL_PROTO_BITS == 7)
#include "tinyacl_v3_golden_d192_q7q7.h"
#else
#error "Unsupported (TINYACL_MAX_D, TINYACL_COV_BITS, TINYACL_PROTO_BITS) configuration! Expected (179,15,7), (192,15,7), (192,15,15), or (192,7,7)."
#endif

#endif /* TINYACL_V3_GOLDEN_DISPATCH_H */
