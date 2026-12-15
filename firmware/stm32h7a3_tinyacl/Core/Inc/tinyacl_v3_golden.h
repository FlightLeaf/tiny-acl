/*
 * TinyACL v3.0 — Auto-Dispatcher for Committed Multi-Config Golden Headers
 * Dispatches strictly based on compile-time (TINYACL_MAX_D, TINYACL_PROTO_BITS)
 * and relies on tinyacl_stm32_bench.c #error guards to prevent any mismatch.
 */
#ifndef TINYACL_V3_GOLDEN_DISPATCH_H
#define TINYACL_V3_GOLDEN_DISPATCH_H

#include "tinyacl_v3.h"

#if (TINYACL_MAX_D == 179) && (TINYACL_PROTO_BITS == 7)
#include "tinyacl_v3_golden_d179_q7.h"
#elif (TINYACL_MAX_D == 192) && (TINYACL_PROTO_BITS == 7)
#include "tinyacl_v3_golden_d192_q7.h"
#elif (TINYACL_MAX_D == 192) && (TINYACL_PROTO_BITS == 15)
#include "tinyacl_v3_golden_d192_q15.h"
#else
#error "Unsupported (TINYACL_MAX_D, TINYACL_PROTO_BITS) configuration! Expected (179,7), (192,7), or (192,15)."
#endif

#endif /* TINYACL_V3_GOLDEN_DISPATCH_H */
