CC ?= gcc
CFLAGS := -std=c99 -O3 -Wall -Wextra -Werror -pedantic
LDFLAGS := -lm

SRCS_G4 := tinyacl_v3.c tinyacl_flash_sim.c test_host_bitexact.c
SRCS_STRESS := tinyacl_v3.c tinyacl_flash_sim.c test_q7_cum_stress.c
SRCS_BENCH := tinyacl_v3.c tinyacl_flash_sim.c tinyacl_stm32_bench.c host_bench_runner.c
COMMON_HDRS := tinyacl_v3.h tinyacl_flash_sim.h

.PHONY: all run test_all test_d179 test_d192 test_d192_q15 test_d192_q7q7 test_q7_cum_stress test_q7_single_fail test_bench_nowram test_e8_val clean

all: test_all

test_d179: $(SRCS_G4) $(COMMON_HDRS) tinyacl_v3_golden_d179_q7.h
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=179 -DTINYACL_MAX_K=100 -DTINYACL_COV_BITS=15 -DTINYACL_PROTO_BITS=7 -DTINYACL_USE_CUM_WIGNER=1 \
		-DTINYACL_GOLDEN_HEADER=\"tinyacl_v3_golden_d179_q7.h\" \
		$(SRCS_G4) -o test_host_bitexact_d179 $(LDFLAGS)
	./test_host_bitexact_d179

test_d192: $(SRCS_G4) $(COMMON_HDRS) tinyacl_v3_golden_d192_q7.h
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=192 -DTINYACL_MAX_K=100 -DTINYACL_COV_BITS=15 -DTINYACL_PROTO_BITS=7 -DTINYACL_USE_CUM_WIGNER=1 \
		-DTINYACL_GOLDEN_HEADER=\"tinyacl_v3_golden_d192_q7.h\" \
		$(SRCS_G4) -o test_host_bitexact_d192 $(LDFLAGS)
	./test_host_bitexact_d192

test_d192_q15: $(SRCS_G4) $(COMMON_HDRS) tinyacl_v3_golden_d192_q15.h
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=192 -DTINYACL_MAX_K=100 -DTINYACL_COV_BITS=15 -DTINYACL_PROTO_BITS=15 -DTINYACL_USE_CUM_WIGNER=1 \
		-DTINYACL_GOLDEN_HEADER=\"tinyacl_v3_golden_d192_q15.h\" \
		$(SRCS_G4) -o test_host_bitexact_d192_q15 $(LDFLAGS)
	./test_host_bitexact_d192_q15

test_d192_q7q7: $(SRCS_G4) $(COMMON_HDRS) tinyacl_v3_golden_d192_q7q7.h
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=192 -DTINYACL_MAX_K=100 -DTINYACL_COV_BITS=7 -DTINYACL_PROTO_BITS=7 -DTINYACL_USE_CUM_WIGNER=1 \
		-DTINYACL_GOLDEN_HEADER=\"tinyacl_v3_golden_d192_q7q7.h\" \
		$(SRCS_G4) -o test_host_bitexact_d192_q7q7 $(LDFLAGS)
	./test_host_bitexact_d192_q7q7

test_q7_cum_stress: $(SRCS_STRESS) $(COMMON_HDRS)
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=192 -DTINYACL_MAX_K=100 -DTINYACL_COV_BITS=7 -DTINYACL_PROTO_BITS=7 -DTINYACL_USE_CUM_WIGNER=1 \
		$(SRCS_STRESS) -o test_host_q7_cum_stress $(LDFLAGS)
	./test_host_q7_cum_stress

test_q7_single_fail: $(SRCS_STRESS) $(COMMON_HDRS)
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=192 -DTINYACL_MAX_K=100 -DTINYACL_COV_BITS=7 -DTINYACL_PROTO_BITS=7 -DTINYACL_USE_CUM_WIGNER=0 \
		$(SRCS_STRESS) -o test_host_q7_single_fail $(LDFLAGS)
	./test_host_q7_single_fail

test_bench_nowram: $(SRCS_BENCH) $(COMMON_HDRS) tinyacl_stm32_bench.h tinyacl_v3_golden_d179_q7.h
	$(CC) $(CFLAGS) -DTINYACL_HOST_SIM -DTINYACL_BENCH_NO_W_RAM -DTINYACL_REQUIRE_EXACT_D \
		-DTINYACL_MAX_D=179 -DTINYACL_MAX_K=100 -DTINYACL_COV_BITS=15 -DTINYACL_PROTO_BITS=7 -DTINYACL_USE_CUM_WIGNER=1 \
		-DTINYACL_GOLDEN_HEADER=\"tinyacl_v3_golden_d179_q7.h\" \
		$(SRCS_BENCH) -o test_host_bench_nowram $(LDFLAGS)
	./test_host_bench_nowram

test_e8_val: $(SRCS_BENCH) tinyacl_e8_real_data.c $(COMMON_HDRS) tinyacl_stm32_bench.h tinyacl_v3_golden_d179_q7.h tinyacl_e8_real_data.h
	$(CC) $(CFLAGS) -DTINYACL_HOST_SIM -DTINYACL_BENCH_NO_W_RAM -DTINYACL_REQUIRE_EXACT_D \
		-DTINYACL_ENABLE_E8_REAL_STREAM \
		-DTINYACL_MAX_D=179 -DTINYACL_MAX_K=100 -DTINYACL_COV_BITS=15 -DTINYACL_PROTO_BITS=7 -DTINYACL_USE_CUM_WIGNER=1 \
		-DTINYACL_GOLDEN_HEADER=\"tinyacl_v3_golden_d179_q7.h\" \
		$(SRCS_BENCH) tinyacl_e8_real_data.c -o test_host_e8_val $(LDFLAGS)
	./test_host_e8_val

test_all: test_d179 test_d192 test_d192_q15 test_d192_q7q7 test_q7_cum_stress test_q7_single_fail test_bench_nowram test_e8_val

run: test_all

clean:
	rm -f test_host_bitexact* test_host_q7_* test_host_bench_nowram* test_host_e8_val* *.exe
