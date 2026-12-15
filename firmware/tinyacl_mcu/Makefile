CC ?= gcc
CFLAGS := -std=c99 -O3 -Wall -Wextra -Werror -pedantic
LDFLAGS := -lm

SRCS := tinyacl_v3.c tinyacl_flash_sim.c test_host_bitexact.c
DEPS := $(SRCS) tinyacl_v3.h tinyacl_flash_sim.h tinyacl_v3_golden.h

.PHONY: all run test_d179 test_d192 test_d192_q15 clean

all: test_d179

test_d179: $(DEPS)
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=179 -DTINYACL_MAX_K=100 -DTINYACL_PROTO_BITS=7 $(SRCS) -o test_host_bitexact_d179 $(LDFLAGS)
	./test_host_bitexact_d179

test_d192: $(DEPS)
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=192 -DTINYACL_MAX_K=100 -DTINYACL_PROTO_BITS=7 $(SRCS) -o test_host_bitexact_d192 $(LDFLAGS)
	./test_host_bitexact_d192

test_d192_q15: $(DEPS)
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=192 -DTINYACL_MAX_K=100 -DTINYACL_PROTO_BITS=15 $(SRCS) -o test_host_bitexact_d192_q15 $(LDFLAGS)
	./test_host_bitexact_d192_q15

run: test_d179

clean:
	rm -f test_host_bitexact* *.exe
