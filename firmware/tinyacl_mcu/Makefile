CC ?= gcc
CFLAGS := -std=c99 -O3 -Wall -Wextra -Werror -pedantic
LDFLAGS := -lm

SRCS := tinyacl_v3.c test_host_bitexact.c
DEPS := $(SRCS) tinyacl_v3.h tinyacl_v3_golden.h

.PHONY: all run test_d179 test_d192 clean

# Default matches README & NUCLEO-H7A3ZI-Q verification (MobileNetV2-Tiny: D=179, K=100)
all: test_d179

test_d179: $(DEPS)
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=179 -DTINYACL_MAX_K=100 $(SRCS) -o test_host_bitexact_d179 $(LDFLAGS)
	./test_host_bitexact_d179

# Tiny-DSCNN vision / KWS dimension upper bound (D=192, K=100)
test_d192: $(DEPS)
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=192 -DTINYACL_MAX_K=100 $(SRCS) -o test_host_bitexact_d192 $(LDFLAGS)
	./test_host_bitexact_d192

run: test_d179

clean:
	rm -f test_host_bitexact test_host_bitexact.exe test_host_bitexact_d179 test_host_bitexact_d179.exe test_host_bitexact_d192 test_host_bitexact_d192.exe
