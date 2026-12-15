CC ?= gcc
CFLAGS := -std=c99 -O3 -Wall -Wextra -Werror -pedantic
LDFLAGS := -lm

TARGET := test_host_bitexact
SRCS := tinyacl_v3.c test_host_bitexact.c

all: $(TARGET)

$(TARGET): $(SRCS) tinyacl_v3.h tinyacl_v3_golden.h
	$(CC) $(CFLAGS) -DTINYACL_MAX_D=192 -DTINYACL_MAX_K=100 $(SRCS) -o $(TARGET) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) $(TARGET).exe
