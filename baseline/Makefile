# =============================================================================
# Transformer Block - Baseline (Original) Makefile
# =============================================================================
# This is the original sequential CPU implementation for comparison.
# =============================================================================

# Compiler
CC = gcc

# Directories
SRC_DIR = src
INCLUDE_DIR = include

# Source files
SRC_FILES = $(SRC_DIR)/matmul.c \
            $(SRC_DIR)/layernorm.c \
            $(SRC_DIR)/softmax.c \
            $(SRC_DIR)/gelu.c \
            $(SRC_DIR)/attention.c \
            $(SRC_DIR)/transformer_block.c

# Flags
INCLUDES = -I$(INCLUDE_DIR)
WARNINGS = -Wall -Wextra -Wno-unused-parameter
CPU_FLAGS = -O3 -march=native -ffast-math $(WARNINGS)
CPU_LIBS = -lm

# =============================================================================
# Targets
# =============================================================================

.PHONY: all cpu clean test help

all: cpu

# -----------------------------------------------------------------------------
# CPU Sequential Baseline
# -----------------------------------------------------------------------------
cpu: main.c $(SRC_FILES)
	@echo "Building CPU sequential baseline..."
	$(CC) $(CPU_FLAGS) $(INCLUDES) -o transformer_cpu $^ $(CPU_LIBS)
	@echo "Done. Run with: ./transformer_cpu [B] [T] [C] [NH] [iters]"

# -----------------------------------------------------------------------------
# Clean
# -----------------------------------------------------------------------------
clean:
	rm -f transformer_cpu
	rm -f *.o

# -----------------------------------------------------------------------------
# Test
# -----------------------------------------------------------------------------
test: cpu
	@echo "Running baseline version..."
	./transformer_cpu 4 64 256 4 3

# -----------------------------------------------------------------------------
# Help
# -----------------------------------------------------------------------------
help:
	@echo "Transformer Block - Baseline Build System"
	@echo "=========================================="
	@echo ""
	@echo "This is the original sequential CPU implementation."
	@echo ""
	@echo "Targets:"
	@echo "  make cpu    - Build CPU sequential baseline"
	@echo "  make clean  - Remove built files"
	@echo "  make test   - Run baseline"
	@echo ""
	@echo "Usage:"
	@echo "  ./transformer_cpu [B] [T] [C] [NH] [iters]"

# =============================================================================
# Benchmark
# =============================================================================
.PHONY: bench

bench: cpu
	@echo ""
	@echo "=== Baseline Sequential Benchmark ==="
	./transformer_cpu 4 32 256 4 5
