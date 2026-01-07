# =============================================================================
# Transformer Block Makefile
# =============================================================================
# Targets:
#   make cpu       - CPU sequential baseline
#   make cpu_omp   - CPU with OpenMP parallelization
#   make cuda      - GPU with cuBLAS (TODO)
#   make profile   - CPU with profiling enabled (gprof)
#   make debug     - Debug build with sanitizers
#   make clean     - Remove build artifacts
#   make all       - Build cpu and cpu_omp
#
# Usage examples:
#   make cpu && ./transformer_cpu 8 128 768 12 10
#   make profile && ./transformer_cpu_profile 8 128 768 12 5 && gprof ./transformer_cpu_profile gmon.out > profile.txt
# =============================================================================

# Compilers
CC = gcc
NVCC = nvcc

# Directories
SRC_DIR = src
INCLUDE_DIR = include
CUDA_DIR = cuda

# Source files
SRC_FILES = $(SRC_DIR)/matmul.c \
            $(SRC_DIR)/layernorm.c \
            $(SRC_DIR)/softmax.c \
            $(SRC_DIR)/gelu.c \
            $(SRC_DIR)/attention.c \
            $(SRC_DIR)/transformer_block.c

CUDA_FILES = $(wildcard $(CUDA_DIR)/*.cu)

# Common flags
INCLUDES = -I$(INCLUDE_DIR)
WARNINGS = -Wall -Wextra -Wno-unused-parameter

# =============================================================================
# Build configurations
# =============================================================================

# CPU Sequential (baseline for speedup measurement)
CPU_FLAGS = -O3 -march=native -ffast-math $(WARNINGS)
CPU_LIBS = -lm

# CPU with OpenMP
OMP_FLAGS = -O3 -march=native -ffast-math -fopenmp $(WARNINGS)
OMP_LIBS = -lm -fopenmp

# Profiling (gprof)
PROFILE_FLAGS = -O2 -pg -g $(WARNINGS)
PROFILE_LIBS = -lm -pg

# Debug
DEBUG_FLAGS = -O0 -g -fsanitize=address,undefined $(WARNINGS)
DEBUG_LIBS = -lm -fsanitize=address,undefined

# CUDA
NVCC_FLAGS = -O3 --use_fast_math -Xcompiler "-O3 -march=native -fopenmp"
CUDA_LIBS = -lcublas -lcublasLt -lm

# =============================================================================
# Targets
# =============================================================================

.PHONY: all cpu cpu_omp cuda profile debug clean help

all: cpu cpu_omp

# -----------------------------------------------------------------------------
# CPU Sequential Baseline
# -----------------------------------------------------------------------------
cpu: main.c $(SRC_FILES)
	@echo "Building CPU sequential baseline..."
	$(CC) $(CPU_FLAGS) $(INCLUDES) -o transformer_cpu $^ $(CPU_LIBS)
	@echo "Done. Run with: ./transformer_cpu [B] [T] [C] [NH] [iters]"

# -----------------------------------------------------------------------------
# CPU with OpenMP
# -----------------------------------------------------------------------------
cpu_omp: main.c $(SRC_FILES)
	@echo "Building CPU with OpenMP..."
	$(CC) $(OMP_FLAGS) $(INCLUDES) -o transformer_cpu_omp $^ $(OMP_LIBS)
	@echo "Done. Run with: ./transformer_cpu_omp [B] [T] [C] [NH] [iters]"
	@echo "Set OMP_NUM_THREADS to control thread count"

# -----------------------------------------------------------------------------
# CPU with OpenMP (parallelized source)
# This target uses the _omp.c versions of source files when they exist
# -----------------------------------------------------------------------------
cpu_omp_full: main.c $(SRC_FILES)
	@echo "Building CPU with OpenMP (full parallelization)..."
	$(CC) $(OMP_FLAGS) $(INCLUDES) -DUSE_OPENMP -o transformer_cpu_omp_full $^ $(OMP_LIBS)
	@echo "Done."

# -----------------------------------------------------------------------------
# CUDA with cuBLAS (placeholder - requires CUDA source files)
# -----------------------------------------------------------------------------
cuda: main.c $(SRC_FILES)
	@echo "CUDA build requires additional kernel implementations in $(CUDA_DIR)/"
	@echo "This is a placeholder target. See README for CUDA implementation guide."
	@if [ -d "$(CUDA_DIR)" ] && [ -n "$(CUDA_FILES)" ]; then \
		echo "Building CUDA version..."; \
		$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -o transformer_cuda main.c $(SRC_FILES) $(CUDA_FILES) $(CUDA_LIBS); \
	else \
		echo "No CUDA files found. Creating directory..."; \
		mkdir -p $(CUDA_DIR); \
	fi

# -----------------------------------------------------------------------------
# Profiling build (for gprof)
# -----------------------------------------------------------------------------
profile: main.c $(SRC_FILES)
	@echo "Building with profiling enabled..."
	$(CC) $(PROFILE_FLAGS) $(INCLUDES) -o transformer_cpu_profile $^ $(PROFILE_LIBS)
	@echo "Done. Run, then analyze with:"
	@echo "  ./transformer_cpu_profile 4 64 256 4 5"
	@echo "  gprof ./transformer_cpu_profile gmon.out > profile.txt"

# -----------------------------------------------------------------------------
# Debug build with sanitizers
# -----------------------------------------------------------------------------
debug: main.c $(SRC_FILES)
	@echo "Building debug version with sanitizers..."
	$(CC) $(DEBUG_FLAGS) $(INCLUDES) -o transformer_debug $^ $(DEBUG_LIBS)
	@echo "Done. Run with: ./transformer_debug 2 32 128 4 1"

# -----------------------------------------------------------------------------
# Clean
# -----------------------------------------------------------------------------
clean:
	rm -f transformer_cpu transformer_cpu_omp transformer_cpu_omp_full
	rm -f transformer_cuda transformer_cpu_profile transformer_debug
	rm -f gmon.out *.o
	rm -rf *.dSYM

# -----------------------------------------------------------------------------
# Help
# -----------------------------------------------------------------------------
help:
	@echo "Transformer Block Build System"
	@echo "=============================="
	@echo ""
	@echo "Targets:"
	@echo "  make cpu       - CPU sequential baseline (for speedup reference)"
	@echo "  make cpu_omp   - CPU with OpenMP parallelization"
	@echo "  make cuda      - GPU with cuBLAS (requires CUDA toolkit)"
	@echo "  make profile   - Build with gprof profiling"
	@echo "  make debug     - Debug build with address/UB sanitizers"
	@echo "  make clean     - Remove all built files"
	@echo "  make all       - Build cpu and cpu_omp"
	@echo ""
	@echo "Usage:"
	@echo "  ./transformer_cpu [B] [T] [C] [NH] [iters]"
	@echo ""
	@echo "Default parameters:"
	@echo "  B  = 8   (batch size)"
	@echo "  T  = 128 (sequence length)"
	@echo "  C  = 768 (embedding dimension)"
	@echo "  NH = 12  (number of attention heads)"
	@echo ""
	@echo "Profiling:"
	@echo "  make profile"
	@echo "  ./transformer_cpu_profile 4 64 256 4 5"
	@echo "  gprof ./transformer_cpu_profile gmon.out > profile.txt"
	@echo ""
	@echo "GPU profiling (requires NVIDIA tools):"
	@echo "  nsys profile ./transformer_cuda"
	@echo "  ncu --set full ./transformer_cuda"

# =============================================================================
# Benchmark convenience target
# =============================================================================
.PHONY: bench bench_small bench_large

bench: cpu cpu_omp
	@echo ""
	@echo "=== CPU Sequential Baseline ==="
	./transformer_cpu 8 128 768 12 10
	@echo ""
	@echo "=== CPU OpenMP (default threads) ==="
	./transformer_cpu_omp 8 128 768 12 10

bench_small: cpu cpu_omp
	@echo ""
	@echo "=== Small benchmark (quick test) ==="
	./transformer_cpu 4 64 256 4 5
	@echo ""
	./transformer_cpu_omp 4 64 256 4 5

bench_large: cpu cpu_omp
	@echo ""
	@echo "=== Large benchmark (stress test) ==="
	./transformer_cpu 16 256 768 12 5
	@echo ""
	./transformer_cpu_omp 16 256 768 12 5
