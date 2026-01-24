# =============================================================================
# Transformer Block - Accelerated Version Makefile (Jetson Nano Orin)
# =============================================================================
# Before compiling, set up CUDA environment:
#   export PATH=$PATH:/usr/local/cuda/bin
#   export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64:/usr/local/cuda/lib
#
# Targets:
#   make cpu_omp   - CPU with OpenMP parallelization
#   make cuda      - GPU with cuBLAS + CPU OpenMP (recommended for Jetson)
#   make all       - Build cuda (default for Jetson)
#   make clean     - Remove build artifacts
#   make test      - Run and compare outputs
# =============================================================================

# Compilers
CC = gcc
NVCC = nvcc

# CUDA Architecture for Jetson Orin Nano (SM 8.7)
CUDA_ARCH = -gencode arch=compute_87,code=sm_87

# Directories
SRC_DIR = src
INCLUDE_DIR = include
CUDA_DIR = cuda

# Source files
C_SRC_FILES = $(SRC_DIR)/layernorm.c \
              $(SRC_DIR)/softmax.c \
              $(SRC_DIR)/gelu.c \
              $(SRC_DIR)/attention.c \
              $(SRC_DIR)/transformer_block.c

CUDA_FILES = $(CUDA_DIR)/matmul_cublas.cu

# Common flags
INCLUDES = -I$(INCLUDE_DIR)
WARNINGS = -Wall -Wextra -Wno-unused-parameter

# =============================================================================
# Build configurations
# =============================================================================

# CPU with OpenMP (parallelized)
OMP_FLAGS = -O3 -march=native -ffast-math -fopenmp $(WARNINGS)
OMP_LIBS = -lm -fopenmp

# CUDA with cuBLAS for Jetson Orin
# Using -Xcompiler to pass flags to host compiler (gcc)
NVCC_FLAGS = -O3 $(CUDA_ARCH) --use_fast_math \
             -Xcompiler "-O3 -fopenmp -ffast-math"
CUDA_LIBS = -lcublas -lm

# =============================================================================
# Targets
# =============================================================================

.PHONY: all cpu_omp cuda clean test help check_cuda

all: cuda

check_cuda:
	@which nvcc > /dev/null 2>&1 || (echo "Error: nvcc not found. Please run:" && \
	echo "  export PATH=\$$PATH:/usr/local/cuda/bin" && \
	echo "  export LD_LIBRARY_PATH=\$$LD_LIBRARY_PATH:/usr/local/cuda/lib64:/usr/local/cuda/lib" && \
	exit 1)

# -----------------------------------------------------------------------------
# CPU with OpenMP (all operations parallelized)
# -----------------------------------------------------------------------------
cpu_omp: main.c $(SRC_DIR)/matmul.c $(C_SRC_FILES)
	@echo "Building CPU with OpenMP (accelerated)..."
	$(CC) $(OMP_FLAGS) $(INCLUDES) -o transformer_cpu_omp \
		main.c $(SRC_DIR)/matmul.c $(C_SRC_FILES) $(OMP_LIBS)
	@echo "Done. Run with: ./transformer_cpu_omp [B] [T] [C] [NH] [iters]"

# -----------------------------------------------------------------------------
# CUDA with cuBLAS (matmul on GPU, rest on CPU with OpenMP)
# Recommended for Jetson Orin Nano
# -----------------------------------------------------------------------------
cuda: check_cuda main.c $(C_SRC_FILES) $(CUDA_FILES)
	@echo "Building CUDA with cuBLAS for Jetson Orin..."
	@echo "CUDA Architecture: SM 8.7 (Ampere)"
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -DUSE_CUDA \
		-o transformer_cuda \
		main.c \
		$(C_SRC_FILES) \
		$(CUDA_FILES) \
		$(CUDA_LIBS) -Xcompiler -fopenmp
	@echo "Done. Run with: ./transformer_cuda [B] [T] [C] [NH] [iters]"

# -----------------------------------------------------------------------------
# Clean
# -----------------------------------------------------------------------------
clean:
	rm -f transformer_cpu_omp transformer_cuda
	rm -f *.o

# -----------------------------------------------------------------------------
# Test - Compare outputs between CPU and CUDA versions
# -----------------------------------------------------------------------------
test: cuda cpu_omp
	@echo ""
	@echo "=== Testing Output Correctness ==="
	@echo "--- CPU OpenMP ---"
	./transformer_cpu_omp 4 64 256 4 1 2>&1 | grep -E "(output\[)"
	@echo "--- CUDA ---"
	./transformer_cuda 4 64 256 4 1 2>&1 | grep -E "(output\[)"

# -----------------------------------------------------------------------------
# Benchmark - Compare performance
# -----------------------------------------------------------------------------
bench: cuda cpu_omp
	@echo ""
	@echo "=== CPU OpenMP Benchmark ==="
	./transformer_cpu_omp 4 64 256 4 5
	@echo ""
	@echo "=== CUDA/cuBLAS Benchmark ==="
	./transformer_cuda 4 64 256 4 5

# -----------------------------------------------------------------------------
# Help
# -----------------------------------------------------------------------------
help:
	@echo "Transformer Block - Jetson Orin Nano Build System"
	@echo "=================================================="
	@echo ""
	@echo "IMPORTANT: Set CUDA environment before building:"
	@echo "  export PATH=\$$PATH:/usr/local/cuda/bin"
	@echo "  export LD_LIBRARY_PATH=\$$LD_LIBRARY_PATH:/usr/local/cuda/lib64:/usr/local/cuda/lib"
	@echo ""
	@echo "Targets:"
	@echo "  make cuda      - GPU with cuBLAS (recommended for Jetson)"
	@echo "  make cpu_omp   - CPU with OpenMP parallelization"
	@echo "  make test      - Verify CUDA output matches CPU"
	@echo "  make bench     - Compare CPU vs CUDA performance"
	@echo "  make clean     - Remove built files"
	@echo ""
	@echo "Usage:"
	@echo "  ./transformer_cuda [B] [T] [C] [NH] [iters]"
