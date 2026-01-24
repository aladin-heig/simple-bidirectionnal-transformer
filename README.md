# Transformer Block - Hardware Acceleration Project

## Overview

This project implements a **Transformer encoder block** (GPT-2/BERT architecture) with hardware acceleration using **OpenMP** (CPU) and **CUDA/cuBLAS** (GPU).

**Target Platform**: NVIDIA Jetson Orin Nano

**Authors**:
- Iseni Aladin
- Giovannetti Ismael

## Project Structure

```
transformer/
├── baseline/                 # Original sequential CPU implementation
│   ├── src/                  # Source files (matmul, attention, etc.)
│   ├── include/              # Header files
│   ├── main.c                # Driver program
│   └── Makefile              # Build: make cpu
│
├── accelerated/              # Optimized implementation
│   ├── src/                  # OpenMP-parallelized sources
│   ├── cuda/                 # cuBLAS GPU implementation
│   ├── include/              # Headers with CUDA declarations
│   ├── main.c
│   └── Makefile              # Build: make cpu_omp, make cuda
│
├── report.md                 # Complete analysis report (Stages 2-4)
├── performances.md           # Course theory reference
└── README.md                 # This file
```

## Quick Start

### Build Baseline
```bash
cd baseline
make cpu
./transformer_cpu 4 64 256 4 5
```

### Build Accelerated (OpenMP)
```bash
cd accelerated
make cpu_omp
./transformer_cpu_omp 4 64 256 4 5
```

### Build Accelerated (CUDA)
```bash
# Set up CUDA environment first
export PATH=$PATH:/usr/local/cuda/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64:/usr/local/cuda/lib

cd accelerated
make cuda
./transformer_cuda 4 64 256 4 5
```

## Performance Results (Jetson Orin Nano)

| Version | Time | Throughput | Speedup |
|---------|------|------------|---------|
| Baseline (CPU) | 716 ms | 0.59 GFLOPS | 1x |
| OpenMP (6 cores) | 138 ms | 3.09 GFLOPS | 5.2x |
| **CUDA/cuBLAS** | **12 ms** | **34.67 GFLOPS** | **58x** |

## Command-Line Parameters

```bash
./transformer_* [B] [T] [C] [NH] [iterations]
```

- `B`: Batch size (number of sequences processed in parallel)
- `T`: Sequence length (tokens per sequence)
- `C`: Embedding dimension
- `NH`: Number of attention heads
- `iterations`: Benchmark iterations

## Block-Level Parallelism

### How It Works

Transformer blocks can be executed in parallel by processing **multiple independent sequences simultaneously**. This is achieved through the **batch dimension (B)**:

```
Batch = 1:  Sequence_A → [Transformer Block] → Output_A

Batch = 4:  Sequence_A → ┐                    ┌→ Output_A
            Sequence_B → ├─[Transformer Block]┼→ Output_B  (parallel!)
            Sequence_C → ├─                   ├→ Output_C
            Sequence_D → ┘                    └→ Output_D
```

### Testing Parallel Block Execution

Increase the batch size `B` to execute more blocks in parallel:

```bash
# 1 block (sequential)
./transformer_cuda 1 64 256 4 5

# 4 blocks in parallel
./transformer_cuda 4 64 256 4 5

# 8 blocks in parallel
./transformer_cuda 8 64 256 4 5

# 16 blocks in parallel (maximum GPU utilization)
./transformer_cuda 16 64 256 4 5
```

**Note**: For stacked blocks (like BERT-12 layers), each block depends on the previous output, so they must run sequentially. Block-level parallelism applies to **independent sequences**, not stacked layers.

## Documentation

See `report.md` for complete analysis including:
- Stage 2: Profiling and bottleneck analysis
- Stage 3: Acceleration implementation details
- Stage 4: Results analysis and future work