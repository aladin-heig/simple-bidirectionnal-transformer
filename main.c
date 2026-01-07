/**
 * Transformer Block - Main Driver
 * 
 * Purpose:
 * 1. Initialize model weights and input data
 * 2. Run forward pass with timing
 * 3. Measure and report performance metrics
 * 4. Support validation between implementations
 * 
 * Usage:
 *   ./transformer_cpu [batch_size] [seq_length] [embed_dim] [num_heads] [num_iterations]
 * 
 * Example:
 *   ./transformer_cpu 8 128 768 12 10
 * 
 * Profiling:
 *   - CPU: Compile with -pg, run, then: gprof ./transformer_cpu gmon.out > analysis.txt
 *   - GPU: nsys profile ./transformer_cuda
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "transformer.h"

// =============================================================================
// Timing utilities
// =============================================================================

/**
 * Get current time in seconds (high resolution)
 * Uses omp_get_wtime() if OpenMP available, else clock_gettime()
 */
static double get_time(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

// =============================================================================
// Performance metrics
// =============================================================================

/**
 * Compute approximate FLOPs for one Transformer block forward pass
 * 
 * Operations:
 * - 2x LayerNorm: ~5*B*T*C each = 10*B*T*C
 * - QKV projection: 2*B*T*C*3C = 6*B*T*C²
 * - Output projection: 2*B*T*C*C = 2*B*T*C²
 * - FFN up: 2*B*T*C*4C = 8*B*T*C²
 * - FFN down: 2*B*T*4C*C = 8*B*T*C²
 * - Attention QK^T: 2*B*NH*T*T*HS = 2*B*T²*C
 * - Attention @V: 2*B*NH*T*T*HS = 2*B*T²*C
 * - GELU: ~20*B*T*4C
 * - Softmax: ~4*B*NH*T*T
 * 
 * Total ≈ 24*B*T*C² + 4*B*T²*C (dominated by matmuls)
 */
static long long compute_flops(const TransformerConfig* cfg) {
    long long B = cfg->B;
    long long T = cfg->T;
    long long C = cfg->C;
    long long NH = cfg->NH;
    long long HS = C / NH;
    
    long long matmul_flops = 0;
    matmul_flops += 2 * B * T * C * 3 * C;  // QKV projection
    matmul_flops += 2 * B * T * C * C;      // Output projection
    matmul_flops += 2 * B * T * C * 4 * C;  // FFN up
    matmul_flops += 2 * B * T * 4 * C * C;  // FFN down
    
    long long attn_flops = 0;
    attn_flops += 2 * B * NH * T * T * HS;  // Q @ K^T
    attn_flops += 2 * B * NH * T * T * HS;  // probs @ V
    
    long long other_flops = 0;
    other_flops += 10 * B * T * C;          // 2x LayerNorm
    other_flops += 20 * B * T * 4 * C;      // GELU
    other_flops += 4 * B * NH * T * T;      // Softmax
    
    return matmul_flops + attn_flops + other_flops;
}

/**
 * Compute memory usage in bytes
 */
static size_t compute_memory_usage(const TransformerConfig* cfg) {
    int B = cfg->B;
    int T = cfg->T;
    int C = cfg->C;
    int NH = cfg->NH;
    
    size_t weights_mem = 0;
    weights_mem += C * 3 * C + 3 * C;       // Wqkv, bqkv
    weights_mem += C * C + C;               // Wo, bo
    weights_mem += C * 4 * C + 4 * C;       // W1, b1
    weights_mem += 4 * C * C + C;           // W2, b2
    weights_mem += 4 * C;                   // LayerNorm params
    
    size_t act_mem = 0;
    act_mem += 2 * B * T * C;               // input, output
    act_mem += 2 * B * T * C;               // residuals
    act_mem += 2 * B * T * C;               // ln outputs
    act_mem += 4 * B * T;                   // ln mean, rstd
    act_mem += B * T * 3 * C;               // qkv
    act_mem += 2 * B * NH * T * T;          // attn scores, probs
    act_mem += 2 * B * T * C;               // attn_out, attn_proj
    act_mem += B * T * 4 * C;               // ffn_hidden
    act_mem += B * T * C;                   // ffn_out
    
    return (weights_mem + act_mem) * sizeof(float);
}

// =============================================================================
// Main
// =============================================================================

void print_usage(const char* prog) {
    printf("Usage: %s [B] [T] [C] [NH] [iters]\n", prog);
    printf("  B     - Batch size (default: %d)\n", DEFAULT_B);
    printf("  T     - Sequence length (default: %d)\n", DEFAULT_T);
    printf("  C     - Embedding dimension (default: %d)\n", DEFAULT_C);
    printf("  NH    - Number of heads (default: %d)\n", DEFAULT_NH);
    printf("  iters - Number of iterations (default: 10)\n");
}

int main(int argc, char** argv) {
    
    // =========================================================================
    // Parse command line arguments
    // =========================================================================
    TransformerConfig cfg;
    cfg.B = (argc > 1) ? atoi(argv[1]) : DEFAULT_B;
    cfg.T = (argc > 2) ? atoi(argv[2]) : DEFAULT_T;
    cfg.C = (argc > 3) ? atoi(argv[3]) : DEFAULT_C;
    cfg.NH = (argc > 4) ? atoi(argv[4]) : DEFAULT_NH;
    cfg.HS = cfg.C / cfg.NH;
    
    int num_iters = (argc > 5) ? atoi(argv[5]) : 10;
    
    // Validate configuration
    if (cfg.C % cfg.NH != 0) {
        fprintf(stderr, "Error: C (%d) must be divisible by NH (%d)\n", cfg.C, cfg.NH);
        return EXIT_FAILURE;
    }
    
    // =========================================================================
    // Print configuration
    // =========================================================================
    printf("==========================================================\n");
    printf("  Transformer Block Benchmark\n");
    printf("==========================================================\n");
    printf("Configuration:\n");
    printf("  Batch size (B):        %d\n", cfg.B);
    printf("  Sequence length (T):   %d\n", cfg.T);
    printf("  Embedding dim (C):     %d\n", cfg.C);
    printf("  Number of heads (NH):  %d\n", cfg.NH);
    printf("  Head size (HS):        %d\n", cfg.HS);
    printf("  Iterations:            %d\n", num_iters);
    printf("----------------------------------------------------------\n");
    
#ifdef _OPENMP
    printf("  OpenMP threads:        %d\n", omp_get_max_threads());
#else
    printf("  OpenMP:                disabled\n");
#endif
    
    // Compute and print memory/compute requirements
    long long flops_per_iter = compute_flops(&cfg);
    size_t memory_bytes = compute_memory_usage(&cfg);
    
    printf("  Memory usage:          %.2f MB\n", memory_bytes / (1024.0 * 1024.0));
    printf("  FLOPs per iteration:   %.2f GFLOP\n", flops_per_iter / 1e9);
    printf("==========================================================\n\n");
    
    // =========================================================================
    // Allocate memory
    // =========================================================================
    printf("Allocating memory...\n");
    
    TransformerWeights weights;
    TransformerActivations act;
    
    alloc_weights(&weights, &cfg);
    alloc_activations(&act, &cfg);
    
    // =========================================================================
    // Initialize weights and input
    // =========================================================================
    printf("Initializing weights and input...\n");
    
    // Random seed for reproducibility
    uint64_t seed = 42;
    
    // Initialize weights with small random values
    init_random(weights.Wqkv, cfg.C * 3 * cfg.C, seed++);
    init_zeros(weights.bqkv, 3 * cfg.C);
    init_random(weights.Wo, cfg.C * cfg.C, seed++);
    init_zeros(weights.bo, cfg.C);
    init_random(weights.W1, cfg.C * 4 * cfg.C, seed++);
    init_zeros(weights.b1, 4 * cfg.C);
    init_random(weights.W2, 4 * cfg.C * cfg.C, seed++);
    init_zeros(weights.b2, cfg.C);
    
    // LayerNorm: gamma=1, beta=0 (standard initialization)
    init_ones(weights.ln1_gamma, cfg.C);
    init_zeros(weights.ln1_beta, cfg.C);
    init_ones(weights.ln2_gamma, cfg.C);
    init_zeros(weights.ln2_beta, cfg.C);
    
    // Scale weights for stability (Xavier-like)
    float scale = 1.0f / sqrtf((float)cfg.C);
    for (int i = 0; i < cfg.C * 3 * cfg.C; i++) weights.Wqkv[i] *= scale;
    for (int i = 0; i < cfg.C * cfg.C; i++) weights.Wo[i] *= scale;
    for (int i = 0; i < cfg.C * 4 * cfg.C; i++) weights.W1[i] *= scale;
    for (int i = 0; i < 4 * cfg.C * cfg.C; i++) weights.W2[i] *= scale;
    
    // Initialize input with random values
    init_random(act.input, cfg.B * cfg.T * cfg.C, seed++);
    
    // =========================================================================
    // Warmup run
    // =========================================================================
    printf("Warmup run...\n");
    transformer_block_forward(&act, &weights, &cfg);
    
    // =========================================================================
    // Benchmark loop with timing
    // =========================================================================
    printf("Running %d iterations...\n\n", num_iters);
    
    double total_time = 0.0;
    double min_time = 1e30;
    double max_time = 0.0;
    
    for (int iter = 0; iter < num_iters; iter++) {
        // Reset input for each iteration (optional, for consistency)
        init_random(act.input, cfg.B * cfg.T * cfg.C, seed + iter);
        
        // =====================================================================
        // TIMING: This is the main timing block for speedup calculation
        // =====================================================================
        double start_time = get_time();
        
        transformer_block_forward(&act, &weights, &cfg);
        
        double end_time = get_time();
        double elapsed = end_time - start_time;
        // =====================================================================
        
        total_time += elapsed;
        if (elapsed < min_time) min_time = elapsed;
        if (elapsed > max_time) max_time = elapsed;
        
        printf("  Iteration %2d: %.4f ms\n", iter + 1, elapsed * 1000.0);
    }
    
    // =========================================================================
    // Print results
    // =========================================================================
    double avg_time = total_time / num_iters;
    double gflops = (flops_per_iter / avg_time) / 1e9;
    
    printf("\n==========================================================\n");
    printf("  Results\n");
    printf("==========================================================\n");
    printf("  Total time:            %.4f s\n", total_time);
    printf("  Average time:          %.4f ms\n", avg_time * 1000.0);
    printf("  Min time:              %.4f ms\n", min_time * 1000.0);
    printf("  Max time:              %.4f ms\n", max_time * 1000.0);
    printf("  Throughput:            %.2f GFLOPS\n", gflops);
    printf("  Tokens/second:         %.0f\n", (double)(cfg.B * cfg.T) / avg_time);
    printf("==========================================================\n");
    
    // Print a few output values for verification
    printf("\nSample output values (for verification):\n");
    printf("  output[0]:     %f\n", act.output[0]);
    printf("  output[100]:   %f\n", act.output[100]);
    printf("  output[1000]:  %f\n", act.output[1000]);
    
    // =========================================================================
    // Cleanup
    // =========================================================================
    free_weights(&weights);
    free_activations(&act);
    
    printf("\nDone.\n");
    return EXIT_SUCCESS;
}
