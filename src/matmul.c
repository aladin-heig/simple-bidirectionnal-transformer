/**
 * Matrix Multiplication - CPU Implementation
 * 
 * This is the most compute-intensive operation in the Transformer (~65-70% of total time).
 * Primary target for:
 * - OpenMP parallelization (collapse outer loops)
 * - CUDA acceleration with cuBLAS
 * 
 * Operation: out = inp @ weight + bias
 * - inp:    (M, K) where M = B*T
 * - weight: (K, N)
 * - bias:   (N) or NULL
 * - out:    (M, N)
 * 
 * FLOPs: 2*M*N*K (multiply-add counted as 2 ops)
 */

#include "transformer.h"

/**
 * Naive matrix multiplication with bias addition
 * 
 * This implementation uses the standard triple-loop algorithm.
 * Loop order: i, j, k (row-major friendly for weight access)
 * 
 * Easy parallelization points:
 * - Outer loop (i): embarrassingly parallel, no dependencies
 * - Middle loop (j): also parallel per row
 * - Inner loop (k): reduction, requires care with parallelization
 * 
 * @param out         Output matrix (M, N)
 * @param inp         Input matrix (M, K)
 * @param weight      Weight matrix (K, N)
 * @param bias        Bias vector (N) or NULL for no bias
 * @param B           Batch size
 * @param T           Sequence length
 * @param in_features  Input features (K)
 * @param out_features Output features (N)
 */
void matmul_forward(float* out, const float* inp, const float* weight, 
                    const float* bias, int B, int T, int in_features, int out_features) {
    int M = B * T;
    int K = in_features;
    int N = out_features;
    
    // =========================================================================
    // PARALLELIZATION TARGET: OpenMP
    // Add: #pragma omp parallel for collapse(2) schedule(static)
    // =========================================================================
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            // Initialize with bias if present
            float sum = (bias != NULL) ? bias[j] : 0.0f;
            
            // Dot product: row i of inp with column j of weight
            for (int k = 0; k < K; k++) {
                sum += inp[i * K + k] * weight[k * N + j];
            }
            
            out[i * N + j] = sum;
        }
    }
}

/**
 * Compute theoretical FLOPs for matmul
 * Useful for performance analysis
 */
long long matmul_flops(int B, int T, int in_features, int out_features) {
    long long M = (long long)B * T;
    long long K = in_features;
    long long N = out_features;
    return 2LL * M * N * K;  // multiply-add = 2 ops
}
