/**
 * Matrix Multiplication - OpenMP Parallelized CPU Implementation
 * 
 * This version uses OpenMP to parallelize the outer loops of the matmul.
 * Falls back to this when CUDA is not available.
 * 
 * Operation: out = inp @ weight + bias
 */

#include "transformer.h"

#ifdef _OPENMP
#include <omp.h>
#endif

/**
 * OpenMP-parallelized matrix multiplication
 * 
 * Parallelizes over rows (i) and columns (j) using collapse(2)
 */
void matmul_forward(float* out, const float* inp, const float* weight, 
                    const float* bias, int B, int T, int in_features, int out_features) {
    int M = B * T;
    int K = in_features;
    int N = out_features;
    
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static)
    #endif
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
 */
long long matmul_flops(int B, int T, int in_features, int out_features) {
    long long M = (long long)B * T;
    long long K = in_features;
    long long N = out_features;
    return 2LL * M * N * K;
}
