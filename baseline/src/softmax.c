/**
 * Softmax - CPU Implementation
 * 
 * softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
 * 
 * Uses the max-subtraction trick for numerical stability:
 * - Prevents overflow in exp() for large values
 * - Mathematically equivalent to standard softmax
 * 
 * Applied to attention scores: (B, NH, T, T)
 * Each row of T elements gets softmax independently.
 * 
 * Parallelization targets:
 * - OpenMP: parallelize over N (rows)
 * - CUDA: one warp/block per row, parallel reduction for max and sum
 */

#include "transformer.h"

/**
 * Softmax forward pass with numerical stability
 * 
 * @param out  Output tensor (N, D)
 * @param inp  Input tensor (N, D)
 * @param N    Number of rows (independent softmax operations)
 * @param D    Dimension of each row (softmax dimension)
 */
void softmax_forward(float* out, const float* inp, int N, int D) {
    
    // =========================================================================
    // PARALLELIZATION TARGET: OpenMP
    // Add: #pragma omp parallel for schedule(static)
    // Each row is independent
    // =========================================================================
    for (int n = 0; n < N; n++) {
        const float* x = inp + n * D;
        float* y = out + n * D;
        
        // Step 1: Find maximum value for numerical stability
        // =====================================================================
        // CUDA: Parallel reduction to find max
        // =====================================================================
        float maxval = x[0];
        for (int d = 1; d < D; d++) {
            if (x[d] > maxval) {
                maxval = x[d];
            }
        }
        
        // Step 2: Compute exp(x - max) and sum
        // =====================================================================
        // CUDA: Parallel exp + parallel reduction for sum
        // =====================================================================
        float sum = 0.0f;
        for (int d = 0; d < D; d++) {
            y[d] = expf(x[d] - maxval);
            sum += y[d];
        }
        
        // Step 3: Normalize
        // =====================================================================
        // CUDA: Embarrassingly parallel
        // =====================================================================
        float inv_sum = 1.0f / sum;
        for (int d = 0; d < D; d++) {
            y[d] *= inv_sum;
        }
    }
}
