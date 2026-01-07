/**
 * Layer Normalization - CPU Implementation
 * 
 * Normalizes each position (B*T vectors of size C) independently.
 * LN(x) = gamma * (x - mean) / sqrt(var + epsilon) + beta
 * 
 * Computational cost: ~5-8% of total Transformer time
 * 
 * Parallelization targets:
 * - OpenMP: parallelize over B*T (each vector is independent)
 * - CUDA: one thread block per vector, reduction for mean/var
 */

#include "transformer.h"

/**
 * Layer Normalization forward pass
 * 
 * @param out    Output tensor (B, T, C)
 * @param mean   Mean values (B*T) - stored for backward pass
 * @param rstd   Reciprocal std (B*T) - stored for backward pass
 * @param inp    Input tensor (B, T, C)
 * @param gamma  Scale parameter (C)
 * @param beta   Shift parameter (C)
 * @param B      Batch size
 * @param T      Sequence length
 * @param C      Embedding dimension
 */
void layernorm_forward(float* out, float* mean, float* rstd,
                       const float* inp, const float* gamma, const float* beta,
                       int B, int T, int C) {
    
    int num_vectors = B * T;
    
    // =========================================================================
    // PARALLELIZATION TARGET: OpenMP
    // Add: #pragma omp parallel for schedule(static)
    // Each iteration is independent (no data dependencies)
    // =========================================================================
    for (int bt = 0; bt < num_vectors; bt++) {
        // Pointer to current vector
        const float* x = inp + bt * C;
        float* y = out + bt * C;
        
        // Step 1: Compute mean
        // =====================================================================
        // CUDA: Use parallel reduction (shared memory)
        // =====================================================================
        float m = 0.0f;
        for (int i = 0; i < C; i++) {
            m += x[i];
        }
        m /= C;
        
        // Step 2: Compute variance
        // =====================================================================
        // CUDA: Use parallel reduction (shared memory)
        // =====================================================================
        float v = 0.0f;
        for (int i = 0; i < C; i++) {
            float diff = x[i] - m;
            v += diff * diff;
        }
        v /= C;
        
        // Step 3: Compute reciprocal std (for efficiency)
        float s = 1.0f / sqrtf(v + EPSILON);
        
        // Store for backward pass (if needed)
        mean[bt] = m;
        rstd[bt] = s;
        
        // Step 4: Normalize and apply affine transformation
        // =====================================================================
        // CUDA: Embarrassingly parallel over C
        // =====================================================================
        for (int i = 0; i < C; i++) {
            y[i] = gamma[i] * (x[i] - m) * s + beta[i];
        }
    }
}
