/**
 * Layer Normalization - OpenMP Parallelized Implementation
 * 
 * Each position (B*T vectors) is normalized independently,
 * making this embarrassingly parallel.
 */

#include "transformer.h"

#ifdef _OPENMP
#include <omp.h>
#endif

/**
 * OpenMP-parallelized Layer Normalization forward pass
 */
void layernorm_forward(float* out, float* mean, float* rstd,
                       const float* inp, const float* gamma, const float* beta,
                       int B, int T, int C) {
    
    int num_vectors = B * T;
    
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int bt = 0; bt < num_vectors; bt++) {
        // Pointer to current vector
        const float* x = inp + bt * C;
        float* y = out + bt * C;
        
        // Step 1: Compute mean
        float m = 0.0f;
        for (int i = 0; i < C; i++) {
            m += x[i];
        }
        m /= C;
        
        // Step 2: Compute variance
        float v = 0.0f;
        for (int i = 0; i < C; i++) {
            float diff = x[i] - m;
            v += diff * diff;
        }
        v /= C;
        
        // Step 3: Compute reciprocal std
        float s = 1.0f / sqrtf(v + EPSILON);
        
        // Store for backward pass
        mean[bt] = m;
        rstd[bt] = s;
        
        // Step 4: Normalize and apply affine transformation
        for (int i = 0; i < C; i++) {
            y[i] = gamma[i] * (x[i] - m) * s + beta[i];
        }
    }
}
