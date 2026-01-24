/**
 * Softmax - OpenMP Parallelized Implementation
 * 
 * Each row is processed independently, making this embarrassingly parallel.
 */

#include "transformer.h"

#ifdef _OPENMP
#include <omp.h>
#endif

/**
 * OpenMP-parallelized Softmax forward pass
 */
void softmax_forward(float* out, const float* inp, int N, int D) {
    
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int n = 0; n < N; n++) {
        const float* x = inp + n * D;
        float* y = out + n * D;
        
        // Step 1: Find maximum value for numerical stability
        float maxval = x[0];
        for (int d = 1; d < D; d++) {
            if (x[d] > maxval) {
                maxval = x[d];
            }
        }
        
        // Step 2: Compute exp(x - max) and sum
        float sum = 0.0f;
        for (int d = 0; d < D; d++) {
            y[d] = expf(x[d] - maxval);
            sum += y[d];
        }
        
        // Step 3: Normalize
        float inv_sum = 1.0f / sum;
        for (int d = 0; d < D; d++) {
            y[d] *= inv_sum;
        }
    }
}
