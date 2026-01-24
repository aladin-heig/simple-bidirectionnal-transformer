/**
 * GELU Activation Function - OpenMP Parallelized Implementation
 * 
 * Element-wise operation, trivially parallel.
 */

#include "transformer.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#define GELU_SQRT_2_OVER_PI 0.7978845608028654f

/**
 * OpenMP-parallelized GELU activation forward pass
 */
void gelu_forward(float* out, const float* inp, int N) {
    
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int i = 0; i < N; i++) {
        float x = inp[i];
        
        // GELU approximation using tanh
        float cube = GELU_COEF * x * x * x;
        float inner = GELU_SQRT_2_OVER_PI * (x + cube);
        out[i] = 0.5f * x * (1.0f + tanhf(inner));
    }
}
