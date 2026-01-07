/**
 * GELU Activation Function - CPU Implementation
 * 
 * GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 * 
 * This is the Gaussian Error Linear Unit activation, commonly used in
 * Transformer models (BERT, GPT, etc.) instead of ReLU.
 * 
 * Computational cost: ~3-5% of total Transformer time
 * 
 * Properties:
 * - Smooth, non-monotonic activation
 * - Approximates the expected value of input under Gaussian mask
 * - Better gradient flow than ReLU
 * 
 * Parallelization targets:
 * - OpenMP: trivially parallel (element-wise)
 * - CUDA: simple kernel, one thread per element
 */

#include "transformer.h"

// Precomputed constant for efficiency
#define GELU_SQRT_2_OVER_PI 0.7978845608028654f  // sqrt(2/pi)

/**
 * GELU activation forward pass (tanh approximation)
 * 
 * @param out  Output tensor (N)
 * @param inp  Input tensor (N)
 * @param N    Number of elements
 */
void gelu_forward(float* out, const float* inp, int N) {
    
    // =========================================================================
    // PARALLELIZATION TARGET: OpenMP
    // Add: #pragma omp parallel for schedule(static)
    // Perfectly parallel - no dependencies between elements
    // =========================================================================
    for (int i = 0; i < N; i++) {
        float x = inp[i];
        
        // GELU approximation using tanh
        // GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x³)))
        float cube = GELU_COEF * x * x * x;
        float inner = GELU_SQRT_2_OVER_PI * (x + cube);
        out[i] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

/**
 * Alternative: Exact GELU using error function
 * GELU(x) = x * Φ(x) = x * 0.5 * (1 + erf(x / sqrt(2)))
 * 
 * Slightly more accurate but slower due to erf() call.
 * Uncomment to use exact version.
 */
/*
void gelu_forward_exact(float* out, const float* inp, int N) {
    const float inv_sqrt2 = 0.7071067811865476f;  // 1/sqrt(2)
    
    for (int i = 0; i < N; i++) {
        float x = inp[i];
        out[i] = 0.5f * x * (1.0f + erff(x * inv_sqrt2));
    }
}
*/
