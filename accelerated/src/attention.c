/**
 * Multi-Head Bidirectional Attention - OpenMP Parallelized Implementation
 * 
 * Parallelizes over batch and attention heads using collapse(2).
 */

#include "transformer.h"

#ifdef _OPENMP
#include <omp.h>
#endif

// Forward declaration for matmul (CPU or CUDA version will be linked)
void matmul_forward(float* out, const float* inp, const float* weight, 
                    const float* bias, int B, int T, int in_features, int out_features);

#ifdef USE_CUDA
// CUDA version declaration
extern void matmul_forward_cuda(float* out, const float* inp, const float* weight, 
                                const float* bias, int B, int T, int in_features, int out_features);
#define MATMUL_FORWARD matmul_forward_cuda
#else
#define MATMUL_FORWARD matmul_forward
#endif

/**
 * OpenMP-parallelized Multi-Head Attention forward pass
 */
void attention_forward(float* out, 
                       float* qkv, float* attn_scores, float* attn_probs, float* attn_out,
                       const float* inp,
                       const float* Wqkv, const float* bqkv,
                       const float* Wo, const float* bo,
                       int B, int T, int C, int NH) {
    
    int HS = C / NH;
    float scale = 1.0f / sqrtf((float)HS);
    
    // Step 1: QKV Projection (use CUDA if available)
    MATMUL_FORWARD(qkv, inp, Wqkv, bqkv, B, T, C, 3 * C);
    
    // Steps 2-5: Multi-Head Attention Core
    // Parallelize over batch and heads
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static)
    #endif
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            
            // Step 3: Compute attention scores: Q @ K^T / sqrt(HS)
            float* scores = attn_scores + (b * NH + h) * T * T;
            
            for (int i = 0; i < T; i++) {
                for (int j = 0; j < T; j++) {
                    float sum = 0.0f;
                    
                    for (int k = 0; k < HS; k++) {
                        int q_idx = b * T * 3 * C + i * 3 * C + 0 * C + h * HS + k;
                        int k_idx = b * T * 3 * C + j * 3 * C + 1 * C + h * HS + k;
                        sum += qkv[q_idx] * qkv[k_idx];
                    }
                    
                    scores[i * T + j] = sum * scale;
                }
            }
            
            // Step 4: Softmax over keys
            softmax_forward(attn_probs + (b * NH + h) * T * T, scores, T, T);
            
            // Step 5: Weighted sum of values: probs @ V
            float* probs = attn_probs + (b * NH + h) * T * T;
            
            for (int i = 0; i < T; i++) {
                for (int k = 0; k < HS; k++) {
                    float sum = 0.0f;
                    
                    for (int j = 0; j < T; j++) {
                        int v_idx = b * T * 3 * C + j * 3 * C + 2 * C + h * HS + k;
                        sum += probs[i * T + j] * qkv[v_idx];
                    }
                    
                    attn_out[b * T * C + i * C + h * HS + k] = sum;
                }
            }
        }
    }
    
    // Step 6: Output projection (use CUDA if available)
    MATMUL_FORWARD(out, attn_out, Wo, bo, B, T, C, C);
}
