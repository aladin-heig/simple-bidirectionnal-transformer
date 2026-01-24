/**
 * Transformer Block - Accelerated Implementation (OpenMP + CUDA)
 * 
 * Combines all operations into a single Transformer encoder block:
 * 
 * Architecture (Pre-LN variant, as in GPT-2):
 * ┌─────────────────────────────────────────────────────────────┐
 * │  x ──────────────────────────────┐                          │
 * │  │                               │ (residual)               │
 * │  ▼                               │                          │
 * │  LayerNorm1                      │                          │
 * │  │                               │                          │
 * │  ▼                               │                          │
 * │  Multi-Head Attention            │                          │
 * │  │                               │                          │
 * │  ▼                               ▼                          │
 * │  + ◄─────────────────────────────┘                          │
 * │  │                                                          │
 * │  x ──────────────────────────────┐                          │
 * │  │                               │ (residual)               │
 * │  ▼                               │                          │
 * │  LayerNorm2                      │                          │
 * │  │                               │                          │
 * │  ▼                               │                          │
 * │  FFN (Linear → GELU → Linear)    │                          │
 * │  │                               │                          │
 * │  ▼                               ▼                          │
 * │  + ◄─────────────────────────────┘                          │
 * │  │                                                          │
 * │  ▼                                                          │
 * │  output                                                     │
 * └─────────────────────────────────────────────────────────────┘
 * 
 * Acceleration:
 * - MatMul: cuBLAS (GPU) when USE_CUDA is defined, else OpenMP (CPU)
 * - LayerNorm, Softmax, GELU: OpenMP parallelized
 * - Attention core: OpenMP parallelized over batch/heads
 * - Residual adds: OpenMP parallelized
 */

#include "transformer.h"

#ifdef _OPENMP
#include <omp.h>
#endif

// Select matmul implementation based on build configuration
#ifdef USE_CUDA
#define MATMUL_FORWARD matmul_forward_cuda
#else
#define MATMUL_FORWARD matmul_forward
#endif

/**
 * Residual addition: out = a + b
 * Element-wise addition for residual connections
 * OpenMP parallelized for multi-core speedup
 */
static void residual_add(float* out, const float* a, const float* b, int N) {
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int i = 0; i < N; i++) {
        out[i] = a[i] + b[i];
    }
}

/**
 * Full Transformer Block forward pass
 * 
 * @param act      Activation buffers (input should be in act->input)
 * @param weights  Model weights
 * @param config   Model configuration
 */
void transformer_block_forward(TransformerActivations* act,
                               const TransformerWeights* weights,
                               const TransformerConfig* config) {
    
    int B = config->B;
    int T = config->T;
    int C = config->C;
    int NH = config->NH;
    
    int BTC = B * T * C;
    int BT4C = B * T * 4 * C;
    
    // =========================================================================
    // Step 1: Save input for residual connection
    // =========================================================================
    memcpy(act->residual1, act->input, BTC * sizeof(float));
    
    // =========================================================================
    // Step 2: LayerNorm 1
    // =========================================================================
    layernorm_forward(act->ln1_out, act->ln1_mean, act->ln1_rstd,
                      act->input, weights->ln1_gamma, weights->ln1_beta,
                      B, T, C);
    
    // =========================================================================
    // Step 3: Multi-Head Attention
    // =========================================================================
    attention_forward(act->attn_proj,
                      act->qkv, act->attn_scores, act->attn_probs, act->attn_out,
                      act->ln1_out,
                      weights->Wqkv, weights->bqkv,
                      weights->Wo, weights->bo,
                      B, T, C, NH);
    
    // =========================================================================
    // Step 4: Residual connection 1
    // =========================================================================
    residual_add(act->residual2, act->residual1, act->attn_proj, BTC);
    
    // =========================================================================
    // Step 5: LayerNorm 2
    // =========================================================================
    layernorm_forward(act->ln2_out, act->ln2_mean, act->ln2_rstd,
                      act->residual2, weights->ln2_gamma, weights->ln2_beta,
                      B, T, C);
    
    // =========================================================================
    // Step 6: Feed-Forward Network
    // =========================================================================
    
    // FFN Part 1: Linear (C -> 4*C) - GPU accelerated when USE_CUDA defined
    MATMUL_FORWARD(act->ffn_hidden, act->ln2_out, weights->W1, weights->b1,
                   B, T, C, 4 * C);
    
    // FFN Part 2: GELU activation
    gelu_forward(act->ffn_hidden, act->ffn_hidden, BT4C);
    
    // FFN Part 3: Linear (4*C -> C) - GPU accelerated when USE_CUDA defined
    MATMUL_FORWARD(act->ffn_out, act->ffn_hidden, weights->W2, weights->b2,
                   B, T, 4 * C, C);
    
    // =========================================================================
    // Step 7: Residual connection 2
    // =========================================================================
    residual_add(act->output, act->residual2, act->ffn_out, BTC);
}

// =============================================================================
// Memory Management
// =============================================================================

/**
 * Allocate weight matrices
 */
void alloc_weights(TransformerWeights* w, const TransformerConfig* cfg) {
    int C = cfg->C;
    
    // Attention weights
    w->Wqkv = (float*)calloc(C * 3 * C, sizeof(float));
    w->bqkv = (float*)calloc(3 * C, sizeof(float));
    w->Wo = (float*)calloc(C * C, sizeof(float));
    w->bo = (float*)calloc(C, sizeof(float));
    
    // FFN weights
    w->W1 = (float*)calloc(C * 4 * C, sizeof(float));
    w->b1 = (float*)calloc(4 * C, sizeof(float));
    w->W2 = (float*)calloc(4 * C * C, sizeof(float));
    w->b2 = (float*)calloc(C, sizeof(float));
    
    // LayerNorm parameters
    w->ln1_gamma = (float*)calloc(C, sizeof(float));
    w->ln1_beta = (float*)calloc(C, sizeof(float));
    w->ln2_gamma = (float*)calloc(C, sizeof(float));
    w->ln2_beta = (float*)calloc(C, sizeof(float));
    
    CHECK_ALLOC(w->Wqkv);
    CHECK_ALLOC(w->bqkv);
    CHECK_ALLOC(w->Wo);
    CHECK_ALLOC(w->bo);
    CHECK_ALLOC(w->W1);
    CHECK_ALLOC(w->b1);
    CHECK_ALLOC(w->W2);
    CHECK_ALLOC(w->b2);
    CHECK_ALLOC(w->ln1_gamma);
    CHECK_ALLOC(w->ln1_beta);
    CHECK_ALLOC(w->ln2_gamma);
    CHECK_ALLOC(w->ln2_beta);
}

/**
 * Allocate activation buffers
 */
void alloc_activations(TransformerActivations* act, const TransformerConfig* cfg) {
    int B = cfg->B;
    int T = cfg->T;
    int C = cfg->C;
    int NH = cfg->NH;
    
    // Main tensors
    act->input = (float*)calloc(B * T * C, sizeof(float));
    act->output = (float*)calloc(B * T * C, sizeof(float));
    
    // Residuals
    act->residual1 = (float*)calloc(B * T * C, sizeof(float));
    act->residual2 = (float*)calloc(B * T * C, sizeof(float));
    
    // LayerNorm outputs
    act->ln1_out = (float*)calloc(B * T * C, sizeof(float));
    act->ln2_out = (float*)calloc(B * T * C, sizeof(float));
    act->ln1_mean = (float*)calloc(B * T, sizeof(float));
    act->ln1_rstd = (float*)calloc(B * T, sizeof(float));
    act->ln2_mean = (float*)calloc(B * T, sizeof(float));
    act->ln2_rstd = (float*)calloc(B * T, sizeof(float));
    
    // Attention buffers
    act->qkv = (float*)calloc(B * T * 3 * C, sizeof(float));
    act->attn_scores = (float*)calloc(B * NH * T * T, sizeof(float));
    act->attn_probs = (float*)calloc(B * NH * T * T, sizeof(float));
    act->attn_out = (float*)calloc(B * T * C, sizeof(float));
    act->attn_proj = (float*)calloc(B * T * C, sizeof(float));
    
    // FFN buffers
    act->ffn_hidden = (float*)calloc(B * T * 4 * C, sizeof(float));
    act->ffn_out = (float*)calloc(B * T * C, sizeof(float));
    
    CHECK_ALLOC(act->input);
    CHECK_ALLOC(act->output);
    CHECK_ALLOC(act->residual1);
    CHECK_ALLOC(act->residual2);
    CHECK_ALLOC(act->ln1_out);
    CHECK_ALLOC(act->ln2_out);
    CHECK_ALLOC(act->ln1_mean);
    CHECK_ALLOC(act->ln1_rstd);
    CHECK_ALLOC(act->ln2_mean);
    CHECK_ALLOC(act->ln2_rstd);
    CHECK_ALLOC(act->qkv);
    CHECK_ALLOC(act->attn_scores);
    CHECK_ALLOC(act->attn_probs);
    CHECK_ALLOC(act->attn_out);
    CHECK_ALLOC(act->attn_proj);
    CHECK_ALLOC(act->ffn_hidden);
    CHECK_ALLOC(act->ffn_out);
}

/**
 * Free weight matrices
 */
void free_weights(TransformerWeights* w) {
    free(w->Wqkv);
    free(w->bqkv);
    free(w->Wo);
    free(w->bo);
    free(w->W1);
    free(w->b1);
    free(w->W2);
    free(w->b2);
    free(w->ln1_gamma);
    free(w->ln1_beta);
    free(w->ln2_gamma);
    free(w->ln2_beta);
}

/**
 * Free activation buffers
 */
void free_activations(TransformerActivations* act) {
    free(act->input);
    free(act->output);
    free(act->residual1);
    free(act->residual2);
    free(act->ln1_out);
    free(act->ln2_out);
    free(act->ln1_mean);
    free(act->ln1_rstd);
    free(act->ln2_mean);
    free(act->ln2_rstd);
    free(act->qkv);
    free(act->attn_scores);
    free(act->attn_probs);
    free(act->attn_out);
    free(act->attn_proj);
    free(act->ffn_hidden);
    free(act->ffn_out);
}

// =============================================================================
// Initialization Utilities
// =============================================================================

/**
 * Initialize with pseudo-random values using xorshift64
 * Values in range [-0.5, 0.5]
 */
void init_random(float* data, int N, uint64_t seed) {
    uint64_t state = seed;
    for (int i = 0; i < N; i++) {
        // xorshift64
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        uint64_t result = state * 0x2545F4914F6CDD1Dull;
        // Convert to float in [-0.5, 0.5]
        data[i] = ((result >> 32) / (float)UINT32_MAX) - 0.5f;
    }
}

/**
 * Initialize all elements to 1.0
 * Useful for LayerNorm gamma initialization
 */
void init_ones(float* data, int N) {
    for (int i = 0; i < N; i++) {
        data[i] = 1.0f;
    }
}

/**
 * Initialize all elements to 0.0
 * Useful for bias initialization
 */
void init_zeros(float* data, int N) {
    memset(data, 0, N * sizeof(float));
}

/**
 * Validate two tensors are approximately equal
 * Returns 1 if all elements match within tolerance, 0 otherwise
 */
int validate_tensors(const float* a, const float* b, int N, float tol, float* max_diff) {
    *max_diff = 0.0f;
    int mismatches = 0;
    
    for (int i = 0; i < N; i++) {
        float diff = fabsf(a[i] - b[i]);
        float rel = diff / fmaxf(fabsf(a[i]), 1e-6f);
        
        if (diff > *max_diff) {
            *max_diff = diff;
        }
        
        if (rel > tol && diff > 1e-6f) {
            mismatches++;
            if (mismatches <= 5) {
                printf("Mismatch at index %d: %.6f vs %.6f (diff=%.6e)\n", 
                       i, a[i], b[i], diff);
            }
        }
    }
    
    return (mismatches == 0) ? 1 : 0;
}
