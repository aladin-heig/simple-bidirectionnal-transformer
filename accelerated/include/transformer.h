/**
 * Transformer Block Implementation in C
 * For hardware acceleration project (OpenMP + CUDA)
 * 
 * Architecture: Single Transformer Encoder Block
 * - LayerNorm -> Multi-Head Bidirectional Attention -> Residual
 * - LayerNorm -> Feed-Forward Network (GELU) -> Residual
 */

#ifndef TRANSFORMER_H
#define TRANSFORMER_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// Configuration
// =============================================================================

typedef struct {
    int B;      // Batch size
    int T;      // Sequence length (number of tokens)
    int C;      // Embedding dimension (channels)
    int NH;     // Number of attention heads
    int HS;     // Head size (C / NH)
} TransformerConfig;

// Default configuration for benchmarking
#define DEFAULT_B   8
#define DEFAULT_T   128
#define DEFAULT_C   768
#define DEFAULT_NH  12

// =============================================================================
// Weights Structure
// =============================================================================

typedef struct {
    // Attention weights
    float* Wqkv;        // (C, 3*C) - Combined Q, K, V projection
    float* bqkv;        // (3*C)    - Combined Q, K, V bias
    float* Wo;          // (C, C)   - Output projection
    float* bo;          // (C)      - Output projection bias
    
    // Feed-Forward Network weights
    float* W1;          // (C, 4*C) - First linear layer (expansion)
    float* b1;          // (4*C)    - First bias
    float* W2;          // (4*C, C) - Second linear layer (contraction)
    float* b2;          // (C)      - Second bias
    
    // LayerNorm parameters
    float* ln1_gamma;   // (C)      - LayerNorm 1 scale
    float* ln1_beta;    // (C)      - LayerNorm 1 shift
    float* ln2_gamma;   // (C)      - LayerNorm 2 scale
    float* ln2_beta;    // (C)      - LayerNorm 2 shift
} TransformerWeights;

// =============================================================================
// Activation Buffers (pre-allocated for efficiency)
// =============================================================================

typedef struct {
    // Input/Output
    float* input;       // (B, T, C)
    float* output;      // (B, T, C)
    
    // Residual connections
    float* residual1;   // (B, T, C)
    float* residual2;   // (B, T, C)
    
    // LayerNorm outputs
    float* ln1_out;     // (B, T, C)
    float* ln2_out;     // (B, T, C)
    float* ln1_mean;    // (B, T)
    float* ln1_rstd;    // (B, T)
    float* ln2_mean;    // (B, T)
    float* ln2_rstd;    // (B, T)
    
    // Attention intermediates
    float* qkv;         // (B, T, 3*C)
    float* q;           // (B, NH, T, HS) - pointer into qkv, reshaped
    float* k;           // (B, NH, T, HS) - pointer into qkv, reshaped
    float* v;           // (B, NH, T, HS) - pointer into qkv, reshaped
    float* attn_scores; // (B, NH, T, T)  - Q @ K^T / sqrt(HS)
    float* attn_probs;  // (B, NH, T, T)  - softmax(attn_scores)
    float* attn_out;    // (B, T, C)      - attention output before projection
    float* attn_proj;   // (B, T, C)      - after output projection
    
    // FFN intermediates
    float* ffn_hidden;  // (B, T, 4*C)    - after first linear + GELU
    float* ffn_out;     // (B, T, C)      - after second linear
} TransformerActivations;

// =============================================================================
// Function Prototypes - Core Operations
// =============================================================================

#ifdef USE_CUDA
// CUDA/cuBLAS acceleration functions
void cublas_init(void);
void cublas_cleanup(void);
void matmul_forward_cuda(float* out, const float* inp, const float* weight, 
                         const float* bias, int B, int T, int in_features, int out_features);
#endif

// Matrix multiplication: out = inp @ weight + bias
// inp: (B*T, in_features), weight: (in_features, out_features), bias: (out_features)
// out: (B*T, out_features)
void matmul_forward(float* out, const float* inp, const float* weight, 
                    const float* bias, int B, int T, int in_features, int out_features);

// Layer Normalization
// inp: (B, T, C), out: (B, T, C), mean: (B*T), rstd: (B*T)
void layernorm_forward(float* out, float* mean, float* rstd,
                       const float* inp, const float* gamma, const float* beta,
                       int B, int T, int C);

// Softmax (applied to last dimension)
// inp: (N, D), out: (N, D) - applies softmax over D for each of N rows
void softmax_forward(float* out, const float* inp, int N, int D);

// GELU activation (element-wise)
// inp: (N), out: (N)
void gelu_forward(float* out, const float* inp, int N);

// Multi-Head Bidirectional Attention
// inp: (B, T, C) - input embeddings
// out: (B, T, C) - attention output
void attention_forward(float* out, 
                       float* qkv, float* attn_scores, float* attn_probs, float* attn_out,
                       const float* inp,
                       const float* Wqkv, const float* bqkv,
                       const float* Wo, const float* bo,
                       int B, int T, int C, int NH);

// Full Transformer Block
void transformer_block_forward(TransformerActivations* act,
                               const TransformerWeights* weights,
                               const TransformerConfig* config);

// =============================================================================
// Utility Functions
// =============================================================================

// Memory allocation
void alloc_weights(TransformerWeights* w, const TransformerConfig* cfg);
void alloc_activations(TransformerActivations* act, const TransformerConfig* cfg);
void free_weights(TransformerWeights* w);
void free_activations(TransformerActivations* act);

// Initialization
void init_random(float* data, int N, uint64_t seed);
void init_ones(float* data, int N);
void init_zeros(float* data, int N);

// Validation
int validate_tensors(const float* a, const float* b, int N, float tol, float* max_diff);

// =============================================================================
// Helper Macros
// =============================================================================

#define IDX2(i, j, stride) ((i) * (stride) + (j))
#define IDX3(i, j, k, s1, s2) ((i) * (s1) * (s2) + (j) * (s2) + (k))
#define IDX4(i, j, k, l, s1, s2, s3) ((i) * (s1) * (s2) * (s3) + (j) * (s2) * (s3) + (k) * (s3) + (l))

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

#define CHECK_ALLOC(ptr) do { \
    if ((ptr) == NULL) { \
        fprintf(stderr, "Memory allocation failed at %s:%d\n", __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

// =============================================================================
// Constants
// =============================================================================

#define EPSILON 1e-5f
#define GELU_COEF 0.044715f

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#endif // TRANSFORMER_H
