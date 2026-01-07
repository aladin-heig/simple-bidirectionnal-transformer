/**
 * Multi-Head Bidirectional Attention - CPU Implementation
 * 
 * Implements scaled dot-product attention with multiple heads:
 * 
 * 1. Linear projections: Q, K, V = inp @ Wqkv + bqkv
 * 2. Split into heads: reshape (B, T, 3*C) -> 3 x (B, NH, T, HS)
 * 3. Attention scores: scores = Q @ K^T / sqrt(HS)
 * 4. Attention weights: probs = softmax(scores)  [bidirectional: no mask]
 * 5. Attention output: attn_out = probs @ V
 * 6. Concatenate heads and project: out = attn_out @ Wo + bo
 * 
 * Computational breakdown (~15-20% of total):
 * - QKV projection (matmul): major cost
 * - Q @ K^T: O(B * NH * T * T * HS) - quadratic in sequence length!
 * - softmax: O(B * NH * T * T)
 * - probs @ V: O(B * NH * T * T * HS)
 * - Output projection (matmul): major cost
 * 
 * Parallelization targets:
 * - Matmuls: cuBLAS
 * - Attention core (steps 3-5): custom CUDA kernel or Flash Attention
 */

#include "transformer.h"

/**
 * Multi-Head Attention forward pass
 * 
 * @param out          Final output (B, T, C)
 * @param qkv          Buffer for QKV projections (B, T, 3*C)
 * @param attn_scores  Buffer for attention scores (B, NH, T, T)
 * @param attn_probs   Buffer for attention probabilities (B, NH, T, T)
 * @param attn_out     Buffer for attention output before projection (B, T, C)
 * @param inp          Input tensor (B, T, C)
 * @param Wqkv         QKV weight matrix (C, 3*C)
 * @param bqkv         QKV bias (3*C)
 * @param Wo           Output projection weight (C, C)
 * @param bo           Output projection bias (C)
 * @param B            Batch size
 * @param T            Sequence length
 * @param C            Embedding dimension
 * @param NH           Number of attention heads
 */
void attention_forward(float* out, 
                       float* qkv, float* attn_scores, float* attn_probs, float* attn_out,
                       const float* inp,
                       const float* Wqkv, const float* bqkv,
                       const float* Wo, const float* bo,
                       int B, int T, int C, int NH) {
    
    int HS = C / NH;  // Head size
    float scale = 1.0f / sqrtf((float)HS);
    
    // =========================================================================
    // Step 1: QKV Projection
    // inp @ Wqkv + bqkv : (B*T, C) @ (C, 3*C) -> (B*T, 3*C)
    // =========================================================================
    // CUDA: Use cuBLAS sgemm
    // =========================================================================
    matmul_forward(qkv, inp, Wqkv, bqkv, B, T, C, 3 * C);
    
    // =========================================================================
    // Step 2-5: Multi-Head Attention Core
    // For each batch and head, compute attention independently
    // =========================================================================
    // CUDA: Can be done as batched matmul or custom kernel
    // OpenMP: Parallelize over b and h
    // =========================================================================
    
    // =========================================================================
    // PARALLELIZATION TARGET: OpenMP
    // Add: #pragma omp parallel for collapse(2) schedule(static)
    // =========================================================================
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            
            // -----------------------------------------------------------------
            // Step 2: Extract Q, K, V for this head
            // QKV layout: (B, T, 3, NH, HS) stored as (B, T, 3*C)
            // We need to access Q[b, :, h, :], K[b, :, h, :], V[b, :, h, :]
            // -----------------------------------------------------------------
            
            // Pointers into qkv buffer for this batch
            // qkv layout: [B, T, 3*C] where 3*C = [Q_all_heads | K_all_heads | V_all_heads]
            // Actually stored as: [B, T, 3, NH, HS] -> [B, T, (Q_h0, Q_h1, ..., K_h0, K_h1, ..., V_h0, ...)]
            
            // -----------------------------------------------------------------
            // Step 3: Compute attention scores: Q @ K^T / sqrt(HS)
            // Q: (T, HS), K: (T, HS) -> scores: (T, T)
            // -----------------------------------------------------------------
            float* scores = attn_scores + (b * NH + h) * T * T;
            
            for (int i = 0; i < T; i++) {
                for (int j = 0; j < T; j++) {
                    float sum = 0.0f;
                    
                    for (int k = 0; k < HS; k++) {
                        // Q[b, i, h, k]: in qkv at position [b, i, 0*C + h*HS + k]
                        // K[b, j, h, k]: in qkv at position [b, j, 1*C + h*HS + k]
                        int q_idx = b * T * 3 * C + i * 3 * C + 0 * C + h * HS + k;
                        int k_idx = b * T * 3 * C + j * 3 * C + 1 * C + h * HS + k;
                        sum += qkv[q_idx] * qkv[k_idx];
                    }
                    
                    scores[i * T + j] = sum * scale;
                }
            }
            
            // -----------------------------------------------------------------
            // Step 4: Softmax over keys (last dimension)
            // Bidirectional attention: no causal mask
            // -----------------------------------------------------------------
            softmax_forward(attn_probs + (b * NH + h) * T * T, 
                           scores, T, T);
            
            // -----------------------------------------------------------------
            // Step 5: Weighted sum of values: probs @ V
            // probs: (T, T), V: (T, HS) -> out: (T, HS)
            // -----------------------------------------------------------------
            float* probs = attn_probs + (b * NH + h) * T * T;
            
            for (int i = 0; i < T; i++) {
                for (int k = 0; k < HS; k++) {
                    float sum = 0.0f;
                    
                    for (int j = 0; j < T; j++) {
                        // V[b, j, h, k]: in qkv at position [b, j, 2*C + h*HS + k]
                        int v_idx = b * T * 3 * C + j * 3 * C + 2 * C + h * HS + k;
                        sum += probs[i * T + j] * qkv[v_idx];
                    }
                    
                    // Store in attn_out: (B, T, C) = (B, T, NH, HS)
                    // attn_out[b, i, h, k] = attn_out[b * T * C + i * C + h * HS + k]
                    attn_out[b * T * C + i * C + h * HS + k] = sum;
                }
            }
        }
    }
    
    // =========================================================================
    // Step 6: Output projection
    // attn_out @ Wo + bo : (B*T, C) @ (C, C) -> (B*T, C)
    // =========================================================================
    // CUDA: Use cuBLAS sgemm
    // =========================================================================
    matmul_forward(out, attn_out, Wo, bo, B, T, C, C);
}
