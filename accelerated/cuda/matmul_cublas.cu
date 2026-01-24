/**
 * Matrix Multiplication - cuBLAS GPU Implementation
 * 
 * Replaces the naive CPU matmul with highly optimized cuBLAS sgemm.
 * This is the primary acceleration target (98.36% of original execution time).
 * 
 * Operation: out = inp @ weight + bias
 * - inp:    (M, K) where M = B*T
 * - weight: (K, N)
 * - bias:   (N) or NULL
 * - out:    (M, N)
 * 
 * cuBLAS uses column-major ordering, so we compute:
 *   C = alpha * A * B + beta * C
 * as: C^T = alpha * B^T * A^T + beta * C^T
 * 
 * This allows us to keep row-major data layout while using cuBLAS.
 */

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>

// Global cuBLAS handle (initialized once)
static cublasHandle_t cublas_handle = NULL;
static int cublas_initialized = 0;

// Device memory pointers (persistent to avoid repeated allocations)
static float* d_inp = NULL;
static float* d_weight = NULL;
static float* d_out = NULL;
static float* d_bias = NULL;
static size_t d_inp_size = 0;
static size_t d_weight_size = 0;
static size_t d_out_size = 0;
static size_t d_bias_size = 0;

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, status); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

/**
 * CUDA kernel to add bias to each row of the output matrix
 * out[i,j] += bias[j] for all i
 */
__global__ void add_bias_kernel(float* out, const float* bias, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        int j = idx % N;  // column index
        out[idx] += bias[j];
    }
}

extern "C" {

/**
 * Initialize cuBLAS - call once at program start
 */
void cublas_init(void) {
    if (!cublas_initialized) {
        CUBLAS_CHECK(cublasCreate(&cublas_handle));
        cublas_initialized = 1;
    }
}

/**
 * Cleanup cuBLAS resources - call at program end
 */
void cublas_cleanup(void) {
    if (d_inp) { cudaFree(d_inp); d_inp = NULL; }
    if (d_weight) { cudaFree(d_weight); d_weight = NULL; }
    if (d_out) { cudaFree(d_out); d_out = NULL; }
    if (d_bias) { cudaFree(d_bias); d_bias = NULL; }
    d_inp_size = d_weight_size = d_out_size = d_bias_size = 0;
    
    if (cublas_initialized) {
        cublasDestroy(cublas_handle);
        cublas_initialized = 0;
    }
}

/**
 * GPU-accelerated matrix multiplication using cuBLAS
 * 
 * Computes: out = inp @ weight + bias
 * 
 * @param out         Output matrix (M, N)
 * @param inp         Input matrix (M, K)
 * @param weight      Weight matrix (K, N)
 * @param bias        Bias vector (N) or NULL
 * @param B           Batch size
 * @param T           Sequence length
 * @param in_features  Input features (K)
 * @param out_features Output features (N)
 */
void matmul_forward_cuda(float* out, const float* inp, const float* weight, 
                         const float* bias, int B, int T, int in_features, int out_features) {
    
    if (!cublas_initialized) {
        cublas_init();
    }
    
    int M = B * T;
    int K = in_features;
    int N = out_features;
    
    size_t inp_bytes = M * K * sizeof(float);
    size_t weight_bytes = K * N * sizeof(float);
    size_t out_bytes = M * N * sizeof(float);
    size_t bias_bytes = N * sizeof(float);
    
    // Allocate/reallocate device memory if needed
    if (inp_bytes > d_inp_size) {
        if (d_inp) cudaFree(d_inp);
        CUDA_CHECK(cudaMalloc(&d_inp, inp_bytes));
        d_inp_size = inp_bytes;
    }
    if (weight_bytes > d_weight_size) {
        if (d_weight) cudaFree(d_weight);
        CUDA_CHECK(cudaMalloc(&d_weight, weight_bytes));
        d_weight_size = weight_bytes;
    }
    if (out_bytes > d_out_size) {
        if (d_out) cudaFree(d_out);
        CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
        d_out_size = out_bytes;
    }
    if (bias != NULL && bias_bytes > d_bias_size) {
        if (d_bias) cudaFree(d_bias);
        CUDA_CHECK(cudaMalloc(&d_bias, bias_bytes));
        d_bias_size = bias_bytes;
    }
    
    // Copy input data to device
    CUDA_CHECK(cudaMemcpy(d_inp, inp, inp_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, weight, weight_bytes, cudaMemcpyHostToDevice));
    
    // Perform matrix multiplication using cuBLAS
    // We want: out = inp @ weight (row-major)
    // cuBLAS is column-major, so we compute: out^T = weight^T @ inp^T
    // This is equivalent to: cublasSgemm with transposed interpretation
    //
    // Actually, for row-major C = A * B:
    // We call cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N)
    
    float alpha = 1.0f;
    float beta = 0.0f;
    
    CUBLAS_CHECK(cublasSgemm(cublas_handle,
                             CUBLAS_OP_N,    // op(B) = B (weight)
                             CUBLAS_OP_N,    // op(A) = A (inp)
                             N,              // rows of op(B) and C
                             M,              // cols of op(A) and C
                             K,              // cols of op(B), rows of op(A)
                             &alpha,
                             d_weight, N,    // B, ldb
                             d_inp, K,       // A, lda
                             &beta,
                             d_out, N));     // C, ldc
    
    // Add bias if present
    if (bias != NULL) {
        CUDA_CHECK(cudaMemcpy(d_bias, bias, bias_bytes, cudaMemcpyHostToDevice));
        
        int total_elements = M * N;
        int block_size = 256;
        int num_blocks = (total_elements + block_size - 1) / block_size;
        
        add_bias_kernel<<<num_blocks, block_size>>>(d_out, d_bias, M, N);
        CUDA_CHECK(cudaGetLastError());
    }
    
    // Copy result back to host
    CUDA_CHECK(cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost));
}

} // extern "C"
