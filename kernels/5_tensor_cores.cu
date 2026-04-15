#include <mma.h>
using namespace nvcuda;

__global__ void matmul_tensor_cores(half* A, half* B, float* C, int M, int N, int K) {
    int lda = K;
    int ldb = N;
    int ldc = N;

    int row = blockIdx.y * 16;
    int col = blockIdx.x * 16;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    for (int i = 0; i < K; i += 16) {
        wmma::load_matrix_sync(a_frag, A + row * lda + i, lda);
        wmma::load_matrix_sync(b_frag, B + i * ldb + col, ldb);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    wmma::store_matrix_sync(C + row * ldc + col, c_frag, ldc, wmma::mem_row_major);
}

void run_tensor_cores(half* A, half* B, float* C, int M, int N, int K) {
    dim3 block(32);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    matmul_tensor_cores<<<grid, block>>>(A, B, C, M, N, K);
}



