__global__ void matmul_bank_conflicts(float* A, float* B, float* C, int M, int N, int K) {
    __shared__ float sA[33][32];
    __shared__ float sB[33][32];

    int tx = threadIdx.x; int ty = threadIdx.y;
    int col = blockIdx.x * 32 + tx;
    int row = blockIdx.y * 32 + ty;

    float sum = 0.0f;
    for (int t = 0; t < (K + 31) / 32; ++t) {
        if (row < M && t * 32 + tx < K) sA[ty][tx] = A[row * K + t * 32 + tx];
        else sA[ty][tx] = 0.0f;

        if (t * 32 + ty < K && col < N) sB[ty][tx] = B[(t * 32 + ty) * N + col];
        else sB[ty][tx] = 0.0f;

        __syncthreads();

        for (int i = 0; i < 32; ++i) {
            sum += sA[ty][i] * sB[i][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

void run_bank_conflicts(float* A, float* B, float* C, int M, int N, int K) {
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    matmul_bank_conflicts<<<grid, block>>>(A, B, C, M, N, K);
}

