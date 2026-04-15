__global__ void matmul_warp_ops(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * 32 + threadIdx.y;
    int col = blockIdx.x * 32 + threadIdx.x;

    float sum = 0.0f;
    for (int t = 0; t < K; t += 32) {
        float a_val = (row < M && t + threadIdx.x < K) ? A[row * K + t + threadIdx.x] : 0.0f;

        for (int i = 0; i < 32; ++i) {
            float a_shfl = __shfl_sync(0xffffffff, a_val, i);
            float b_val = (t + i < K && col < N) ? B[(t + i) * N + col] : 0.0f;
            sum += a_shfl * b_val;
        }
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

void run_warp_ops(float* A, float* B, float* C, int M, int N, int K) {
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    matmul_warp_ops<<<grid, block>>>(A, B, C, M, N, K);
}


