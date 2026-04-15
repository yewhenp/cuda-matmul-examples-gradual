#include <cuda.h>
#include <stdio.h>

__global__ void matmul_tma(__grid_constant__ const CUtensorMap tmaA,
                           __grid_constant__ const CUtensorMap tmaB,
                           float* C, int M, int N, int K) {
    __shared__ __align__(128) float sA[32][32];
    __shared__ __align__(128) float sB[32][32];
    __shared__ __align__(8) uint64_t bar;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 32 + tx;

    if (tid == 0) {
        uint32_t bar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
        asm volatile("mbarrier.init.shared.b64 [%0], 1;" : : "r"(bar_ptr));
    }
    __syncthreads();

    int row_start = blockIdx.y * 32;
    int col_start = blockIdx.x * 32;

    float sum = 0.0f;

    for (int k = 0; k < K; k += 32) {
        if (tid == 0) {
            uint32_t bar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
            // Expect 2 chunks of 32x32 floats
            uint32_t bytes = static_cast<uint32_t>(32 * 32 * sizeof(float) * 2);
            asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                         : : "r"(bar_ptr), "r"(bytes));

            // TMA Load A (M=row, K=col): dims are {fastest=K, slowest=M}. So coord is {k, row_start}
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                " [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(sA))),
                  "l"(&tmaA),
                  "r"(k), "r"(row_start),
                  "r"(bar_ptr)
                : "memory"
            );

            // TMA Load B (K=row, N=col): dims are {fastest=N, slowest=K}. So coord is {col_start, k}
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                " [%0], [%1, {%2, %3}], [%4];"
                :
                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(sB))),
                  "l"(&tmaB),
                  "r"(col_start), "r"(k),
                  "r"(bar_ptr)
                : "memory"
            );

            uint64_t state;
            asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar_ptr));

            uint32_t phase = static_cast<uint32_t>((state >> 62) & 1);
            asm volatile(
                "{\n\t"
                ".reg .pred p;\n\t"
                "waitLoop:\n\t"
                "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n\t"
                "@!p bra waitLoop;\n\t"
                "}"
                : : "r"(bar_ptr), "r"(phase)
            );
        }
        __syncthreads(); // all threads wait for data to be visible

        for (int i = 0; i < 32; ++i) {
            sum += sA[ty][i] * sB[i][tx];
        }
        __syncthreads(); // wait before next load overwrites SMEM
    }

    if (row_start + ty < M && col_start + tx < N) {
        C[(row_start + ty) * N + (col_start + tx)] = sum;
    }
}

void run_tma(float* A, float* B, float* C, int M, int N, int K) {
    cuInit(0);
    CUtensorMap tmaA, tmaB;

    // A: row-major [M, K]. Fastest dim is 0 (K), slower is 1 (M)
    uint64_t sizeA[2] = {static_cast<uint64_t>(K), static_cast<uint64_t>(M)};
    uint64_t strideA[1] = {static_cast<uint64_t>(K * sizeof(float))};
    uint32_t boxA[2] = {32, 32};
    uint32_t elemA[2] = {1, 1};

    CUresult resA = cuTensorMapEncodeTiled(
        &tmaA, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, A, sizeA, strideA, boxA, elemA,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );

    // B: row-major [K, N]. Fastest dim is 0 (N), slower is 1 (K)
    uint64_t sizeB[2] = {static_cast<uint64_t>(N), static_cast<uint64_t>(K)};
    uint64_t strideB[1] = {static_cast<uint64_t>(N * sizeof(float))};
    uint32_t boxB[2] = {32, 32};
    uint32_t elemB[2] = {1, 1};

    CUresult resB = cuTensorMapEncodeTiled(
        &tmaB, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, B, sizeB, strideB, boxB, elemB,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );

    if (resA != CUDA_SUCCESS || resB != CUDA_SUCCESS) {
        static bool not_supported_printed = false;
        if (!not_supported_printed) {
            printf("cuTensorMapEncodeTiled failed! Error %d. TMA is only supported on Hopper (sm_90) and above.\n", resA);
            not_supported_printed = true;
        }
        return;
    }

    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    matmul_tma<<<grid, block>>>(tmaA, tmaB, C, M, N, K);
}


