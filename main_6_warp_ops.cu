#include "utils.cuh"
#include "kernels/6_warp_ops.cuh"

int main() {
    int M = 256, N = 256, K = 256;
    benchmark_and_check([](void* A, void* B, float* C, int m, int n, int k) {
        run_warp_ops((float*)A, (float*)B, C, m, n, k);
    }, "6_warp_ops", M, N, K, false);
    return 0;
}
