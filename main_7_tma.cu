#include "utils.cuh"
#include "kernels/7_tma.cuh"

int main() {
    int M = 256, N = 256, K = 256;
    benchmark_and_check([](void* A, void* B, float* C, int m, int n, int k) {
        run_tma((float*)A, (float*)B, C, m, n, k);
    }, "7_tma", M, N, K, false);
    return 0;
}
