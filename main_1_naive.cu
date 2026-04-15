#include "utils.cuh"
#include "kernels/1_naive.cuh"

int main() {
    int M = 256, N = 256, K = 256;
    benchmark_and_check([](void* A, void* B, float* C, int m, int n, int k) {
        run_naive((float*)A, (float*)B, C, m, n, k);
    }, "1_naive", M, N, K, false);
    return 0;
}
