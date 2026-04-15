#include "utils.cuh"
#include "kernels/4_bank_conflicts.cuh"

int main() {
    int M = 256, N = 256, K = 256;
    benchmark_and_check([](void* A, void* B, float* C, int m, int n, int k) {
        run_bank_conflicts((float*)A, (float*)B, C, m, n, k);
    }, "4_bank_conflicts", M, N, K, false);
    return 0;
}
