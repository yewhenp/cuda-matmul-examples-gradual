#include "utils.cuh"
#include "kernels/5_tensor_cores.cuh"

int main() {
    int M = 256, N = 256, K = 256;
    benchmark_and_check([](void* A, void* B, float* C, int m, int n, int k) {
        run_tensor_cores((half*)A, (half*)B, C, m, n, k);
    }, "5_tensor_cores", M, N, K, true);
    return 0;
}
