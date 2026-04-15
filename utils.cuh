#pragma once
#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

inline void host_matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

inline bool check_correctness(const float* C_host, const float* C_device, int M, int N) {
    bool correct = true;
    for (int i = 0; i < M * N; ++i) {
        if (std::abs(C_host[i] - C_device[i]) > 0.1f) {
            std::cout << "Mismatch at " << i << ": host=" << C_host[i] << " != device=" << C_device[i] << std::endl;
            correct = false;
            break;
        }
    }
    if (correct) {
        std::cout << "Correctness check passed!" << std::endl;
    }
    return correct;
}

inline void init_matrices(float* A, float* B, half* A_h, half* B_h, int M, int N, int K) {
    for (int i = 0; i < M * K; ++i) {
        float val = static_cast<float>(rand()) / RAND_MAX;
        A[i] = val;
        if (A_h) A_h[i] = __float2half(val);
    }
    for (int i = 0; i < K * N; ++i) {
        float val = static_cast<float>(rand()) / RAND_MAX;
        B[i] = val;
        if (B_h) B_h[i] = __float2half(val);
    }
}

template<typename Func>
inline void benchmark_and_check(Func run_func, const char* name, int M, int N, int K, bool use_half = false) {
    size_t size_A = M * K * sizeof(float);
    size_t size_B = K * N * sizeof(float);
    size_t size_C = M * N * sizeof(float);

    std::vector<float> h_A(M * K), h_B(K * N), h_C(M * N, 0), h_C_ref(M * N, 0);
    std::vector<half> h_A_h(M * K), h_B_h(K * N);

    init_matrices(h_A.data(), h_B.data(), h_A_h.data(), h_B_h.data(), M, N, K);
    host_matmul(h_A.data(), h_B.data(), h_C_ref.data(), M, N, K);

    float *d_A, *d_B, *d_C;
    half *d_A_h, *d_B_h;
    cudaMalloc(&d_A, size_A);
    cudaMalloc(&d_B, size_B);
    cudaMalloc(&d_C, size_C);
    cudaMalloc(&d_A_h, M * K * sizeof(half));
    cudaMalloc(&d_B_h, K * N * sizeof(half));

    cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice);
    cudaMemcpy(d_A_h, h_A_h.data(), M * K * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B_h, h_B_h.data(), K * N * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemset(d_C, 0, size_C);

    run_func((void*)(use_half ? (void*)d_A_h : (void*)d_A), 
             (void*)(use_half ? (void*)d_B_h : (void*)d_B), d_C, M, N, K);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C.data(), d_C, size_C, cudaMemcpyDeviceToHost);
    std::cout << "--- " << name << " ---" << std::endl;
    check_correctness(h_C_ref.data(), h_C.data(), M, N);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    int iters = 100;
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) {
        run_func((void*)(use_half ? (void*)d_A_h : (void*)d_A), 
                 (void*)(use_half ? (void*)d_B_h : (void*)d_B), d_C, M, N, K);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= iters;

    double flops = 2.0 * M * N * K;
    double tflops = (flops / (ms / 1000.0)) / 1e12;

    std::cout << "Time: " << ms << " ms" << std::endl;
    std::cout << "Performance: " << tflops << " TFLOPS" << std::endl << std::endl;

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    cudaFree(d_A_h); cudaFree(d_B_h);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}
