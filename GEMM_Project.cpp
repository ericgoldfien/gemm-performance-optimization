// GEMM_Project.cpp : This file contains the 'main' function. Program execution begins and ends there.
//

#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <algorithm>
#include <immintrin.h>
#include <cmath>
#include <functional>
#include <numeric>
#include <iomanip>
#include <limits>

using namespace std;

// GEMM Performance Optimization Experiments
//
// Implements several matrix multiplication strategies to evaluate
// performance improvements from loop reordering, SIMD vectorization,
// fused multiply-add instructions, and register blocking.
//
// All implementations use row-major matrix storage and overwrite
// the output matrix C on each invocation.
//
// Target architecture: x86-64 with AVX2 and FMA support.
// Data type: double precision (float64).


// Standard matrix multiplication using the conventional i-j-k loop ordering.
// Computes each output element independently using a dot product between
// a row of A and a column of B. Simple baseline implementation, but has
// poor cache locality when accessing columns of row-major matrix B.
void gemm_naive(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    int M, int K, int N)
{
    fill(C.begin(), C.end(), 0.0);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double sum = 0.0;

            for (int k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}


// Optimized matrix multiplication using i-k-j loop ordering.
// Improves cache locality by accessing rows of B and C sequentially.
// Reuses each loaded element of A across the output row, reducing
// redundant memory accesses.
void gemm_ikj(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    int M, int K, int N)
{
    fill(C.begin(), C.end(), 0.0);

    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            double a = A[i * K + k];

            for (int j = 0; j < N; ++j) {
                C[i * N + j] += a * B[k * N + j];
            }
        }
    }
}


// SIMD-optimized matrix multiplication using AVX2 and FMA instructions.
// Processes four double-precision elements simultaneously using 256-bit
// vector registers. Uses fused multiply-add operations to improve
// computational throughput, with scalar handling for remaining columns.
void gemm_avx2(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    int M, int K, int N)
{
    fill(C.begin(), C.end(), 0.0);

    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {

            __m256d a = _mm256_set1_pd(A[i * K + k]);

            int j = 0;

            for (; j + 3 < N; j += 4) {
                __m256d b = _mm256_loadu_pd(
                    &B[k * N + j]);

                __m256d c = _mm256_loadu_pd(
                    &C[i * N + j]);

                c = _mm256_fmadd_pd(a, b, c);

                _mm256_storeu_pd(&C[i * N + j], c);
            }

            for (; j < N; ++j) {
                C[i * N + j] +=
                    A[i * K + k] * B[k * N + j];
            }
        }
    }
}


// Register-blocked matrix multiplication using two AVX2 accumulators.
// Computes eight output columns simultaneously while maintaining partial
// results in CPU registers throughout the inner K loop. Reduces repeated
// memory reads and writes to the output matrix.
void gemm_avx2_1x8(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    int M, int K, int N)
{
    fill(C.begin(), C.end(), 0.0);

    for (int i = 0; i < M; ++i) {
        int j = 0;

        for (; j + 7 < N; j += 8) {

            __m256d c0 = _mm256_setzero_pd();
            __m256d c1 = _mm256_setzero_pd();

            for (int k = 0; k < K; ++k) {
                __m256d a = _mm256_set1_pd(A[i * K + k]);

                __m256d b0 = _mm256_loadu_pd(
                    &B[k * N + j]);

                __m256d b1 = _mm256_loadu_pd(
                    &B[k * N + j + 4]);

                c0 = _mm256_fmadd_pd(a, b0, c0);
                c1 = _mm256_fmadd_pd(a, b1, c1);
            }

            _mm256_storeu_pd(&C[i * N + j], c0);
            _mm256_storeu_pd(&C[i * N + j + 4], c1);
        }

        for (; j < N; ++j) {
            double sum = 0.0;

            for (int k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}


// Register-blocked matrix multiplication using three AVX2 accumulators.
// Computes twelve output columns simultaneously, increasing instruction-
// level parallelism and reducing loop overhead. Keeps intermediate results
// in CPU registers until accumulation is complete.
void gemm_avx2_1x12(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    int M, int K, int N)
{
    fill(C.begin(), C.end(), 0.0);

    for (int i = 0; i < M; ++i) {
        int j = 0;

        for (; j + 11 < N; j += 12) {

            __m256d c0 = _mm256_setzero_pd();
            __m256d c1 = _mm256_setzero_pd();
            __m256d c2 = _mm256_setzero_pd();

            for (int k = 0; k < K; ++k) {
                __m256d a = _mm256_set1_pd(A[i * K + k]);

                __m256d b0 = _mm256_loadu_pd(&B[k * N + j]);
                __m256d b1 = _mm256_loadu_pd(&B[k * N + j + 4]);
                __m256d b2 = _mm256_loadu_pd(&B[k * N + j + 8]);

                c0 = _mm256_fmadd_pd(a, b0, c0);
                c1 = _mm256_fmadd_pd(a, b1, c1);
                c2 = _mm256_fmadd_pd(a, b2, c2);
            }

            _mm256_storeu_pd(&C[i * N + j], c0);
            _mm256_storeu_pd(&C[i * N + j + 4], c1);
            _mm256_storeu_pd(&C[i * N + j + 8], c2);
        }

        for (; j < N; ++j) {
            double sum = 0.0;

            for (int k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}


// Register-blocked matrix multiplication using four AVX2 accumulators.
// Computes sixteen output columns simultaneously, increasing available
// independent operations and reducing memory traffic by retaining
// intermediate results in CPU registers.
void gemm_avx2_1x16(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    int M, int K, int N)
{
    fill(C.begin(), C.end(), 0.0);

    for (int i = 0; i < M; ++i) {
        int j = 0;

        for (; j + 15 < N; j += 16) {

            __m256d c0 = _mm256_setzero_pd();
            __m256d c1 = _mm256_setzero_pd();
            __m256d c2 = _mm256_setzero_pd();
            __m256d c3 = _mm256_setzero_pd();

            for (int k = 0; k < K; ++k) {
                __m256d a = _mm256_set1_pd(A[i * K + k]);

                __m256d b0 = _mm256_loadu_pd(&B[k * N + j]);
                __m256d b1 = _mm256_loadu_pd(&B[k * N + j + 4]);
                __m256d b2 = _mm256_loadu_pd(&B[k * N + j + 8]);
                __m256d b3 = _mm256_loadu_pd(&B[k * N + j + 12]);

                c0 = _mm256_fmadd_pd(a, b0, c0);
                c1 = _mm256_fmadd_pd(a, b1, c1);
                c2 = _mm256_fmadd_pd(a, b2, c2);
                c3 = _mm256_fmadd_pd(a, b3, c3);
            }

            _mm256_storeu_pd(&C[i * N + j], c0);
            _mm256_storeu_pd(&C[i * N + j + 4], c1);
            _mm256_storeu_pd(&C[i * N + j + 8], c2);
            _mm256_storeu_pd(&C[i * N + j + 12], c3);
        }

        for (; j < N; ++j) {
            double sum = 0.0;

            for (int k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}


// Two-dimensional register-blocked matrix multiplication using eight AVX2
// accumulators. Computes a 2x16 output tile simultaneously, reusing loaded
// elements of matrix B across two output rows. Improves data reuse,
// instruction-level parallelism, and reduces memory traffic.
void gemm_avx2_2x16(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    int M, int K, int N)
{
    fill(C.begin(), C.end(), 0.0);

    int i = 0;

    for (; i + 1 < M; i += 2) {
        int j = 0;

        for (; j + 15 < N; j += 16) {

            __m256d c00 = _mm256_setzero_pd();
            __m256d c01 = _mm256_setzero_pd();
            __m256d c02 = _mm256_setzero_pd();
            __m256d c03 = _mm256_setzero_pd();

            __m256d c10 = _mm256_setzero_pd();
            __m256d c11 = _mm256_setzero_pd();
            __m256d c12 = _mm256_setzero_pd();
            __m256d c13 = _mm256_setzero_pd();

            for (int k = 0; k < K; ++k) {
                __m256d a0 = _mm256_set1_pd(A[i * K + k]);
                __m256d a1 = _mm256_set1_pd(A[(i + 1) * K + k]);

                __m256d b0 = _mm256_loadu_pd(&B[k * N + j]);
                __m256d b1 = _mm256_loadu_pd(&B[k * N + j + 4]);
                __m256d b2 = _mm256_loadu_pd(&B[k * N + j + 8]);
                __m256d b3 = _mm256_loadu_pd(&B[k * N + j + 12]);

                c00 = _mm256_fmadd_pd(a0, b0, c00);
                c01 = _mm256_fmadd_pd(a0, b1, c01);
                c02 = _mm256_fmadd_pd(a0, b2, c02);
                c03 = _mm256_fmadd_pd(a0, b3, c03);

                c10 = _mm256_fmadd_pd(a1, b0, c10);
                c11 = _mm256_fmadd_pd(a1, b1, c11);
                c12 = _mm256_fmadd_pd(a1, b2, c12);
                c13 = _mm256_fmadd_pd(a1, b3, c13);
            }

            _mm256_storeu_pd(&C[i * N + j], c00);
            _mm256_storeu_pd(&C[i * N + j + 4], c01);
            _mm256_storeu_pd(&C[i * N + j + 8], c02);
            _mm256_storeu_pd(&C[i * N + j + 12], c03);

            _mm256_storeu_pd(&C[(i + 1) * N + j], c10);
            _mm256_storeu_pd(&C[(i + 1) * N + j + 4], c11);
            _mm256_storeu_pd(&C[(i + 1) * N + j + 8], c12);
            _mm256_storeu_pd(&C[(i + 1) * N + j + 12], c13);
        }

        // Handle remaining columns
        for (; j < N; ++j) {
            double sum0 = 0.0;
            double sum1 = 0.0;

            for (int k = 0; k < K; ++k) {
                sum0 += A[i * K + k] * B[k * N + j];
                sum1 += A[(i + 1) * K + k] * B[k * N + j];
            }

            C[i * N + j] = sum0;
            C[(i + 1) * N + j] = sum1;
        }
    }

    // Handle an odd final row
    for (; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double sum = 0.0;

            for (int k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}


//Code for running benchmark
using GemmFn = void(*)(
    const vector<double>&,
    const vector<double>&,
    vector<double>&,
    int, int, int
    );

volatile double benchmark_sink = 0.0;

double check_error(
    const vector<double>& reference,
    const vector<double>& result)
{
    double max_error = 0.0;

    for (size_t i = 0; i < reference.size(); ++i) {
        max_error = max(
            max_error,
            abs(reference[i] - result[i])
        );
    }

    return max_error;
}

double benchmark(
    GemmFn fn,
    const string& name,
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    const vector<double>& reference,
    int M, int K, int N)
{
    const int iterations = 1000;
    const int batches = 7;

    // Warm-up
    fn(A, B, C, M, K, N);

    // Verify correctness
    double error = check_error(reference, C);

    cout << left << setw(20) << name
        << " Error: " << scientific << error;

    if (error > 1e-10) {
        cout << " FAILED\n";
        return -1.0;
    }

    vector<double> times;

    for (int batch = 0; batch < batches; ++batch) {

        auto start = chrono::steady_clock::now();

        for (int i = 0; i < iterations; ++i) {
            fn(A, B, C, M, K, N);
        }

        auto end = chrono::steady_clock::now();

        double elapsed =
            chrono::duration<double, milli>(
                end - start
            ).count();

        // Consume output after timing
        double checksum = accumulate(
            C.begin(), C.end(), 0.0
        );

        benchmark_sink = checksum;

        times.push_back(elapsed / iterations);
    }

    sort(times.begin(), times.end());

    double median = times[times.size() / 2];

    cout << " | Median: "
        << fixed << setprecision(6)
        << median << " ms\n";

    return median;
}



int main()
{
    const int M = 200;
    const int K = 300;
    const int N = 50;

    vector<double> A(M * K);
    vector<double> B(K * N);
    vector<double> C(M * N);
    vector<double> reference(M * N);

    mt19937 rng(42);
    uniform_real_distribution<double> dist(-1.0, 1.0);

    for (auto& x : A) x = dist(rng);
    for (auto& x : B) x = dist(rng);

    // Calculate reference result
    gemm_naive(A, B, reference, M, K, N);

    cout << "\nGEMM Benchmark\n";
    cout << "Dimensions: "
        << M << "x" << K << " * "
        << K << "x" << N << "\n\n";

    cout << "7 batches, 1000 iterations each\n\n";

    vector<pair<string, GemmFn>> implementations = {
        { "Naive", gemm_naive },
        { "Optimized", gemm_ikj },
        { "AVX2/FMA", gemm_avx2 },
        { "Register 8", gemm_avx2_1x8 },
        { "Register 12", gemm_avx2_1x12 },
        { "Register 16", gemm_avx2_1x16 },
        { "Register 2x16", gemm_avx2_2x16 }
    };

    double best_time = numeric_limits<double>::max();
    string best_name;

    for (const auto& [name, fn] : implementations) {

        double time = benchmark(
            fn, name, A, B, C, reference, M, K, N
        );

        if (time > 0.0 && time < best_time) {
            best_time = time;
            best_name = name;
        }
    }

    cout << "\nFastest: " << best_name
        << " (" << best_time << " ms)\n";

    return 0;
}