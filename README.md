# GEMM Performance Optimization in C++

## Overview

This project explores several approaches to optimizing General Matrix Multiplication (GEMM) using C++ and x86 AVX2/FMA instructions.

Starting with a conventional matrix multiplication implementation, I progressively introduced memory-access optimizations, SIMD vectorization, and register blocking to investigate their effects on execution time.

The goal was to understand how low-level CPU optimizations can improve computational performance and to measure the impact of each approach.

## Implementations

Seven implementations are included, each demonstrating a different optimization strategy:

| Implementation | Description |
|---|---|
| Naive | Conventional i-j-k loop ordering; baseline implementation. |
| Loop Reordered | Uses i-k-j ordering to improve cache locality and sequential memory access. |
| AVX2/FMA | Uses 256-bit AVX2 SIMD instructions and fused multiply-add operations to process four doubles simultaneously. |
| Register 1×8 | Uses two AVX2 accumulators to compute eight output columns while keeping intermediate results in CPU registers. |
| Register 1×12 | Expands register blocking to twelve output columns using three accumulators. |
| Register 1×16 | Expands register blocking to sixteen output columns using four accumulators. |
| Register 2×16 | Computes a 2×16 output tile using eight accumulators, reusing loaded B matrix data across two output rows. |

## Benchmark Results

All implementations were tested using the same input matrices:

- Matrix A: 200 × 300
- Matrix B: 300 × 50
- Output matrix C: 200 × 50
- Data type: 64-bit floating point (`double`)
- Storage layout: Row-major

| Implementation | Median Execution Time |
|---|---:|
| Naive | 1.060886 ms |
| Loop Reordered | 0.663950 ms |
| AVX2/FMA | 0.397303 ms |
| Register 1×8 | 0.293554 ms |
| Register 1×12 | 0.221869 ms |
| Register 1×16 | 0.212191 ms |
| **Register 2×16** | **0.173983 ms** |

The fastest implementation achieved approximately **6.1× speedup** over the naive C++ baseline, reducing execution time by approximately 83.6%.

## Benchmark Methodology

To improve measurement consistency:

- Inputs are generated using a fixed random seed.
- Each implementation is warmed up before timing.
- Seven benchmark batches are performed per implementation.
- Each batch executes 1,000 matrix multiplications.
- Median execution time is reported.
- Results are checked against the naive implementation using maximum absolute error, with a tolerance of 1e-10.

All implementations passed the correctness checks. The SIMD implementations exhibited maximum absolute errors of approximately 1.42 × 10⁻¹⁴, attributable to floating-point accumulation differences.

## Development Environment

- Processor: AMD Ryzen 7 9800X3D
- Compiler: Microsoft Visual C++ 19.52
- IDE: Visual Studio Community 2026
- Configuration: Release, x64
- Instruction set: AVX2 and FMA
- Language: C++

## Building

The project requires an x86-64 processor supporting AVX2 and FMA.

Using the x64 Native Tools Command Prompt for Visual Studio:

```powershell
cl /O2 /std:c++17 /EHsc /arch:AVX2 GEMM_Project.cpp
```

Run the resulting executable:

```powershell
GEMM_Project.exe
```

## AI Collaboration

ChatGPT (OpenAI) was used as a development collaborator throughout this project, with AI assistance explicitly permitted as part of the interview exercise.

AI assistance included:

- Discussing optimization strategies and matrix multiplication performance.
- Exploring AVX2/FMA vectorization and register-blocking approaches.
- Reviewing implementation logic and helping identify correctness issues.
- Developing and refining the benchmark methodology.
- Documenting the implementations and interpreting performance results.

The development process was iterative: proposed approaches were implemented, compiled, benchmarked, and validated through testing. Final implementation decisions and performance evaluations were based on the resulting code and measured behavior.

## Key Takeaways

This project provided practical experience with:

- Cache locality and memory-access patterns.
- SIMD vectorization using AVX2 intrinsics.
- Fused multiply-add operations.
- Register blocking and instruction-level parallelism.
- Performance benchmarking and numerical correctness validation.

The experiments demonstrate how progressively optimizing memory access and CPU execution can substantially improve performance, even for relatively small matrix multiplication workloads.

*Note: Benchmark results are specific to the hardware, compiler configuration, and matrix dimensions described above. Performance may vary with different workloads and processors.*
