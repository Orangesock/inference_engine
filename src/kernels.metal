#include <metal_stdlib>
using namespace metal;

// ==============================================================================
// 1. ENVIRONMENT VERIFICATION KERNELS
// ==============================================================================
/**
 * Simple element-wise multiplication test kernel.
 * Demonstrates 1D parallel execution across simple linear buffers.
 */
kernel void multiply_by_two(device float* data          [[buffer(0)]],
                            uint index                  [[thread_position_in_grid]])
{
    data[index] = data[index] * 2.0f;
}

// ==============================================================================
// 2. BASELINE INFERENCE ENGINE KERNELS (GEMM)
// ==============================================================================
/**
 * Optimized General Matrix Multiplication (GEMM): C = A x B
 * Engineered with register hoisting and compiler unrolling hints.
 */
kernel void matmul(device const float* A    [[buffer(0)]],
                   device const float* B    [[buffer(1)]],
                   device float* C          [[buffer(2)]],
                   constant uint& M         [[buffer(3)]],
                   constant uint& N         [[buffer(4)]],
                   constant uint& K         [[buffer(5)]],
                   uint2 pos                [[thread_position_in_grid]])
{
    // Hardware Boundary Guard
    if (pos.x >= N || pos.y >= M) {
        return;
    }

    // High-Performance Optimization: Hoist row calculation out of high-frequency loops
    uint row_A_start = pos.y * K;
    uint col_B_start = pos.x;
    
    float accumulator = 0.0f;
    
    // Performance Optimization Hint: Loop unrolling to maximize compute unit throughput
    #pragma unroll(4)
    for (uint i = 0; i < K; ++i) {
        accumulator += A[row_A_start + i] * B[(i * N) + col_B_start];
    }

    // Direct stream back to Unified Memory
    C[(pos.y * N) + pos.x] = accumulator;
}

// ==============================================================================
// 3. PRODUCTION-GRADE FUSED LINEAR LAYER KERNEL
// ==============================================================================
/**
 * Fused Linear Layer: C = Max(0.0, (A x B) + Bias)
 * Fuses GEMM, Bias Addition, and ReLU Activation into one single memory pass.
 * Eliminates redundant memory bandwidth roundtrips back to global system RAM.
 */
kernel void fused_linear(device const float* A    [[buffer(0)]],
                         device const float* B    [[buffer(1)]],
                         device const float* bias [[buffer(2)]],
                         device float* C          [[buffer(3)]],
                         constant uint& M         [[buffer(4)]],
                         constant uint& N         [[buffer(5)]],
                         constant uint& K         [[buffer(6)]],
                         uint2 pos                [[thread_position_in_grid]])
{
    // Hardware Boundary Guard
    if (pos.x >= N || pos.y >= M) {
        return;
    }

    // Register Hoisting
    uint row_A_start = pos.y * K;
    uint col_B_start = pos.x;
    
    float accumulator = 0.0f;
    
    // Unrolled Dot Product Loop
    #pragma unroll(4)
    for (uint i = 0; i < K; ++i) {
        accumulator += A[row_A_start + i] * B[(i * N) + col_B_start];
    }

    // --- THE FUSION ZONE ---
    // 1. Add the column bias element directly from local registers
    accumulator += bias[pos.x];

    // 2. Apply Rectified Linear Unit (ReLU) activation function in-place
    if (accumulator < 0.0f) {
        accumulator = 0.0f;
    }

    // Stream final fully-baked result back to Unified Memory
    C[(pos.y * N) + pos.x] = accumulator;
}

// ==============================================================================
// 4. ULTRA-PERFORMANCE MEMORY-TILED GEMM KERNEL
// ==============================================================================
/**
 * Tiled Matrix Multiplication using High-Speed On-Chip Threadgroup Cache (SRAM).
 * Cuts global memory bandwidth traffic by caching reusable blocks of Matrix A and B.
 */
kernel void tiled_matmul(device const float* A        [[buffer(0)]],
                         device const float* B        [[buffer(1)]],
                         device float* C              [[buffer(2)]],
                         constant uint& M             [[buffer(3)]],
                         constant uint& N             [[buffer(4)]],
                         constant uint& K             [[buffer(5)]],
                         uint2 pos                    [[thread_position_in_grid]],
                         uint2 local_pos              [[thread_position_in_threadgroup]])
{
    // Local cache tiles carved directly out of the GPU's ultra-fast internal SRAM memory
    threadgroup float tile_A[16][16];
    threadgroup float tile_B[16][16];

    uint row = pos.y;
    uint col = pos.x;
    float accumulator = 0.0f;

    // Loop through matrices chunk-by-chunk in 16x16 blocks across the inner K-dimension
    for (uint tile_idx = 0; tile_idx < K; tile_idx += 16) {
        
        // Cooperative Loading: Each active thread loads exactly one element into the shared cache
        if (row < M && (tile_idx + local_pos.x) < K) {
            tile_A[local_pos.y][local_pos.x] = A[row * K + (tile_idx + local_pos.x)];
        } else {
            tile_A[local_pos.y][local_pos.x] = 0.0f; // Zero padding for out-of-bounds cells
        }

        if (col < N && (tile_idx + local_pos.y) < K) {
            tile_B[local_pos.y][local_pos.x] = B[(tile_idx + local_pos.y) * N + col];
        } else {
            tile_B[local_pos.y][local_pos.x] = 0.0f;
        }

        // Hardware Synchronization Barrier: Halt all 256 processing cores until the tile is fully loaded
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute math out of ultra-fast on-chip threadgroup cache
        #pragma unroll(16)
        for (uint i = 0; i < 16; ++i) {
            accumulator += tile_A[local_pos.y][i] * tile_B[i][local_pos.x];
        }

        // Hardware Synchronization Barrier: Clear cache safely before executing the next block load cycle
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stream the highly optimized result back to Unified Memory
    if (row < M && col < N) {
        C[row * N + col] = accumulator;
    }
}