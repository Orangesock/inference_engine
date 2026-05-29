#pragma once

#include <Metal/Metal.hpp>
#include <vector>
#include <numeric>
#include <iostream>

/**
 * Supported Data Types for the Engine
 */
enum class DataType {
    FP32,
    FP16,
    INT8
};

/**
 * A Production-Grade Tensor Abstraction
 */
class Tensor {
public:
    // We use MTL::Buffer because it allows the GPU to access the memory directly
    MTL::Buffer* buffer;
    std::vector<size_t> shape;
    std::vector<size_t> strides;
    DataType dtype;
    size_t num_elements;

    Tensor(MTL::Device* device, const std::vector<size_t>& shape, DataType dtype)
        : shape(shape), dtype(dtype) {
        
        num_elements = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<size_t>());
        size_t element_size = get_element_size(dtype);
        size_t total_bytes = num_elements * element_size;

        // Allocate Unified Memory (Shared between CPU and GPU)
        // This is "Zero-Copy" - the most efficient way on Mac hardware
        buffer = device->newBuffer(total_bytes, MTL::ResourceStorageModeShared);
        
        compute_strides();
    }

    ~Tensor() {
        if (buffer) buffer->release();
    }

    // Helper to get the byte size of different types
    static size_t get_element_size(DataType type) {
        switch (type) {
            case DataType::FP32: return 4;
            case DataType::FP16: return 2;
            case DataType::INT8: return 1;
            default: return 0;
        }
    }

    // Pointer to the raw data that the CPU can write to
    void* data() {
        return buffer->contents();
    }

private:
    void compute_strides() {
        strides.resize(shape.size());
        size_t stride = 1;
        for (int i = shape.size() - 1; i >= 0; --i) {
            strides[i] = stride;
            stride *= shape[i];
        }
    }
};