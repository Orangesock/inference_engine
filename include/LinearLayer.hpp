#pragma once

#include <Metal/Metal.hpp>
#include "Tensor.hpp"
#include <string>
#include <memory>

class LinearLayer {
private:
    MTL::ComputePipelineState* pipelineState;
    uint32_t m_M, m_N, m_K;

public:
    std::unique_ptr<Tensor> weights;
    std::unique_ptr<Tensor> bias;

    // Constructor: Pre-compiles the hardware pipelines and allocates internal parameters
    LinearLayer(MTL::Device* device, MTL::Library* library, uint32_t M, uint32_t N, uint32_t K)
        : m_M(M), m_N(N), m_K(K) {
        
        NS::Error* error = nullptr;
        NS::String* funcName = NS::String::string("fused_linear", NS::UTF8StringEncoding);
        MTL::Function* func = library->newFunction(funcName);
        
        pipelineState = device->newComputePipelineState(func, &error);
        func->release(); // Clean up intermediate function reference immediately

        if (!pipelineState) {
            std::cerr << "CRITICAL: Failed to initialize LinearLayer pipeline state!" << std::endl;
            exit(1);
        }

        // Allocate internal weight matrix (K x N) and bias vector (1 x N)
        weights = std::make_unique<Tensor>(device, std::vector<size_t>{K, N}, DataType::FP32);
        bias = std::make_unique<Tensor>(device, std::vector<size_t>{1, N}, DataType::FP32);
    }

    // Destructor: Safely handles hardware reference releases
    ~LinearLayer() {
        if (pipelineState) pipelineState->release();
    }

    // The Forward Pass execution wrapper
    void forward(MTL::CommandQueue* queue, Tensor& input, Tensor& output) {
        MTL::CommandBuffer* cmdBuffer = queue->commandBuffer();
        MTL::ComputeCommandEncoder* encoder = cmdBuffer->computeCommandEncoder();

        encoder->setComputePipelineState(pipelineState);
        
        // Match the signature map of your fused_linear GPU kernel
        encoder->setBuffer(input.buffer, 0, 0);
        encoder->setBuffer(weights->buffer, 0, 1);
        encoder->setBuffer(bias->buffer, 0, 2);
        encoder->setBuffer(output.buffer, 0, 3);

        // Bind raw dimensions to register space
        encoder->setBytes(&m_M, sizeof(uint32_t), 4);
        encoder->setBytes(&m_N, sizeof(uint32_t), 5);
        encoder->setBytes(&m_K, sizeof(uint32_t), 6);

        // Optimal 16x16 Thread Group Topology
        MTL::Size gridSize(m_N, m_M, 1);
        MTL::Size threadGroupSize(16, 16, 1);
        
        encoder->dispatchThreads(gridSize, threadGroupSize);
        encoder->endEncoding();

        cmdBuffer->commit();
        cmdBuffer->waitUntilCompleted(); // Await full hardware execution clearance
    }
};