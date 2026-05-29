#pragma once

#include <Metal/Metal.hpp>
#include "Tensor.hpp"
#include "LinearLayer.hpp"
#include <vector>
#include <memory>
#include <iostream>

class Sequential {
private:
    MTL::Device* m_device;
    std::vector<std::unique_ptr<LinearLayer>> layers;
    
    // The two reusable activation work slabs for our ping-pong memory loop
    std::unique_ptr<Tensor> workspaceA;
    std::unique_ptr<Tensor> workspaceB;

    uint32_t m_batch_size;
    uint32_t m_final_features;

public:
    // Constructor: Cleaned up the unused initial features assignment
    Sequential(MTL::Device* device, uint32_t batch_size, uint32_t input_features)
        : m_device(device), m_batch_size(batch_size), m_final_features(input_features) {}

    // Dynamically append a layer to the network chain
    void add_layer(MTL::Library* library, uint32_t output_features) {
        uint32_t input_features = m_final_features;
        
        auto layer = std::make_unique<LinearLayer>(m_device, library, m_batch_size, output_features, input_features);
        layers.push_back(std::move(layer));
        
        m_final_features = output_features;
    }

    // Automatically allocate the minimum required workspace memory pools
    void compile(uint32_t max_hidden_dimension) {
        std::cout << "Compiling Execution Graph... Allocating Ping-Pong Workspaces (Size: " 
                  << m_batch_size << "x" << max_hidden_dimension << ")..." << std::endl;
                  
        workspaceA = std::make_unique<Tensor>(m_device, std::vector<size_t>{m_batch_size, max_hidden_dimension}, DataType::FP32);
        workspaceB = std::make_unique<Tensor>(m_device, std::vector<size_t>{m_batch_size, max_hidden_dimension}, DataType::FP32);
    }

    // Execute the entire pipeline through the ping-pong memory tracks
    void forward(MTL::CommandQueue* queue, Tensor& input, Tensor& final_output) {
        size_t total_layers = layers.size();
        if (total_layers == 0) return;

        for (size_t i = 0; i < total_layers; ++i) {
            Tensor* current_input = nullptr;
            Tensor* current_output = nullptr;

            // 1. Determine Input Track
            if (i == 0) {
                current_input = &input;
            } else {
                current_input = (i % 2 == 1) ? workspaceA.get() : workspaceB.get();
            }

            // 2. Determine Output Track
            if (i == total_layers - 1) {
                current_output = &final_output;
            } else {
                current_output = (i % 2 == 0) ? workspaceA.get() : workspaceB.get();
            }

            // 3. Dispatch Layer onto Hardware
            layers[i]->forward(queue, *current_input, *current_output);
        }
    }

    // Access individual layer parameters for initialization
    LinearLayer* get_layer(size_t index) {
        return layers[index].get();
    }
};