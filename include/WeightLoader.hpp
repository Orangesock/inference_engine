#pragma once

#include <Metal/Metal.hpp>
#include "Tensor.hpp"
#include "Sequential.hpp"
#include <string>
#include <fstream>
#include <iostream>

class WeightLoader {
public:
    // Streams binary weight layers from disk straight into our Sequential container
    static bool load_weights(const std::string& filepath, Sequential& model, size_t num_layers) {
        std::ifstream file(filepath, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "CRITICAL ERROR: Weights file could not be opened at: " << filepath << std::endl;
            return false;
        }

        std::cout << "Opening Binary Weights Vault: " << filepath << "..." << std::endl;

        for (size_t i = 0; i < num_layers; ++i) {
            LinearLayer* layer = model.get_layer(i);
            
            // 1. Fetch references to our dedicated unified memory tensors
            Tensor& W = *(layer->weights);
            Tensor& B = *(layer->bias);

            // 2. High-Speed Stream: Read Weight Buffer directly from disk into GPU memory
            size_t weight_bytes = W.num_elements * sizeof(float);
            file.read(reinterpret_cast<char*>(W.data()), weight_bytes);
            if (!file) {
                std::cerr << "CRITICAL: Premature EOF while reading weights for Layer " << i << std::endl;
                return false;
            }

            // 3. High-Speed Stream: Read Bias Buffer directly from disk into GPU memory
            size_t bias_bytes = B.num_elements * sizeof(float);
            file.read(reinterpret_cast<char*>(B.data()), bias_bytes);
            if (!file) {
                std::cerr << "CRITICAL: Premature EOF while reading bias for Layer " << i << std::endl;
                return false;
            }

            std::cout << " -> Layer [" << i << "] Loaded: Successfully streamed " 
                      << (weight_bytes + bias_bytes) / 1024.0 << " KB directly into Unified Memory." << std::endl;
        }

        file.close();
        std::cout << "Weights ingestion pipeline complete. Storage connection closed cleanly.\n" << std::endl;
        return true;
    }
};