#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION

#include <Metal/Metal.hpp>
#include "Tensor.hpp"
#include "Sequential.hpp"
#include "WeightLoader.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <vector>

std::string read_shader_file(const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "CRITICAL ERROR: Could not open " << filepath << std::endl;
        exit(1);
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

int main() {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    MTL::Device* device = MTL::CreateSystemDefaultDevice();
    
    if (!device) {
        std::cerr << "GPU Initialization Failed!" << std::endl;
        return 1;
    }

    std::cout << "--- Custom Metal Inference Engine: Live Vision Deployment ---" << std::endl;

    // 1. Compile GPU Operator Core Libraries
    std::string shaderSource = read_shader_file("kernels.metal");
    NS::String* nsSource = NS::String::string(shaderSource.c_str(), NS::UTF8StringEncoding);
    NS::Error* error = nullptr;
    MTL::Library* library = device->newLibrary(nsSource, nullptr, &error);
    if (!library) {
        std::cerr << "Shader Library Compilation Failed!" << std::endl;
        return 1;
    }

    // 2. Configure Dimensional Footprints for MNIST Network
    uint32_t batch_size = 1;   // Single image inference
    uint32_t input_dim  = 784; // 28x28 Pixel input vector
    uint32_t hidden_dim = 256; // Internal layer width
    uint32_t output_dim = 10;  // Classification classes (Digits 0-9)

    // 3. Assemble Network Architecture
    Sequential model(device, batch_size, input_dim);
    model.add_layer(library, hidden_dim); // Layer 0: 784 -> 256
    model.add_layer(library, hidden_dim); // Layer 1: 256 -> 256
    model.add_layer(library, output_dim); // Layer 2: 256 -> 10
    model.compile(hidden_dim);

    // 4. Ingest Serialized Parameters From Disk
    if (!WeightLoader::load_weights("model.weights", model, 3)) {
        return 1;
    }

    // 5. Ingest and Stream Raw Image Canvas Data
    Tensor input(device, {batch_size, input_dim}, DataType::FP32);
    Tensor final_output(device, {batch_size, output_dim}, DataType::FP32);

    std::ifstream imgFile("input.bin", std::ios::binary);
    if (!imgFile.is_open()) {
        std::cerr << "CRITICAL ERROR: Failed to open input.bin image file!" << std::endl;
        return 1;
    }
    imgFile.read(reinterpret_cast<char*>(input.data()), input_dim * sizeof(float));
    imgFile.close();

    // 6. TERMINAL ASCII RENDERER
    float* raw_input = static_cast<float*>(input.data());
    std::cout << "\n[Captured Hardware Buffer Input Frame (28x28 Pixel Matrix)]\n";
    for (uint32_t r = 0; r < 28; ++r) {
        std::cout << "    ";
        for (uint32_t c = 0; c < 28; ++c) {
            float pixel_intensity = raw_input[r * 28 + c];
            if (pixel_intensity > 0.5f) {
                std::cout << "██"; // Dark pixel trace
            } else {
                std::cout << "  "; // Void space
            }
        }
        std::cout << "\n";
    }
    std::cout << std::endl;

    // 7. Fire Live GPU Processing Command Chain
    MTL::CommandQueue* queue = device->newCommandQueue();
    
    std::cout << "Pushing input array to Intel GPU Compute Cores..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    model.forward(queue, input, final_output);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;

    // 8. HIGH-PERFORMANCE ARGMAX REDUCTION PASS
    float* raw_output = static_cast<float*>(final_output.data());
    uint32_t predicted_digit = 0;
    float maximum_activation_score = raw_output[0];

    std::cout << "\nRaw Logit Classification Scores:" << std::endl;
    for (uint32_t i = 0; i < 10; ++i) {
        std::cout << "  Class [" << i << "]: " << raw_output[i] << std::endl;
        if (raw_output[i] > maximum_activation_score) {
            maximum_activation_score = raw_output[i];
            predicted_digit = i;
        }
    }

    std::cout << "\n================ DEPLOYMENT STATUS REPORT ================" << std::endl;
    std::cout << "GPU Execution Latency: " << duration.count() << " ms" << std::endl;
    std::cout << "PREDICTED IMAGE DIGIT:  [" << predicted_digit << "]" << std::endl;
    std::cout << "==========================================================\n" << std::endl;

    // Infrastructure cleanup
    queue->release();
    library->release();
    device->release();
    pool->release();

    return 0;
}