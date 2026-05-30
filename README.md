# C++ GPU Inference Engine

A minimal, bare-metal hardware-accelerated inference engine built from scratch in C++ utilizing Apple's native Metal API for parallel GPU compute orchestration. This project bypasses heavy framework overhead to achieve hyper-optimized execution directly on the hardware layer.

## 🚀 Performance Benchmarks
* **Compute Throughput:** Achieves **30.1 GFLOPS** on integrated GPU hardware using custom threadgroup-tiled matrix multiplication caching.
* **Memory Overhead:** **O(1) runtime memory allocation overhead** achieved via a custom PyTorch-style sequential graph container utilizing ping-pong activation buffers.
* **Inference Latency:** **3.64 ms** end-to-end MNIST inference latency driven by a zero-copy binary serialization weight loader.

## 🛠️ Tech Stack & Tools
* **Languages:** C++20, Python (Weight Generation Pipeline)
* **Hardware Acceleration API:** Metal API (`metal-cpp` bindings)
* **Build System:** CMake, Ninja

## 📂 Repository Structure
```text
├── build/                 # Out-of-source compilation artifacts (ignored)
├── env/                   # Python tooling virtual environment (ignored)
├── include/               # C++ Header files (.hpp)
├── src/                   # C++ Implementation source files (.cpp)
├── third_party/           # External dependencies (metal-cpp bindings)
├── CMakeLists.txt         # Core build configuration script
└── generate_weights.py    # Python utility for binary weight serialization
```

## ⚡ Quick Start & Compilation

### Prerequisites
* macOS with Apple Silicon or Intel Iris Graphics supporting Metal
* CMake (v3.20+) and Ninja build tools installed

### Building the Engine
From the root directory, execute the following commands to configure and compile the optimized release binary:

```bash
# Configure the build system
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release

# Compile the executable
cmake --build build
```

---

## 3. Push to GitHub Right Now
Open your terminal inside the `inference_engine` directory and run these commands sequentially to initialize your repository and push it live:

```bash
# Initialize git repository
git init

# Stage all files (the .gitignore will automatically drop the build and env folders)
git add .

# Create the initial commit
git commit -m "Initial commit: Bare-metal C++ Metal inference engine architecture"

# Rename the default branch to main
git branch -M main

# Link your local repository to your remote GitHub repository
git remote add origin https://github.com/Orangesock/inference_engine.git

# Push the code live
git push -u origin main
```