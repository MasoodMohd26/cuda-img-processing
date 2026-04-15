#include "image_processor.h"
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <cmath>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error in " << __FILE__ << ":" << __LINE__ << ": " \
                      << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// ============================================================================
// CUDA Kernels
// ============================================================================

__global__ void sobelEdgeDetectionKernel(const unsigned char* input,
                                          unsigned char* output,
                                          int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    // Sobel operators
    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    
    int sumX = 0, sumY = 0;
    
    // Apply convolution
    for (int i = -1; i <= 1; i++) {
        for (int j = -1; j <= 1; j++) {
            int nx = x + j;
            int ny = y + i;
            
            // Handle boundaries
            nx = max(0, min(width - 1, nx));
            ny = max(0, min(height - 1, ny));
            
            int pixel = input[ny * width + nx];
            sumX += pixel * Gx[i + 1][j + 1];
            sumY += pixel * Gy[i + 1][j + 1];
        }
    }
    
    // Compute gradient magnitude
    int magnitude = (int)sqrtf((float)(sumX * sumX + sumY * sumY));
    magnitude = min(255, max(0, magnitude));
    
    output[y * width + x] = (unsigned char)magnitude;
}

__global__ void gaussianBlurKernel(const unsigned char* input,
                                    unsigned char* output,
                                    int width, int height,
                                    float sigma) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    // 5x5 Gaussian kernel
    const int kernelSize = 5;
    const int radius = kernelSize / 2;
    
    float sum = 0.0f;
    float weightSum = 0.0f;
    
    for (int i = -radius; i <= radius; i++) {
        for (int j = -radius; j <= radius; j++) {
            int nx = x + j;
            int ny = y + i;
            
            // Handle boundaries
            nx = max(0, min(width - 1, nx));
            ny = max(0, min(height - 1, ny));
            
            // Gaussian weight
            float weight = expf(-(i * i + j * j) / (2.0f * sigma * sigma));
            
            sum += input[ny * width + nx] * weight;
            weightSum += weight;
        }
    }
    
    output[y * width + x] = (unsigned char)(sum / weightSum);
}

__global__ void sharpenKernel(const unsigned char* input,
                               unsigned char* output,
                               int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    // Sharpening kernel
    float kernel[3][3] = {
        {0, -1, 0},
        {-1, 5, -1},
        {0, -1, 0}
    };
    
    float sum = 0.0f;
    
    for (int i = -1; i <= 1; i++) {
        for (int j = -1; j <= 1; j++) {
            int nx = x + j;
            int ny = y + i;
            
            // Handle boundaries
            nx = max(0, min(width - 1, nx));
            ny = max(0, min(height - 1, ny));
            
            sum += input[ny * width + nx] * kernel[i + 1][j + 1];
        }
    }
    
    int result = (int)sum;
    result = min(255, max(0, result));
    
    output[y * width + x] = (unsigned char)result;
}

__global__ void brightnessKernel(const unsigned char* input,
                                  unsigned char* output,
                                  int width, int height,
                                  float factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    int idx = y * width + x;
    int value = (int)(input[idx] * factor);
    value = min(255, max(0, value));
    
    output[idx] = (unsigned char)value;
}

// ============================================================================
// Wrapper Functions
// ============================================================================

void applySobelEdgeDetectionGPU(const unsigned char* input, unsigned char* output,
                                 int width, int height) {
    size_t imageSize = width * height * sizeof(unsigned char);
    
    unsigned char *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));
    
    CUDA_CHECK(cudaMemcpy(d_input, input, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    
    sobelEdgeDetectionKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

void applyGaussianBlurGPU(const unsigned char* input, unsigned char* output,
                          int width, int height, float sigma) {
    size_t imageSize = width * height * sizeof(unsigned char);
    
    unsigned char *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));
    
    CUDA_CHECK(cudaMemcpy(d_input, input, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    
    gaussianBlurKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height, sigma);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

void applySharpenGPU(const unsigned char* input, unsigned char* output,
                     int width, int height) {
    size_t imageSize = width * height * sizeof(unsigned char);
    
    unsigned char *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));
    
    CUDA_CHECK(cudaMemcpy(d_input, input, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    
    sharpenKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

void adjustBrightnessGPU(const unsigned char* input, unsigned char* output,
                         int width, int height, float factor) {
    size_t imageSize = width * height * sizeof(unsigned char);
    
    unsigned char *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, imageSize));
    CUDA_CHECK(cudaMalloc(&d_output, imageSize));
    
    CUDA_CHECK(cudaMemcpy(d_input, input, imageSize, cudaMemcpyHostToDevice));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);
    
    brightnessKernel<<<gridSize, blockSize>>>(d_input, d_output, width, height, factor);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(output, d_output, imageSize, cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

// ============================================================================
// Utility Functions
// ============================================================================

std::vector<Image*> loadMNISTFromCSV(const std::string& filename, int maxImages) {
    std::vector<Image*> images;
    std::ifstream file(filename);
    
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        return images;
    }
    
    std::string line;
    // Skip header if present
    std::getline(file, line);
    
    int count = 0;
    while (std::getline(file, line) && (maxImages <= 0 || count < maxImages)) {
        std::istringstream ss(line);
        std::string token;
        
        Image* img = new Image();
        img->width = 28;
        img->height = 28;
        img->data = new unsigned char[28 * 28];
        
        // First value is the label
        std::getline(ss, token, ',');
        img->label = std::stoi(token);
        
        // Read 784 pixel values
        int pixelIndex = 0;
        while (std::getline(ss, token, ',') && pixelIndex < 784) {
            img->data[pixelIndex++] = (unsigned char)std::stoi(token);
        }
        
        if (pixelIndex == 784) {
            images.push_back(img);
            count++;
        } else {
            delete img;
        }
    }
    
    file.close();
    std::cout << "Loaded " << images.size() << " images from " << filename << std::endl;
    return images;
}

void saveImagePGM(const std::string& filename, const unsigned char* data,
                  int width, int height) {
    std::ofstream file(filename, std::ios::binary);
    
    if (!file.is_open()) {
        std::cerr << "Error: Could not create file " << filename << std::endl;
        return;
    }
    
    // PGM header
    file << "P5\n" << width << " " << height << "\n255\n";
    
    // Write pixel data
    file.write((char*)data, width * height);
    file.close();
}

void printGPUInfo() {
    int deviceCount;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    
    std::cout << "=== GPU Information ===" << std::endl;
    std::cout << "Number of CUDA devices: " << deviceCount << std::endl;
    
    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        
        std::cout << "\nDevice " << i << ": " << prop.name << std::endl;
        std::cout << "  Compute capability: " << prop.major << "." << prop.minor << std::endl;
        std::cout << "  Total global memory: " << prop.totalGlobalMem / (1024 * 1024) << " MB" << std::endl;
        std::cout << "  Multiprocessors: " << prop.multiProcessorCount << std::endl;
        std::cout << "  Max threads per block: " << prop.maxThreadsPerBlock << std::endl;
    }
    std::cout << "=======================" << std::endl << std::endl;
}
