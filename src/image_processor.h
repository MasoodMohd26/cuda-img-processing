#ifndef IMAGE_PROCESSOR_H
#define IMAGE_PROCESSOR_H

#include <string>
#include <vector>

// Structure to hold image data
struct Image {
    unsigned char* data;
    int width;
    int height;
    int label;  // For MNIST, the digit label
    
    Image() : data(nullptr), width(0), height(0), label(-1) {}
    ~Image() {
        if (data) delete[] data;
    }
};

// Filter types
enum FilterType {
    SOBEL_EDGE,
    GAUSSIAN_BLUR,
    SHARPEN,
    BRIGHTNESS
};

// CUDA kernel wrapper functions
void applySobelEdgeDetectionGPU(const unsigned char* input, unsigned char* output,
                                 int width, int height);

void applyGaussianBlurGPU(const unsigned char* input, unsigned char* output,
                          int width, int height, float sigma);

void applySharpenGPU(const unsigned char* input, unsigned char* output,
                     int width, int height);

void adjustBrightnessGPU(const unsigned char* input, unsigned char* output,
                         int width, int height, float factor);

// Utility functions
std::vector<Image*> loadMNISTFromCSV(const std::string& filename, int maxImages);
void saveImagePGM(const std::string& filename, const unsigned char* data,
                  int width, int height);
void printGPUInfo();

#endif // IMAGE_PROCESSOR_H
