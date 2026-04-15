#include "image_processor.h"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <string>
#include <cstring>

void printUsage(const char* programName) {
    std::cout << "Usage: " << programName << " [OPTIONS]\n\n"
              << "CUDA-based Image Processing for MNIST Dataset\n\n"
              << "Options:\n"
              << "  --input <file>        Input CSV file (required)\n"
              << "  --output <dir>        Output directory (default: output/)\n"
              << "  --filter <type>       Filter type: sobel, blur, sharpen, brightness (default: sobel)\n"
              << "  --count <n>           Number of images to process (default: 100)\n"
              << "  --sigma <value>       Sigma for Gaussian blur (default: 1.5)\n"
              << "  --brightness <value>  Brightness factor (default: 1.5)\n"
              << "  --verbose             Enable verbose output\n"
              << "  --gpu-info            Print GPU information and exit\n"
              << "  --help                Display this help message\n\n"
              << "Examples:\n"
              << "  " << programName << " --input data/mnist_train.csv --filter sobel --count 200\n"
              << "  " << programName << " --input data/mnist_test.csv --filter blur --sigma 2.0\n"
              << "  " << programName << " --input data/mnist_train.csv --filter brightness --brightness 1.3\n"
              << std::endl;
}

struct Config {
    std::string inputFile;
    std::string outputDir = "output";
    std::string filterType = "sobel";
    int imageCount = 100;
    float sigma = 1.5f;
    float brightness = 1.5f;
    bool verbose = false;
};

bool parseArguments(int argc, char* argv[], Config& config) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        
        if (arg == "--help") {
            printUsage(argv[0]);
            return false;
        } else if (arg == "--gpu-info") {
            printGPUInfo();
            return false;
        } else if (arg == "--input" && i + 1 < argc) {
            config.inputFile = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            config.outputDir = argv[++i];
        } else if (arg == "--filter" && i + 1 < argc) {
            config.filterType = argv[++i];
        } else if (arg == "--count" && i + 1 < argc) {
            config.imageCount = std::stoi(argv[++i]);
        } else if (arg == "--sigma" && i + 1 < argc) {
            config.sigma = std::stof(argv[++i]);
        } else if (arg == "--brightness" && i + 1 < argc) {
            config.brightness = std::stof(argv[++i]);
        } else if (arg == "--verbose") {
            config.verbose = true;
        } else {
            std::cerr << "Error: Unknown argument '" << arg << "'" << std::endl;
            printUsage(argv[0]);
            return false;
        }
    }
    
    if (config.inputFile.empty()) {
        std::cerr << "Error: Input file is required\n" << std::endl;
        printUsage(argv[0]);
        return false;
    }
    
    return true;
}

void processImages(const std::vector<Image*>& images, const Config& config) {
    std::cout << "\n=== Processing Configuration ===" << std::endl;
    std::cout << "Filter type: " << config.filterType << std::endl;
    std::cout << "Number of images: " << images.size() << std::endl;
    std::cout << "Output directory: " << config.outputDir << std::endl;
    
    if (config.filterType == "blur") {
        std::cout << "Gaussian sigma: " << config.sigma << std::endl;
    } else if (config.filterType == "brightness") {
        std::cout << "Brightness factor: " << config.brightness << std::endl;
    }
    std::cout << "================================\n" << std::endl;
    
    // Create output buffers
    unsigned char* outputBuffer = new unsigned char[28 * 28];
    
    // Timing
    auto startTotal = std::chrono::high_resolution_clock::now();
    
    int successCount = 0;
    double totalProcessingTime = 0.0;
    
    for (size_t i = 0; i < images.size(); i++) {
        Image* img = images[i];
        
        auto startImg = std::chrono::high_resolution_clock::now();
        
        // Apply the selected filter
        if (config.filterType == "sobel") {
            applySobelEdgeDetectionGPU(img->data, outputBuffer, img->width, img->height);
        } else if (config.filterType == "blur") {
            applyGaussianBlurGPU(img->data, outputBuffer, img->width, img->height, config.sigma);
        } else if (config.filterType == "sharpen") {
            applySharpenGPU(img->data, outputBuffer, img->width, img->height);
        } else if (config.filterType == "brightness") {
            adjustBrightnessGPU(img->data, outputBuffer, img->width, img->height, config.brightness);
        } else {
            std::cerr << "Error: Unknown filter type '" << config.filterType << "'" << std::endl;
            delete[] outputBuffer;
            return;
        }
        
        auto endImg = std::chrono::high_resolution_clock::now();
        double imgTime = std::chrono::duration<double, std::milli>(endImg - startImg).count();
        totalProcessingTime += imgTime;
        
        // Save original and processed images
        std::string origFilename = config.outputDir + "/original_" + 
                                   std::to_string(i) + "_label" + 
                                   std::to_string(img->label) + ".pgm";
        std::string procFilename = config.outputDir + "/processed_" + 
                                   config.filterType + "_" + 
                                   std::to_string(i) + "_label" + 
                                   std::to_string(img->label) + ".pgm";
        
        saveImagePGM(origFilename, img->data, img->width, img->height);
        saveImagePGM(procFilename, outputBuffer, img->width, img->height);
        
        successCount++;
        
        if (config.verbose) {
            std::cout << "Processed image " << (i + 1) << "/" << images.size() 
                      << " (label: " << img->label << ") in " 
                      << std::fixed << std::setprecision(3) << imgTime << " ms" << std::endl;
        } else if ((i + 1) % 10 == 0) {
            std::cout << "Progress: " << (i + 1) << "/" << images.size() << " images" << std::endl;
        }
    }
    
    auto endTotal = std::chrono::high_resolution_clock::now();
    double totalTime = std::chrono::duration<double, std::milli>(endTotal - startTotal).count();
    
    // Print summary
    std::cout << "\n=== Processing Summary ===" << std::endl;
    std::cout << "Successfully processed: " << successCount << " images" << std::endl;
    std::cout << "Total time: " << std::fixed << std::setprecision(2) << totalTime << " ms" << std::endl;
    std::cout << "Average time per image: " << std::fixed << std::setprecision(3) 
              << (totalProcessingTime / successCount) << " ms" << std::endl;
    std::cout << "Throughput: " << std::fixed << std::setprecision(2) 
              << (successCount / (totalTime / 1000.0)) << " images/sec" << std::endl;
    std::cout << "==========================\n" << std::endl;
    
    delete[] outputBuffer;
}

int main(int argc, char* argv[]) {
    std::cout << "CUDA Image Processing for MNIST Dataset\n" << std::endl;
    
    Config config;
    
    if (!parseArguments(argc, argv, config)) {
        return 0;
    }
    
    // Print GPU information
    printGPUInfo();
    
    // Load images
    std::cout << "Loading images from: " << config.inputFile << std::endl;
    std::vector<Image*> images = loadMNISTFromCSV(config.inputFile, config.imageCount);
    
    if (images.empty()) {
        std::cerr << "Error: No images loaded" << std::endl;
        return 1;
    }
    
    // Process images
    processImages(images, config);
    
    // Cleanup
    for (Image* img : images) {
        delete img;
    }
    
    std::cout << "Processing complete. Output saved to: " << config.outputDir << "/" << std::endl;
    
    return 0;
}
