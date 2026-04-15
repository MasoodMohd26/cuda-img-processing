# CUDA Image Processing Makefile
# For MNIST Dataset Processing

# Compiler settings
NVCC = nvcc
CXX = g++

# CUDA architecture - adjust based on your GPU
# Common options: sm_35, sm_50, sm_60, sm_70, sm_75, sm_80, sm_86
CUDA_ARCH = -arch=sm_75

# Compiler flags
NVCC_FLAGS = $(CUDA_ARCH) -O3 -std=c++11
CXX_FLAGS = -std=c++11 -O3

# Directories
SRC_DIR = src
BUILD_DIR = build
OUTPUT_DIR = output

# Target executable
TARGET = mnist_processor

# Source files
CUDA_SRC = $(SRC_DIR)/image_processor.cu
CPP_SRC = $(SRC_DIR)/main.cpp
HEADERS = $(SRC_DIR)/image_processor.h

# Object files
CUDA_OBJ = $(BUILD_DIR)/image_processor.o
CPP_OBJ = $(BUILD_DIR)/main.o

# Default target
all: directories $(TARGET)

# Create necessary directories
directories:
	@mkdir -p $(BUILD_DIR)
	@mkdir -p $(OUTPUT_DIR)

# Link object files to create executable
$(TARGET): $(CUDA_OBJ) $(CPP_OBJ)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@
	@echo "Build complete: $(TARGET)"

# Compile CUDA source
$(CUDA_OBJ): $(CUDA_SRC) $(HEADERS)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

# Compile C++ source
$(CPP_OBJ): $(CPP_SRC) $(HEADERS)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

# Clean build artifacts
clean:
	rm -rf $(BUILD_DIR)
	rm -f $(TARGET)
	@echo "Clean complete"

# Clean everything including outputs
distclean: clean
	rm -rf $(OUTPUT_DIR)/*.pgm
	@echo "Deep clean complete"

# Run with default parameters
run: $(TARGET)
	./$(TARGET) --input data/mnist_train.csv --filter sobel --count 100

# Run tests with different filters
test-all: $(TARGET)
	@echo "Testing Sobel edge detection..."
	./$(TARGET) --input data/mnist_train.csv --filter sobel --count 50
	@echo "\nTesting Gaussian blur..."
	./$(TARGET) --input data/mnist_train.csv --filter blur --count 50 --sigma 1.5
	@echo "\nTesting sharpening..."
	./$(TARGET) --input data/mnist_train.csv --filter sharpen --count 50
	@echo "\nTesting brightness adjustment..."
	./$(TARGET) --input data/mnist_train.csv --filter brightness --count 50 --brightness 1.5

# GPU info
gpu-info: $(TARGET)
	./$(TARGET) --gpu-info

# Help
help:
	@echo "CUDA Image Processing Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all         - Build the project (default)"
	@echo "  clean       - Remove build artifacts"
	@echo "  distclean   - Remove build artifacts and output files"
	@echo "  run         - Build and run with default parameters"
	@echo "  test-all    - Run tests with all filter types"
	@echo "  gpu-info    - Display GPU information"
	@echo "  help        - Display this help message"

.PHONY: all clean distclean run test-all gpu-info help directories
