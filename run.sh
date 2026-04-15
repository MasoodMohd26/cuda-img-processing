#!/bin/bash

# CUDA Image Processing Runner Script
# Convenience script for running MNIST image processing

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default values
FILTER="sobel"
COUNT=100
INPUT="data/mnist_train.csv"
OUTPUT_DIR="output"
VERBOSE=0

# Function to print usage
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -f, --filter TYPE      Filter type: sobel, blur, sharpen, brightness (default: sobel)"
    echo "  -c, --count N          Number of images to process (default: 100)"
    echo "  -i, --input FILE       Input CSV file (default: data/mnist_train.csv)"
    echo "  -o, --output DIR       Output directory (default: output)"
    echo "  -v, --verbose          Enable verbose output"
    echo "  -b, --build            Build before running"
    echo "  -t, --test             Run all filter tests"
    echo "  -g, --gpu-info         Show GPU information only"
    echo "  -h, --help             Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 --filter sobel --count 200"
    echo "  $0 --build --filter blur --count 150"
    echo "  $0 --test"
}

# Parse command line arguments
BUILD=0
TEST_MODE=0
GPU_INFO_ONLY=0

while [[ $# -gt 0 ]]; do
    case $1 in
        -f|--filter)
            FILTER="$2"
            shift 2
            ;;
        -c|--count)
            COUNT="$2"
            shift 2
            ;;
        -i|--input)
            INPUT="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -v|--verbose)
            VERBOSE=1
            shift
            ;;
        -b|--build)
            BUILD=1
            shift
            ;;
        -t|--test)
            TEST_MODE=1
            shift
            ;;
        -g|--gpu-info)
            GPU_INFO_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo -e "${RED}Error: Unknown option $1${NC}"
            usage
            exit 1
            ;;
    esac
done

# Check if CUDA is available
if ! command -v nvcc &> /dev/null; then
    echo -e "${RED}Error: nvcc (CUDA compiler) not found${NC}"
    echo "Please ensure CUDA toolkit is installed and in PATH"
    exit 1
fi

# Build if requested or executable doesn't exist
if [ $BUILD -eq 1 ] || [ ! -f "./mnist_processor" ]; then
    echo -e "${YELLOW}Building project...${NC}"
    make clean
    make -j$(nproc)
    echo -e "${GREEN}Build complete${NC}"
    echo ""
fi

# Run GPU info only
if [ $GPU_INFO_ONLY -eq 1 ]; then
    ./mnist_processor --gpu-info
    exit 0
fi

# Run test mode
if [ $TEST_MODE -eq 1 ]; then
    echo -e "${YELLOW}Running comprehensive tests...${NC}"
    make test-all
    exit 0
fi

# Check if input file exists
if [ ! -f "$INPUT" ]; then
    echo -e "${RED}Error: Input file '$INPUT' not found${NC}"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Prepare arguments
ARGS="--input $INPUT --output $OUTPUT_DIR --filter $FILTER --count $COUNT"

if [ $VERBOSE -eq 1 ]; then
    ARGS="$ARGS --verbose"
fi

# Run the program
echo -e "${GREEN}Starting CUDA image processing...${NC}"
echo "Filter: $FILTER"
echo "Count: $COUNT"
echo "Input: $INPUT"
echo "Output: $OUTPUT_DIR"
echo ""

./mnist_processor $ARGS

if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}Processing completed successfully!${NC}"
    echo "Output files saved to: $OUTPUT_DIR/"
    
    # Count output files
    ORIG_COUNT=$(ls -1 "$OUTPUT_DIR"/original_*.pgm 2>/dev/null | wc -l)
    PROC_COUNT=$(ls -1 "$OUTPUT_DIR"/processed_*.pgm 2>/dev/null | wc -l)
    echo "Generated $ORIG_COUNT original images and $PROC_COUNT processed images"
else
    echo -e "${RED}Processing failed!${NC}"
    exit 1
fi
