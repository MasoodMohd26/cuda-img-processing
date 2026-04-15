#!/bin/bash

# Quick Reference for CUDA Image Processing Project
# All commands use command-line arguments

echo "========================================"
echo "CUDA Image Processing - Quick Reference"
echo "========================================"
echo ""

echo "1. SETUP CUDA ENVIRONMENT:"
echo "   export PATH=/usr/local/cuda-11.1/bin:\$PATH"
echo "   export LD_LIBRARY_PATH=/usr/local/cuda-11.1/lib64:\$LD_LIBRARY_PATH"
echo ""

echo "2. BUILD PROJECT:"
echo "   make clean && make -j4"
echo ""

echo "3. BASIC USAGE (all via command-line arguments):"
echo "   ./mnist_processor --input data/mnist_train.csv --filter sobel --count 100"
echo ""

echo "4. AVAILABLE FILTERS:"
echo "   --filter sobel       (Edge detection)"
echo "   --filter blur        (Gaussian smoothing)"
echo "   --filter sharpen     (Detail enhancement)"
echo "   --filter brightness  (Lighten/darken)"
echo ""

echo "5. COMMAND-LINE OPTIONS:"
echo "   --input <file>         Input CSV file (REQUIRED)"
echo "   --output <dir>         Output directory (default: output/)"
echo "   --filter <type>        Filter to apply (default: sobel)"
echo "   --count <n>            Number of images (default: 100)"
echo "   --sigma <value>        Blur sigma (default: 1.5)"
echo "   --brightness <value>   Brightness factor (default: 1.5)"
echo "   --verbose              Show detailed progress"
echo "   --gpu-info             Display GPU info"
echo "   --help                 Show help message"
echo ""

echo "6. EXAMPLE COMMANDS:"
echo "   # Sobel edge detection on 200 images"
echo "   ./mnist_processor --input data/mnist_train.csv --filter sobel --count 200"
echo ""
echo "   # Gaussian blur with sigma=2.0"
echo "   ./mnist_processor --input data/mnist_train.csv --filter blur --sigma 2.0 --count 150"
echo ""
echo "   # Sharpen with verbose output"
echo "   ./mnist_processor --input data/mnist_train.csv --filter sharpen --count 100 --verbose"
echo ""
echo "   # Brightness adjustment (darker)"
echo "   ./mnist_processor --input data/mnist_train.csv --filter brightness --brightness 0.7 --count 100"
echo ""

echo "7. USING RUN SCRIPT (alternative):"
echo "   ./run.sh --build --filter sobel --count 100"
echo "   ./run.sh --test                    # Run all tests"
echo "   ./run.sh --gpu-info               # Show GPU info"
echo ""

echo "8. VIEW RESULTS:"
echo "   ls -lh output/                    # List output files"
echo "   display output/processed_sobel_0_label5.pgm  # View with ImageMagick"
echo ""

echo "========================================"
echo "Project Directory: /storage1/intern/course3_CUDA_at_Scale_Independent_Project"
echo "========================================"
