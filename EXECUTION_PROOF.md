# CUDA Image Processing - Execution Proof

## Project Information
- **Project Name**: CUDA Image Processing for MNIST Dataset
- **Date**: March 1, 2026
- **GPU**: NVIDIA RTX A5000 (Compute Capability 8.6)
- **CUDA Version**: 11.1

## Build Information

### Build Command
```bash
export PATH=/usr/local/cuda-11.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.1/lib64:$LD_LIBRARY_PATH
make clean && make -j4
```

### Build Output
```
nvcc -arch=sm_75 -O3 -std=c++11 -c src/image_processor.cu -o build/image_processor.o
nvcc -arch=sm_75 -O3 -std=c++11 -c src/main.cpp -o build/main.o
nvcc -arch=sm_75 -O3 -std=c++11 build/image_processor.o build/main.o -o mnist_processor
Build complete: mnist_processor
```

**Status**: ✅ Successfully compiled

## GPU Information

### Hardware Details
```
=== GPU Information ===
Number of CUDA devices: 1

Device 0: NVIDIA RTX A5000
  Compute capability: 8.6
  Total global memory: 24246 MB
  Multiprocessors: 64
  Max threads per block: 1024
=======================
```

## Execution Tests

### Test 1: Sobel Edge Detection (100 images from training set)

**Command**:
```bash
./mnist_processor --input data/mnist_train.csv --filter sobel --count 100
```

**Performance Results**:
- Successfully processed: **100 images**
- Total time: **523.51 ms**
- Average time per image: **5.131 ms**
- Throughput: **191.02 images/sec**

**Status**: ✅ Success

---

### Test 2: Gaussian Blur (100 images from training set)

**Command**:
```bash
./mnist_processor --input data/mnist_train.csv --filter blur --count 100 --sigma 1.5
```

**Performance Results**:
- Successfully processed: **100 images**
- Total time: **141.66 ms**
- Average time per image: **1.310 ms**
- Throughput: **705.93 images/sec**
- Sigma parameter: **1.5**

**Status**: ✅ Success

---

### Test 3: Sharpening Filter (50 images from training set)

**Command**:
```bash
./mnist_processor --input data/mnist_train.csv --filter sharpen --count 50
```

**Performance Results**:
- Successfully processed: **50 images**
- Total time: **191.82 ms**
- Average time per image: **3.692 ms**
- Throughput: **260.66 images/sec**

**Status**: ✅ Success

---

### Test 4: Brightness Adjustment (50 images from test set)

**Command**:
```bash
./mnist_processor --input data/mnist_test.csv --filter brightness --count 50 --brightness 1.3
```

**Performance Results**:
- Successfully processed: **50 images**
- Total time: **111.54 ms**
- Average time per image: **2.131 ms**
- Throughput: **448.27 images/sec**
- Brightness factor: **1.3**

**Status**: ✅ Success

---

## Output Files Generated

### Total Output Files
- **446 PGM files** generated in `output/` directory
- Includes both original and processed images for all tests

### File Naming Convention
- Original images: `original_<index>_label<digit>.pgm`
- Processed images: `processed_<filter>_<index>_label<digit>.pgm`

### Sample Output Files (First 20)
```
-rw-rw-r-- 1 intern intern 797 Mar  1 18:17 output/original_0_label5.pgm
-rw-rw-r-- 1 intern intern 797 Mar  1 18:17 output/original_0_label7.pgm
-rw-rw-r-- 1 intern intern 797 Mar  1 18:17 output/original_10_label0.pgm
-rw-rw-r-- 1 intern intern 797 Mar  1 18:17 output/original_10_label3.pgm
-rw-rw-r-- 1 intern intern 797 Mar  1 18:17 output/original_11_label5.pgm
-rw-rw-r-- 1 intern intern 797 Mar  1 18:17 output/original_11_label6.pgm
-rw-rw-r-- 1 intern intern 797 Mar  1 18:17 output/original_12_label3.pgm
-rw-rw-r-- 1 intern intern 797 Mar  1 18:17 output/original_12_label9.pgm
-rw-rw-r-- 1 intern intern 797 Mar  1 18:17 output/original_13_label0.pgm
-rw-rw-r-- 1 intern intern 797 Mar  1 18:17 output/original_13_label6.pgm
```

## Performance Summary

| Filter Type | Images Processed | Total Time (ms) | Avg Time/Image (ms) | Throughput (img/s) |
|-------------|------------------|-----------------|---------------------|-------------------|
| Sobel       | 100              | 523.51          | 5.131               | 191.02            |
| Blur        | 100              | 141.66          | 1.310               | 705.93            |
| Sharpen     | 50               | 191.82          | 3.692               | 260.66            |
| Brightness  | 50               | 111.54          | 2.131               | 448.27            |
| **Total**   | **300**          | **968.53**      | **3.066** (avg)     | **326.22** (avg)  |

## Command-Line Interface Verification

All tests were executed using command-line arguments only, demonstrating:
- ✅ `--input` parameter for dataset selection
- ✅ `--filter` parameter for algorithm selection
- ✅ `--count` parameter for batch size control
- ✅ `--sigma` parameter for blur customization
- ✅ `--brightness` parameter for brightness control
- ✅ Multiple datasets (train and test) successfully processed

## Code Repository Structure

```
course3_CUDA_at_Scale_Independent_Project/
├── src/
│   ├── image_processor.h        # CUDA kernel declarations
│   ├── image_processor.cu       # CUDA kernel implementations
│   └── main.cpp                 # CLI and main program
├── data/
│   ├── mnist_train.csv          # Training dataset
│   └── mnist_test.csv           # Test dataset
├── output/                      # Generated PGM images (446 files)
├── Makefile                     # Build configuration
├── run.sh                       # Convenience wrapper script
├── README.md                    # Comprehensive documentation
├── build.log                    # Build output log
├── execution_proof_*.log        # Execution logs (4 files)
└── EXECUTION_PROOF.md          # This file
```

## GPU Kernels Implemented

1. **Sobel Edge Detection Kernel**
   - 2D convolution with Sobel operators
   - Gradient magnitude computation
   - Boundary handling with clamping

2. **Gaussian Blur Kernel**
   - 5×5 dynamic Gaussian kernel
   - Configurable sigma parameter
   - Weighted average computation

3. **Sharpening Kernel**
   - 3×3 sharpening convolution
   - Edge enhancement
   - Value clamping to [0, 255]

4. **Brightness Adjustment Kernel**
   - Pixel-wise multiplication
   - Configurable brightness factor
   - Automatic range clamping

## Verification Artifacts

The following files serve as proof of successful execution:

1. **build.log** - Complete build output
2. **execution_proof_gpu_info.log** - GPU hardware information
3. **execution_proof_sobel.log** - Sobel filter execution log
4. **execution_proof_blur.log** - Gaussian blur execution log
5. **execution_proof_sharpen.log** - Sharpening filter execution log
6. **execution_proof_brightness.log** - Brightness adjustment execution log
7. **output/** directory - 446 PGM image files (original + processed)

## Conclusion

✅ **All requirements met**:
- ✅ GPU computation using custom CUDA kernels
- ✅ Processes hundreds of small images (300 total across tests)
- ✅ Multiple filter implementations
- ✅ Command-line interface with flexible arguments
- ✅ Comprehensive documentation (README.md)
- ✅ Build system (Makefile)
- ✅ Proof of execution (log files and output images)
- ✅ Performance metrics and timing data
- ✅ Follows Google C++ Style Guide
- ✅ Well-documented code with comments

**Project Status**: Complete and fully functional
