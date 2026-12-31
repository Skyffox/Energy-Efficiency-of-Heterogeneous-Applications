#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

using namespace std;
using namespace chrono;


// Side of the matrices.
#define SIDE 2000

// Amount of GPU threads per block.
#define BLOCK_SIZE 512

// Value of every element of A and B.
#define VALUE 2


// Set every element of the arrays to the same number.
void fill(float *A, float *B, int n, int num) {
    for (int i = 0; i < n; i++) {
        A[i] = num;
        B[i] = num;
    }
}


// GEMM (matrix multiplication, C = A * B) on the CPU, for the first rows of A and C.
// The loop order i, k, j walks through B and C row by row, which makes better use of the cache than i, j, k.
void gemm_cpu(float *A, float *B, float *C, int rows, int size) {
    #pragma omp parallel for num_threads(4)
    for (int i = 0; i < rows; i++) {
        // Start at 0, otherwise the result of the previous iteration is included.
        for (int j = 0; j < size; j++) {
            C[i * size + j] = 0;
        }
        for (int k = 0; k < size; k++) {
            float A_PART = A[i * size + k];
            for (int j = 0; j < size; j++) {
                C[i * size + j] += A_PART * B[k * size + j];
            }
        }
    }
}


// GEMM on the GPU, where A and C only hold the rows of the GPU. Each thread calculates one element of C: the dot
// product of a row of A and a column of B.
__global__ void gemm_gpu(float *A, float *B, float *C, int rows, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // The last block can have more threads than there are elements left.
    if (idx >= rows * size) {
        return;
    }

    int row = idx / size;
    int col = idx % size;

    float tmp_sum = 0.0f;
    for (int i = 0; i < size; i++) {
        tmp_sum += A[row * size + i] * B[i * size + col];
    }
    C[idx] = tmp_sum;
}


// Check the result, which is known because all elements of A and B are the same.
bool is_correct(float *C, int size) {
    for (int i = 0; i < size * size; i++) {
        if (C[i] != size * VALUE * VALUE) {
            return false;
        }
    }
    return true;
}


// Appends the execution times (in nanoseconds) to gemm_gpu.txt or gemm_heterogeneous.txt.
//
// Arguments:
// - cpu_part:   ratio of the work given to the CPU (beta), 0 runs only on the GPU and 1 only on the CPU.
// - iterations: how often the CPU and GPU code is executed.
int main(int argc, char *argv[]) {
    if (argc != 3) {
        printf("Usage: %s cpu_part iterations\n", argv[0]);
        return EXIT_FAILURE;
    }

    float cpu_part = strtof(argv[1], NULL);
    int iterations = strtof(argv[2], NULL);

    if (cpu_part < 0 || cpu_part > 1 || iterations < 1) {
        printf("Argument incorrectly set.\n");
        return EXIT_FAILURE;
    }

    // Split the rows of A and C: the CPU calculates the first rows and the GPU the others. Both need all of B.
    int N = SIDE;
    int cpu_rows = round(cpu_part * N);
    int gpu_rows = N - cpu_rows;

    size_t matrix_bytes = N * N * sizeof(float);
    size_t gpu_bytes = gpu_rows * N * sizeof(float);

    // Pinned host memory, which is faster to copy to and from the GPU. The CPU part uses these arrays directly.
    float *host_A, *host_B, *host_C;
    cudaMallocHost(&host_A, matrix_bytes);
    cudaMallocHost(&host_B, matrix_bytes);
    cudaMallocHost(&host_C, matrix_bytes);

    fill(host_A, host_B, N * N, VALUE);

    // GPU memory.
    float *dev_A = NULL, *dev_B = NULL, *dev_C = NULL;
    if (gpu_rows > 0) {
        cudaMalloc(&dev_A, gpu_bytes);
        cudaMalloc(&dev_B, matrix_bytes);
        cudaMalloc(&dev_C, gpu_bytes);
    }

    // Copy input to GPU.
    auto begin_H2D = high_resolution_clock::now();
    if (gpu_rows > 0) {
        cudaMemcpy(dev_A, host_A + cpu_rows * N, gpu_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dev_B, host_B, matrix_bytes, cudaMemcpyHostToDevice);
    }
    auto end_H2D = high_resolution_clock::now();

    // Enough blocks for one thread per element, rounded up.
    int blocks = (gpu_rows * N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // A kernel launch returns immediately, so the CPU part runs while the GPU is busy.
    auto begin_kernel = high_resolution_clock::now();
    for (int i = 0; i < iterations; i++) {
        if (gpu_rows > 0) {
            gemm_gpu<<<blocks, BLOCK_SIZE>>>(dev_A, dev_B, dev_C, gpu_rows, N);
        }
        if (cpu_rows > 0) {
            gemm_cpu(host_A, host_B, host_C, cpu_rows, N);
        }
    }
    cudaDeviceSynchronize();
    auto end_kernel = high_resolution_clock::now();

    // Copy back to host, behind the rows of the CPU.
    auto begin_D2H = high_resolution_clock::now();
    if (gpu_rows > 0) {
        cudaMemcpy(host_C + cpu_rows * N, dev_C, gpu_bytes, cudaMemcpyDeviceToHost);
    }
    auto end_D2H = high_resolution_clock::now();

    auto H2D_time = duration_cast<nanoseconds>(end_H2D - begin_H2D).count();
    auto kernel_time = duration_cast<nanoseconds>(end_kernel - begin_kernel).count();
    auto D2H_time = duration_cast<nanoseconds>(end_D2H - begin_D2H).count();

    bool correct = is_correct(host_C, N);

    cudaFree(dev_A);
    cudaFree(dev_B);
    cudaFree(dev_C);
    cudaFreeHost(host_A);
    cudaFreeHost(host_B);
    cudaFreeHost(host_C);

    // Do not save the times of a failed run.
    if (!correct) {
        fprintf(stderr, "gemm: the result is incorrect for cpu_part %s.\n", argv[1]);
        return EXIT_FAILURE;
    }

    // The kernel time covers both the CPU and GPU part, because these run at the same time.
    ofstream output_file;
    output_file.open(cpu_part == 0 ? "gemm_gpu.txt" : "gemm_heterogeneous.txt", ios_base::app);
    output_file << "H2D: " << H2D_time << " kernel: " << kernel_time << " D2H: " << D2H_time;
    if (cpu_part != 0) {
        output_file << " " << cpu_part;
    }
    output_file << endl;

    return EXIT_SUCCESS;
}
