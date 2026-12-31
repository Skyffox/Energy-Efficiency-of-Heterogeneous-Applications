#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

using namespace std;
using namespace chrono;


// Amount of elements, chosen so that 1 CPU thread without OpenMP takes about 10 seconds.
#define ELEMENTS 150000

// Amount of GPU threads per block, must be a power of 2.
#define BLOCK_SIZE 512

// Value of every element.
#define VALUE 2


// Set every element of the array to the same number.
void fill(float *A, int n, int num) {
    for (int i = 0; i < n; i++) {
        A[i] = num;
    }
}


// CPU reduction with the help of OpenMP. The for and simd constructs can be combined, to divide the execution of a
// loop into multiple threads, and then execute those loop slices in parallel using SIMD. SIMD means that multiple
// calculations will be performed simultaneously by the processor, using special instructions that perform the same
// calculation to multiple values at once.
int reduction_cpu(float *data, int size) {
    int sum = 0;
    #pragma omp parallel for simd reduction(+:sum) num_threads(4)
    for (int i = 0; i < size; i++) {
        sum += data[i];
    }
    return sum;
}


// Reduction on the GPU. Each block sums BLOCK_SIZE elements in shared memory, by adding pairs of partial sums until one
// sum is left. That sum is stored in block_sums, main adds these together.
// See reduction kernel of nvidia https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf
__global__ void reduce_gpu(float *data, int *block_sums, int size) {
    __shared__ int sdata[BLOCK_SIZE];

    // Each thread loads one element from global to shared mem. The last block can have more threads than there are
    // elements left, these threads load 0.
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = i < size ? data[i] : 0;

    __syncthreads();

    // Do the reduction in shared mem, s is the distance between the pairs and doubles each step.
    for (int s = 1; s < blockDim.x; s *= 2) {
        int index = 2 * s * tid;

        if (index < blockDim.x) {
            sdata[index] += sdata[index + s];
        }
        __syncthreads();
    }

    // Write results for this block to global mem
    if (tid == 0) {
        block_sums[blockIdx.x] = sdata[0];
    }
}


// Check the result, which is known because all elements are the same.
bool is_correct(int sum, int size) {
    return sum == size * VALUE;
}


// Appends the execution times (in nanoseconds) to reduction_gpu.txt or reduction_heterogeneous.txt.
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

    // Split the elements: the CPU sums the first elements and the GPU the others.
    int N = ELEMENTS;
    int cpu_size = round(cpu_part * N);
    int gpu_size = N - cpu_size;

    // Enough blocks for one thread per element, rounded up.
    int blocks = (gpu_size + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Pinned host memory, which is faster to copy to and from the GPU. The CPU part uses host_in directly.
    float *host_in;
    int *host_sums = NULL;
    cudaMallocHost(&host_in, N * sizeof(float));

    fill(host_in, N, VALUE);

    // Memory for the GPU part.
    float *dev_in = NULL;
    int *dev_sums = NULL;
    if (gpu_size > 0) {
        cudaMallocHost(&host_sums, blocks * sizeof(int));
        cudaMalloc(&dev_in, gpu_size * sizeof(float));
        cudaMalloc(&dev_sums, blocks * sizeof(int));
    }

    // Copy data to GPU.
    auto begin_H2D = high_resolution_clock::now();
    if (gpu_size > 0) {
        cudaMemcpy(dev_in, host_in + cpu_size, gpu_size * sizeof(float), cudaMemcpyHostToDevice);
    }
    auto end_H2D = high_resolution_clock::now();

    // Execute kernel.
    // A kernel launch returns immediately, so the CPU part runs while the GPU is busy.
    int sum = 0;
    auto begin_kernel = high_resolution_clock::now();
    for (int i = 0; i < iterations; i++) {
        if (gpu_size > 0) {
            reduce_gpu<<<blocks, BLOCK_SIZE>>>(dev_in, dev_sums, gpu_size);
        }
        if (cpu_size > 0) {
            sum = reduction_cpu(host_in, cpu_size);
        }
    }
    cudaDeviceSynchronize();
    auto end_kernel = high_resolution_clock::now();

    // Copy back to host, and add the sums of the blocks to that of the CPU.
    auto begin_D2H = high_resolution_clock::now();
    if (gpu_size > 0) {
        cudaMemcpy(host_sums, dev_sums, blocks * sizeof(int), cudaMemcpyDeviceToHost);
        for (int i = 0; i < blocks; i++) {
            sum += host_sums[i];
        }
    }
    auto end_D2H = high_resolution_clock::now();

    auto H2D_time = duration_cast<nanoseconds>(end_H2D - begin_H2D).count();
    auto kernel_time = duration_cast<nanoseconds>(end_kernel - begin_kernel).count();
    auto D2H_time = duration_cast<nanoseconds>(end_D2H - begin_D2H).count();

    cudaFree(dev_in);
    cudaFree(dev_sums);
    cudaFreeHost(host_in);
    if (host_sums != NULL) {
        cudaFreeHost(host_sums);
    }

    // Do not save the times of a failed run.
    if (!is_correct(sum, N)) {
        fprintf(stderr, "reduction: the result is incorrect for cpu_part %s.\n", argv[1]);
        return EXIT_FAILURE;
    }

    // The kernel time covers both the CPU and GPU part, because these run at the same time.
    ofstream output_file;
    output_file.open(cpu_part == 0 ? "reduction_gpu.txt" : "reduction_heterogeneous.txt", ios_base::app);
    output_file << "H2D: " << H2D_time << " kernel: " << kernel_time << " D2H: " << D2H_time;
    if (cpu_part != 0) {
        output_file << " " << cpu_part;
    }
    output_file << endl;

    return EXIT_SUCCESS;
}
