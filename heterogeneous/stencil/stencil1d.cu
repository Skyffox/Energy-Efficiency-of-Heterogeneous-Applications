#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

using namespace std;
using namespace chrono;


// Amount of cells, without the halo.
#define CELLS 150000

// Radius of the stencil: the amount of neighbours on each side that are used for the new value of a cell.
#define HALO 3

// Amount of GPU threads per block.
#define BLOCK_SIZE 512

// Value of every cell, including the halo.
#define VALUE 2


// Set every element of the array to the same number.
void fill(float *A, int n, int num) {
    for (int i = 0; i < n; i++) {
        A[i] = num;
    }
}


// 1D stencil on the CPU: the new value of a cell is the sum of the cell and its neighbours.
// The input starts with a halo of HALO cells and also ends with one, so all neighbours exist. The output has no halo.
void stencil_1d_cpu(float *in, float *out, int cells) {
    #pragma omp parallel for num_threads(4)
    for (int i = 0; i < cells; i++) {
        float result = 0;
        for (int offset = -HALO; offset <= HALO; offset++) {
            result += in[HALO + i + offset];
        }
        out[i] = result;
    }
}


// 1D stencil on the GPU, which does the same as the CPU version.
__global__ void stencil_1d(float *in, float *out, int cells) {
    // Index to access global memory.
    int gindex = threadIdx.x + blockIdx.x * blockDim.x;

    // The last block can have more threads than there are cells left.
    if (gindex >= cells) {
        return;
    }

    // Apply the stencil.
    float result = 0;
    for (int offset = -HALO; offset <= HALO; offset++) {
        result += in[HALO + gindex + offset];
    }

    // Store the result.
    out[gindex] = result;
}


// Check the result, which is known because all cells have the same value.
bool is_correct(float *out, int cells) {
    for (int i = 0; i < cells; i++) {
        if (out[i] != (2 * HALO + 1) * VALUE) {
            return false;
        }
    }
    return true;
}


// Appends the execution times (in nanoseconds) to stencil1d_gpu.txt or stencil1d_heterogeneous.txt.
//
// Arguments:
// - cpu_part:   ratio of the work given to the CPU (beta), 0 runs only on the GPU and 1 only on the CPU.
// - iterations: how often the CPU and GPU code is executed.
int main(int argc, char** argv) {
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

    // Split the cells: the CPU calculates the first cells and the GPU the others. Each iteration uses the same input, so
    // the parts do not have to exchange their results in between.
    int N = CELLS;
    int cpu_cells = round(cpu_part * N);
    int gpu_cells = N - cpu_cells;

    // The input of the GPU includes the neighbours on both sides.
    size_t gpu_in_bytes = (gpu_cells + 2 * HALO) * sizeof(float);
    size_t gpu_out_bytes = gpu_cells * sizeof(float);

    // Host memory, which the CPU part uses directly.
    float *host_in = (float *)malloc((N + 2 * HALO) * sizeof(float));
    float *host_out = (float *)malloc(N * sizeof(float));

    fill(host_in, N + 2 * HALO, VALUE);
    fill(host_out, N, 0);

    // GPU memory.
    float *dev_in = NULL, *dev_out = NULL;
    if (gpu_cells > 0) {
        cudaMalloc(&dev_in, gpu_in_bytes);
        cudaMalloc(&dev_out, gpu_out_bytes);
    }

    // Copy data to GPU.
    auto begin_H2D = high_resolution_clock::now();
    if (gpu_cells > 0) {
        cudaMemcpy(dev_in, host_in + cpu_cells, gpu_in_bytes, cudaMemcpyHostToDevice);
    }
    auto end_H2D = high_resolution_clock::now();

    // Enough blocks for one thread per cell, rounded up.
    int blocks = (gpu_cells + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Launch kernel.
    // A kernel launch returns immediately, so the CPU part runs while the GPU is busy.
    auto begin_kernel = high_resolution_clock::now();
    for (int i = 0; i < iterations; i++) {
        if (gpu_cells > 0) {
            stencil_1d<<<blocks, BLOCK_SIZE>>>(dev_in, dev_out, gpu_cells);
        }
        if (cpu_cells > 0) {
            stencil_1d_cpu(host_in, host_out, cpu_cells);
        }
    }
    cudaDeviceSynchronize();
    auto end_kernel = high_resolution_clock::now();

    // Copy result back to host, behind the cells of the CPU.
    auto begin_D2H = high_resolution_clock::now();
    if (gpu_cells > 0) {
        cudaMemcpy(host_out + cpu_cells, dev_out, gpu_out_bytes, cudaMemcpyDeviceToHost);
    }
    auto end_D2H = high_resolution_clock::now();

    auto H2D_time = duration_cast<nanoseconds>(end_H2D - begin_H2D).count();
    auto kernel_time = duration_cast<nanoseconds>(end_kernel - begin_kernel).count();
    auto D2H_time = duration_cast<nanoseconds>(end_D2H - begin_D2H).count();

    bool correct = is_correct(host_out, N);

    // Cleanup
    free(host_in);
    free(host_out);
    cudaFree(dev_in);
    cudaFree(dev_out);

    // Do not save the times of a failed run.
    if (!correct) {
        fprintf(stderr, "stencil1d: the result is incorrect for cpu_part %s.\n", argv[1]);
        return EXIT_FAILURE;
    }

    // The kernel time covers both the CPU and GPU part, because these run at the same time.
    ofstream output_file;
    output_file.open(cpu_part == 0 ? "stencil1d_gpu.txt" : "stencil1d_heterogeneous.txt", ios_base::app);
    output_file << "H2D: " << H2D_time << " kernel: " << kernel_time << " D2H: " << D2H_time;
    if (cpu_part != 0) {
        output_file << " " << cpu_part;
    }
    output_file << endl;

    return EXIT_SUCCESS;
}
