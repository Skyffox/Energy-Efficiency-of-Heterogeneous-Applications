#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

using namespace std;
using namespace chrono;


// Side of the grid.
#define SIDE 2000

// Radius of the stencil: the amount of neighbours on each side that are used for the new value of a cell.
#define HALO 3

// Amount of GPU threads per block.
#define BLOCK_SIZE 512

// Value of every cell.
#define VALUE 2


// Set every element of the array to the same number.
void fill(float *A, int n, int num) {
    for (int i = 0; i < n; i++) {
        A[i] = num;
    }
}


// 2D stencil on the CPU, for the first rows of a grid of side x side cells. The new value of a cell is 1 + the sum of
// the surrounding square of 7 x 7 cells, including the cell itself. Neighbours outside of the grid count as 1.
void stencil_2d_cpu(float* in, float* out, int rows, int side) {
    #pragma omp parallel for num_threads(4)
    for (int row = 0; row < rows; row++) {
        for (int col = 0; col < side; col++) {
            float result = 1;
            for (int r = row - HALO; r <= row + HALO; r++) {
                for (int c = col - HALO; c <= col + HALO; c++) {
                    if (r < 0 || c < 0 || r >= side || c >= side) {
                        result += 1;
                        continue;
                    }
                    result += in[r * side + c];
                }
            }
            out[row * side + col] = result;
        }
    }
}


// 2D stencil on the GPU, which does the same as the CPU version for the rows from first_row until the end of the grid.
// The input starts at row first_in_row of the grid, because it includes the neighbours above first_row. The output
// starts at first_row.
__global__ void stencil_2d(float* in, float* out, int first_row, int first_in_row, int side) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // The last block can have more threads than there are cells left.
    if (idx >= (side - first_row) * side) {
        return;
    }

    // Position in the whole grid.
    int row = first_row + idx / side;
    int col = idx % side;

    // Apply the stencil.
    float result = 1;
    for (int r = row - HALO; r <= row + HALO; r++) {
        for (int c = col - HALO; c <= col + HALO; c++) {
            if (r < 0 || c < 0 || r >= side || c >= side) {
                result += 1;
                continue;
            }
            result += in[(r - first_in_row) * side + c];
        }
    }

    // Store the result
    out[idx] = result;
}


// Amount of cells from i - HALO to i + HALO that are inside the grid.
int cells_inside(int i, int side) {
    return min(i + HALO, side - 1) - max(i - HALO, 0) + 1;
}


// Check the result, which is known because all cells have the same value.
bool is_correct(float *out, int side) {
    int square = (2 * HALO + 1) * (2 * HALO + 1);

    for (int row = 0; row < side; row++) {
        for (int col = 0; col < side; col++) {
            int inside = cells_inside(row, side) * cells_inside(col, side);
            if (out[row * side + col] != 1 + inside * VALUE + (square - inside)) {
                return false;
            }
        }
    }
    return true;
}


// Appends the execution times (in nanoseconds) to stencil2d_gpu.txt or stencil2d_heterogeneous.txt.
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

    // Split the rows: the CPU calculates the first rows and the GPU the others. Each iteration uses the same input, so
    // the parts do not have to exchange their results in between.
    int N = SIDE;
    int cpu_rows = round(cpu_part * N);
    int gpu_rows = N - cpu_rows;

    // The input of the GPU includes the neighbours above its first row, if there are any.
    int first_in_row = max(cpu_rows - HALO, 0);
    size_t gpu_in_bytes = (N - first_in_row) * N * sizeof(float);
    size_t gpu_out_bytes = gpu_rows * N * sizeof(float);

    // Host memory, which the CPU part uses directly.
    float *host_in = (float *)malloc(N * N * sizeof(float));
    float *host_out = (float *)malloc(N * N * sizeof(float));

    fill(host_in, N * N, VALUE);
    fill(host_out, N * N, 0);

    // GPU memory.
    float *dev_in = NULL, *dev_out = NULL;
    if (gpu_rows > 0) {
        cudaMalloc(&dev_in, gpu_in_bytes);
        cudaMalloc(&dev_out, gpu_out_bytes);
    }

    // Copy data to GPU.
    auto begin_H2D = high_resolution_clock::now();
    if (gpu_rows > 0) {
        cudaMemcpy(dev_in, host_in + first_in_row * N, gpu_in_bytes, cudaMemcpyHostToDevice);
    }
    auto end_H2D = high_resolution_clock::now();

    // Enough blocks for one thread per cell, rounded up.
    int blocks = (gpu_rows * N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Launch kernel.
    // A kernel launch returns immediately, so the CPU part runs while the GPU is busy.
    auto begin_kernel = high_resolution_clock::now();
    for (int i = 0; i < iterations; i++) {
        if (gpu_rows > 0) {
            stencil_2d<<<blocks, BLOCK_SIZE>>>(dev_in, dev_out, cpu_rows, first_in_row, N);
        }
        if (cpu_rows > 0) {
            stencil_2d_cpu(host_in, host_out, cpu_rows, N);
        }
    }
    cudaDeviceSynchronize();
    auto end_kernel = high_resolution_clock::now();

    // Copy result back to host, behind the rows of the CPU.
    auto begin_D2H = high_resolution_clock::now();
    if (gpu_rows > 0) {
        cudaMemcpy(host_out + cpu_rows * N, dev_out, gpu_out_bytes, cudaMemcpyDeviceToHost);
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
        fprintf(stderr, "stencil2d: the result is incorrect for cpu_part %s.\n", argv[1]);
        return EXIT_FAILURE;
    }

    // The kernel time covers both the CPU and GPU part, because these run at the same time.
    ofstream output_file;
    output_file.open(cpu_part == 0 ? "stencil2d_gpu.txt" : "stencil2d_heterogeneous.txt", ios_base::app);
    output_file << "H2D: " << H2D_time << " kernel: " << kernel_time << " D2H: " << D2H_time;
    if (cpu_part != 0) {
        output_file << " " << cpu_part;
    }
    output_file << endl;

    return EXIT_SUCCESS;
}
