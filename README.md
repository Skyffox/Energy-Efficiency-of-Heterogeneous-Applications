# Performance and energy efficiency of heterogeneous applications

Bachelor thesis project supervised by Ana-Lucia Varbanescu. It investigates the tension between
performance and energy efficiency in heterogeneous applications: programs that divide their work between the CPU and
the GPU.

Four benchmarks (GEMM, reduction, 1D stencil and 2D stencil) are written in CUDA and OpenMP. Each one takes a ratio
*beta*, the part of the work that is given to the CPU (0 means GPU only). The benchmarks are run for 20 values of beta
between 0 and 0.5, five times each, while the power usage of the CPU and GPU is recorded. The execution time, power,
Energy Delay Product and FLOPS per watt are then plotted for two machines:

| Name | Machine          | CPU              | GPU         | Results                     |
|------|------------------|------------------|-------------|-----------------------------|
| PM   | Personal machine | Ryzen 7 1800X    | GTX 1080 Ti | `results/personal_machine/` |
| DM   | DAS-5 node       | Xeon E5-2630 v3  | GTX Titan X | `results/DAS/`              |

## Requirements

**Creating the plots**:

- Python 3.10 or newer
- The packages in `requirements.txt` (numpy and matplotlib)

**Running the experiments** needs a Linux machine with:

- An NVIDIA GPU with its driver (`nvidia-smi`) and the CUDA toolkit (`nvcc`)
- GCC with OpenMP, and `make`
- [LIKWID](https://github.com/RRZE-HPC/likwid) 5.0.1 (`likwid-perfctr`). See [Running the experiments](#running-the-experiments)
- A CPU with energy counters that are supported by LIKWID
- The Python requirements above

## How to run

Install the Python packages, preferably in a virtual environment:

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Creating the plots

With the measurements of the thesis in `results/`, run:

```
python plot.py
```

This overwrites the images in `plots/`. Use `--plots <folder>` to save them somewhere else and `--results <folder>` to
read other measurements. Add `--sleep` to also plot the power draw of the idle GPU, and `--threads` to also plot the
GEMM results of the DAS-5 for different amounts of CPU threads.

### Running the experiments

1. Download, build and install LIKWID. The commands below use the version of the thesis, which
   is a commit from shortly after the release of 5.0.1. Newer versions may work too, but have not been tested.

   ```
   git clone https://github.com/RRZE-HPC/likwid.git
   cd likwid
   git checkout 9c98fc5cfd
   make
   sudo make install
   ```

   For the thesis, `ACCESSMODE` in `config.mk` was changed from `accessdaemon` to `direct` before building. LIKWID then
   reads the hardware counters without its helper program, which means that `likwid-perfctr` itself needs root rights.

2. Give LIKWID access to the hardware counters. Reading them usually needs root rights:

   ```
   sudo modprobe msr
   ```

3. Build the benchmarks:

   ```
   make -C heterogeneous/gemm
   make -C heterogeneous/reduction
   make -C heterogeneous/stencil
   ```

   They can also be run separately, for example with 10% of the work on the CPU and 100 iterations:

   ```
   ./heterogeneous/gemm/gemm 0.1 100
   ```

4. Run all measurements. This can take more than a day, mostly because of GEMM:

   ```
   python logger.py
   ```

   Everything is saved in `results-new/personal_machine/`, in the layout that `plot.py` reads. `logger.py` stops if there
   are already measurements in that folder, so nothing is overwritten. Use `--output <folder>` to save them somewhere
   else, and `--sleep` to measure the idle machine for 5 minutes instead.

5. `plot.py` always compares two machines. On the second machine, save the measurements in the `DAS` folder:

   ```
   python logger.py --output results-new/DAS
   ```

6. With the `results-new/` folders of both machines combined, create the plots:

   ```
   python plot.py --results results-new
   ```

## Project layout

```
logger.py            Runs the benchmarks while logging the CPU and GPU power usage
plot.py              Creates the plots from the measurements
requirements.txt     Python packages
heterogeneous/       Source code and Makefiles of the benchmarks
  gemm/              Matrix multiplication
  reduction/         Sum of an array
  stencil/           1D and 2D stencil
results/             Measurements of the thesis
  personal_machine/  Personal machine: one folder per benchmark, and sleep/ for the idle machine
  DAS/               DAS-5 node: one folder per benchmark
  threads/           DAS-5 node: GEMM with different CPU threads, one folder per configuration
plots/               Created plots, one folder per benchmark
```

The measurements are named `<run>-<beta>-cpu.out` (output of `likwid-perfctr`) and `<run>-<beta>-gpu.out` (output of
`nvidia-smi`, one line per 500 ms).

### CPU thread configurations

The folders in `results/threads/` are named after the hardware threads of the DAS-5 node that were used. The node has
two CPUs with 8 cores each, and every core has two hardware threads:

| Folder               | Label in plots | Threads | Used cores                         |
|----------------------|----------------|---------|------------------------------------|
| `0-3_threads/`       | 4              | 4       | 4 cores, one thread each           |
| `0-7_threads/`       | 8              | 8       | 8 cores, one thread each           |
| `0-7_16-23_threads/` | 16-1           | 16      | 8 cores, two threads each          |
| `0-15_threads/`      | 16-2           | 16      | 16 separate cores, one thread each |
| `32_threads/`        | 32             | 32      | 16 cores, two threads each         |

## How the benchmarks divide the work

Every benchmark solves one problem of a fixed size, so the total amount of work is the same for each beta. The CPU
calculates the first part of the result, and the GPU the rest:

| Benchmark | Problem                       | Divided by |
|-----------|-------------------------------|------------|
| gemm      | 2000 x 2000 matrices          | Row        |
| reduction | 150,000 elements              | Element    |
| stencil1d | 150,000 cells                 | Cell       |
| stencil2d | 2000 x 2000 cells             | Row        |

The GPU starts one thread per element. A beta of 1 runs only on the CPU. After measuring, each benchmark checks its
result. If that is incorrect, it prints an error, saves no execution time and returns a non-zero exit code. `logger.py`
continues after such an error, so check its output for these messages.