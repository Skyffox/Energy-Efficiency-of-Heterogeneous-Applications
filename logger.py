"""Log the power usage of the CPU and GPU while running the heterogeneous benchmarks.

The CPU is measured with likwid-perfctr and the GPU with nvidia-smi. Linux only.

Supervisor: Ana-Lucia Varbanescu
"""

import argparse
import sys
from os import killpg  # pylint: disable=no-name-in-module  # does not exist on Windows, this script is Linux only
from os.path import relpath
from pathlib import Path
from signal import SIGTERM
from subprocess import Popen, run
from tempfile import TemporaryDirectory
from time import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent

# Query the GPU every 500 milliseconds. plot.py depends on the order of these fields.
GPU_FIELDS = [
    "timestamp",
    "fan.speed",
    "utilization.gpu",
    "utilization.memory",
    "temperature.gpu",
    "power.draw",
    "power.limit",
]
GPU_COMMAND = ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader", "-lms", "500"]

# Measure the ENERGY performance group of LIKWID, even if the counters are in use (--force), and print it as CSV (-O).
CPU_COMMAND = ["likwid-perfctr", "-g", "ENERGY", "--force", "-O"]

# Path to the binary and the amount of iterations for each benchmark.
BENCHMARKS = {
    "gemm": (REPO_ROOT / "heterogeneous/gemm/gemm", 2500),
    "reduction": (REPO_ROOT / "heterogeneous/reduction/reduction", 1000000),
    "stencil1d": (REPO_ROOT / "heterogeneous/stencil/stencil1d", 1000000),
    "stencil2d": (REPO_ROOT / "heterogeneous/stencil/stencil2d", 5000),
}

# Warm up the GPU before each series of measurements, so the first one does not start on a cold GPU.
# The order of the arguments is: cpu_part iterations. The amount of iterations keeps the GPU busy for about half a minute.
WARMUP_COMMAND = [REPO_ROOT / "heterogeneous/gemm/gemm", "0", "65"]

# Ratio of the work given to the CPU: a set of small steps and then bigger steps to determine the optimal beta.
BETAS = np.append(np.arange(0, 0.3, 0.02), np.arange(0.3, 0.54, 0.05)).round(decimals=2)
RUNS = 5


def create_folders(folders):
    """Create the folders for the measurements, or stop if there are already measurements in one of them."""
    for folder in folders:
        if folder.exists() and any(folder.iterdir()):
            sys.exit(f"{folder} already contains files. Use --output to choose another folder, or remove it first.")
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)


def warm_up():
    """Warm up the GPU, in a temporary folder because the execution time of this run is not needed."""
    with TemporaryDirectory() as folder:
        run(WARMUP_COMMAND, cwd=folder, check=False)


def run_experiment(command, folder, log_name, times_name, name, *, beta=None):
    """Run one command in the given folder, while recording the data of the CPU and GPU.

    The output of likwid-perfctr is written to <log_name>-cpu.out and that of nvidia-smi to <log_name>-gpu.out. The total
    duration is appended to <times_name>-times.out.
    """
    print(f"{name} experiment started with beta: {beta}")
    start = time()

    with open(folder / f"{log_name}-cpu.out", "w") as output_cpu, open(folder / f"{log_name}-gpu.out", "w") as output_gpu:
        # Start nvidia-smi in its own session, so it can be killed together with any child processes.
        # The with-statement waits until it has stopped.
        with Popen(GPU_COMMAND, stdout=output_gpu, start_new_session=True) as gpu_logger:
            try:
                run(CPU_COMMAND + command, stdout=output_cpu, cwd=folder, check=False)
            finally:
                killpg(gpu_logger.pid, SIGTERM)

    with open(folder / f"{times_name}-times.out", "a") as experiment_times:
        experiment_times.write(f"DONE! {name} experiment took: {time() - start} seconds for beta: {beta}\n")


def run_sleep(output):
    """Measure the idle CPU and GPU for 5 minutes."""
    folder = output / "sleep"
    create_folders([folder])
    run_experiment(["sleep", "300"], folder, "sleep", "sleep", "sleep")


def run_benchmarks(output):
    """Run every benchmark for each beta.

    The benchmarks save their execution times in the folder they are started from, so they are started from the folder of
    their measurements. That is where plot.py expects them.
    """
    create_folders([output / name for name in BENCHMARKS])

    for name, (binary, iterations) in BENCHMARKS.items():
        folder = output / name
        # A relative path, because spaces in the location of the repository could be a problem for likwid-perfctr.
        program = relpath(binary, folder)

        for i in range(RUNS):
            warm_up()

            for beta in BETAS:
                run_experiment([program, str(beta), str(iterations)], folder, f"{i}-{beta}", i, name, beta=beta)


def parse_args():
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results-new/personal_machine",
                        help="folder to store the measurements in, which may not contain measurements yet "
                             "(default: results-new/personal_machine, to keep the original results)")
    parser.add_argument("--sleep", action="store_true", help="measure the idle machine instead of the benchmarks")
    return parser.parse_args()


def main():
    """Run the idle measurement or the benchmarks, depending on the arguments."""
    args = parse_args()
    output = args.output.resolve()

    if args.sleep:
        run_sleep(output)
    else:
        run_benchmarks(output)


if __name__ == "__main__":
    main()
