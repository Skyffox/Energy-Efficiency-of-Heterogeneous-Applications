"""Plot the CPU and GPU measurements collected by logger.py.

Results of two machines are compared: the personal machine (PM, results/personal_machine/<benchmark>/) and a DAS-5 node
(DM, results/DAS/<benchmark>/).
"""

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent

# Ratio of the work given to the CPU, and how often each ratio was measured.
BETAS = np.append(np.arange(0, 0.3, 0.02), np.arange(0.3, 0.54, 0.05)).round(decimals=2)
RUNS = 5

# The theoretical amount of operations done per benchmark: operations per iteration * iterations (see logger.py).
# A cell of the stencils is the sum of 7 (1D) or 7 * 7 (2D) cells.
OPERATIONS = {
    "gemm": 2 * 2000**3 * 2500,
    "reduction": 150000 * 1000000,
    "stencil1d": 7 * 150000 * 1000000,
    "stencil2d": 7 * 7 * 2000**2 * 5000,
}

# Folder in results/threads/ with the GEMM results per CPU thread configuration of the DAS-5, and the label used in the
# plots. The folders are named after the hardware threads that were used, the labels after the amount. 16 threads were
# tested in two ways: 8 cores with two threads each (16-1), and 16 separate cores (16-2).
THREAD_CONFIGS = {
    "0-3_threads": "4",
    "0-7_threads": "8",
    "0-7_16-23_threads": "16-1",
    "0-15_threads": "16-2",
    "32_threads": "32",
}


@dataclass
class Measurements:
    """Measurements of one benchmark on one machine.

    Each list holds one list per beta (in the order of BETAS), which holds one value per run. The times are in seconds,
    the power in watts and the energy in joules.
    """

    times: list
    gpu_power: list
    cpu_power: list
    cpu_energy: list

    @property
    def mean_time(self):
        """Mean execution time per beta."""
        return mean_per_beta(self.times)

    @property
    def std_time(self):
        """Standard deviation of the execution time per beta."""
        return np.array([np.std(runs) for runs in self.times])

    @property
    def mean_gpu_power(self):
        """Mean GPU power per beta."""
        return mean_per_beta(self.gpu_power)

    @property
    def mean_cpu_power(self):
        """Mean CPU power per beta."""
        return mean_per_beta(self.cpu_power)

    @property
    def total_power(self):
        """Mean power of the GPU and CPU together per beta."""
        return self.mean_gpu_power + self.mean_cpu_power

    @property
    def total_energy(self):
        """Energy used by the GPU and CPU together per beta."""
        # LIKWID reports the energy of the CPU directly, for the GPU only the power was logged.
        return self.mean_gpu_power * self.mean_time + mean_per_beta(self.cpu_energy)

    @property
    def energy_delay_product(self):
        """Total energy multiplied by the mean execution time per beta."""
        return self.total_energy * self.mean_time

    def flops_per_watt(self, operations):
        """Operations per second per watt for each beta, given the total amount of operations."""
        return operations / self.mean_time / self.total_power


def mean_per_beta(values):
    """Average the runs of each beta."""
    return np.array([np.mean(runs) for runs in values])


def divide_chunks(values, size):
    """Divide a list up into a list of lists of the given size."""
    return [values[i:i + size] for i in range(0, len(values), size)]


def find_logs(folder, unit):
    """Find the "<run>-<beta>-<unit>.out" files (unit is cpu or gpu), as one list of runs per beta."""

    def beta_then_run(file):
        run, beta, _ = file.name.split("-")
        return float(beta), int(run)

    return divide_chunks(sorted(folder.glob(f"*-*-{unit}.out"), key=beta_then_run), RUNS)


def read_execution_times(folder, benchmark):
    """Read the execution times (transfers + kernel) in seconds, as one list of runs per beta."""

    def total_seconds(fields):
        # A line looks like: "H2D: <ns> kernel: <ns> D2H: <ns> [beta]".
        return round((float(fields[1]) + float(fields[3]) + float(fields[5])) / 1000000000, 2)

    gpu_lines = (folder / f"{benchmark}_gpu.txt").read_text().splitlines()
    het_lines = (folder / f"{benchmark}_heterogeneous.txt").read_text().splitlines()

    # The GPU only runs have a beta of 0, so these come first.
    gpu = [line.split() for line in gpu_lines]
    het = sorted((line.split() for line in het_lines), key=lambda fields: float(fields[6]))

    return divide_chunks([total_seconds(fields) for fields in gpu + het], RUNS)


def read_power_draw(file):
    """Read all power draw samples (in watts) from an nvidia-smi log."""
    with open(file) as f:
        # power.draw is the sixth field (see GPU_FIELDS in logger.py), and looks like " 93.27 W".
        return [float(line.split(",")[5].split("W")[0]) for line in f]


def read_elapsed_seconds(file):
    """Read the time of all samples from an nvidia-smi log, in seconds since the first sample."""
    with open(file) as f:
        times = [datetime.strptime(line.split(",")[0], "%Y/%m/%d %H:%M:%S.%f") for line in f]
    return [(time - times[0]).total_seconds() for time in times]


def read_gpu_power(folder):
    """Read the average GPU power draw of each run."""
    return [[round(np.mean(read_power_draw(file)), 2) for file in runs] for runs in find_logs(folder, "gpu")]


def read_cpu_stats(folder):
    """Read the CPU package power and energy of each run, from the output of likwid-perfctr.

    The STAT lines hold the sum, min, max and average of all hardware threads. The sum is used, because the value of the
    whole package is reported on one thread and is 0 for the others. The metrics are called "Power PKG" and "Energy PKG"
    for the AMD CPU of the PM, and "Power" and "Energy" for the Intel CPU of the DM.
    """
    power, energy = [], []

    for runs in find_logs(folder, "cpu"):
        run_power, run_energy = [], []
        for file in runs:
            with open(file) as f:
                for line in f:
                    fields = line.split(",")
                    if fields[0] in ("Power PKG [W] STAT", "Power [W] STAT"):
                        run_power.append(round(float(fields[1]), 2))
                    elif fields[0] in ("Energy PKG [J] STAT", "Energy [J] STAT"):
                        run_energy.append(round(float(fields[1]), 2))
        power.append(run_power)
        energy.append(run_energy)

    return power, energy


def read_measurements(folder, benchmark):
    """Read everything that was measured for one benchmark on one machine."""
    cpu_power, cpu_energy = read_cpu_stats(folder)
    return Measurements(read_execution_times(folder, benchmark), read_gpu_power(folder), cpu_power, cpu_energy)


def save_plot(file, xlabel, ylabel):
    """Label, save and close the current figure."""
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()

    file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(file)
    plt.close()


def label_bars(bars):
    """Display the height of each bar above it."""
    for rectangle in bars:
        height = rectangle.get_height()
        plt.text(rectangle.get_x() + rectangle.get_width() / 2, height, f"{height:.1f}", ha="center", va="bottom")


def plot_comparison(pm, dm, file, ylabel, *, pm_std=0, dm_std=0, show_values=False):
    """Plot the values of both machines next to each other for each beta."""
    plt.figure(figsize=(16, 8))
    idx = np.arange(len(BETAS))
    width = 0.35

    pm_bars = plt.bar(idx - width, pm, width, yerr=pm_std, label="PM")
    dm_bars = plt.bar(idx, dm, width, yerr=dm_std, label="DM")
    if show_values:
        label_bars(pm_bars)
        label_bars(dm_bars)

    plt.xticks(idx, BETAS, rotation=20)
    plt.legend()
    save_plot(file, "Beta", ylabel)


def plot_power(pm, dm, file):
    """Plot the GPU and CPU power stacked on top of each other, for both machines."""
    plt.figure(figsize=(16, 8))
    idx = np.arange(len(BETAS))
    width = 0.35

    plt.bar(idx - width, pm.mean_gpu_power, width, label="PM: GTX 1080 Ti", color="lightcoral")
    plt.bar(idx - width, pm.mean_cpu_power, width, bottom=pm.mean_gpu_power, label="PM: Ryzen 7 1800X", color="lime")
    plt.bar(idx, dm.mean_gpu_power, width, label="DM: GTX Titan X", color="grey")
    plt.bar(idx, dm.mean_cpu_power, width, bottom=dm.mean_gpu_power, label="DM: Xeon E5-2630 v3", color="violet")

    plt.xticks(idx, BETAS, rotation=20)
    plt.legend()
    save_plot(file, "Beta", "Power (in watts)")


def plot_benchmark(results, plots, benchmark):
    """Create all plots of one benchmark."""
    pm = read_measurements(results / "personal_machine" / benchmark, benchmark)
    dm = read_measurements(results / "DAS" / benchmark, benchmark)
    operations = OPERATIONS[benchmark]
    folder = plots / benchmark

    plot_comparison(pm.mean_time, dm.mean_time, folder / "execution_times.png", "Execution time (in seconds)", pm_std=pm.std_time, dm_std=dm.std_time, show_values=True)

    plot_power(pm, dm, folder / "total_power.png")

    plot_comparison(pm.energy_delay_product, dm.energy_delay_product, folder / "EDP.png", "Energy Delay Product")

    plot_comparison(pm.flops_per_watt(operations), dm.flops_per_watt(operations), folder / "flops_per_watt.png", "FLOPS per watt")


def plot_thread_bars(values, file, ylabel, stacked_values=None):
    """Plot one bar per thread configuration for each beta, optionally with a second set of bars on top."""
    plt.figure(figsize=(16, 8))
    idx = np.arange(len(BETAS))
    width = 0.15
    suffix = "" if stacked_values is None else " gpu"

    # There are 5 bars per beta, i - 2 centers these around the tick.
    for i, (label, heights) in enumerate(zip(THREAD_CONFIGS.values(), values, strict=True)):
        plt.bar(idx + (i - 2) * width, heights, width, label=label + suffix)

    if stacked_values is not None:
        for i, (label, heights) in enumerate(zip(THREAD_CONFIGS.values(), stacked_values, strict=True)):
            plt.bar(idx + (i - 2) * width, heights, width, bottom=values[i], label=label + " cpu")

    plt.xticks(idx, BETAS, rotation=20)
    plt.legend()
    save_plot(file, "Betas", ylabel)


def plot_threads(results, plots):
    """Compare the GEMM results of the DAS-5 for different amounts of CPU threads."""
    configs = [read_measurements(results / "threads" / folder, "gemm") for folder in THREAD_CONFIGS]
    folder = plots / "threads"

    plot_thread_bars([c.mean_time for c in configs], folder / "execution_time.png", "Execution time (in seconds)")
    plot_thread_bars([c.mean_gpu_power for c in configs], folder / "total_power.png", "Power (in watts)", stacked_values=[c.mean_cpu_power for c in configs])
    plot_thread_bars([c.energy_delay_product for c in configs], folder / "edp.png", "Energy Delay Product")
    plot_thread_bars([c.flops_per_watt(OPERATIONS["gemm"]) for c in configs], folder / "flops_per_watt.png", "Flops per watt")


def plot_sleep(results, plots):
    """Plot the GPU power draw of the idle (sleep) experiment."""
    file = results / "personal_machine" / "sleep" / "sleep-gpu.out"

    plt.figure(figsize=(16, 8))
    plt.plot(read_elapsed_seconds(file), read_power_draw(file))
    plt.title("GPU power draw when idling")
    save_plot(plots / "sleep" / "gpu_power_draw.png", "Time (in seconds)", "Power draw (in watts)")


def parse_args():
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results", help="folder with the measurements")
    parser.add_argument("--plots", type=Path, default=REPO_ROOT / "plots", help="folder to save the plots in")
    parser.add_argument("--sleep", action="store_true", help="also plot the idle (sleep) experiment")
    parser.add_argument("--threads", action="store_true", help="also plot the CPU thread experiment")
    return parser.parse_args()


def main():
    """Create the plots of all benchmarks, and of the optional experiments."""
    args = parse_args()

    for benchmark in OPERATIONS:
        plot_benchmark(args.results, args.plots, benchmark)
    if args.threads:
        plot_threads(args.results, args.plots)
    if args.sleep:
        plot_sleep(args.results, args.plots)


if __name__ == "__main__":
    main()
