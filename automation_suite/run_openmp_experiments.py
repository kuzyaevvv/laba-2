from pathlib import Path
import csv
import re
import subprocess

import numpy as np


root = Path(__file__).resolve().parents[1]
exe_candidates = [
    root / "lab2_omp.exe",
    root / "лаба один.exe",
]
data_dir = root / "input_sets"
results_dir = root / "benchmark_reports"
results_dir.mkdir(exist_ok=True)
results_csv = results_dir / "openmp_results.csv"

sizes = [200, 400, 800, 1200, 1600, 2000]
thread_counts = [1, 2, 4, 8]
core_counts = [1, 2, 4, 8]

line_re = re.compile(r"N=(\d+)\s+\|\s+Threads:\s+(\d+)\s+\|\s+Cores:\s+(-?\d+)\s+\|\s+Time:\s+(\d+)\s+ms")


def read_matrix(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as f:
        n = int(f.readline().strip())
        mat = np.loadtxt(f, dtype=np.float64)
    return mat.reshape((n, n))


exe = next((candidate for candidate in exe_candidates if candidate.exists()), None)
if exe is None:
    names = ", ".join(str(path.name) for path in exe_candidates)
    raise SystemExit(
        f"Executable not found. Expected one of: {names}. "
        "Build the C++ project first."
    )

with results_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["size", "threads", "cores", "time_ms", "task_volume", "verification"])

    for cores in core_counts:
        for threads in thread_counts:
            for n in sizes:
                a = data_dir / f"A_{n}.txt"
                b = data_dir / f"B_{n}.txt"
                c = results_dir / f"C_{n}_t{threads}_c{cores}.txt"

                cmd = [
                    str(exe),
                    "--a", str(a),
                    "--b", str(b),
                    "--out", str(c),
                    "--threads", str(threads),
                    "--cores", str(cores),
                ]

                run = subprocess.run(cmd, capture_output=True, text=True)
                if run.returncode != 0:
                    print(run.stdout)
                    print(run.stderr)
                    raise SystemExit(run.returncode)

                time_ms = ""
                used_cores = cores
                for line in run.stdout.splitlines():
                    m = line_re.search(line)
                    if m:
                        _, _, used_cores, time_ms = m.groups()
                        break

                a_m = read_matrix(a)
                b_m = read_matrix(b)
                c_m = read_matrix(c)
                ok = np.allclose(c_m, a_m @ b_m, atol=1e-9)
                task_volume = 2 * n * n * n

                writer.writerow([n, threads, used_cores, time_ms, task_volume, str(ok)])
                print(f"size={n}, threads={threads}, cores={used_cores}, time_ms={time_ms}, verify={ok}")

print(f"Saved results: {results_csv}")
