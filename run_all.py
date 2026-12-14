"""Reproduce the analysis in the configured local environment."""

from pathlib import Path
import csv
import os
import subprocess
import sys
import time


def main():
    root = Path(__file__).resolve().parent
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12 and install the pinned requirements first.")
    if not (root / "config.toml").is_file():
        raise SystemExit("Copy config.example.toml to config.toml and set the data directories.")
    out = root / "outputs"
    for folder in ("tables", "cache"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    steps = sorted((root / "src").glob("[0-9][0-9]_*.py"))
    with (out / "module_timings.csv").open("w", encoding="utf-8", newline="") as f:
        report = csv.writer(f)
        report.writerow(("module", "seconds", "exit_code"))
        for step in steps:
            start = time.perf_counter()
            result = subprocess.run([sys.executable, "-B", str(step)], cwd=root, env=env)
            seconds = time.perf_counter() - start
            report.writerow((step.name, seconds, result.returncode))
            f.flush()
            print(f"{step.name}  {seconds:.1f} s  status {result.returncode}", flush=True)
            if result.returncode:
                raise SystemExit(f"{step.name} failed with status {result.returncode}.")


if __name__ == "__main__":
    main()
