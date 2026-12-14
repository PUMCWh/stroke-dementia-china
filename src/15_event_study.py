"""Run the longitudinal trajectory and missing-cognition analyses.
Reads the longitudinal panel and baseline cohort through the two analysis modules.
Writes event-time estimates, mixed-model estimates and pooled imputation results.
"""

from common import *
import subprocess


def main():
    for module in ("event_study.py", "missing_cognition.py"):
        subprocess.run([sys.executable, "-B", str(CODE / "longitudinal" / module)], check=True)


if __name__ == "__main__":
    main()
