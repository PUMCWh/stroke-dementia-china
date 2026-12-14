"""Provide shared settings, estimators and table writers for longitudinal modules.
Reads the common configuration and imports shared mathematical functions.
Writes longitudinal results to the shared tables directory.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import *

RESULTS_ROOT = ROOT
LONGITUDINAL_CACHE = ROOT / "cache/longitudinal"
from scipy.stats import t
from scipy.optimize import minimize_scalar

from math_models import fit, design, rcs, bootstrap_counts


def save(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS_ROOT / "tables" / ("long_" + name), index=False, encoding="utf-8-sig")


def summarize(v):
    a = np.asarray(v, float)
    a = a[np.isfinite(a)]
    return (
        {
            "median": np.median(a),
            "p025": np.quantile(a, 0.025),
            "p975": np.quantile(a, 0.975),
            "valid_n": len(a),
        }
        if len(a)
        else {"median": np.nan, "p025": np.nan, "p975": np.nan, "valid_n": 0}
    )
