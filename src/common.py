"""Provide shared paths, study constants, input readers and numerical utilities.
Reads config.toml and external_inputs.csv.
Writes named table or cache files when called by the analysis modules.
"""

from pathlib import Path
import sys, os, json, hashlib

CODE = Path(__file__).resolve().parent
REPOSITORY = CODE.parent
INPUTS = REPOSITORY / "inputs"
ROOT = REPOSITORY / "outputs"
sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import tomllib

with (REPOSITORY / "config.toml").open("rb") as f:
    CONFIG = tomllib.load(f)


def input_root(name):
    return (REPOSITORY / CONFIG["data"][name]).resolve()


CHARLS = input_root("charls")
LASI = input_root("lasi")
WAVE6 = input_root("charls_wave6")
import numpy as np, pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm
from scipy.optimize import brentq, root, least_squares

F = [
    "time5",
    "recall3",
    "serial7",
    "immediate",
    "delay",
    "recognition",
    "animal",
    "naming_command",
    "draw",
    "IQCODE",
    "Blessed",
]
SELF = set(F[:9] + ["naming3"])
FEATURES = {
    "V0": F,
    "V1": [x for x in F if x != "Blessed"],
    "V2": F[:9],
    "V3": [("naming3" if x == "naming_command" else x) for x in F[:9] if x != "draw"],
}
KNOTS = [62.0, 67.0, 80.0]
AGES = ["60-69", "70-79", "80+", "all"]
EDS = ["LT1", "Y1_6", "GT6"]
WORKERS = int(CONFIG.get("execution", {}).get("workers", 8))
BOOTSTRAP_REPLICATES = 500


SEEDS = {
    "ridge_groupCV": 2026103106,
    "joint": 2026110201,
    "targets": 2026110202,
    "PBA": 2026110203,
    "national": 2026110204,
    "descriptive": 2026110301,
    "incident": 2026110302,
    "LASIcalibration": 2026110303,
    "LASIcrossval": 2026121201,
}


def county_id(community_id):
    """Return the six-digit CHARLS county code, preserving missing identifiers."""
    codes = community_id.astype("string")
    codes = codes.mask(codes.eq(""))
    if not codes.dropna().str.fullmatch(r"[0-9]{7}").all():
        raise ValueError("Nonempty community IDs must contain seven digits")
    return codes.str[:6]


def external():
    return pd.read_csv(INPUTS / "external_inputs.csv", encoding="utf-8-sig").set_index("id")


def save(name, rows, *, folder="tables"):
    pd.DataFrame(rows).to_csv(ROOT / folder / name, index=False, encoding="utf-8-sig")


def wmean(x, w):
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    q = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return np.average(x[q], weights=w[q]) if q.any() else np.nan


def bounds(values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    return (*np.quantile(a, [0.025, 0.975]), len(a)) if len(a) else (np.nan, np.nan, 0)


def source_read(path, **kwargs):
    return pd.read_stata(path, convert_categoricals=False, **kwargs)
