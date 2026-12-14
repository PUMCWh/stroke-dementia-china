"""Quantify how differential dementia classification changes estimates by stroke status.

Reads paired bias-analysis, census projection and LASI-DAD calibration draws.
Writes classification_bias_grid.csv, classification_bias_thresholds.csv and
lasi_relative_calibration.csv.
"""

from importlib import import_module

import numpy as np
import pandas as pd

from common import ROOT, bounds, save

bias = import_module("07_bias_analysis")
national = import_module("09_national")

GRIDS = {
    "multiplicative": np.arange(80, 301) / 100,
    "additive": np.arange(151) / 1000,
}
NEUTRAL = {"multiplicative": 1, "additive": 0}
INTERVAL_STATISTICS = ("median", "p025", "p975")


def scenario_estimates(definition, p1, draws, national_inputs, population, external_inputs):
    """Apply the recorded stroke correction and project using its paired national draws."""
    corrected = bias.mixture(p1, draws["p0"], draws["r"], draws["PPV"], draws["Se"], draws["k"])
    corrected["valid"] &= draws["prior_valid"]
    with np.errstate(divide="ignore", invalid="ignore"):
        corrected["PR"] = np.where(
            corrected["valid"], corrected["q1"] / corrected["q0star"], np.nan
        )
        corrected["share"] = draws["share"]
        overall_pr = bias.summarize(national.bias_arrays(corrected)[0][:, -1])

    source = national_inputs["source_index"]
    projection_inputs = {
        **national_inputs,
        "PR": corrected["PR"][source],
        "valid": corrected["valid"][source].copy(),
    }
    national.restrict_source_prevalence(projection_inputs)
    projection = national.project_census(
        projection_inputs, national.YEARS, population, external_inputs
    )[2025]
    totals = national.physical_rows(definition, "T_main_prior", projection, 2025)[-1]

    return {
        **{f"PR_{s}": overall_pr[s] for s in INTERVAL_STATISTICS},
        **{
            f"excess_millions_{s}": totals[f"excess_persons_{s}"] / 1e6 for s in INTERVAL_STATISTICS
        },
        **{
            f"excess_share_{s}": totals[f"fraction_of_age_dementia_{s}"] * 100
            for s in INTERVAL_STATISTICS
        },
        "valid_fraction": float(projection["draw_valid_all_years"].mean()),
    }


def bias_grid(draws, projections):
    rows = []
    for definition, national_inputs in projections["branches"].items():
        prior = draws[definition, "main_prior"]
        p1 = prior["p1"]
        for scale, values in GRIDS.items():
            for value in values:
                adjusted = p1 / value if scale == "multiplicative" else (p1 - value) / (1 - value)
                estimates = scenario_estimates(
                    definition,
                    adjusted,
                    prior,
                    national_inputs,
                    projections["population"],
                    projections["external_inputs"],
                )
                rows.append({"definition": definition, "scale": scale, "value": value, **estimates})
    return pd.DataFrame(rows)


def downward_crossing(values, estimates, target, precision):
    """Interpolate the first crossing between adjacent finite estimates."""
    if estimates[0] <= target:
        return values[0]
    for x0, x1, y0, y1 in zip(values[:-1], values[1:], estimates[:-1], estimates[1:]):
        if np.isfinite([y0, y1]).all() and y0 > target >= y1:
            return x0 + (x1 - x0) * (y0 - target) / (y0 - y1)
    return f"> {values[-1]:.{precision}f}"


def bias_thresholds(grid):
    rows = []
    for (definition, scale), subset in grid.groupby(["definition", "scale"], sort=False):
        curve = subset.loc[subset["value"] >= NEUTRAL[scale]]
        values = curve["value"].to_numpy()
        median = curve["excess_share_median"].to_numpy()
        lower = curve["excess_share_p025"].to_numpy()
        precision = 2 if scale == "multiplicative" else 3
        for threshold_type, estimates, target in [
            ("half_median", median, median[0] / 2),
            ("zero_median", median, 0),
            ("zero_lower_limit", lower, 0),
        ]:
            rows.append(
                {
                    "definition": definition,
                    "scale": scale,
                    "threshold_type": threshold_type,
                    "threshold": downward_crossing(values, estimates, target, precision),
                }
            )
    return rows


def relative_calibration(calibration):
    """Contrast stroke-specific O/E ratios within each paired household replicate."""
    rows = []
    for definition, variant in (("V0_main", "V0"), ("V1", "V1")):
        stroke = calibration[variant, 1]
        nonstroke = calibration[variant, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_draws = stroke["OE_draws"] / nonstroke["OE_draws"]
            lower, upper, valid = bounds(ratio_draws)
            ratio = np.divide(stroke["OE"], nonstroke["OE"])
            k, k_lower, k_upper = 1 / np.array([ratio, upper, lower])

        row = {"definition": definition}
        for group, stats in (("stroke", stroke), ("nonstroke", nonstroke)):
            for field in (
                "n",
                "observed_CDR_cases",
                "predicted_cases",
                "OE",
                "OE_low",
                "OE_high",
                "valid_replicates",
            ):
                row[f"{group}_{field}"] = stats[field]
        row.update(
            R=ratio,
            R_p025=lower,
            R_p975=upper,
            k=k,
            k_p025=k_lower,
            k_p975=k_upper,
            paired_valid_replicates=valid,
        )
        rows.append(row)
    return rows


def main():
    draws = pd.read_pickle(ROOT / "cache/bias_draws.pkl")
    projections = pd.read_pickle(ROOT / "cache/national_main_prior_inputs.pkl")
    calibration = pd.read_pickle(ROOT / "cache/lasi_stroke_calibration_draws.pkl")
    grid = bias_grid(draws, projections)
    save("classification_bias_grid.csv", grid)
    save("classification_bias_thresholds.csv", bias_thresholds(grid))
    save("lasi_relative_calibration.csv", relative_calibration(calibration))


if __name__ == "__main__":
    main()
