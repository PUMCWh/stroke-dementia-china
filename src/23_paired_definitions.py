"""Compare national dementia estimates across definitions on paired draws.

Reads common-sample eligibility, V1 predictors, joint draws and national inputs.
Writes paired_definition_comparison.csv and the aligned projection inputs.
"""

from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import combinations

import numpy as np
import pandas as pd

from common import BOOTSTRAP_REPLICATES, ROOT, WORKERS, save

calibration = import_module("04_recalibration")
prevalence = import_module("05_point_estimates")
bias = import_module("07_bias_analysis")
national = import_module("09_national")

VARIANTS = ("V0", "V1", "V2")
COMMON = {v: f"common_sample_{v}" for v in VARIANTS}
FULL = {"V0": "V0_main", "V1": "V1", "V2": "V2"}
YEAR = 2025
SETTING = "main_prior"
SUMMARY_FIELDS = ("median", "p025", "p975")
BOOTSTRAP_INPUTS = None


def standardize(charls, scope, lp, weights, age_targets, education_or, crude):
    fitted = calibration.recalibrate(
        lp,
        weights,
        charls.age3.to_numpy(),
        charls.edu_new.to_numpy(),
        charls.female.to_numpy(float),
        charls.urban.to_numpy(float),
        charls.age.to_numpy(float),
        scope,
        age_targets,
        education_or,
        crude,
    )
    if not fitted["success"]:
        return None
    rows, coefficients = prevalence.marginal(charls, fitted["p"], weights, scope)
    estimates = prevalence.estimates_array(rows)
    if coefficients is None or not np.isfinite(estimates).all():
        return None
    return estimates, prevalence.stroke_and_age_weights(charls, weights, scope)


def initialize_bootstrap(charls, scope, weights, crude):
    global BOOTSTRAP_INPUTS
    BOOTSTRAP_INPUTS = charls, scope, weights, crude


def standardize_draw(job):
    i, lp, multiplicity, age_targets, education_or = job
    charls, scope, weights, crude = BOOTSTRAP_INPUTS
    result = standardize(
        charls, scope, lp, weights * multiplicity, age_targets, education_or, crude
    )
    return i, result


def common_scope(charls, branches, lp):
    scope = np.asarray(branches[COMMON["V0"]]["target"])
    if not np.array_equal(scope, branches[COMMON["V2"]]["target"]):
        raise ValueError("The two common-sample branches have different participants")
    missing = int(np.sum(scope & ~np.isfinite(lp)))
    if missing:
        raise ValueError(f"{missing} common-sample participants lack V1 predictions")
    if not charls.ID.is_unique:
        raise ValueError("CHARLS participant IDs are not unique")
    return scope


def common_v1(charls, scope, lp, boots, external):
    weights = charls.w.fillna(0).to_numpy(float)
    age_targets = external.loc[["J21", "J22", "J23"], "value"].to_numpy(float) / 100
    education_or = external.loc[["J31", "J32"], "value"].to_numpy(float)
    crude = external.loc[["J44", "J45"], "value"].to_numpy(float)
    point = standardize(charls, scope, lp, weights, age_targets, education_or, crude)
    if point is None:
        raise ValueError("Common-sample V1 calibration or standardization failed")
    with (
        np.load(ROOT / "cache/joint_indices.npz") as indices,
        np.load(ROOT / "cache/joint_v1_linear_predictors.npz") as predictors,
    ):
        participants = charls.ID.to_numpy(str)
        if not (
            np.array_equal(indices["charls_ID"], participants)
            and np.array_equal(predictors["charls_ID"], participants)
        ):
            raise ValueError("Joint predictors and resampling indices must match CHARLS IDs")
        expected_ids = np.arange(BOOTSTRAP_REPLICATES)
        if not (
            np.array_equal([b["replicate"] for b in boots], expected_ids)
            and np.array_equal(predictors["replicate"], expected_ids)
        ):
            raise ValueError("Joint predictors do not match the joint replicate sequence")
        logits = predictors["linear_predictor"]
        counts = indices["charls_counts"]
        age_draws = indices["age_targets"]
        education_draws = indices["OR_targets"]
    jobs = [
        (i, logits[i], counts[i], age_draws[i], education_draws[i])
        for i, draw in enumerate(boots)
        if draw["paired_common_sample_valid"] and np.isfinite(logits[i, scope]).all()
    ]
    with ProcessPoolExecutor(
        max_workers=WORKERS,
        initializer=initialize_bootstrap,
        initargs=(charls, scope, weights, crude),
    ) as pool:
        draws = dict(pool.map(standardize_draw, jobs))
    return point, draws


def joint_estimates(boot, branch):
    fit = boot["branches"][branch]
    return (fit["PR"], fit["r_share"]) if fit["valid"] else None


def corrected_draws(fits, replicate_ids, prior, k):
    """Apply the main stroke correction on the common-sample draw sequence."""
    estimates = np.full((len(replicate_ids), 3, 2), np.nan)
    stroke_prevalence = np.full((len(replicate_ids), 3), np.nan)
    for j, i in enumerate(replicate_ids):
        fit = fits.get(i)
        if fit is not None:
            estimates[j] = fit[0][:3, :2]
            stroke_prevalence[j] = fit[1][:3, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        corrected = bias.mixture(
            estimates[:, :, 0],
            estimates[:, :, 1],
            stroke_prevalence,
            prior["PPV"],
            prior["Se"],
            k,
        )
        corrected["PR"] = np.where(
            corrected["valid"], corrected["q1"] / corrected["q0star"], np.nan
        )
    corrected["bootstrap_index"] = replicate_ids
    return corrected


def projection_input(draws, national_reference, age_targets):
    source = national_reference["source_index"]
    joint = draws["bootstrap_index"][source]
    projected = {
        "PR": draws["PR"][source],
        "valid": draws["valid"][source].copy(),
        "source_index": source.copy(),
        "joint_index": joint,
        "Jia_P": age_targets[joint],
        "s": national_reference["s"],
    }
    national.restrict_source_prevalence(projected)
    return projected


def quantities(projected):
    cases = projected["cases"].sum(axis=1)
    excess = projected["excess"].sum(axis=1)
    return np.column_stack([cases, excess, excess / projected["total_dementia"]])


def sample_sizes(charls, scope):
    return {
        "stroke_n": int((scope & charls.stroke.eq(1).to_numpy()).sum()),
        "total_n": int(scope.sum()),
    }


def summarize_result(population, variant, values, sizes, other=None):
    share_unit = "percentage_points" if other is not None else "percent"
    row = {
        "population": population,
        "setting": "T_main_prior",
        "year": YEAR,
        "estimate_type": "difference" if other is not None else "definition",
        "definition": variant,
        "comparison_definition": other,
        **sizes[variant],
        "share_unit": share_unit,
        "attempted_draws": len(values),
        "valid_draws": int(np.isfinite(values).all(axis=1).sum()),
    }
    if other is not None:
        row.update({f"comparison_{k}": n for k, n in sizes[other].items()})
    for j, field in enumerate(("dementia_in_stroke_persons", "excess_persons", "excess_share")):
        estimate = bias.summarize(values[:, j])
        scale = 100 if field == "excess_share" else 1
        row.update({f"{field}_{stat}": estimate[stat] * scale for stat in SUMMARY_FIELDS})
    return row


def paired_rows(inputs, projections, sizes, population):
    projected = {v: quantities(projections[v]) for v in VARIANTS}
    rows = (
        [summarize_result(population, v, projected[v], sizes) for v in VARIANTS]
        if population == "common_sample"
        else []
    )
    for a, b in combinations(VARIANTS, 2):
        if not (
            np.array_equal(inputs[a]["source_index"], inputs[b]["source_index"])
            and np.array_equal(inputs[a]["joint_index"], inputs[b]["joint_index"])
        ):
            raise ValueError(f"National draws for {a} and {b} have different paired indices")
        rows.append(summarize_result(population, a, projected[a] - projected[b], sizes, b))
    return rows


def main():
    charls = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
    branches = pd.read_pickle(ROOT / "cache/point_branches.pkl")["branches"]
    lp = pd.read_pickle(ROOT / "cache/linear_predictors.pkl")["V1"]
    scope = common_scope(charls, branches, lp)
    boots = pd.read_pickle(ROOT / "cache/joint_bootstrap.pkl")
    prior_draws = pd.read_pickle(ROOT / "cache/bias_draws.pkl")
    national_pack = pd.read_pickle(ROOT / "cache/national_main_prior_inputs.pkl")
    external = national_pack["external_inputs"]
    reference = national_pack["branches"]["V0_main"]
    age_targets = np.stack([b["age_targets"] for b in boots])

    prior = prior_draws[COMMON["V0"], SETTING]
    replicate_ids = prior["bootstrap_index"]
    if not np.array_equal(replicate_ids, prior_draws[COMMON["V2"], SETTING]["bootstrap_index"]):
        raise ValueError("The common-sample bias draws are not paired")
    if len(replicate_ids) != national.N_DRAWS or not np.all(
        [boots[i]["paired_common_sample_valid"] for i in replicate_ids]
    ):
        raise ValueError("The common-sample bias draws do not match the joint resamples")
    v1_point, v1_fits = common_v1(charls, scope, lp, boots, external)

    k = float(external.loc["P06", "value"])
    prior_fits = {
        v: {i: joint_estimates(boots[i], COMMON[v]) for i in np.unique(replicate_ids)}
        for v in ("V0", "V2")
    }
    prior_fits["V1"] = v1_fits
    common_draws = {v: corrected_draws(prior_fits[v], replicate_ids, prior, k) for v in VARIANTS}
    full_draws = {v: prior_draws[FULL[v], SETTING] for v in VARIANTS}
    rows = []
    inputs_by_branch = {}
    for population, definitions, draws, sizes in (
        ("common_sample", COMMON, common_draws, {v: sample_sizes(charls, scope) for v in VARIANTS}),
        (
            "definition_specific",
            FULL,
            full_draws,
            {v: sample_sizes(charls, branches[FULL[v]]["target"]) for v in VARIANTS},
        ),
    ):
        inputs = {v: projection_input(draws[v], reference, age_targets) for v in VARIANTS}
        projections = {
            v: national.project_census(z, national.YEARS, national_pack["population"], external)[
                YEAR
            ]
            for v, z in inputs.items()
        }
        rows += paired_rows(inputs, projections, sizes, population)
        inputs_by_branch.update({definitions[v]: inputs[v] for v in VARIANTS})

    frame = pd.DataFrame(rows)
    for field in ("comparison_stroke_n", "comparison_total_n"):
        frame[field] = frame[field].astype("Int64")
    save("paired_definition_comparison.csv", frame)
    pd.to_pickle(
        {
            "inputs": inputs_by_branch,
            "common_v1_point": v1_point,
            "common_v1_valid_replicates": np.array(
                sorted(i for i, result in v1_fits.items() if result is not None)
            ),
        },
        ROOT / "cache/paired_definition_projection_inputs.pkl",
    )


if __name__ == "__main__":
    main()
