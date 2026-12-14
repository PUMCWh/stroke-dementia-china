"""Estimate sensitivity to excluding two informant items potentially affected by motor function.

Reads linked informant responses, scored features, resampling indices, bias inputs and
primary results. Writes motor_items_sensitivity.csv with the paired analysis and reference rows.
"""

from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

import numpy as np
import pandas as pd

from common import BOOTSTRAP_REPLICATES, FEATURES, INPUTS, KNOTS, ROOT, WORKERS, bounds, save
from math_models import classifier_prediction, classifier_training, fit, patterns, predict_patterns
from scoring_items import iqcode_mean

calibration = import_module("04_recalibration")
prevalence = import_module("05_point_estimates")
bias = import_module("07_bias_analysis")
national = import_module("09_national")
performance = import_module("10_performance")

MEASURES = {"V0": "V0_iq14", "V1": "V1_iq14"}
REFERENCE = {"V0": "V0_main", "V1": "V1"}
VARIANTS = (*MEASURES, "V2")
METRICS = ("P1", "P0", "PR", "PD")
NATIONAL_METRICS = ("dementia_in_stroke_persons", "excess_persons", "fraction_of_age_dementia")
INTERVAL = ("median", "p025", "p975")
SCENARIO = "T_main_prior"
RESAMPLING_MODEL = None


def score_features(excluded_items, minimum_items):
    """Replace the coordinated IQCODE score using the specified item subset."""
    mapping = pd.read_csv(INPUTS / "iqcode_crosswalk.csv")
    mapping = mapping.loc[~mapping.lasi_variable.isin(excluded_items)]
    charls = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
    lasi = pd.read_pickle(ROOT / "cache/lasi_features.pkl")

    raw = pd.read_pickle(ROOT / "cache/charls_raw.pkl")[["ID", *mapping.charls_variable]]
    iq = raw.set_index("ID", verify_integrity=True).loc[charls.ID]
    charls["IQCODE"] = iqcode_mean(iq, minimum_items).to_numpy()

    harmonized = pd.read_pickle(ROOT / "cache/lasi_harmonized_raw.pkl")
    informant = pd.read_pickle(ROOT / "cache/lasi_informant_raw.pkl")
    if not lasi.ID.equals(harmonized.prim_key) or not informant.index.equals(harmonized.index):
        raise ValueError("The LASI-DAD features and informant responses have different row orders")
    iq = informant[mapping.lasi_variable].apply(
        lambda column: pd.to_numeric(column.astype(str), errors="coerce")
    )
    lasi["IQCODE"] = iqcode_mean(iq, minimum_items).to_numpy()
    return charls, lasi


class JointPrevalence:
    """Fit the informant classifiers and the paired cognitive-only reference."""

    def __init__(self, charls, lasi, targets):
        self.charls = charls
        self.weights = charls.w.fillna(0).to_numpy(float)
        self.known = charls.stroke.notna().to_numpy() & (self.weights > 0)
        self.targets = targets
        self.crude = targets.loc[["J44", "J45"], "value"].to_numpy(float)

        keys = {v: patterns(charls, FEATURES[v]) for v in VARIANTS}
        self.required = {v: set(keys[v]) - {None} for v in VARIANTS}
        full = {tuple(FEATURES[v]) for v in VARIANTS}
        self.major = self.required["V0"] | self.required["V2"]
        self.training = classifier_training(
            lasi, sorted(set().union(*self.required.values()) | full), KNOTS
        )
        self.prediction = {v: classifier_prediction(charls, keys[v], KNOTS) for v in VARIANTS}
        self.scopes = {}

    def fit_models(self, counts=None):
        return {
            key: fit(x, y, np.ones(len(ix)) if counts is None else counts[ix])
            for key, (ix, x, y) in self.training.items()
        }

    def predict(self, models, variant):
        return predict_patterns(models, self.prediction[variant], len(self.charls))

    def estimates(self, lp, weights, scope, age_targets, education_or):
        d = self.charls
        calibrated = calibration.recalibrate(
            lp,
            weights,
            d.age3.to_numpy(),
            d.edu_new.to_numpy(),
            d.female.to_numpy(float),
            d.urban.to_numpy(float),
            d.age.to_numpy(float),
            scope,
            age_targets,
            education_or,
            self.crude,
        )
        if not calibrated["success"]:
            return None
        rows, coefficients = prevalence.marginal(d, calibrated["p"], weights, scope)
        estimates = prevalence.estimates_array(rows)
        if coefficients is None or not np.isfinite(estimates).all():
            return None
        return rows, estimates

    def point(self, models):
        age = self.targets.loc[["J21", "J22", "J23"], "value"].to_numpy(float) / 100
        odds = self.targets.loc[["J31", "J32"], "value"].to_numpy(float)
        result = {}
        for variant in VARIANTS:
            lp = self.predict(models, variant)
            scope = self.known & np.isfinite(lp)
            self.scopes[variant] = scope
            summary = self.estimates(lp, self.weights, scope, age, odds)
            if summary is None:
                raise RuntimeError(f"Point estimate failed for {variant}")
            result[variant] = summary[0][-1]
        return result

    def resample(self, lasi_counts, charls_counts, age_targets, education_or):
        models = self.fit_models(lasi_counts)
        if any(models[key] is None for key in self.major):
            return {}
        weights = self.weights * charls_counts
        results = {}
        for variant, scope in self.scopes.items():
            if any(models[key] is None for key in self.required[variant]):
                continue
            lp = self.predict(models, variant)
            summary = self.estimates(lp, weights, scope, age_targets, education_or)
            if summary is not None:
                results[variant] = (
                    summary[1],
                    prevalence.stroke_and_age_weights(self.charls, weights, scope),
                )
        return results


def init_resampling(model):
    global RESAMPLING_MODEL
    RESAMPLING_MODEL = model


def resample_one(job):
    try:
        return RESAMPLING_MODEL.resample(*job)
    except Exception:
        return {}


def resample(model, lasi, indices):
    if not np.array_equal(indices["charls_ID"], model.charls.ID.to_numpy(str)):
        raise ValueError("The CHARLS indices do not match the target population")
    if not np.array_equal(indices["lasi_ID"], lasi.ID.to_numpy(str)):
        raise ValueError("The LASI-DAD indices do not match the training population")
    arrays = [indices[k] for k in ("lasi_counts", "charls_counts", "age_targets", "OR_targets")]
    if any(len(array) != BOOTSTRAP_REPLICATES for array in arrays):
        raise ValueError("The number of joint resamples differs from the configured number")
    with ProcessPoolExecutor(
        max_workers=WORKERS, initializer=init_resampling, initargs=(model,)
    ) as pool:
        return list(pool.map(resample_one, zip(*arrays, strict=True)))


def corrected_projection(variant, draws, age_targets, random, projections):
    paired_variant = "V2" if variant == "V0" else variant
    pool = np.array(
        [i for i, draw in enumerate(draws) if variant in draw and paired_variant in draw],
        dtype=int,
    )
    if not len(pool):
        raise ValueError(f"No valid joint resamples for {variant}")
    u = random["uniform_index"]
    joint_index = pool[np.minimum((u * len(pool)).astype(int), len(pool) - 1)]
    estimates = np.stack([draws[i][variant][0] for i in joint_index])
    r_share = np.stack([draws[i][variant][1] for i in joint_index])
    ppv = np.repeat(random["PPV_main"][:, None], 3, axis=1)
    external = projections["external_inputs"]
    k = float(external.loc["P06", "value"])
    corrected = bias.mixture(
        estimates[:, :3, 0], estimates[:, :3, 1], r_share[:, :3, 0], ppv, random["Se"], k
    )
    corrected["share"] = r_share[:, :3, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        corrected["PR"] = np.where(
            corrected["valid"], corrected["q1"] / corrected["q0star"], np.nan
        )
        overall_pr = bias.summarize(national.bias_arrays(corrected)[0][:, -1])

    reference = projections["branches"][REFERENCE[variant]]
    source = reference["source_index"]
    paired = joint_index[source]
    inputs = {
        **reference,
        "PR": corrected["PR"][source],
        "valid": corrected["valid"][source].copy(),
        "joint_index": paired,
        "Jia_P": age_targets[paired],
    }
    national.restrict_source_prevalence(inputs)
    projection = national.project_census(
        inputs, national.YEARS, projections["population"], external
    )
    totals = national.physical_rows(MEASURES[variant], SCENARIO, projection[2025], 2025)[-1]
    return overall_pr, totals


def national_fields(row):
    return {f"{k}_{s}": row[f"{k}_{s}"] for k in NATIONAL_METRICS for s in INTERVAL}


def reference_rows():
    tables = ROOT / "tables"
    read = lambda name: pd.read_csv(tables / name, float_precision="round_trip")
    points = (
        pd.read_csv(ROOT / "cache/point_estimates_PR_PD.csv", float_precision="round_trip")
        .query("age_group == 'all'")
        .set_index("branch")
    )
    intervals = read("bootstrap_PR_PD.csv").query("age_group == 'all'").set_index("branch")
    corrected = (
        read("bias_analysis_summary.csv")
        .query("age_group == 'all' and setting == 'main_prior'")
        .set_index("branch")
    )
    projected = (
        read("national_estimates_all.csv")
        .query("age_group == 'all' and setting == @SCENARIO and year == 2025")
        .set_index("branch")
    )
    auc = read("model_performance_LASI.csv").set_index("variant")
    return [
        {
            "definition": branch,
            "stroke_n": int(points.loc[branch, "stroke_n"]),
            "nonstroke_n": int(points.loc[branch, "nonstroke_n"]),
            "lasi_optimism_corrected_auc": auc.loc[variant, "corrected_AUC"],
            **{k: points.loc[branch, k] for k in METRICS},
            **{k + s: intervals.loc[branch, k + s] for k in METRICS for s in ("_low", "_high")},
            **{f"PR_corrected_{s}": corrected.loc[branch, f"PR_{s}"] for s in INTERVAL},
            **national_fields(projected.loc[branch]),
        }
        for variant, branch in REFERENCE.items()
    ]


def sensitivity_estimates(charls, lasi):
    projections = pd.read_pickle(ROOT / "cache/national_main_prior_inputs.pkl")
    model = JointPrevalence(charls, lasi, projections["external_inputs"])
    fitted = model.fit_models()
    point = model.point(fitted)
    with np.load(ROOT / "cache/joint_indices.npz") as indices:
        age_targets = indices["age_targets"]
        draws = resample(model, lasi, indices)

    validation, _ = performance.internal_validation(
        {"TRAIN": model.training, "models": {"unweighted": fitted}}, lasi, variants=tuple(MEASURES)
    )
    auc = {row["variant"]: row["corrected_AUC"] for row in validation}
    rows = []
    with np.load(ROOT / "cache/bias_random_draws.npz") as random:
        for variant, name in MEASURES.items():
            draw_values = np.stack([draw[variant][0][-1] for draw in draws if variant in draw])
            corrected, projected = corrected_projection(
                variant, draws, age_targets, random, projections
            )
            row = {
                "definition": name,
                "stroke_n": point[variant]["stroke_n"],
                "nonstroke_n": point[variant]["nonstroke_n"],
                "lasi_optimism_corrected_auc": auc[variant],
            }
            for j, metric in enumerate(METRICS):
                low, high, _ = bounds(draw_values[:, j])
                row.update(
                    {metric: point[variant][metric], metric + "_low": low, metric + "_high": high}
                )
            row.update({f"PR_corrected_{s}": corrected[s] for s in INTERVAL})
            row.update(national_fields(projected))
            rows.append(row)
    return rows


def main():
    charls, lasi = score_features(("j8score", "j13score"), 11)
    save("motor_items_sensitivity.csv", [*reference_rows(), *sensitivity_estimates(charls, lasi)])


if __name__ == "__main__":
    main()
