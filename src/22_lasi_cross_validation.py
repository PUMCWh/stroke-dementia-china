"""Evaluate out-of-sample LASI-DAD classification with household-grouped folds.

Reads scored LASI-DAD features and in-sample stroke calibration results.
Writes lasi_cross_validation.csv and lasi_cross_validation_coverage.csv.
"""

from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from common import FEATURES, ROOT, SEEDS, SELF, WORKERS, bounds, save
from math_models import fit, lasi_classifier_inputs, lasi_probabilities, lasi_stroke_groups

FOLDS = 10
REPETITIONS = 20
INTERVAL_REPLICATES = 1000
VARIANTS = ("V0", "V1", "V2")
FOLD_INPUTS = None

weighted_auc = import_module("10_performance").weighted_auc


def initialize_folds(training, prediction, clinical_mask, household_codes, household_count):
    global FOLD_INPUTS
    FOLD_INPUTS = training, prediction, clinical_mask, household_codes, household_count


def household_folds(seed, clinical, household, household_count):
    """Assign every clinical member of a household to the same fold."""
    order = np.random.default_rng(seed).permutation(household_count)
    by_household = np.empty(household_count, int)
    by_household[order] = np.arange(household_count) % FOLDS
    fold = np.full(len(clinical), -1)
    fold[clinical] = by_household[household]
    return fold


def predict_repetition(seed):
    training, prediction, clinical, household, household_count = FOLD_INPUTS
    fold = household_folds(seed, clinical, household, household_count)
    return predict_folds(training, prediction, clinical, fold, VARIANTS)


def predict_folds(training, prediction, clinical, fold, variants):
    """Fit on each training partition and return predictions for the held-out rows."""
    result = np.full((int(clinical.sum()), len(variants)), np.nan)
    for f in range(FOLDS):
        weights = (clinical & (fold != f)).astype(float)
        predictions = lasi_probabilities(training, prediction, weights)
        held_out = fold[clinical] == f
        for column, variant in enumerate(variants):
            result[held_out, column] = predictions[variant][fold == f]
    return result


def average_predictions(repetitions):
    available = np.isfinite(repetitions).sum(axis=0)
    predictions = np.full(available.shape, np.nan)
    np.divide(np.nansum(repetitions, axis=0), available, out=predictions, where=available > 0)
    return predictions, available


def household_draws(household, household_count, seed):
    rng = np.random.default_rng(seed)
    weights = np.ones((INTERVAL_REPLICATES + 1, len(household)), np.int16)
    for i in range(1, len(weights)):
        sampled = rng.integers(household_count, size=household_count)
        multiplicity = np.bincount(sampled, minlength=household_count)
        weights[i] = multiplicity[household]
    return weights


def finite_ratio(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.full(np.shape(numerator), np.nan),
        where=np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0),
    )


def interval(values, report=True):
    lower, upper, valid = bounds(values[1:]) if report else (np.nan, np.nan, 0)
    return {
        "estimate": values[0],
        "ci95_low": lower,
        "ci95_high": upper,
        "valid_bootstrap_replicates": valid,
    }


def calibration_totals(outcome, predictions, weights, scope):
    scope = scope & np.isfinite(predictions)
    w = weights[:, scope]
    observed = w @ outcome[scope]
    expected = w @ predictions[scope]
    observed[0] = outcome[scope].sum()
    expected[0] = predictions[scope].sum()
    return int(scope.sum()), observed, expected, finite_ratio(observed, expected)


def within_sample_results():
    table = pd.read_csv(
        ROOT / "tables/lasi_calibration_by_stroke.csv", float_precision="round_trip"
    )
    records = table.to_dict("records")
    reference_draws = pd.read_pickle(ROOT / "cache/lasi_stroke_calibration_draws.pkl")
    records.extend(reference_draws["V1", s] for s in (1, 0))
    return {(r["variant"], r["definition"], r["stroke"]): r for r in records}


def calibration_rows(variant, sample, p, weights, groups, reference, by_completeness=True):
    y = sample.y.to_numpy(float)
    full = np.ones(len(sample), bool)
    observed_inputs = sample[[v for v in FEATURES[variant] if v in SELF]].notna()
    completeness = {
        "all": observed_inputs.all(axis=1).to_numpy(),
        "none": ~observed_inputs.any(axis=1).to_numpy(),
    }
    completeness["some"] = ~(completeness["all"] | completeness["none"])
    rows = []
    for definition in groups:
        results = {}
        for stroke in (1, 0):
            status = "stroke" if stroke else "no_stroke"
            group = sample[definition].eq(stroke).to_numpy()
            scopes = {"any": full}
            if by_completeness and definition == "stroke_self":
                scopes.update(completeness)
            for level, item_scope in scopes.items():
                n, obs, exp, oe = calibration_totals(y, p, weights, group & item_scope)
                row = {
                    "variant": variant,
                    "stroke_definition": definition,
                    "stroke_group": status,
                    "cognitive_inputs": level,
                    "metric": "OE",
                    "n": n,
                    "observed_cases": int(obs[0]),
                    "expected_cases": exp[0],
                    **interval(oe, report=level == "any" or obs[0] >= 5),
                }
                if level == "any":
                    base = reference[variant, definition, stroke]
                    row.update(
                        in_sample_n=base["n"],
                        in_sample_observed_cases=base["observed_CDR_cases"],
                        in_sample_expected_cases=base["predicted_cases"],
                        in_sample_OE=base["OE"],
                    )
                    results[stroke] = n, oe
                rows.append(row)
        stroke_n, stroke_oe = results[1]
        nonstroke_n, nonstroke_oe = results[0]
        for name, values in (
            ("OE_ratio", finite_ratio(stroke_oe, nonstroke_oe)),
            ("relative_overprediction", finite_ratio(nonstroke_oe, stroke_oe)),
        ):
            rows.append(
                {
                    "variant": variant,
                    "stroke_definition": definition,
                    "stroke_group": "contrast",
                    "cognitive_inputs": "any",
                    "metric": name,
                    "n": stroke_n,
                    "comparison_n": nonstroke_n,
                    **interval(values),
                }
            )
    return rows


def auc(y, p, w):
    used = w > 0
    if np.unique(y[used]).size != 2:
        return np.nan
    return weighted_auc(y[used], p[used], w[used])


def calibration_shape(y, p, weights):
    if not np.all((p > 0) & (p < 1)):
        return np.full((len(weights), 2), np.nan)
    lp = logit(p)
    design = np.column_stack([np.ones(len(p)), lp])
    values = []
    for w in weights:
        if np.unique(y[w > 0]).size != 2:
            values.append((np.nan, np.nan))
            continue
        coefficient = fit(design, y, w)
        intercept = brentq(lambda a: np.sum(w * (y - expit(a + lp))), -100, 100, xtol=1e-13)
        values.append((intercept, coefficient[1] if coefficient is not None else np.nan))
    return np.asarray(values)


def discrimination_rows(variant, sample, p, weights, groups):
    known = np.isfinite(p)
    y = sample.y.to_numpy(float)
    scopes = {("all", "all"): known}
    for definition in groups:
        scopes[definition, "stroke"] = known & sample[definition].eq(1).to_numpy()
        scopes[definition, "no_stroke"] = known & sample[definition].eq(0).to_numpy()
    rows = []
    for (definition, stroke), use in scopes.items():
        values = np.array([auc(y[use], p[use], w) for w in weights[:, use]])
        rows.append(
            {
                "variant": variant,
                "stroke_definition": definition,
                "stroke_group": stroke,
                "cognitive_inputs": "any",
                "metric": "AUC",
                "n": int(use.sum()),
                "observed_cases": int(y[use].sum()),
                **interval(values),
            }
        )
    estimates = calibration_shape(y[known], p[known], weights[:, known])
    for column, name in enumerate(("calibration_intercept", "calibration_slope")):
        rows.append(
            {
                "variant": variant,
                "stroke_definition": "all",
                "stroke_group": "all",
                "cognitive_inputs": "any",
                "metric": name,
                "n": int(known.sum()),
                "observed_cases": int(y[known].sum()),
                **interval(estimates[:, column]),
            }
        )
    return rows


def coverage(variant, available, classifiable, household_count):
    unavailable = REPETITIONS - available
    fit_failure = classifiable & (unavailable > 0)
    return {
        "variant": variant,
        "clinical_participants": len(available),
        "clinical_households": household_count,
        "folds": FOLDS,
        "repetitions": REPETITIONS,
        "interval_replicates": INTERVAL_REPLICATES,
        "prediction_attempts": len(available) * REPETITIONS,
        "successful_prediction_attempts": int(available.sum()),
        "unavailable_prediction_attempts": int(unavailable.sum()),
        "participants_with_unavailable_prediction": int((unavailable > 0).sum()),
        "participants_without_any_prediction": int((available == 0).sum()),
        "participants_without_eligible_inputs": int((~classifiable).sum()),
        "unavailable_attempts_due_to_inputs": int(unavailable[~classifiable].sum()),
        "unavailable_attempts_due_to_fit": int(unavailable[classifiable].sum()),
        "participants_with_fold_fit_failure": int(fit_failure.sum()),
        "participants_with_fit_failure_in_every_repetition": int(
            (classifiable & (available == 0)).sum()
        ),
    }


def main():
    lasi = pd.read_pickle(ROOT / "cache/lasi_features.pkl")
    clinical = np.isfinite(lasi.y.to_numpy(float))
    sample = lasi.loc[clinical]
    if not sample.ID.is_unique or sample.cluster.isna().any():
        raise ValueError("Clinical participants must have unique IDs and known households")
    households, household_codes = np.unique(sample.cluster.to_numpy(str), return_inverse=True)
    if len(households) < FOLDS:
        raise ValueError("Fewer households than cross-validation folds")
    keys, training, prediction = lasi_classifier_inputs(lasi)
    groups = lasi_stroke_groups(lasi, keys)
    stroke_definitions = {
        v: list(dict.fromkeys(g["definition"] for g in groups if g["variant"] == v))
        for v in VARIANTS
    }
    fold_seeds, interval_seed = np.random.SeedSequence(SEEDS["LASIcrossval"]).spawn(2)
    with ProcessPoolExecutor(
        max_workers=WORKERS,
        initializer=initialize_folds,
        initargs=(training, prediction, clinical, household_codes, len(households)),
    ) as pool:
        repetitions = np.stack(
            list(pool.map(predict_repetition, fold_seeds.generate_state(REPETITIONS)))
        )
    predictions, available = average_predictions(repetitions)
    weights = household_draws(household_codes, len(households), interval_seed)
    reference = within_sample_results()
    rows = []
    coverage_rows = []
    for j, v in enumerate(VARIANTS):
        rows.extend(
            calibration_rows(
                v, sample, predictions[:, j], weights, stroke_definitions[v], reference
            )
        )
        rows.extend(
            discrimination_rows(v, sample, predictions[:, j], weights, stroke_definitions[v])
        )
        classifiable = np.array([key is not None for key in keys[v]])[clinical]
        coverage_rows.append(coverage(v, available[:, j], classifiable, len(households)))
    save("lasi_cross_validation.csv", rows)
    save("lasi_cross_validation_coverage.csv", coverage_rows)


if __name__ == "__main__":
    main()
