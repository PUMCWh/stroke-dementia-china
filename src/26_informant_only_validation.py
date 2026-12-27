"""Estimate out-of-sample performance with informant measures alone in LASI-DAD.

Read scored LASI-DAD features. Fit each model on its eligible training participants
and write informant_only_validation.csv for participants with a clinical assessment.
"""

from importlib import import_module

import numpy as np
import pandas as pd

from common import FEATURES, KNOTS, ROOT, SEEDS, SELF, save
from math_models import classifier_prediction, classifier_training, lasi_probabilities, patterns

cv = import_module("22_lasi_cross_validation")
VARIANTS = ("V0", "V1")


def resampling_plan(sample, clinical):
    """Allocate all clinical participants before applying predictor eligibility."""
    if not sample.ID.is_unique or sample.cluster.isna().any():
        raise ValueError("Clinical participants must have unique IDs and known households")
    households, codes = np.unique(sample.cluster.to_numpy(str), return_inverse=True)
    if len(households) < cv.FOLDS:
        raise ValueError("Fewer households than cross-validation folds")
    fold_seeds, interval_seed = np.random.SeedSequence(SEEDS["LASIcrossval"]).spawn(2)
    folds = [
        cv.household_folds(seed, clinical, codes, len(households))
        for seed in fold_seeds.generate_state(cv.REPETITIONS)
    ]
    weights = cv.household_draws(codes, len(households), interval_seed)
    return folds, weights


def informant_inputs(lasi):
    """Mask cognitive scores for model selection while retaining all training records."""
    masked = lasi.copy()
    masked[sorted(SELF)] = np.nan
    masked["standard"] = masked[["age", "female", "edu", "w"]].notna().all(axis=1) & masked.w.gt(0)
    keys = {v: patterns(masked, FEATURES[v]) for v in VARIANTS}
    required = {key for choices in keys.values() for key in choices if key is not None}
    training = classifier_training(lasi, required, KNOTS)
    prediction = {v: classifier_prediction(masked, keys[v], KNOTS) for v in VARIANTS}
    return training, prediction


def in_sample_totals(variant, groups, sample, probabilities):
    """Summarize the informant-only models fitted to the full clinical sample."""
    rows = {}
    y = sample.y.to_numpy(float)
    for definition in groups:
        for stroke in (1, 0):
            use = sample[definition].eq(stroke).to_numpy() & np.isfinite(probabilities)
            observed = y[use].sum()
            predicted = probabilities[use].sum()
            rows[variant, definition, stroke] = {
                "n": int(use.sum()),
                "observed_CDR_cases": int(observed),
                "predicted_cases": predicted,
                "OE": observed / predicted if predicted > 0 else np.nan,
            }
    return rows


def main():
    lasi = pd.read_pickle(ROOT / "cache/lasi_features.pkl")
    clinical = np.isfinite(lasi.y.to_numpy(float))
    sample = lasi.loc[clinical]
    folds, weights = resampling_plan(sample, clinical)
    training, prediction = informant_inputs(lasi)
    repetitions = np.stack(
        [cv.predict_folds(training, prediction, clinical, fold, VARIANTS) for fold in folds]
    )
    predictions, _ = cv.average_predictions(repetitions)
    fitted = lasi_probabilities(training, prediction, clinical.astype(float))
    rows = []
    for column, variant in enumerate(VARIANTS):
        groups = ("stroke_self", "stroke_inf") if variant == "V0" else ("stroke_self",)
        reference = in_sample_totals(variant, groups, sample, fitted[variant][clinical])
        p = predictions[:, column]
        rows.extend(
            cv.calibration_rows(
                variant, sample, p, weights, groups, reference, by_completeness=False
            )
        )
        rows.extend(cv.discrimination_rows(variant, sample, p, weights, groups))
    save("informant_only_validation.csv", rows)


if __name__ == "__main__":
    main()
