"""Estimate stroke-associated cognitive impairment in the CLHLS cross-sectional release.

Reads the participant file from the configured CLHLS directory.
Writes independent_survey_prevalence.csv and independent_survey_sample.csv.
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest

import numpy as np
import pandas as pd
import pyreadstat
from scipy.special import expit

from common import WORKERS, bounds, input_root, save, wmean
from math_models import fit

DATASET = "CLHLS_2018"
DATA_FILE = "clhls_2018_cross_sectional_dataset_15874.sav"
DATA_SHA256 = "562c94509e31251d7e76018716257e009250221bd662781c87e8547f31e87df0"
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 2026121101
AGE_GROUPS = ("65-69", "70-79", "80+", "all")
BINARY_MMSE_ITEMS = (
    "c11",
    "c12",
    "c13",
    "c14",
    "c15",
    "c21a",
    "c21b",
    "c21c",
    "c31a",
    "c31b",
    "c31c",
    "c31d",
    "c31e",
    "c32",
    "c41a",
    "c41b",
    "c41c",
    "c51a",
    "c51b",
    "c52",
    "c53a",
    "c53b",
    "c53c",
)
ADL_ITEMS = ("e1", "e2", "e3", "e4", "e5", "e6")
DEFINITIONS = ("mmse_only", "mmse_and_adl")
SAMPLES = (
    ("main", False, False),
    ("include_institutions", True, False),
    ("include_untested", False, True),
)
STROKE_GROUPS = ("stroke", "no_stroke", "unknown")
METRICS = ("P1", "P0", "PR", "PD")


def read_release():
    """Read raw codes and retain metadata for release-specific missing values."""
    path = input_root("clhls") / DATA_FILE
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != DATA_SHA256:
            raise ValueError("The CLHLS file does not match the specified release")
    fields = [
        "id",
        "trueage",
        "a1",
        "f1",
        "residenc",
        "a51",
        "g15d1",
        "g15d2",
        "w_2018",
        "c16",
        "c54",
        "c55",
        *BINARY_MMSE_ITEMS,
        *ADL_ITEMS,
    ]
    raw, metadata = pyreadstat.read_sav(
        str(path), usecols=fields, user_missing=True, apply_value_formats=False
    )
    if missing := set(fields) - set(raw.columns):
        raise ValueError(f"The CLHLS file is missing required fields: {sorted(missing)}")
    if raw["id"].isna().any() or not raw["id"].is_unique:
        raise ValueError("The CLHLS participant ID must be complete and unique")
    return raw, metadata


def scoring_values(raw, metadata):
    """Use declared SPSS missing ranges while retaining their codes in the raw frame."""
    values = raw.copy()
    for field, ranges in metadata.missing_ranges.items():
        for interval in ranges:
            values[field] = values[field].mask(raw[field].between(interval["lo"], interval["hi"]))
    return values


def score_mmse(data):
    """Score the mental status examination and distinguish absent interviews."""
    answers = data[list(BINARY_MMSE_ITEMS)]
    food_count = data["c16"].where(data["c16"].between(0, 87))
    item_points = answers.replace(8, 0)
    item_points["c32"] = item_points["c32"].replace(9, 0)
    item_points = item_points.where(item_points.isin([0, 1]))
    item_points["c16"] = food_count.clip(upper=7).mask(data["c16"].eq(88), 0)

    no_task_response = ~answers.isin([0, 1]).any(axis=1) & food_count.isna()
    unable_to_answer = data["c54"].isin([2, 3])
    health_reason = data["c55"].isin([1, 2, 3, 4, 6, 7])
    untested_for_health = no_task_response & unable_to_answer & health_reason
    declined = no_task_response & unable_to_answer & data["c55"].eq(5)
    item_points.loc[declined] = np.nan
    all_missing = item_points.isna().all(axis=1)
    score = item_points.sum(axis=1, min_count=len(item_points.columns))
    return score, untested_for_health, all_missing


def prepare_participants(data):
    score, untested_for_health, all_missing = score_mmse(data)
    adl = data[list(ADL_ITEMS)]
    # The release codes partial and full dependence, including continence, as 2 and 3.
    needs_help = adl.isin([2, 3]).any(axis=1)
    adl_dependence = needs_help.astype(float).where(needs_help | adl.eq(1).all(axis=1))
    years = data["f1"].where(data["f1"].ge(0) & ~data["f1"].isin([88, 99]))
    education = pd.cut(years, [-1, 0, 6, np.inf], labels=False)
    cutoff = education.map({0: 17, 1: 20, 2: 24})
    cognitive_impairment = score.le(cutoff).astype(float).where(score.notna() & cutoff.notna())
    age = data["trueage"].where(np.isfinite(data["trueage"]))

    return pd.DataFrame(
        {
            "age": age,
            "age_group": pd.cut(age, [65, 70, 80, np.inf], labels=False, right=False),
            "female": data["a1"].map({1: 0, 2: 1}),
            "education": education,
            "residence_type": data["a51"],
            "stroke": data["g15d1"].map({1: 1, 2: 0}),
            "weight": data["w_2018"].where(np.isfinite(data["w_2018"])),
            "cognitive_impairment": cognitive_impairment,
            "untested_for_health": untested_for_health,
            "all_mmse_missing": all_missing,
            "adl_dependence": adl_dependence,
        }
    )


def study_sample(participants, definition, include_institutions, include_untested):
    """Apply successive inclusion rules and describe the resulting samples by stroke."""
    d = participants
    untested = d["untested_for_health"] | d["all_mmse_missing"]
    cognitive = d["cognitive_impairment"].copy()
    if include_untested:
        cognitive = cognitive.mask(untested, 1)
    outcome = cognitive
    if definition == "mmse_and_adl":
        outcome = (cognitive * d["adl_dependence"]).mask(cognitive.eq(0), 0)

    eligibility = [
        ("excluded_age", d["age"].ge(65)),
        ("excluded_residence_unknown", d["residence_type"].isin([1, 2, 3])),
        ("excluded_institution", d["residence_type"].ne(3) | include_institutions),
        ("excluded_stroke_unknown", d["stroke"].notna()),
        ("excluded_weight", d["weight"].gt(0)),
    ]
    analysis_rules = [
        ("excluded_covariates", d[["female", "education"]].notna().all(axis=1)),
        ("excluded_cognition", cognitive.notna()),
        ("excluded_function", outcome.notna()),
    ]

    remaining = pd.Series(True, index=d.index)
    excluded = {}
    for name, rule in eligibility + analysis_rules:
        excluded[name] = remaining & ~rule
        remaining &= rule
        if name == "excluded_weight":
            population = remaining.copy()

    status = d["stroke"].map({1: "stroke", 0: "no_stroke"}).fillna("unknown")
    rows = []
    for group in STROKE_GROUPS:
        g = status.eq(group)
        selected = population & g
        analytic = remaining & g
        weight = d.loc[selected, "weight"]
        adl = d.loc[selected, "adl_dependence"]
        rows.append(
            {
                "stroke_status": group,
                "n_released": int(g.sum()),
                **{name: int((mask & g).sum()) for name, mask in excluded.items()},
                "n_population_eligible": int(selected.sum()),
                "n_analytic": int(analytic.sum()),
                "n_health_untested": int((selected & d["untested_for_health"]).sum()),
                "n_all_mmse_missing": int((selected & d["all_mmse_missing"]).sum()),
                "n_untested": int((selected & untested).sum()),
                "weighted_untested_proportion": wmean(untested[selected], weight),
                "n_untested_analytic": int((analytic & untested).sum()),
                "n_untested_added": int(
                    (analytic & untested & d["cognitive_impairment"].isna()).sum()
                ),
                "n_adl_known": int(adl.notna().sum()),
                "n_adl_needs_help": int(adl.eq(1).sum()),
                "weighted_adl_needs_help_proportion": wmean(adl, weight),
            }
        )
    analytic = d.loc[remaining, ["stroke", "age_group", "female", "education", "weight"]].copy()
    analytic["outcome"] = outcome[remaining]
    return analytic, rows


def design_matrix(stroke, age, female, education):
    return np.column_stack(
        [
            np.ones(len(age)),
            stroke,
            age == 1,
            age == 2,
            stroke * (age == 1),
            stroke * (age == 2),
            female,
            education == 1,
            education == 2,
        ]
    ).astype(float)


def boundary_risks(x, age, stroke, total_weight, response, group_rate):
    """Use limiting logistic risks in age-by-stroke groups with constant outcomes."""
    group = 2 * age + stroke
    mixed = np.flatnonzero((group_rate > 0) & (group_rate < 1))
    keep = np.isin(group, mixed)

    def design(groups):
        return np.column_stack(
            [np.ones(len(groups)), groups[:, None] == mixed[1:], x[:, -3:]]
        ).astype(float)

    if mixed.size:
        coefficients = fit(design(group)[keep], response[keep], total_weight[keep])
        if coefficients is None:
            return None, None

    def risks(groups):
        predicted = group_rate[groups].copy()
        if mixed.size:
            active = np.isin(groups, mixed)
            predicted[active] = expit(design(groups)[active] @ coefficients)
        return predicted

    return risks(2 * age + 1), risks(2 * age)


def standardized_prevalence(x, x1, x0, age, stroke, total_weight, case_weight):
    """Fit weighted logistic regression to the categorical covariate cells."""
    response = np.divide(
        case_weight, total_weight, out=np.zeros_like(case_weight), where=total_weight > 0
    )
    group = 2 * age + stroke
    group_weight = np.bincount(group, total_weight, minlength=2 * (len(AGE_GROUPS) - 1))
    group_cases = np.bincount(group, case_weight, minlength=len(group_weight))
    group_rate = np.divide(
        group_cases, group_weight, out=np.full(len(group_weight), np.nan), where=group_weight > 0
    )
    if ((group_rate > 0) & (group_rate < 1)).all():
        coefficients = fit(x, response, total_weight)
        if coefficients is None:
            return np.full((len(AGE_GROUPS), len(METRICS)), np.nan)
        predicted1, predicted0 = expit(x1 @ coefficients), expit(x0 @ coefficients)
    else:
        predicted1, predicted0 = boundary_risks(x, age, stroke, total_weight, response, group_rate)
        if predicted1 is None:
            return np.full((len(AGE_GROUPS), len(METRICS)), np.nan)

    estimates = []
    for i in range(len(AGE_GROUPS)):
        mask = age == i if i < len(AGE_GROUPS) - 1 else np.ones(len(age), bool)
        active = mask & (total_weight > 0)
        if not (np.isfinite(predicted1[active]).all() and np.isfinite(predicted0[active]).all()):
            estimates.append(np.full(len(METRICS), np.nan))
            continue
        weights = total_weight[mask]
        p1, p0 = wmean(predicted1[mask], weights), wmean(predicted0[mask], weights)
        ratio = p1 / p0 if p0 > 0 else (np.inf if p1 > 0 else np.nan)
        estimates.append([p1, p0, ratio, p1 - p0])
    return np.array(estimates)


def prevalence_ratio_interval(values):
    """Compute percentile limits while retaining infinite ratios."""
    if not np.isposinf(values).any():
        return bounds(values)
    ordered = np.sort(values[~np.isnan(values)])
    limits = []
    for p in (0.025, 0.975):
        index = (len(ordered) - 1) * p
        lower, upper = int(index), int(np.ceil(index))
        end = ordered[upper]
        limits.append(
            np.inf
            if np.isposinf(end)
            else ordered[lower] + (index - lower) * (end - ordered[lower])
        )
    return *limits, len(ordered)


def estimate_sample(job):
    sample, definition, data, seed = job
    covariates, cell = np.unique(
        data[["stroke", "age_group", "female", "education"]].to_numpy(int),
        axis=0,
        return_inverse=True,
    )
    stroke, age, female, education = covariates.T
    x = design_matrix(stroke, age, female, education)
    x1 = design_matrix(np.ones(len(age)), age, female, education)
    x0 = design_matrix(np.zeros(len(age)), age, female, education)
    weight = data["weight"].to_numpy(float)
    outcome = data["outcome"].to_numpy(float)
    case_weight = outcome * weight

    def estimate(index):
        groups = cell[index]
        return standardized_prevalence(
            x,
            x1,
            x0,
            age,
            stroke,
            np.bincount(groups, weight[index], minlength=len(age)),
            np.bincount(groups, case_weight[index], minlength=len(age)),
        )

    point = estimate(np.arange(len(data)))
    if not np.isfinite(point).all():
        raise ValueError(f"Could not estimate prevalence for {sample}, {definition}")
    rng = np.random.default_rng(seed)
    draws = np.array(
        [estimate(rng.integers(len(data), size=len(data))) for _ in range(BOOTSTRAP_REPLICATES)]
    )
    rows = []
    for i, group in enumerate(AGE_GROUPS):
        eligible = data["age_group"].eq(i) if i < len(AGE_GROUPS) - 1 else data["age_group"].notna()
        stroke_rows = eligible & data["stroke"].eq(1)
        no_stroke_rows = eligible & data["stroke"].eq(0)
        row = {
            "dataset": DATASET,
            "definition": definition,
            "sample": sample,
            "age_group": group,
            "stroke_n": int(stroke_rows.sum()),
            "stroke_cases": int(data.loc[stroke_rows, "outcome"].sum()),
            "no_stroke_n": int(no_stroke_rows.sum()),
            "no_stroke_cases": int(data.loc[no_stroke_rows, "outcome"].sum()),
            "bootstrap_attempted": BOOTSTRAP_REPLICATES,
        }
        for j, metric in enumerate(METRICS):
            values = draws[:, i, j]
            interval = prevalence_ratio_interval if metric == "PR" else bounds
            low, high, valid = interval(values)
            row.update({metric: point[i, j], f"{metric}_low": low, f"{metric}_high": high})
            if metric == "PR":
                row["PR_bootstrap_valid"] = valid
                row["PR_bootstrap_infinite"] = int(np.isposinf(values).sum())
        row["bootstrap_valid"] = valid
        rows.append(row)
    return rows


def main():
    raw, metadata = read_release()
    participants = prepare_participants(scoring_values(raw, metadata))
    jobs, sample_rows = [], []
    for i, (sample, institutions, untested) in enumerate(SAMPLES):
        for definition in DEFINITIONS:
            analysis, rows = study_sample(participants, definition, institutions, untested)
            jobs.append((sample, definition, analysis, np.random.SeedSequence([BOOTSTRAP_SEED, i])))
            sample_rows.extend(
                {
                    "dataset": DATASET,
                    "definition": definition,
                    "sample": sample,
                    **row,
                }
                for row in rows
            )
    with ThreadPoolExecutor(max_workers=min(WORKERS, len(jobs))) as pool:
        prevalence = [row for group in pool.map(estimate_sample, jobs) for row in group]
    save("independent_survey_prevalence.csv", prevalence)
    save("independent_survey_sample.csv", sample_rows)


if __name__ == "__main__":
    main()
