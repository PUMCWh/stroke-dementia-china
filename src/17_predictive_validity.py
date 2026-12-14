"""Evaluate associations of predicted dementia with diagnosis, survival and cognition.
Reads fixed CHARLS probabilities, community resamples and the follow-up records.
Writes predictive validity regression, discrimination and sample-count tables.
"""

from common import *
from concurrent.futures import ThreadPoolExecutor
import validity_endpoints
import validity_base as base
import weighted_firth as firth

OUTCOMES = ["memory_diagnosis_2018", "dementia_diagnosis_wave6", "death_by_wave6", "cognition_2020"]
VARIANTS = base.VARIANTS
GROUPS = [(1, "stroke"), (0, "no_stroke")]
SEGMENTS = {1: "2018_to_2020", 2: "2020_to_W6", 3: "2018_to_W6"}
CONTROL = {
    "max_iterations": 150,
    "score_tolerance": 1e-09,
    "step_tolerance": 1e-09,
    "objective_tolerance": 1e-09,
    "minimum_step_fraction": 1e-08,
}


def ci(point, draws, exponent=False):
    valid = np.asarray(draws, float)
    valid = valid[np.isfinite(valid)]

    if len(valid) == BOOTSTRAP_REPLICATES:
        return base.ci(point, valid, exponent) | {"failed_bootstrap_n": 0}
    limits = np.quantile(valid, [0.025, 0.975]) if len(valid) else [np.nan, np.nan]
    out = np.array([point, *limits])
    if exponent:
        out = np.exp(out)
    return dict(
        estimate=float(out[0]),
        CI_low=float(out[1]),
        CI_high=float(out[2]),
        valid_bootstrap_n=len(valid),
        failed_bootstrap_n=BOOTSTRAP_REPLICATES - len(valid),
    )


def summarize(point, boot, fit_counts):
    reg0, auc0, _ = point
    regb, aucb = [r[0] for r in boot], [r[1] for r in boot]
    regression, discrimination = [], []
    for key, p in reg0.items():
        o, m, v = key
        if m == "paired_common_ADL":
            continue
        ns, nn = fit_counts[key]
        for j, g in enumerate(["no_stroke", "stroke", "interaction"]):
            regression.append(
                dict(
                    outcome=o,
                    analysis=m,
                    definition=v,
                    contrast=g,
                    metric=(
                        "SD_difference" if o == "cognition_2020" else "OR_ratio" if j == 2 else "OR"
                    ),
                    n_stroke=ns,
                    n_no_stroke=nn,
                    **ci(
                        p[j],
                        [r[key][j] if key in r else np.nan for r in regb],
                        o != "cognition_2020",
                    ),
                )
            )
    for key, p in auc0.items():
        o, m, v, g = key
        if m == "unadjusted":
            discrimination.append(
                dict(
                    outcome=o,
                    analysis=m,
                    definition=v,
                    stroke=g,
                    metric="AUC",
                    **ci(p, [r.get(key, np.nan) for r in aucb]),
                )
            )
    for o in OUTCOMES:
        if o != "dementia_diagnosis_wave6" and (o, "main_ADL", "V0") not in reg0:
            continue
        for v in ("V0", "V1"):
            common = dict(outcome=o, analysis="paired_common", definition=f"{v}_vs_V2", stroke=1)
            if o != "cognition_2020":
                a, b = (o, "paired_common", v, 1), (o, "paired_common", "V2", 1)
                discrimination.append(
                    dict(
                        **common,
                        metric="AUC_difference",
                        **ci(
                            auc0[a] - auc0[b],
                            [r[a] - r[b] if a in r and b in r else np.nan for r in aucb],
                        ),
                    )
                )
            if o != "dementia_diagnosis_wave6":
                a, b = (o, "paired_common_ADL", v), (o, "paired_common_ADL", "V2")
                discrimination.append(
                    dict(
                        **common,
                        metric=(
                            "SD_effect_difference" if o == "cognition_2020" else "stroke_OR_ratio"
                        ),
                        **ci(
                            reg0[a][1] - reg0[b][1],
                            [r[a][1] - r[b][1] if a in r and b in r else np.nan for r in regb],
                            o != "cognition_2020",
                        ),
                    )
                )
    return pd.DataFrame(regression), pd.DataFrame(discrimination)


def make_segments(d, extras):
    w6_valid = extras["new_memory_diagnosis_wave6"]["W6_combined_diagnosis_valid"]
    w6_yes = extras["new_memory_diagnosis_wave6"]["W6_combined_diagnosis_positive"]
    assert (w6_yes <= w6_valid).all() and (
        w6_valid <= d.neg4
    ).all(), (
        "Positive incident diagnoses require valid follow-up among baseline-negative participants"
    )
    has_2020 = d.new_memory_diagnosis_2020.notna()
    masks = [has_2020, d.new_memory_diagnosis_2020.eq(0) & w6_valid, ~has_2020 & w6_valid]
    assert all(
        (not (m & ~d.neg4).any() for m in masks)
    ), "Every diagnostic interval requires a negative baseline diagnosis"
    segments = []
    for segment, mask, answer in zip(
        SEGMENTS, masks, (d.new_memory_diagnosis_2020, w6_yes, w6_yes)
    ):
        frame = d.loc[mask].copy()
        frame["segment"] = segment
        frame["new_memory_diagnosis_by_followup_interval"] = answer.loc[mask].astype(float)
        segments.append(frame)
    result = pd.concat(segments)
    assert (
        not result.reset_index().duplicated(["ID", "segment"]).any()
    ), "Each participant must have at most one record per interval"
    has_later = result.loc[result.segment.eq(2)].index
    preceding_diagnosis = d.new_memory_diagnosis_2020
    assert (
        preceding_diagnosis.loc[has_later].eq(0).all()
    ), "The second interval requires a negative diagnosis at the preceding visit"
    assert (
        not result.loc[result.segment.eq(3)]
        .index.isin(result.loc[result.segment.ne(3)].index)
        .any()
    ), "An interval spanning both follow-ups cannot coexist with either shorter interval"
    assert (
        result.groupby(level=0).size().le(2).all()
    ), "A participant can contribute at most two diagnostic intervals"
    case_ids = result.loc[result.new_memory_diagnosis_by_followup_interval.eq(1)].index
    assert case_ids.is_unique and case_ids.sort_values().equals(
        d.index[d.pos5 | w6_yes].sort_values()
    ), "Each incident diagnosis must be counted in one interval"
    return result


def tally(d, outcome, mask, label, definition="cohort", segment=None):
    label_seg = None if segment is None else SEGMENTS[segment]
    output = []
    for g, gname in [*GROUPS, (-1, "all")]:
        selected = mask if g == -1 else mask & d.stroke.eq(g)
        cases = d.loc[selected].loc[lambda r: r[outcome].eq(1)]
        output.append(
            dict(
                outcome=outcome,
                analysis=label,
                definition=definition,
                stroke_group=gname,
                segment=segment,
                segment_label=label_seg,
                unit=(
                    "followup_segment"
                    if outcome == "new_memory_diagnosis_by_followup_interval"
                    else "person"
                ),
                n=int(selected.sum()),
                n_people=int(d.index[selected].nunique()),
                events=len(cases),
                stroke_events_lt20=(
                    (g == 1 and len(cases) < 20) if not label.startswith("excluded_") else None
                ),
            )
        )
    return output


def fit_outcome(outcome, multiplier, regressions, aucs, control):
    """Fit the interval model or the weighted Firth model."""
    if outcome == "new_memory_diagnosis_by_followup_interval":
        return base.one(multiplier, regressions, aucs)
    effects, failures = {}, []
    for key, (ix, x, y, w, binary) in regressions.items():
        assert binary, "Firth logistic regression requires a binary outcome"
        b, detail = firth.fit(x, y, w, multiplier[ix], control)
        if b is None:
            failures.append((key, detail["reason"]))
            continue
        effects[key] = np.array([b[1], b[1] + b[3], b[3]])
    return effects, {}, failures


def sample_counts(o, frame, reg, auc):
    rows = []

    def append(mask, label, v):
        rows.extend(tally(frame, o, mask, label, v))
        if o == "new_memory_diagnosis_by_followup_interval":
            for seg in SEGMENTS:
                rows.extend(tally(frame, o, mask & frame.segment.eq(seg), label, v, seg))

    for label in ("main_ADL", "sensitivity_no_ADL", "unadjusted_AUC"):
        if o == "dementia_diagnosis_wave6_firth" and label == "unadjusted_AUC":
            continue
        for v in VARIANTS:
            indices = reg[o, "main_ADL" if label == "unadjusted_AUC" else label, v][0]
            mask = np.isin(np.arange(len(frame)), indices)
            append(mask, label, v)
    for label in ("paired_common_regression", "paired_common_AUC"):
        if o == "dementia_diagnosis_wave6_firth":
            continue
        ix = (
            reg[o, "paired_common_ADL", "V0"][0]
            if label == "paired_common_regression"
            else auc[o, "paired_common", "V0", 1][0]
        )
        append(np.isin(np.arange(len(frame)), ix), label, "all_three")
    return rows


def summarize_extended(points, draws, fit_count):
    effects, scores = points
    regression, auc = [], []
    for key, p in effects.items():
        o, m, v = key
        if m == "paired_common_ADL":
            continue
        n_s, n_ns = fit_count[key]
        for j, c in enumerate(("no_stroke", "stroke", "interaction")):
            interval = ci(p[j], [r[0][key][j] if key in r[0] else np.nan for r in draws], True)
            regression.append(
                dict(
                    outcome=o,
                    analysis=m,
                    definition=v,
                    contrast=c,
                    metric="OR_ratio" if j == 2 else "OR",
                    n_stroke=n_s,
                    n_no_stroke=n_ns,
                    **interval,
                )
            )
    for key, p in scores.items():
        o, m, v, g = key
        if m == "unadjusted":
            auc.append(
                dict(
                    outcome=o,
                    analysis=m,
                    definition=v,
                    stroke=g,
                    metric="AUC",
                    **ci(p, [r[1].get(key, np.nan) for r in draws]),
                )
            )
    for v in ("V0", "V1"):
        row = dict(
            outcome="new_memory_diagnosis_by_followup_interval",
            analysis="paired_common",
            definition=f"{v}_vs_V2",
            stroke=1,
        )
        a, b = ("new_memory_diagnosis_by_followup_interval", "paired_common", v, 1), (
            "new_memory_diagnosis_by_followup_interval",
            "paired_common",
            "V2",
            1,
        )
        auc.append(
            dict(
                **row,
                metric="AUC_difference",
                **ci(
                    scores[a] - scores[b],
                    [r[1][a] - r[1][b] if a in r[1] and b in r[1] else np.nan for r in draws],
                ),
            )
        )
        a, b = ("new_memory_diagnosis_by_followup_interval", "paired_common_ADL", v), (
            "new_memory_diagnosis_by_followup_interval",
            "paired_common_ADL",
            "V2",
        )
        auc.append(
            dict(
                **row,
                metric="stroke_OR_ratio",
                **ci(
                    effects[a][1] - effects[b][1],
                    [r[0][a][1] - r[0][b][1] if a in r[0] and b in r[0] else np.nan for r in draws],
                    True,
                ),
            )
        )
    return pd.DataFrame(regression), pd.DataFrame(auc)


def main():
    d, clusters, keep, extras = validity_endpoints.outcomes()
    d["dementia_diagnosis_wave6_firth"] = d.dementia_diagnosis_wave6
    followup = make_segments(d, extras)
    position = d.index.get_indexer(followup.index)
    assert (position >= 0).all(), "Each interval record must match a participant in the analysis"
    seeds = np.random.SeedSequence(SEEDS["incident"]).generate_state(BOOTSTRAP_REPLICATES)
    counts = [base.bootstrap_counts(clusters, np.random.default_rng(seed))[keep] for seed in seeds]
    knots = d.age.quantile([0.1, 0.5, 0.9]).to_numpy(float)
    jobs, aucs, samples, fit_counts = base.make_jobs(
        d,
        knots,
        OUTCOMES,
        eligibility_columns={
            "new_memory_diagnosis_wave6": "new_memory_diagnosis_wave6_eligible",
            "dementia_diagnosis_wave6": "dementia_diagnosis_wave6_eligible",
            "cognition_2020": "alive_interview",
        },
        record_denial_for=(
            "memory_diagnosis_2018",
            "new_memory_diagnosis_wave6",
            "dementia_diagnosis_wave6",
        ),
        omit_common_regression=("dementia_diagnosis_wave6",),
    )
    jobs = {k: v for k, v in jobs.items() if k[0] != "dementia_diagnosis_wave6"}
    point = base.one(np.ones(len(d), int), jobs, aucs)
    assert not point[2], "A primary validity fit failed"
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        draws = list(pool.map(lambda m: base.one(m, jobs, aucs), counts))
    reg, auc = summarize(point, draws, fit_counts)
    save("predictive_validity_wave6_regression.csv", reg)
    save("predictive_validity_wave6_auc.csv", auc)
    save("predictive_validity_wave6_counts.csv", samples)
    extended_point = ({}, {})
    extended_draws = [({}, {}) for _ in counts]
    extended_counts = []
    fit_n = {}
    for outcome, frame, ix in [
        ("new_memory_diagnosis_by_followup_interval", followup, position),
        ("dementia_diagnosis_wave6_firth", d, np.arange(len(d))),
    ]:
        interval_model = outcome == "new_memory_diagnosis_by_followup_interval"
        jobs, aucs, _, n = base.make_jobs(
            frame,
            knots,
            [outcome],
            followup_intervals=interval_model,
            omit_common_regression=() if interval_model else (outcome,),
            include_auc=interval_model,
        )
        fit_n.update(n)
        extended_counts.extend(sample_counts(outcome, frame, jobs, aucs))
        a = fit_outcome(outcome, np.ones(len(frame), int), jobs, aucs, CONTROL)
        assert not a[2], "A follow-up outcome fit failed"
        extended_point[0].update(a[0])
        extended_point[1].update(a[1])
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for i, result in enumerate(
                pool.map(lambda m: fit_outcome(outcome, m[ix], jobs, aucs, CONTROL), counts)
            ):
                extended_draws[i][0].update(result[0])
                extended_draws[i][1].update(result[1])
    reg, auc = summarize_extended(extended_point, extended_draws, fit_n)
    save("predictive_validity_segmented_and_firth_regression.csv", reg)
    save("predictive_validity_segmented_auc.csv", auc)
    save("predictive_validity_segmented_and_firth_counts.csv", extended_counts)


if __name__ == "__main__":
    main()
