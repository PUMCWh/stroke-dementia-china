"""Assemble fixed dementia predictions and define the validation model designs.
Reads CHARLS features, recalibrated probabilities, the cognition panel and 2020 follow-up.
Returns cohort data, regression designs and discrimination statistics in memory.
"""

from common import *
from math_models import bootstrap_counts, fit, rcs

WAVE5 = CHARLS / "2020charls"
HEALTH = "Health_Status_and_Functioning"
REASONS = [f"dc007_{j}" for j in range(1, 6)]
ANSWERS = [f"{name}_1" for name in REASONS]
MEM4 = ["da007_12_", "da010_w2_2_12_"]
MEM5 = ["da002_12_", "da002_13_", "da003_12_", "da003_13_"]
VARIANTS = ["V0", "V1", "V2"]
PROBS = {v: "prob_" + v for v in VARIANTS}


def read(folder, module, columns):
    frame = pd.read_stata(
        folder / f"{module}.dta", columns=["ID", *columns], convert_categoricals=False
    )
    assert (
        frame["ID"].str.fullmatch("\\d{12}").all()
    ), "Expected an ID of twelve digits in the input module"
    assert frame["ID"].is_unique, "The input module must have unique participant IDs"
    return frame.set_index("ID")


def assemble():
    cohort = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
    primary_mask = pd.read_pickle(ROOT / "cache/population_masks.pkl")["primary"]
    assert len(primary_mask) == len(cohort), "The mask must align with the cohort"
    assert cohort.ID.is_unique, "The analysis cohort must have unique participant IDs"
    columns = ["ID", "stroke", "age", "female", "edu", "w", "cluster", "ADL_cat"]
    d = cohort.loc[primary_mask, columns].set_index("ID")
    assert (
        d[["age", "female", "edu", "w", "cluster"]].notna().all().all()
    ), "Analysis participants require complete covariates, weights and clusters"
    assert (
        d.female.isin([0, 1]).all()
        and d.edu.isin(
            ["education_no_years", "education_one_to_five_years", "education_six_or_more_years"]
        ).all()
        and d.w.gt(0).all()
    ), "Analysis participants require valid sex, education and positive weights"
    assert d.index.str.fullmatch(
        "\\d{12}"
    ).all(), "The analysis cohort must use twelve-digit participant IDs"
    branches = pd.read_pickle(ROOT / "cache/point_branches.pkl")["branches"]
    for variant, branch in [("V0", "V0_main"), ("V1", "V1"), ("V2", "V2")]:
        p = pd.Series(branches[branch]["p"], index=cohort.ID)
        d[PROBS[variant]] = p.where(branches[branch]["target"]).reindex(d.index)

    h4 = read(CHARLS / "2018charls", HEALTH, MEM4)
    status4 = read(CHARLS / "2018charls", "Sample_Infor", ["died", "iyear", "imonth"]).add_suffix(
        "_2018"
    )
    h5 = read(WAVE5, HEALTH, [*MEM5, *REASONS, *ANSWERS, "dc008", "dc009"])
    vital = read(WAVE5, "Sample_Infor", ["died"])
    interview = read(WAVE5, "Demographic_Background", [])
    exits = read(WAVE5, "Exit_Module", ["exb001_1", "exb001_2", "exb001_3", "exb002"])
    assert (
        vital.index[vital.died.eq(0)].symmetric_difference(interview.index).empty
    ), "Interview records must correspond to living participants in the status file"
    assert h5.index.difference(
        interview.index
    ).empty, "Health records require a corresponding interview"
    assert exits.index.difference(
        vital.index[vital.died.eq(1)]
    ).empty, "Exit interview records require a recorded death"
    d = d.join(h4).join(status4).join(vital).join(exits).join(h5)
    baseline_survival = d.died_2018
    assert baseline_survival.eq(0).all(), "The cohort must be alive at the baseline visit"
    d["alive_interview"] = d.died.eq(0) & d.index.isin(interview.index)
    assert d.died.eq(0).equals(
        d.alive_interview
    ), "An alive status must correspond to an observed interview"
    d["death_by_2020"] = d.died
    mem_history = [f"r{i}memrye" for i in (1, 2, 3)]
    harmonized = pd.read_stata(
        CHARLS / "Harmonized_CHARLS_D/H_CHARLS_D_Data.dta",
        columns=["ID", *mem_history],
        convert_categoricals=False,
    )
    assert (
        harmonized.ID.is_unique
    ), "The harmonized diagnosis histories must have unique participant IDs"
    histories = harmonized.set_index("ID").reindex(d.index)
    prior_confirmed = histories[mem_history].eq(1).any(axis=1) | d[MEM4[1]].isin([1, 2, 3])
    denial = d[MEM4[1]].eq(99)
    positive = (d[MEM4[0]].eq(1) | d[MEM4[1]].isin([1, 2, 3])) & ~denial
    negative = d[MEM4[0]].eq(2) & ~prior_confirmed & ~denial
    assert not (positive & negative).any(), "Diagnosis categories must be disjoint"
    d["memory_diagnosis_2018"] = np.select([positive, negative], [1.0, 0.0], default=np.nan)
    d["denial"] = denial
    d["new_memory_diagnosis_2020_eligible"] = negative & d.alive_interview
    yes5 = d[MEM5[2:]].eq(1).any(axis=1)
    no5 = d[MEM5[2:]].eq(2).all(axis=1)
    d["new_memory_diagnosis_2020"] = np.select(
        [d.new_memory_diagnosis_2020_eligible & yes5, d.new_memory_diagnosis_2020_eligible & no5],
        [1.0, 0.0],
        default=np.nan,
    )

    scores = []
    previous = pd.Series(100.0, index=d.index)
    for reason, answer in zip(REASONS, ANSWERS):
        valid = d[reason].eq(1) & d[answer].notna() & previous.notna()
        scores.append(d[answer].eq(previous - 7).astype(float).where(valid))
        previous = d[answer].where(valid)
    serial7 = pd.concat(scores, axis=1).sum(axis=1, min_count=5).where(d.dc008.eq(2))
    draw = d.dc009.map({1: 1.0, 2: 0.0})
    panel = pd.read_pickle(ROOT / "cache/longitudinal/cognition_panel.pkl")
    p4 = panel.loc[panel.wave.eq(4), ["ID", "ser7", "draw", "cog"]].set_index("ID")
    assert (
        p4.index.is_unique
    ), "The cognition panel must have unique participant IDs in the baseline wave"
    p4 = p4.reindex(d.index)
    d["cog4"] = p4.cog
    assert d.cog4.notna().equals(
        p4[["ser7", "draw"]].notna().all(axis=1)
    ), "The two required cognitive components determine score availability"
    norms = pd.read_csv(ROOT / "cache/longitudinal/cognitive_standardization.csv").set_index(
        "component"
    )
    z1 = (serial7 - norms.loc["ser7", "mean"]) / norms.loc["ser7", "sd"]
    z2 = (draw - norms.loc["draw", "mean"]) / norms.loc["draw", "sd"]
    cog5 = ((z1 + z2) / 2 - norms.loc["mean2_then_standardize", "mean"]) / norms.loc[
        "mean2_then_standardize", "sd"
    ]
    stage1 = d.stroke.isin([0, 1])
    stage2 = stage1 & d.alive_interview
    stage3 = stage2 & ~d.dc008.eq(1)
    stage4 = stage3 & serial7.notna()
    stage5 = stage4 & draw.notna()
    stage6 = stage5 & d.cog4.notna()
    d["cognition_2020"] = cog5.where(stage6)
    raw = pd.read_pickle(ROOT / "cache/charls_raw.pkl")
    adls = [f"db{i:03d}" for i in range(10, 16)]
    physical = ["db001"] + [f"db{i:03d}" for i in range(4, 10)]
    z = raw.set_index("ID")[adls + physical].reindex(d.index)
    valid_adl = z[adls].isin([1, 2, 3, 4]).sum(axis=1)
    skip = valid_adl.eq(0) & z[physical].eq(1).all(axis=1)
    assert d.ADL_cat.eq("missing").equals(
        valid_adl.lt(6)
    ), "Incomplete activity items must correspond to a missing activity category"
    d.loc[skip, "ADL_cat"] = "0"
    d["adl_valid"] = d.ADL_cat.isin(["0", "1_2", "3plus"])
    return d, cohort.cluster.to_numpy(), primary_mask


def make_jobs(
    d,
    knots,
    outcomes,
    *,
    eligibility_columns=None,
    record_denial_for=(),
    followup_intervals=False,
    omit_common_regression=(),
    include_auc=True,
):
    """Build regression and discrimination inputs for the requested outcomes."""
    eligibility_columns = eligibility_columns or {}
    n = len(d)
    w = d.w.to_numpy(float)
    s = d.stroke.to_numpy(float)
    base = np.column_stack(
        [
            rcs(d.age, knots),
            d.female,
            d.edu.eq("education_one_to_five_years"),
            d.edu.eq("education_six_or_more_years"),
        ]
    ).astype(float)
    if followup_intervals:
        base = np.column_stack([base, d.segment.eq(2), d.segment.eq(3)])
    adl = np.column_stack([d.ADL_cat.eq("1_2"), d.ADL_cat.eq("3plus")]).astype(float)
    pp = {v: d[PROBS[v]].to_numpy(float) for v in VARIANTS}
    common = np.isfinite(np.column_stack(list(pp.values()))).all(axis=1)
    jobs, aucs, count_rows, fit_counts = {}, {}, [], {}

    def tally(outcome, analysis, definition, mask):
        y = d[outcome]
        for g in [1, 0]:
            q = mask & d.stroke.eq(g).to_numpy()
            cases = int(
                y.loc[q].notna().sum() if outcome == "cognition_2020" else y.loc[q].eq(1).sum()
            )
            count_rows.append(
                dict(
                    outcome=outcome,
                    analysis=analysis,
                    definition=definition,
                    stroke=g,
                    n=int(q.sum()),
                    events=cases,
                    stroke_events_lt20=bool(
                        not analysis.startswith("excluded_")
                        and outcome != "cognition_2020"
                        and g == 1
                        and cases < 20
                    ),
                )
            )

    for o in outcomes:
        y = d[o].to_numpy(float)
        eligibility = (
            d[eligibility_columns[o]].to_numpy() if o in eligibility_columns else np.ones(n, bool)
        )
        if o == "memory_diagnosis_2018":
            eligibility &= ~d.denial.to_numpy()
        binary = o != "cognition_2020"

        for v in VARIANTS:
            if o in record_denial_for:
                tally(o, "excluded_2018_denied_prior_diagnosis", v, d.denial.to_numpy())
            eligible_prediction = eligibility & np.isfinite(pp[v])
            tally(o, "excluded_no_prediction", v, eligibility & ~np.isfinite(pp[v]))
            miss = eligible_prediction & ~np.isfinite(y)
            tally(o, "excluded_outcome_unavailable", v, miss)
            tally(
                o,
                "excluded_ADL_unavailable",
                v,
                eligible_prediction & np.isfinite(y) & ~d.adl_valid.to_numpy(),
            )
        for label, adjust, common_only in [
            ("main_ADL", True, False),
            ("sensitivity_no_ADL", False, False),
            ("paired_common_ADL", True, True),
        ]:
            if common_only and o in omit_common_regression:
                continue
            for v in VARIANTS:
                q = np.isfinite(pp[v]) & np.isfinite(y) & d.adl_valid.to_numpy()
                if common_only:
                    q &= common
                ix = np.flatnonzero(q)
                x = np.column_stack([np.ones(n), pp[v] * 10, s, pp[v] * 10 * s, base])
                if adjust:
                    x = np.column_stack([x, adl])
                if not binary:
                    x = np.column_stack([x, d.cog4.to_numpy(float)])
                x = np.ascontiguousarray(x[ix])
                assert np.isfinite(x).all(), "The design matrix must contain finite entries"
                assert (
                    np.linalg.matrix_rank(x) == x.shape[1]
                ), "The design matrix must have full column rank"
                key = (o, label, v)
                jobs[key] = (ix, x, y[ix], w[ix], binary)
                fit_counts[key] = (int((q & (s == 1)).sum()), int((q & (s == 0)).sum()))
                if not common_only:
                    tally(o, label, v, q)
                elif v == "V0":
                    tally(o, "paired_common_regression", "all_three", q)
        if binary and include_auc:
            for label, common_only in [("unadjusted", False), ("paired_common", True)]:
                for v in VARIANTS:
                    q = np.isfinite(pp[v]) & np.isfinite(y) & d.adl_valid.to_numpy()
                    if common_only:
                        q &= common
                    for g in ([1] if common_only else [1, 0]):
                        ix = np.flatnonzero(q & (s == g))
                        order = np.argsort(pp[v][ix], kind="stable")
                        ix = ix[order]
                        starts = np.r_[0, np.flatnonzero(np.diff(pp[v][ix])) + 1]
                        positive = y[ix]
                        assert (
                            positive.min() == 0 and positive.max() == 1
                        ), "Both outcome classes are required to compute the AUC"
                        aucs[(o, label, v, g)] = (ix, starts, positive)
                    if not common_only:
                        tally(o, "unadjusted_AUC", v, q)
                    elif v == "V0":
                        tally(o, "paired_common_AUC", "all_three", q & (s == 1))
                        count_rows.pop()
    return jobs, aucs, count_rows, fit_counts


def one(counts, jobs, aucs):
    reg, discrimination, failures = {}, {}, []
    for key, (ix, x, y, w, binary) in jobs.items():
        weight = w * counts[ix]
        if binary:
            b = fit(x, y, weight)
        else:
            root = np.sqrt(weight)
            b, _, rank, _ = np.linalg.lstsq(x * root[:, None], y * root, rcond=None)
            if rank != x.shape[1]:
                b = None
        if b is None or not np.isfinite(b).all():
            failures.append((key, "nonconverged or singular fit"))
            continue
        effects = np.array([b[1], b[1] + b[3], b[3]])
        reg[key] = effects
    for key, (ix, starts, y) in aucs.items():
        mult = counts[ix]
        pos = np.add.reduceat(mult * y, starts)
        neg = np.add.reduceat(mult * (1 - y), starts)
        if pos.sum() == 0 or neg.sum() == 0:
            failures.append((key, "AUC missing one outcome class"))
            continue
        discrimination[key] = np.dot(pos, np.cumsum(neg) - 0.5 * neg) / (pos.sum() * neg.sum())
    return reg, discrimination, failures


def ci(point, draws, exponent=False):
    data = np.asarray(draws, float)
    assert (
        len(data) == BOOTSTRAP_REPLICATES and np.isfinite(data).all()
    ), "The interval requires the configured number of finite resampling estimates"
    lo, hi = np.quantile(data, [0.025, 0.975])
    vals = np.array([point, lo, hi])
    if exponent:
        vals = np.exp(vals)
    return dict(
        estimate=float(vals[0]),
        CI_low=float(vals[1]),
        CI_high=float(vals[2]),
        valid_bootstrap_n=len(data),
    )
