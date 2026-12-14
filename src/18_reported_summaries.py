"""Build cohort characteristics and comparisons with published prevalence estimates.
Reads CHARLS measurements, selection counts, incident estimates and external benchmarks.
Writes participant characteristics, flow and benchmark comparison tables.
"""

from common import *


def participant_characteristics():
    d = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"].copy()
    raw = pd.read_pickle(ROOT / "cache/charls_raw.pkl").set_index("ID").reindex(d.ID)
    q = pd.read_pickle(ROOT / "cache/population_masks.pkl")["primary"]
    adls = [f"db{i:03d}" for i in range(10, 16)]
    physical = ["db001"] + [f"db{i:03d}" for i in range(4, 10)]
    skip = ~raw[adls].isin([1, 2, 3, 4]).any(axis=1) & raw[physical].eq(1).all(axis=1)
    d.loc[skip.to_numpy(), "ADL_cat"] = "0"
    w = d.w.to_numpy(float)
    rows = []
    for group in [1, 0]:
        scope = q & d.stroke.eq(group).to_numpy()
        for v in ["age", *F]:
            x = d[v].to_numpy(float)
            use = scope & np.isfinite(x) & np.isfinite(w) & (w > 0)
            mean = np.average(x[use], weights=w[use])
            sd = np.sqrt(np.average((x[use] - mean) ** 2, weights=w[use]))
            rows.append(
                dict(
                    stroke=group,
                    measure=v,
                    category="continuous",
                    unweighted_n=int(use.sum()),
                    weighted_mean=mean,
                    weighted_SD=sd,
                )
            )
        for measure, column in [
            ("age", "age3"),
            ("sex", "female"),
            ("Jia education", "edu_new"),
            ("urban", "urban"),
            ("ADL limitation count", "ADL_cat"),
        ]:
            levels = d[column].fillna("missing").astype(str)
            categories = (
                ("0", "1_2", "3plus", "missing")
                if column == "ADL_cat"
                else sorted(levels[scope].unique())
            )
            for cat in categories:
                sel = scope & levels.eq(cat).to_numpy()
                fraction = w[sel].sum() / w[scope].sum()
                rows.append(
                    dict(
                        stroke=group,
                        measure=measure,
                        category=cat,
                        unweighted_n=int(sel.sum()),
                        weighted_pct=100 * fraction,
                    )
                )
    save("participant_characteristics.csv", rows)


def participant_flow():
    d = pd.read_csv(ROOT / "cache/flow_counts.csv").set_index("stage")
    keys = [
        "2018 demographic respondents",
        "age60 observed birth month",
        "HCAP frame",
        "known stroke in frame",
        "positive weight known stroke",
        "classifier finalized primary",
    ]
    n = d.loc[keys, "n"].to_numpy(int)
    primary = d.loc[keys[-1]]
    rows = [
        dict(step=key, participants=x, excluded=n[i] - n[i + 1] if i + 1 < len(n) else 0)
        for i, (key, x) in enumerate(zip(keys, n))
    ]
    rows[-1].update(stroke_n=int(primary.stroke_n), nonstroke_n=int(primary.nonstroke_n))
    save("participant_flow.csv", rows)


def reference_studies():
    external = pd.read_csv(
        INPUTS / "external_benchmarks.csv", encoding="utf-8-sig", float_precision="round_trip"
    )
    absolute = external[external.id.isin(["G01", "G02", "G03", "G04", "G05"])]
    cols = [
        "id",
        "value",
        "ci_low",
        "ci_high",
        "pi_low",
        "pi_high",
        "unit",
        "n_studies",
        "used_in",
        "note",
        "source",
        "location",
    ]
    save("benchmark_external_prevalence.csv", absolute[cols])
    bridge = pd.read_csv(
        ROOT / "tables/incident_stroke_prevalence.csv", float_precision="round_trip"
    )
    comparisons = []
    for model, variant in [
        ("demographics", "V0"),
        ("adjusted_pre_stroke_two_tests", "V0"),
        ("demographics", "V2"),
        ("adjusted_pre_stroke_two_tests", "V2"),
    ]:
        r = bridge[
            bridge.setting.eq("main")
            & bridge.weighting.eq("INDV_weight_ad2")
            & bridge.model.eq(model)
            & bridge.variant.eq(variant)
        ].iloc[0]
        comparisons.append(
            dict(
                id=f"{variant}_{model}",
                model=model,
                variant=variant,
                effect_measure="PR",
                estimate=r.PR,
                ci_low=r.PR_low,
                ci_high=r.PR_high,
                n=r.n,
                stroke_n=r.stroke_n,
            )
        )
    for r in external[external.id.isin(["K01", "K02"])].itertuples():
        comparisons.append(
            dict(
                id=r.id,
                effect_measure="RR",
                estimate=r.value,
                ci_low=r.ci_low,
                ci_high=r.ci_high,
                pi_low=r.pi_low,
                pi_high=r.pi_high,
                n_studies=r.n_studies,
            )
        )
    save("benchmark_relative_comparison.csv", comparisons)


if __name__ == "__main__":
    participant_characteristics()
    participant_flow()
    reference_studies()
