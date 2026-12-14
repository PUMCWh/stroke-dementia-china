"""Link the CHARLS waves and construct the longitudinal stroke and cognition cohort.
Reads the raw and harmonized CHARLS records and linked source caches.
Writes the cognition panel, longitudinal baseline and standardization inputs.
"""

from long_common import *
import re

BASE = CHARLS


def load_selected(path, pattern):
    with pd.read_stata(path, iterator=True, convert_categoricals=False) as rr:
        cols = list(rr.variable_labels())
    return pd.read_stata(
        path,
        columns=[
            c
            for c in cols
            if c.lower() in ["id", "householdid", "communityid"] or re.search(pattern, c, re.I)
        ],
        convert_categoricals=False,
    )


def main():
    h = pd.read_pickle(RESULTS_ROOT / "cache/harmonized_charls_raw.pkl")
    h = h.set_index("ID", drop=False)
    assert h.index.is_unique, "The harmonized cohort must contain unique participant IDs"
    raws = {}
    for w, year in enumerate([2011, 2013, 2015, 2018], 1):
        path = (
            BASE
            / f"{year}charls"
            / (
                "health_status_and_functioning.dta"
                if w == 1
                else "Health_Status_and_Functioning.dta"
            )
        )
        r = load_selected(path, r"^da009.*8|^da010_w2_2_8_")
        idc = next(c for c in r if c.lower() == "id")
        r = r.set_index(idc)
        ids = h.ID_w1 if w == 1 else h.ID
        r = r.reindex(ids).set_axis(h.index)
        raws[w] = r
    birth_observed = h.rabmonth.between(1, 12)
    parts = []
    for w in [1, 2, 3, 4]:
        x = pd.DataFrame(
            {
                "ID": h.ID,
                "wave": w,
                "age": h[f"r{w}agey"].where(birth_observed),
                "year": h[f"r{w}iwy"],
                "month": h[f"r{w}iwm"],
                "status": h[f"r{w}iwstat"],
                "stroke": h[f"r{w}stroke"].where(h[f"r{w}stroke"].isin([0, 1])),
                "stroke_flag": h[f"r{w}strokf"],
                "female": h.ragender.map({1: 0, 2: 1}),
                "edu": h.raeduc_c.map(
                    {
                        1: "education_no_years",
                        2: "education_one_to_five_years",
                        3: "education_one_to_five_years",
                        **{i: "education_six_or_more_years" for i in range(4, 11)},
                    }
                ),
                "rural": h[f"h{w}rural"],
                "htn": h[f"r{w}hibpe"],
                "dm": h[f"r{w}diabe"],
                "heart": h[f"r{w}hearte"],
                "bmi": h.get(f"r{w}mbmi", pd.Series(np.nan, index=h.index)),
                "smoke": h[f"r{w}smoken"],
                "baseline_weight": h.r1wtrespb,
                "cluster": h.communityID.astype(str),
            }
        )
        for v in ["ser7", "draw", "imrc", "dlrc", "orient"]:
            x[v] = h[f"r{w}{v}"]
        raw = raws[w]
        yy = raw.get("da009_1_8_", pd.Series(np.nan, index=h.index))
        selector = raw.get("da009_8_", pd.Series(np.nan, index=h.index))
        x["diagnosis_year"] = yy.where(selector.eq(1) & yy.between(1900, 2020))
        x["raw_denial"] = raw.get("da010_w2_2_8_", pd.Series(np.nan, index=h.index)).eq(
            99
        ) | selector.eq(99)
        x["known_alive"] = x.status.isin([1, 4])
        x["respondent"] = x.status.eq(1)
        parts.append(x.reset_index(drop=True))
    panel = pd.concat(parts, ignore_index=True)
    reference = panel.wave.eq(1) & panel.age.ge(45) & panel.respondent
    norms = []
    for v in ["ser7", "draw"]:
        q = panel.loc[reference, v]
        mu = q.mean()
        sd = q.std()
        norms.append({"component": v, "reference_n": q.notna().sum(), "mean": mu, "sd": sd})
        panel["zbase_" + v] = (panel[v] - mu) / sd
    z = (
        panel[["zbase_ser7", "zbase_draw"]]
        .mean(axis=1)
        .where(panel[["ser7", "draw"]].notna().all(axis=1))
    )
    mu = z[reference].mean()
    sd = z[reference].std()
    panel["cog"] = (z - mu) / sd
    norms.append(
        {
            "component": "mean2_then_standardize",
            "reference_n": z[reference].notna().sum(),
            "mean": mu,
            "sd": sd,
        }
    )
    wide = panel.pivot(index="ID", columns="wave", values="stroke").reindex(h.ID)
    flags = panel.pivot(index="ID", columns="wave", values="stroke_flag").reindex(h.ID)
    diag = panel.pivot(index="ID", columns="wave", values="diagnosis_year").reindex(h.ID)
    years = panel.pivot(index="ID", columns="wave", values="year").reindex(h.ID)
    denials = panel.pivot(index="ID", columns="wave", values="raw_denial").reindex(h.ID)
    history = []
    for ident in h.ID:
        st = wide.loc[ident]
        positive = [w for w in [1, 2, 3, 4] if st[w] == 1]
        first = positive[0] if positive else 0
        g = 0
        reason = "never_reported" if first == 0 else "baseline_prevalent"
        late = False
        disputed = False
        if first >= 2:
            if st[first - 1] != 0:
                reason = "positive_without_adjacent_previous_no"
            elif flags.loc[ident, first] != 0:
                reason = "disputed_first_positive"
                disputed = True
            elif (
                pd.notna(diag.loc[ident, first])
                and pd.notna(years.loc[ident, first - 1])
                and diag.loc[ident, first] < years.loc[ident, first - 1]
            ):
                reason = "late_report_prior_diagnosis"
                late = True
            else:
                g = first
                reason = "incident_valid"
        history.append(
            {
                "ID": ident,
                "g": g,
                "first_positive": first,
                "history_reason": reason,
                "late_report": late,
                "disputed_first": disputed,
                "any_raw_denial": bool(denials.loc[ident].any()),
                "never": first == 0,
            }
        )
    hist = pd.DataFrame(history).set_index("ID")
    panel = panel.merge(hist, on="ID", validate="many_to_one")
    base = panel[panel.wave.eq(1)].copy().set_index("ID")
    base["baseline_eligible"] = (
        base.age.ge(45) & base.stroke.eq(0) & base.cog.notna() & base.respondent
    )
    base["analysis_history"] = base.never | base.g.gt(0)
    base["bmi_group"] = pd.cut(
        base.bmi,
        [0, 18.5, 25, 30, np.inf],
        right=False,
        labels=["underweight", "normal", "overweight", "obese"],
    )
    base["base_cog_q5"] = (
        np.searchsorted(
            base.loc[base.baseline_eligible, "cog"].quantile([0.2, 0.4, 0.6, 0.8]).to_numpy(),
            base.cog,
            side="right",
        )
        + 1
    )
    cov = ["age", "female", "edu", "rural", "htn", "dm", "heart", "bmi_group", "smoke"]
    base["baseline_cov_complete"] = base[cov].notna().all(axis=1)
    base["longitudinal_eligible"] = (
        base.baseline_eligible & base.analysis_history & base.baseline_cov_complete
    )

    for v in cov + [
        "cog",
        "base_cog_q5",
        "longitudinal_eligible",
        "baseline_eligible",
        "baseline_cov_complete",
    ]:
        panel[
            (
                "base_" + v
                if v not in ["longitudinal_eligible", "baseline_eligible", "baseline_cov_complete"]
                else v
            )
        ] = panel.ID.map(base[v])
    panel["time_years"] = (
        panel.year + ((panel.month - 1) / 12) - panel.ID.map(base.year + (base.month - 1) / 12)
    )
    onset = (
        panel.loc[panel.g.gt(0) & panel.wave.eq(panel.g), ["ID", "time_years"]]
        .set_index("ID")
        .time_years
    )
    panel["onset_time"] = panel.ID.map(onset)
    panel["event_time"] = panel.wave - panel.g
    panel.loc[panel.g.eq(0), "event_time"] = np.nan
    panel["post"] = panel.g.gt(0) & panel.wave.ge(panel.g)
    panel["after_years"] = (
        (panel.time_years - panel.onset_time).clip(lower=0).where(panel.g.gt(0), 0)
    )
    panel["group_stroke"] = panel.g.gt(0)
    base.to_pickle(LONGITUDINAL_CACHE / "longitudinal_baseline.pkl")
    panel.to_pickle(LONGITUDINAL_CACHE / "cognition_panel.pkl")
    pd.DataFrame(norms).to_csv(
        LONGITUDINAL_CACHE / "cognitive_standardization.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
