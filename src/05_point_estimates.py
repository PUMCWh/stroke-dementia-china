"""Estimate standardized dementia prevalence ratios and differences.
Reads CHARLS features, eligibility masks and recalibrated probabilities.
Writes point estimates and branch definitions for the joint resampling analysis.
"""

from common import *

from math_models import fit, rcs


def prevalence_model(d, s, education=False):
    n = len(d)
    a = d.age3.eq("70-79").to_numpy(float)
    b = d.age3.eq("80+").to_numpy(float)
    if not education:
        return np.column_stack(
            [
                np.ones(n),
                s,
                a,
                b,
                s * a,
                s * b,
                d.female,
                d.edu.eq("education_one_to_five_years"),
                d.edu.eq("education_six_or_more_years"),
            ]
        ).astype(float)
    ed = np.column_stack([d.edu_new.eq(v).to_numpy(float) for v in EDS[:2]])
    return np.column_stack(
        [np.ones(n), s, a, b, ed, s * a, s * b, s[:, None] * ed, d.female]
    ).astype(float)


def marginal(d, p, w, target):
    S = d.stroke.to_numpy(float)
    x = prevalence_model(d, S)
    x1 = prevalence_model(d, np.ones(len(d)))
    x0 = prevalence_model(d, np.zeros(len(d)))
    fitmask = target & np.isfinite(S) & np.isfinite(p) & (w > 0)
    b = fit(x, np.where(fitmask, p, np.nan), w)
    rows = []
    for age in AGES:
        q = (
            target
            & (np.ones(len(d), bool) if age == "all" else d.age3.eq(age).to_numpy())
            & (w > 0)
        )
        p1 = wmean(expit(x1[q] @ b), w[q]) if b is not None else np.nan
        p0 = wmean(expit(x0[q] @ b), w[q]) if b is not None else np.nan
        rows.append(
            {
                "age_group": age,
                "standard_population_n": int(q.sum()),
                "fit_n": int((fitmask & q).sum()),
                "stroke_n": int((fitmask & q & (S == 1)).sum()),
                "nonstroke_n": int((fitmask & q & (S == 0)).sum()),
                "P1": p1,
                "P0": p0,
                "PR": p1 / p0,
                "PD": p1 - p0,
                "weighted_mean_probability": wmean(p[q], w[q]),
                "fit_success": b is not None,
            }
        )
    return rows, b


def estimates_array(rows):
    return np.array(
        [[r[k] for k in ["P1", "P0", "PR", "PD", "weighted_mean_probability"]] for r in rows]
    )


def stroke_and_age_weights(d, w, target):
    s = d.stroke.to_numpy(float)
    out = []
    for age in AGES:
        q = (
            target
            & (np.ones(len(d), bool) if age == "all" else d.age3.eq(age).to_numpy())
            & (w > 0)
        )
        known = q & np.isfinite(s)
        out.append(
            [
                wmean(s[known], w[known]),
                w[q].sum() / w[target & (w > 0)].sum() if w[target & (w > 0)].sum() else np.nan,
            ]
        )
    return np.array(out)


def main():
    d = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
    pack = pd.read_pickle(ROOT / "cache/recalibrated_point.pkl")
    M = pd.read_pickle(ROOT / "cache/population_masks.pkl")
    W = d.w.fillna(0).to_numpy(float)
    S = d.stroke.to_numpy(float)
    main = pack["V0_main"]
    branches = {
        b: {"p": r["p"], "target": r["scope"], "weights": W, "calibration_source": b}
        for b, r in pack.items()
        if r["success"]
    }
    branches["V0_exclude_denial"] = {
        "p": main["p"],
        "target": M["primary"] & ~d.stroke_denial.to_numpy(),
        "weights": W,
        "calibration_source": "V0_main parameters",
    }
    branches["V0_exclude_ge6"] = {
        "p": main["p"],
        "target": M["primary"] & ~d.edu.eq("education_six_or_more_years").to_numpy(),
        "weights": W,
        "calibration_source": "V0_main parameters",
    }
    q = M["selection"]
    knots = d.loc[q, "age"].quantile([0.1, 0.5, 0.9]).to_numpy()
    x = np.column_stack(
        [
            np.ones(len(d)),
            S,
            rcs(d.age, knots),
            d.female,
            d.edu.eq("education_one_to_five_years"),
            d.edu.eq("education_six_or_more_years"),
            d.urban,
            d.ADL_cat.eq("1_2"),
            d.ADL_cat.eq("3plus"),
            d.ADL_cat.eq("missing"),
        ]
    ).astype(float)
    b = fit(x, np.where(q, M["primary"].astype(float), np.nan), W)
    assert b is not None, "IPW selection model failed"
    pi = expit(x @ b)
    target = M["primary"] & q
    ipw = np.where(target, W / pi, 0)
    branches["V0_IPW"] = {
        "p": main["p"],
        "target": target,
        "weights": ipw,
        "calibration_source": "V0_main parameters",
    }
    rows = []
    for branch, info in branches.items():
        estimates, _ = marginal(d, info["p"], info["weights"], info["target"])
        rows += [
            {"branch": branch, "calibration_source": info["calibration_source"], **r}
            for r in estimates
        ]
    save("point_estimates_PR_PD.csv", rows, folder="cache")
    pd.to_pickle({"branches": branches}, ROOT / "cache/point_branches.pkl")


if __name__ == "__main__":
    main()
