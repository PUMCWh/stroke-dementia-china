"""Estimate prevalence under alternative regression specifications.
Reads fixed classifier inputs, shared bootstrap indices and stroke correction draws.
Writes sensitivity draws, vascular covariate summaries and prevalence estimates.
"""

from common import *
from math_models import fit, rcs
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module

PM = import_module("05_point_estimates")
BA = import_module("07_bias_analysis")
summarize = BA.summarize
interval = lambda values: bounds(values)
from scipy.stats import beta

VASCULAR = "vascular"
AGE_SPLINE = "age_spline"
CRUDE = "crude"
COVS = ["hypertension", "diabetes", "heart_disease", "ever_smoked"]
SUFFIX = dict(zip(COVS, ["hibpe", "diabe", "hearte", "smokev"]))


def feature_matrix(d, s, formula):
    base = PM.prevalence_model(d, s)
    if formula == CRUDE:
        return base[:, :6].copy(order="C")
    if formula == AGE_SPLINE:
        return np.column_stack([base, rcs(d.age, AGE_KNOTS)])
    if formula == VASCULAR:
        return np.column_stack([base] + [d[v].eq(1).to_numpy(float) for v in COVS])
    raise ValueError(formula)


def marginal(d, p, w, target, covariates):
    s = d.stroke.to_numpy(float)
    x = feature_matrix(d, s, covariates)
    x1 = feature_matrix(d, np.ones(len(d)), covariates)
    x0 = feature_matrix(d, np.zeros(len(d)), covariates)
    mask = target & np.isfinite(s) & np.isfinite(p) & (w > 0)
    b = fit(x, np.where(mask, p, np.nan), w)
    out = []
    for age in AGES:
        q = (
            target
            & (np.ones(len(d), bool) if age == "all" else d.age3.eq(age).to_numpy())
            & (w > 0)
        )
        p1 = wmean(expit(x1[q] @ b), w[q]) if b is not None else np.nan
        p0 = wmean(expit(x0[q] @ b), w[q]) if b is not None else np.nan
        out.append([p1, p0, p1 / p0, p1 - p0, wmean(p[q], w[q])])
    return np.array(out), b


def describe(d, mask, stroke, weights, analysis):
    out = []
    for g in [1, 0]:
        q = mask & (stroke == g)
        den = weights[q].sum()
        for v in COVS:
            for cat in ["yes", "no", "missing"]:
                qq = q & (
                    d[v].isna().to_numpy()
                    if cat == "missing"
                    else d[v].eq(1 if cat == "yes" else 0).to_numpy()
                )
                out.append(
                    dict(
                        analysis=analysis,
                        group="stroke" if g == 1 else "no_stroke",
                        covariate=v,
                        category=cat,
                        n=int(qq.sum()),
                        group_n=int(q.sum()),
                        weighted_percent=float(weights[qq].sum() / den * 100),
                        unweighted_percent=float(qq.sum() / q.sum() * 100),
                    )
                )
    return out


def make_pr_rows(label, point, a, bias):
    rows = []
    for j, age in enumerate(AGES):
        r = dict(
            analysis=label,
            definition="cognitive_tests_and_informant",
            age_group=age,
            correction="uncorrected",
            n=int(
                (
                    SCOPE & (np.ones(len(D), bool) if age == "all" else D.age3.eq(age).to_numpy())
                ).sum()
            ),
            bootstrap_attempted=500,
        )
        for k, m in enumerate(["P1", "P0", "PR", "PD"]):
            lo, hi, n = bounds(a[:, j, k])
            r.update({m: point[j, k], m + "_low": lo, m + "_high": hi, m + "_valid": n})
        rows.append(r)
        values = (
            bias["PR"][:, j]
            if j < 3
            else np.sum(bias["share"] * bias["q1"], axis=1)
            / np.sum(bias["share"] * bias["q0star"], axis=1)
        )
        ok = bias["valid"][:, j] if j < 3 else bias["valid"].all(1)
        values = values.copy()
        values[~ok] = np.nan
        lo, hi, n = bounds(values)
        rows.append(
            dict(
                analysis=label,
                definition="cognitive_tests_and_informant",
                age_group=age,
                correction="main_prior",
                PR=float(np.nanmedian(values)),
                PR_low=lo,
                PR_high=hi,
                PR_valid=n,
                attempted_simulations=5000,
                point_kind="simulation_median",
            )
        )
    return rows


def calibrated_draw_probabilities(i):
    """Fit the unweighted classifier and apply the calibration offsets for the draw."""
    lm = IND["lasi_counts"][i]
    models = {}
    for key in DES["PRED"]["V0"]:
        ix, x, y = DES["TRAIN"][key]
        models[key] = fit(x, y, lm[ix])
        if models[key] is None:
            raise RuntimeError(
                "Classifier failed in eligible joint draw " + str(i) + " " + str(key)
            )
    lp = np.full(len(D), np.nan)
    for key, (ix, x) in DES["PRED"]["V0"].items():
        lp[ix] = x @ models[key]
    joint_draw = BOOTS[i]["branches"]["V0_main"]
    w = W * IND["charls_counts"][i]
    q = SCOPE & (w > 0) & np.isfinite(lp)
    ed = np.column_stack([D.edu_new.eq(g).to_numpy(float) for g in ["LT1", "Y1_6"]])
    ag = np.column_stack([D.age3.eq(a).to_numpy() for a in AGES[:3]])
    p = np.full(len(D), np.nan)

    p[q] = expit(lp[q] + ed[q] @ joint_draw["b"] + ag[q] @ joint_draw["a"])
    return p


def estimate_sensitivity_draw(i):
    p = calibrated_draw_probabilities(i)
    w = W * IND["charls_counts"][i]
    return i, [marginal(D, p, w, SCOPE, model)[0] for model in MODELS]


def main():
    global D, W, SCOPE, AGE_KNOTS, DES, BOOTS, IND, MODELS
    D = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
    h = pd.read_pickle(ROOT / "cache/harmonized_charls_raw.pkl").set_index("ID")
    for v, s in SUFFIX.items():
        D[v] = D.ID.map(h[f"r4{s}"])
    W = D.w.fillna(0).to_numpy(float)
    cal = pd.read_pickle(ROOT / "cache/recalibrated_point.pkl")["V0_main"]
    SCOPE = np.asarray(cal["scope"], bool)
    AGE_KNOTS = np.quantile(D.loc[SCOPE, "age"], [0.1, 0.5, 0.9])
    DES = pd.read_pickle(ROOT / "cache/classifier_design.pkl")
    BOOTS = pd.read_pickle(ROOT / "cache/joint_bootstrap.pkl")
    with np.load(ROOT / "cache/joint_indices.npz") as data:
        IND = {name: data[name] for name in ["lasi_counts", "charls_counts"]}
    MODELS = [VASCULAR, AGE_SPLINE, CRUDE]
    valid = [i for i, b in enumerate(BOOTS) if b["paired_main_valid"]]
    draws = {model: np.full((len(BOOTS), 4, 5), np.nan) for model in MODELS}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, parts in pool.map(estimate_sensitivity_draw, valid):
            for model, a in zip(MODELS, parts):
                draws[model][i] = a
    primary = pd.read_pickle(ROOT / "cache/bias_draws.pkl")[("V0_main", "main_prior")]
    correction = {}
    for model, a in draws.items():
        point, _ = marginal(D, cal["p"], W, SCOPE, model)
        idx = primary["bootstrap_index"]
        p1, p0 = a[idx, :3, 0], a[idx, :3, 1]
        z = BA.mixture(p1, p0, primary["r"], primary["PPV"], primary["Se"], primary["k"])
        z["valid"] &= primary["prior_valid"]
        pr = z["q1"] / z["q0star"]
        pr[~z["valid"]] = np.nan
        z.update(
            PR=pr,
            bootstrap_index=idx.copy(),
            PPV=primary["PPV"].copy(),
            Se=primary["Se"].copy(),
            r=primary["r"].copy(),
            share=primary["share"].copy(),
            k=primary["k"],
            p1=p1,
            p0=p0,
            prior_valid=primary["prior_valid"].copy(),
        )
        correction[(f"V0_{model}", "main_prior")] = z
        save(f"{model}_pr_2018.csv", make_pr_rows(model, point, a, z))
    pd.to_pickle(correction, ROOT / "cache/sensitivity_bias_draws.pkl")
    save(
        "vascular_covariates_description.csv",
        describe(D, SCOPE, D.stroke.to_numpy(), W, "prevalent_2018"),
    )


if __name__ == "__main__":
    main()
