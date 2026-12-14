"""Compare dementia prevalence by incident stroke and assess classifier calibration by stroke.
Reads pre-stroke cognition, the longitudinal design and LASI and CHARLS predictions.
Writes incident_stroke_prevalence.csv and lasi_calibration_by_stroke.csv.
Stores paired self-reported stroke calibration draws for relative calibration.
"""

from common import *
import concurrent.futures
from math_models import (
    bootstrap_counts,
    fit,
    lasi_classifier_inputs,
    lasi_probabilities,
    lasi_stroke_groups,
    rcs,
)

D = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
L = pd.read_pickle(ROOT / "cache/lasi_features.pkl")
DES = pd.read_pickle(ROOT / "cache/classifier_design.pkl")
LP = pd.read_pickle(ROOT / "cache/linear_predictors.pkl")
CAL = pd.read_pickle(ROOT / "cache/recalibrated_point.pkl")
BD = pd.read_pickle(ROOT / "cache/bridge_design.pkl")
Z = BD["frame"]
K = BD["knots"]
JOBS = []


def spline(x, k):
    return rcs(x, k) if len(np.unique(k)) == 3 else np.asarray(x, float)[:, None]


def rank_basis(X):
    selected = []
    rank = 0
    for j in range(X.shape[1]):
        r = np.linalg.matrix_rank(X[:, selected + [j]], tol=1e-9)
        if r > rank:
            selected.append(j)
            rank = r
    return selected


def apply_shifts(v, branch):
    a = CAL[branch]["a"]
    b = CAL[branch]["b"]
    ai = np.select([D.age3.eq(x) for x in AGES[:3]], [0, 1, 2], default=0)
    eb = np.where(D.edu_new.eq("LT1"), b[0], np.where(D.edu_new.eq("Y1_6"), b[1], 0))
    return expit(LP[v] + a[ai] + eb)


for v, b in [("V0", "V0_main"), ("V2", "V2")]:
    Z[v + "_cal"] = Z.ID.map(pd.Series(apply_shifts(v, b), index=D.ID))


def bridge_matrix(dd, model):
    g = dd.group.eq("I").to_numpy(float)
    parts = [
        np.ones((len(dd), 1)),
        g[:, None],
        spline(dd.age, K["age"]),
        dd.female.to_numpy(float)[:, None],
        dd.edu.eq("education_one_to_five_years").to_numpy(float)[:, None],
        dd.edu.eq("education_six_or_more_years").to_numpy(float)[:, None],
    ]
    if model != "demographics":
        v = "pre_cog" if model == "adjusted_pre_stroke_two_tests" else "pre_full_main"
        wv = "pre_wave" if model == "adjusted_pre_stroke_two_tests" else "pre_full_main_wave"
        parts += [
            spline(dd[v], K[v]),
            dd.baseline_age.to_numpy(float)[:, None],
            dd[wv].eq(2).to_numpy(float)[:, None],
            dd[wv].eq(3).to_numpy(float)[:, None],
            dd.baseline_elapsed.to_numpy(float)[:, None],
        ]
    X = np.column_stack(parts)
    keep = rank_basis(X)
    X = X[:, keep]
    c = keep.index(1)
    x1 = X.copy()
    x0 = X.copy()
    x1[:, c] = 1
    x0[:, c] = 0
    return X, x1, x0


for model in ["demographics", "adjusted_pre_stroke_two_tests", "adjusted_pre_stroke_four_tests"]:
    mask = (
        BD["four_test_sample_mask"]
        if model == "adjusted_pre_stroke_four_tests"
        else BD["demographics_sample_mask"]
    )
    for setting, m in [("main", mask), ("exclude_denial", mask & ~Z.any_denial.fillna(False))]:
        dd = Z.loc[m]
        X, x1, x0 = bridge_matrix(dd, model)
        for v in ["V0", "V2"]:
            for weighting in ["INDV_weight_ad2", "unweighted"]:
                JOBS.append(
                    {
                        "model": model,
                        "setting": setting,
                        "variant": v,
                        "weighting": weighting,
                        "X": X,
                        "X1": x1,
                        "X0": x0,
                        "y": dd[v + "_cal"].to_numpy(float),
                        "w": (
                            dd.w.to_numpy(float)
                            if weighting == "INDV_weight_ad2"
                            else np.ones(len(dd))
                        ),
                        "ix": dd.D_position.to_numpy(int),
                        "stroke": dd.group.eq("I").to_numpy(),
                        "n": len(dd),
                    }
                )


def bestimate(job, counts):
    w = job["w"] * counts[job["ix"]]
    b = fit(job["X"], job["y"], w)
    if b is None or w.sum() <= 0:
        return np.full(4, np.nan)
    p1 = wmean(expit(job["X1"] @ b), w)
    p0 = wmean(expit(job["X0"] @ b), w)
    return [p1, p0, p1 / p0, p1 - p0]


def bridge_one(seed):
    cm = bootstrap_counts(D.cluster, np.random.default_rng(seed))
    result = np.array([bestimate(j, cm) for j in JOBS])
    return result


LKEY, LTRAIN, LPRED = lasi_classifier_inputs(L)
LY = L.y.to_numpy(float)
LJOBS = lasi_stroke_groups(L, LKEY)


def lcalc(mult):
    pred = lasi_probabilities(LTRAIN, LPRED, mult)
    out = []
    for j in LJOBS:
        q = j["scope"]
        y = pred[j["variant"]]
        valid = np.isfinite(y[q & (mult > 0)]).all()
        o = float(np.sum(mult[q] * LY[q]))
        ex = float(np.nansum(mult[q] * y[q]))
        out.append([o, ex, o / ex if valid and ex > 0 and j["cases"] >= 5 else np.nan])
    return np.array(out)


def lasi_one(seed):
    result = lcalc(bootstrap_counts(L.cluster, np.random.default_rng(seed)))
    return result


def main():
    point = np.array([bestimate(j, np.ones(len(D))) for j in JOBS])
    seeds = np.random.SeedSequence(SEEDS["incident"]).generate_state(BOOTSTRAP_REPLICATES)
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as ex:
        arr = np.array(list(ex.map(bridge_one, seeds)))
    rows = []
    for i, j in enumerate(JOBS):
        r = {k: j[k] for k in ["model", "setting", "variant", "weighting", "n"]}
        r.update(
            stroke_n=int(j["stroke"].sum()),
            nonstroke_n=int((~j["stroke"]).sum()),
            bootstrap_attempted=BOOTSTRAP_REPLICATES,
            classifier_uncertainty="fixed point classifier and primary/V2 calibration parameters",
        )
        for k, n in enumerate(["P1", "P0", "PR", "PD"]):
            lo, hi, nv = bounds(arr[:, i, k])
            r.update({n: point[i, k], n + "_low": lo, n + "_high": hi, n + "_valid": nv})
        rows.append(r)
    save("incident_stroke_prevalence.csv", rows)
    lpoint = lcalc(np.ones(len(L)))
    seeds = np.random.SeedSequence(SEEDS["LASIcalibration"]).generate_state(BOOTSTRAP_REPLICATES)
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as ex:
        la = np.array(list(ex.map(lasi_one, seeds)))
    rows = []
    stroke_calibration = {}
    for i, j in enumerate(LJOBS):
        r = {k: v for k, v in j.items() if k != "scope"}
        lo, hi, nv = bounds(la[:, i, 2])
        r.update(
            observed_CDR_cases=lpoint[i, 0],
            predicted_cases=lpoint[i, 1],
            OE=lpoint[i, 2],
            OE_low=lo,
            OE_high=hi,
            valid_replicates=nv,
            case_gate=j["cases"] >= 5,
        )
        if j["variant"] != "V1":
            rows.append(r)
        if j["definition"] == "stroke_self" and j["variant"] in ("V0", "V1"):
            stroke_calibration[j["variant"], j["stroke"]] = {**r, "OE_draws": la[:, i, 2]}
    save("lasi_calibration_by_stroke.csv", rows)
    pd.to_pickle(stroke_calibration, ROOT / "cache/lasi_stroke_calibration_draws.pkl")


if __name__ == "__main__":
    main()
