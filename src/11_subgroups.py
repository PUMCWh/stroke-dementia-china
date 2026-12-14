"""Estimate prevalence ratios, differences and paired subgroup contrasts.
Reads the classifier design, recalibration results and shared bootstrap indices.
Writes subgroup_PR_PD.csv, subgroup_contrasts.csv.
"""

from common import *
from math_models import fit
import concurrent.futures
from importlib import import_module

VARIANTS = ["V0", "V1", "V2"]
BRANCH = {"V0": "V0_main", "V1": "V1", "V2": "V2"}
LAYERS = ["Male", "Female", "Urban", "Rural"]


def initialize():
    global DES, D, CP, IND, JOINT, PM
    DES = pd.read_pickle(ROOT / "cache/classifier_design.pkl")
    D = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
    CP = pd.read_pickle(ROOT / "cache/recalibrated_point.pkl")
    IND = np.load(ROOT / "cache/joint_indices.npz")
    JOINT = pd.read_pickle(ROOT / "cache/joint_bootstrap.pkl")
    PM = import_module("05_point_estimates")


def predict_draw(i):
    lm = IND["lasi_counts"][i]
    cm = IND["charls_counts"][i]
    w = D.w.fillna(0).to_numpy(float) * cm
    keys = set().union(*(set(DES["patterns"][v]) - {None} for v in VARIANTS))
    models = {}
    for key in keys:
        ix, x, y = DES["TRAIN"][key]
        models[key] = fit(x, y, lm[ix])
        if models[key] is None:
            return {
                "replicate": i,
                "success": False,
                "reason": "Classifier fit failed for the subgroup draw",
                "pattern": ";".join(key),
            }
    out = {
        "replicate": i,
        "success": True,
        "predictions": {},
    }
    for v in VARIANTS:
        lp = np.full(len(D), np.nan)
        for key, (ix, x) in DES["PRED"][v].items():
            lp[ix] = x @ models[key]
        branch = BRANCH[v]
        joint_draw = JOINT[i]["branches"][branch]
        a = joint_draw["a"]
        b = joint_draw["b"]
        ashift = np.select(
            [D.age3.eq("60-69"), D.age3.eq("70-79"), D.age3.eq("80+")], a, default=0.0
        )
        eshift = np.where(D.edu_new.eq("LT1"), b[0], np.where(D.edu_new.eq("Y1_6"), b[1], 0.0))
        p = expit(lp + ashift + eshift)
        scope = CP[branch]["scope"]
        p[~scope] = np.nan
        out["predictions"][v] = p
        rr, coef = PM.marginal(D, p, w, scope)
        pr = rr[3]["PR"]
        if coef is None or not np.isfinite(pr):
            out["success"] = False
    return out


def layer_mask(layer):
    return {
        "Male": D.female.eq(0),
        "Female": D.female.eq(1),
        "Urban": D.urban.eq(1),
        "Rural": D.urban.eq(0),
    }[layer].to_numpy(bool)


def matrix(s, layer):
    age1 = D.age3.eq("70-79").to_numpy(float)
    age2 = D.age3.eq("80+").to_numpy(float)
    parts = [
        np.ones(len(D)),
        s,
        age1,
        age2,
        s * age1,
        s * age2,
        D.edu.eq("education_one_to_five_years").to_numpy(float),
        D.edu.eq("education_six_or_more_years").to_numpy(float),
    ]
    if layer in ["Urban", "Rural"]:
        parts.append(D.female.to_numpy(float))
    return np.column_stack(parts)


def estimate(v, layer, p, cm):
    q = CP[BRANCH[v]]["scope"] & layer_mask(layer)
    w = D.w.fillna(0).to_numpy(float) * cm
    s = D.stroke.to_numpy(float)
    x = matrix(s, layer)
    x1 = matrix(np.ones(len(D)), layer)
    x0 = matrix(np.zeros(len(D)), layer)
    fitmask = q & np.isfinite(p) & np.isfinite(s)
    b = fit(x, np.where(fitmask, p, np.nan), w)
    if b is None:
        return np.full(4, np.nan)
    target = q & (w > 0)
    p1 = np.average(expit(x1[target] @ b), weights=w[target])
    p0 = np.average(expit(x0[target] @ b), weights=w[target])
    return np.array([p1, p0, p1 / p0, p1 - p0])


def layers_one(draw):
    i, probabilities = draw
    cm = IND["charls_counts"][i]
    out = np.array(
        [[estimate(v, layer, probabilities[v], cm) for layer in LAYERS] for v in VARIANTS]
    )
    return out


def interval(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (*np.quantile(x, [0.025, 0.975]), len(x)) if len(x) else (np.nan, np.nan, 0)


def main():
    initialize()
    valid = np.flatnonzero([r.get("paired_main_valid", False) for r in JOINT])
    predictions = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for r in ex.map(predict_draw, valid):
            if not r["success"]:
                raise RuntimeError(f"Could not refit replicate {r['replicate']}")
            predictions.append((r["replicate"], r["predictions"]))
    counts = []
    for v in VARIANTS:
        q = CP[BRANCH[v]]["scope"]
        for layer in LAYERS + ["Residence_missing"]:
            z = q & (
                D.urban.isna().to_numpy() if layer == "Residence_missing" else layer_mask(layer)
            )
            counts.append(
                {
                    "variant": v,
                    "layer": layer,
                    "n": int(z.sum()),
                    "stroke_n": int((z & D.stroke.eq(1).to_numpy()).sum()),
                    "nonstroke_n": int((z & D.stroke.eq(0).to_numpy()).sum()),
                }
            )
    point = np.array(
        [
            [estimate(v, layer, CP[BRANCH[v]]["p"], np.ones(len(D))) for layer in LAYERS]
            for v in VARIANTS
        ]
    )
    arr = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for r in ex.map(layers_one, predictions):
            arr.append(r)
            failed = np.sum(~np.isfinite(np.array(arr)).all(axis=3), axis=0)
            if np.max(failed) > 24:
                ex.shutdown(wait=True, cancel_futures=True)
                raise RuntimeError("Too many failed subgroup fits")
    arr = np.array(arr)
    out = []
    for vi, v in enumerate(VARIANTS):
        for li, layer in enumerate(LAYERS):
            r = next(r.copy() for r in counts if r["variant"] == v and r["layer"] == layer)
            for mi, m in enumerate(["P1", "P0", "PR", "PD"]):
                low, high, n = interval(arr[:, vi, li, mi])
                r.update(
                    {m: point[vi, li, mi], m + "_low": low, m + "_high": high, m + "_valid": n}
                )
            r["valid_replicates"] = int(np.isfinite(arr[:, vi, li]).all(axis=1).sum())
            out.append(r)
    save("subgroup_PR_PD.csv", out)
    contrasts = []
    for vi, v in enumerate(VARIANTS):
        for label, a, b in [("Female/Male", 1, 0), ("Rural/Urban", 3, 2)]:
            for metric, values, value in [
                (
                    "PR_ratio",
                    arr[:, vi, a, 2] / arr[:, vi, b, 2],
                    point[vi, a, 2] / point[vi, b, 2],
                ),
                (
                    "PD_difference",
                    arr[:, vi, a, 3] - arr[:, vi, b, 3],
                    point[vi, a, 3] - point[vi, b, 3],
                ),
            ]:
                lo, hi, n = interval(values)
                contrasts.append(
                    {
                        "variant": v,
                        "contrast": label,
                        "metric": metric,
                        "estimate": value,
                        "low": lo,
                        "high": hi,
                        "valid_replicates": n,
                    }
                )
    for li, layer in enumerate(LAYERS):
        lo, hi, n = interval(arr[:, 0, li, 2] - arr[:, 2, li, 2])
        contrasts.append(
            {
                "variant": "V0-V2",
                "contrast": layer,
                "metric": "PR_difference",
                "estimate": point[0, li, 2] - point[2, li, 2],
                "low": lo,
                "high": hi,
                "valid_replicates": n,
            }
        )
    save("subgroup_contrasts.csv", contrasts)


if __name__ == "__main__":
    main()
