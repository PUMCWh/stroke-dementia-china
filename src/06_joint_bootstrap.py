"""Resample LASI households and CHARLS communities and repeat the prevalence analysis.
Reads the classifier design, scored data, cohort masks and external targets.
Writes resampling indices, draw-level results, V1 predictors and interval summaries.
"""

from common import *
import concurrent.futures, time
from importlib import import_module
import math_models as math

D = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
L = pd.read_pickle(ROOT / "cache/lasi_features.pkl")
DES = pd.read_pickle(ROOT / "cache/classifier_design.pkl")
CP = pd.read_pickle(ROOT / "cache/recalibrated_point.pkl")
BP = pd.read_pickle(ROOT / "cache/point_branches.pkl")
MASK = pd.read_pickle(ROOT / "cache/population_masks.pkl")
CAL = import_module("04_recalibration")
PM = import_module("05_point_estimates")
fit = math.fit
design = math.design
rcs = math.rcs
W = D.w.fillna(0).to_numpy(float)
S = D.stroke.to_numpy(float)
LW = L.w.to_numpy(float)
TRAIN = DES["TRAIN"]
KEYS = DES["patterns"]
PRED = DES["PRED"]
BRANCH = list(BP["branches"])
N = len(D)
e = external()
R = e.loc[["J21", "J22", "J23"], ["value", "ci_low", "ci_high"]].to_numpy(float) / 100
O = e.loc[["J31", "J32"], ["value", "ci_low", "ci_high"]].to_numpy(float)
AGESE = (logit(R[:, 2]) - logit(R[:, 1])) / (2 * norm.ppf(0.975))
ORSE = (np.log(O[:, 2]) - np.log(O[:, 1])) / (2 * norm.ppf(0.975))
CRUDE = e.loc[["J44", "J45"], "value"].to_numpy(float)
MAJOR = set(KEYS["V0"]) | set(KEYS["V2"])
MAJOR.discard(None)
UKEYS = set().union(*(set(KEYS[v]) - {None} for v in ["V0", "V1", "V2", "not_assessed_missing"]))
V0KEYS = set(KEYS["V0"]) - {None}


def indices():
    path = ROOT / "cache/joint_indices.npz"
    seeds = np.random.SeedSequence(SEEDS["joint"]).generate_state(BOOTSTRAP_REPLICATES)
    lms = []
    cms = []
    targets = []
    ors = []
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        lms.append(math.bootstrap_counts(L.cluster, rng))
        cms.append(math.bootstrap_counts(D.cluster, rng))
        rng = np.random.default_rng(np.random.SeedSequence([SEEDS["targets"], i]))
        targets.append(expit(rng.normal(logit(R[:, 0]), AGESE)))
        ors.append(np.exp(rng.normal(np.log(O[:, 0]), ORSE)))
    values = {
        "lasi_counts": np.array(lms, dtype="int16"),
        "charls_counts": np.array(cms, dtype="int16"),
        "age_targets": np.array(targets),
        "OR_targets": np.array(ors),
        "replicate_seeds": seeds,
        "lasi_ID": L.ID.to_numpy(str),
        "charls_ID": D.ID.to_numpy(str),
    }
    np.savez_compressed(path, **values)
    return values


def train(lm):
    models = {}
    weighted = {}
    trim = {}
    ridge = {}
    for key in UKEYS:
        ix, x, y = TRAIN[key]
        models[key] = fit(x, y, lm[ix])
    for key in V0KEYS:
        ix, x, y = TRAIN[key]
        w = LW[ix]
        mult = lm[ix]
        weighted[key] = fit(x, y, w * mult)
        rep = np.repeat(w, mult.astype(int))
        cap = np.quantile(rep, 0.95) if len(rep) else np.nan
        trim[key] = fit(x, y, np.minimum(w, cap) * mult) if np.isfinite(cap) else None
        lam = DES["ridge_lambdas"][key]
        ridge[key] = fit(x, y, mult, lam) if np.isfinite(lam) else None
    return {"U": models, "V0_weighted": weighted, "V0_trim": trim, "V0_ridge": ridge}


def predict(models, variant):
    lp = np.full(N, np.nan)
    for key, (ix, x) in PRED[variant].items():
        b = models.get(key)
        if b is not None:
            lp[ix] = x @ b
    return lp


def one(job):
    i, lm, cm, at, ot = job
    out = {"replicate": i, "age_targets": at, "OR_targets": ot, "branches": {}}
    try:
        models = train(lm)
        bad = [k for k in MAJOR if models["U"].get(k) is None]
        if bad:
            for branch in BRANCH:
                out["branches"][branch] = {"valid": False}
        else:
            lp = {v: predict(models["U"], v) for v in ["V0", "V1", "V2", "not_assessed_missing"]}
            for v in ["V0_weighted", "V0_trim", "V0_ridge"]:
                lp[v] = predict(models[v], "V0")
            results = {}
            w = W * cm
            for branch, rp in CP.items():
                scope = rp["scope"]
                variant = rp["variant"]
                scheme = rp["scheme"]
                md = models[variant] if variant in models else models["U"]
                pv = "V0" if variant.startswith("V0_") else variant
                failed = [k for k in set(KEYS[pv]) - {None} if md.get(k) is None]
                if failed:
                    results[branch] = {"valid": False}
                    continue
                if variant == "V1":
                    out["v1_linear_predictor"] = lp[variant]
                if scheme == "none":
                    rr = {
                        "success": True,
                        "p": expit(lp[variant]),
                        "a": np.zeros(3),
                        "b": np.zeros(2),
                    }
                else:
                    rr = CAL.recalibrate(
                        lp[variant],
                        w,
                        D.age3.to_numpy(),
                        D.edu_new.to_numpy(),
                        D.female.to_numpy(float),
                        D.urban.to_numpy(float),
                        D.age.to_numpy(float),
                        scope,
                        at,
                        ot,
                        CRUDE,
                        scheme,
                    )
                if not rr["success"]:
                    results[branch] = {"valid": False}
                    continue
                rows, coef = PM.marginal(D, rr["p"], w, scope)
                valid = coef is not None and np.isfinite(PM.estimates_array(rows)).all()
                results[branch] = {
                    "valid": bool(valid),
                    "PR": PM.estimates_array(rows),
                    "r_share": PM.stroke_and_age_weights(D, w, scope),
                    "a": rr["a"],
                    "b": rr["b"],
                }
                if branch == "V0_main":
                    for sub in ["V0_exclude_denial", "V0_exclude_ge6"]:
                        target = BP["branches"][sub]["target"]
                        sr, bc = PM.marginal(D, rr["p"], w, target)
                        results[sub] = {
                            "valid": bc is not None,
                            "PR": PM.estimates_array(sr),
                            "r_share": PM.stroke_and_age_weights(D, w, target),
                        }
                    q = MASK["selection"]
                    knots = D.loc[q, "age"].quantile([0.1, 0.5, 0.9]).to_numpy()
                    x = np.column_stack(
                        [
                            np.ones(N),
                            S,
                            rcs(D.age, knots),
                            D.female,
                            D.edu.eq("education_one_to_five_years"),
                            D.edu.eq("education_six_or_more_years"),
                            D.urban,
                            D.ADL_cat.eq("1_2"),
                            D.ADL_cat.eq("3plus"),
                            D.ADL_cat.eq("missing"),
                        ]
                    ).astype(float)
                    bb = fit(x, np.where(q, MASK["primary"].astype(float), np.nan), w)
                    target = BP["branches"]["V0_IPW"]["target"]
                    if bb is not None:
                        pi = expit(x @ bb)
                        iw = np.where(target, W / pi, 0) * cm
                        sr, bc = PM.marginal(D, rr["p"], iw, target)
                        results["V0_IPW"] = {
                            "valid": bc is not None,
                            "PR": PM.estimates_array(sr),
                            "r_share": PM.stroke_and_age_weights(D, iw, target),
                        }
                    else:
                        results["V0_IPW"] = {"valid": False}
            for branch in BRANCH:
                results.setdefault(branch, {"valid": False})
            out["branches"] = results
        out["paired_main_valid"] = all(
            (out["branches"].get(k, {}).get("valid", False) for k in ["V0_main", "V2"])
        )
        out["paired_common_sample_valid"] = all(
            (
                out["branches"].get(k, {}).get("valid", False)
                for k in ["common_sample_V0", "common_sample_V2"]
            )
        )
    except Exception:
        out["paired_main_valid"] = False
        out["paired_common_sample_valid"] = False
        out["branches"] = {b: {"valid": False} for b in BRANCH}
    return out


def main():
    t = time.monotonic()
    ix = indices()
    jobs = [
        (i, ix["lasi_counts"][i], ix["charls_counts"][i], ix["age_targets"][i], ix["OR_targets"][i])
        for i in range(BOOTSTRAP_REPLICATES)
    ]
    out = []
    v1_linear_predictors = np.full((len(jobs), N), np.nan)
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            predictor = r.pop("v1_linear_predictor", None)
            if predictor is not None:
                v1_linear_predictors[i] = predictor
            out.append(r)
            if (i + 1) % 25 == 0:
                print(
                    "joint bootstrap",
                    i + 1,
                    f"/{BOOTSTRAP_REPLICATES} seconds",
                    round(time.monotonic() - t),
                    flush=True,
                )
    pd.to_pickle(out, ROOT / "cache/joint_bootstrap.pkl")
    np.savez_compressed(
        ROOT / "cache/joint_v1_linear_predictors.npz",
        charls_ID=ix["charls_ID"],
        replicate=np.arange(len(jobs)),
        linear_predictor=v1_linear_predictors,
    )
    rows = []
    point = pd.read_csv(ROOT / "cache/point_estimates_PR_PD.csv")
    for branch in BRANCH:
        valid = [b for b in out if b["branches"][branch]["valid"]]
        stack = np.array([b["branches"][branch]["PR"] for b in valid])
        for j, age in enumerate(AGES):
            pr = point[point.branch.eq(branch) & point.age_group.eq(age)].iloc[0]
            row = {
                "branch": branch,
                "age_group": age,
                "n": int(pr.standard_population_n),
                "stroke_n": int(pr.stroke_n),
                "nonstroke_n": int(pr.nonstroke_n),
                "valid_replicates": len(valid),
                "failed_replicates": BOOTSTRAP_REPLICATES - len(valid),
            }
            for k, n in enumerate(["P1", "P0", "PR", "PD", "weighted_mean_probability"]):
                lo, hi, nv = bounds(stack[:, j, k] if len(valid) else [])
                row.update({n: float(pr[n]), n + "_low": lo, n + "_high": hi, n + "_valid": nv})
            rows.append(row)
    save("bootstrap_PR_PD.csv", rows)

    print("Joint bootstrap complete", len(out), "replicates", flush=True)


if __name__ == "__main__":
    main()
