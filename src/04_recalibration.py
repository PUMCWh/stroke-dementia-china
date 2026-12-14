"""Recalibrate predicted probabilities against external dementia estimates.
Reads CHARLS features, linear predictions, cohort masks and calibration targets.
Writes recalibrated probabilities, parameter and target tables, and age-education summaries.
"""

from common import *

from math_models import fit


def recalibrate(
    lp,
    weights,
    age3,
    neweducation,
    female,
    urban,
    age,
    scope,
    age_targets,
    OR_targets,
    crude_targets,
    scheme="main",
):
    """No stroke input. Return shifts/probabilities and achieved constraints."""
    n = len(lp)
    age3 = np.asarray(age3)
    ed = np.column_stack([np.asarray(neweducation) == g for g in EDS[:2]]).astype(float)
    ag = np.column_stack([age3 == a for a in AGES[:3]])
    w = np.asarray(weights, float)
    scope = np.asarray(scope, bool)
    age = np.asarray(age, float)
    q = scope & (w > 0) & np.isfinite(lp)
    n90 = int(np.sum(scope & (age >= 90)))
    pool = n90 < 30
    age4 = np.select([age < 70, age < 80, age < 90], ["60-69", "70-79", "80-89"], default="90+")
    if pool:
        age4[np.isin(age4, ["80-89", "90+"])] = "80+"
    levels = ["70-79", "80+"] if pool else ["70-79", "80-89", "90+"]
    xo = np.column_stack([np.ones(n), ed, *[age4 == a for a in levels], female, urban]).astype(
        float
    )
    orok = scope & np.isfinite(xo).all(axis=1) & pd.notna(neweducation)
    l = lp[q]
    ww = w[q]
    aaq = ag[q]
    ee = ed[q]
    cache = {}

    def ORcoef(p):
        return fit(xo, np.where(orok, p, np.nan), w)

    def at_b(b):
        b = np.asarray(b, float)
        if "b" in cache and np.array_equal(b, cache["b"]):
            return cache
        shift = ee @ b
        aa = []
        for j in range(3):
            mask = aaq[:, j]
            assert mask.any(), "empty age cell"
            aa.append(
                brentq(
                    lambda a: np.average(expit(l[mask] + shift[mask] + a), weights=ww[mask])
                    - age_targets[j],
                    -100,
                    100,
                    xtol=1e-12,
                )
            )
        p = expit(l + shift + aaq @ np.array(aa))
        pp = np.full(n, np.nan)
        pp[q] = p
        v = p * (1 - p)
        da = np.zeros((3, 2))
        for j in range(3):
            mask = aaq[:, j]
            da[j] = -np.sum((ww[mask] * v[mask])[:, None] * ee[mask], axis=0) / np.sum(
                ww[mask] * v[mask]
            )
        dp = v[:, None] * (ee + aaq @ da)
        if scheme == "main":
            coef = ORcoef(pp)
            if coef is None:
                raise ValueError("OR target model failed")
            residual = coef[1:3] - np.log(OR_targets)
            z = orok[q]
            xx = xo[q][z]
            wv = ww[z]
            fitted = expit(xx @ coef)
            h = xx.T @ ((wv * fitted * (1 - fitted))[:, None] * xx)
            right = xx.T @ (wv[:, None] * dp[z])
            jac = np.linalg.lstsq(h, right, rcond=1e-12)[0][1:3]
        elif scheme == "crude_education":
            means = []
            dm = []
            for e in EDS:
                mask = np.asarray(neweducation)[q] == e
                means.append(np.average(p[mask], weights=ww[mask]))
                dm.append(np.average(dp[mask], weights=ww[mask], axis=0))
            means = np.array(means)
            dm = np.array(dm)
            residual = np.log(means[:2] / means[2]) - np.log(crude_targets)
            jac = dm[:2] / means[:2, None] - dm[2] / means[2]
        else:
            residual = np.zeros(2)
            jac = np.eye(2)
        cache.clear()
        cache.update(b=b.copy(), a=np.array(aa), p=pp, residual=residual, jac=jac)
        return cache

    try:
        method = "age_brentq"
        if scheme == "age_only":
            r = at_b([0, 0])
        else:
            sol = root(
                lambda b: at_b(b)["residual"],
                np.zeros(2),
                jac=lambda b: at_b(b)["jac"],
                method="hybr",
                options={"xtol": 1e-9},
            )
            r = at_b(sol.x)
            method = "nested_root"
            if not np.isfinite(r["residual"]).all() or np.max(np.abs(r["residual"])) >= 1e-6:
                sol = least_squares(
                    lambda b: at_b(b)["residual"],
                    np.zeros(2),
                    jac=lambda b: at_b(b)["jac"],
                    xtol=1e-11,
                    ftol=1e-11,
                    gtol=1e-11,
                    max_nfev=100,
                )
                r = at_b(sol.x)
                method = "nested_least_squares"
        p = r["p"]
        ach = np.array([wmean(p[scope & ag[:, j]], w[scope & ag[:, j]]) for j in range(3)])
        coef = ORcoef(p)
        achOR = np.exp(coef[1:3]) if coef is not None else np.full(2, np.nan)
        mu = np.array(
            [
                wmean(
                    p[scope & (np.asarray(neweducation) == e)],
                    w[scope & (np.asarray(neweducation) == e)],
                )
                for e in EDS
            ]
        )
        ageerr = float(np.max(np.abs(ach - age_targets)))
        ederr = float(np.max(np.abs(r["residual"]))) if scheme != "age_only" else 0.0
        ok = ageerr < 1e-6 and ederr < 1e-6
        return {
            "success": bool(ok),
            "a": r["a"],
            "b": r["b"],
            "p": p,
            "scheme": scheme,
            "method": method,
            "achieved_age": ach,
            "achieved_OR": achOR,
            "achieved_crude": mu[:2] / mu[2],
            "age_error": ageerr,
            "education_log_error": ederr,
            "calibration_n": int(scope.sum()),
            "OR_n": int(orok.sum()),
            "n90": n90,
            "pooled90": pool,
            "OR_age_levels": levels,
        }
    except Exception as err:
        return {
            "success": False,
            "reason": type(err).__name__ + ": " + str(err),
            "calibration_n": int(scope.sum()),
        }


def main():
    D = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
    LP = pd.read_pickle(ROOT / "cache/linear_predictors.pkl")
    M = pd.read_pickle(ROOT / "cache/population_masks.pkl")
    e = external()
    W = D.w.fillna(0).to_numpy(float)
    known = D.stroke.notna().to_numpy() & (W > 0)
    age_target = e.loc[["J21", "J22", "J23"], "value"].to_numpy(float) / 100
    ort = e.loc[["J31", "J32"], "value"].to_numpy(float)
    crude = e.loc[["J44", "J45"], "value"].to_numpy(float)
    specs = {
        "V0_main": ("V0", "main", M["primary"]),
        "V0_age_only": ("V0", "age_only", M["primary"]),
        "V0_crude_education": ("V0", "crude_education", M["primary"]),
        "V1": ("V1", "main", known & np.isfinite(LP["V1"])),
        "V2": ("V2", "main", known & np.isfinite(LP["V2"])),
        "common_sample_V0": ("V0", "main", M["common_sample"]),
        "common_sample_V2": ("V2", "main", M["common_sample"]),
    }
    for branch, v in [
        ("V0_weighted", "V0_weighted"),
        ("V0_trim", "V0_trim"),
        ("V0_ridge", "V0_ridge"),
        ("V0_notassessed_missing", "not_assessed_missing"),
    ]:
        specs[branch] = (v, "main", known & np.isfinite(LP[v]))
    out = {}
    targets = []
    means = []
    for branch, (variant, scheme, scope) in specs.items():
        r = recalibrate(
            LP[variant],
            W,
            D.age3.to_numpy(),
            D.edu_new.to_numpy(),
            D.female.to_numpy(float),
            D.urban.to_numpy(float),
            D.age.to_numpy(float),
            scope,
            age_target,
            ort,
            crude,
            scheme,
        )
        r.update(variant=variant, scope=scope)
        out[branch] = r
        if not r["success"]:
            print(
                "Calibration failed for", branch, r.get("reason", "tolerance not met"), flush=True
            )
            continue
        for kind, ids, t, got in [
            ("age", ["J21", "J22", "J23"], age_target, r["achieved_age"]),
            ("OR", ["J31", "J32"], ort, r["achieved_OR"]),
            ("crude_ratio", ["J44", "J45"], crude, r["achieved_crude"]),
        ]:
            for id, tv, gv in zip(ids, t, got):
                targets.append(
                    {
                        "branch": branch,
                        "kind": kind,
                        "target_id": id,
                        "target": tv,
                        "achieved": gv,
                        "absolute_error": abs(gv - tv),
                        "log_error": abs(np.log(gv / tv)),
                        "constrained": kind == "age"
                        or (scheme == "main" and kind == "OR")
                        or (scheme == "crude_education" and kind == "crude_ratio"),
                    }
                )
        for ag in AGES:
            for ed in EDS:
                q = (
                    scope
                    & (np.ones(len(D), bool) if ag == "all" else D.age3.eq(ag).to_numpy())
                    & D.edu_new.eq(ed).to_numpy()
                )
                means.append(
                    {
                        "branch": branch,
                        "age_group": ag,
                        "Jia_education": ed,
                        "n": int(q.sum()),
                        "raw_probability": wmean(expit(LP[variant][q]), W[q]),
                        "recalibrated_probability": wmean(r["p"][q], W[q]),
                    }
                )

    assert (
        out["V0_main"]["success"] and out["V2"]["success"]
    ), "The two primary probability definitions must calibrate successfully"
    out["V0_uncal"] = {
        "success": True,
        "p": expit(LP["V0"]),
        "scope": M["primary"],
        "variant": "V0",
        "scheme": "none",
        "a": np.zeros(3),
        "b": np.zeros(2),
    }
    pd.to_pickle(out, ROOT / "cache/recalibrated_point.pkl")
    save("calibration_targets_achieved.csv", targets)
    save("calibration_age_education_probabilities.csv", means)


if __name__ == "__main__":
    main()
