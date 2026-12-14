"""Evaluate the dementia classifiers in their clinical training population.
Reads LASI and CHARLS features, classifier designs and calibrated predictions.
Writes classifier coefficients, calibration curves and performance tables.
"""

from common import *
from math_models import fit
from statsmodels.nonparametric.smoothers_lowess import lowess
import concurrent.futures

VARIANTS = ["V0", "V1", "V2"]
METRICS = ["AUC", "calibration_slope", "CIL", "Brier"]
BOOT_TRAIN = None
BAND_INPUTS = {}
COUNTS = None


def manual_design(d, key):
    x = np.asarray(d.age, float)
    k1, k2, k3 = 62.0, 67.0, 80.0
    h = (
        np.maximum(x - k1, 0) ** 3
        - (k3 - k1) / (k3 - k2) * np.maximum(x - k2, 0) ** 3
        + (k2 - k1) / (k3 - k2) * np.maximum(x - k3, 0) ** 3
    ) / (k3 - k1) ** 2
    return np.column_stack(
        [
            np.ones(len(d)),
            d[list(key)].to_numpy(float),
            (x - 70) / 10,
            h / 10,
            d.female.to_numpy(float),
            d.edu.eq("education_one_to_five_years").to_numpy(float),
            d.edu.eq("education_six_or_more_years").to_numpy(float),
        ]
    )


def names(key):
    return (
        ["Intercept"]
        + list(key)
        + [
            "age_linear_center70_div10",
            "age_rcs_nonlinear_div10",
            "female",
            "education_1_5",
            "education_6plus",
        ]
    )


def weighted_auc(y, p, w):
    order = np.argsort(p, kind="stable")
    p = p[order]
    y = y[order]
    w = w[order]
    start = np.r_[True, p[1:] != p[:-1]]
    groups = np.cumsum(start) - 1
    pos = np.bincount(groups, weights=w * y)
    neg = np.bincount(groups, weights=w * (1 - y))
    return float(np.sum(pos * (np.cumsum(neg) - neg / 2)) / (pos.sum() * neg.sum()))


def metrics(y, lp, w=None):
    if w is None:
        w = np.ones(len(y))
    q = np.isfinite(y) & np.isfinite(lp) & np.isfinite(w) & (w > 0)
    y = y[q]
    lp = lp[q]
    w = w[q]
    if not len(y) or len(np.unique(y)) < 2:
        return np.full(4, np.nan)
    p = expit(lp)
    b = fit(np.column_stack([np.ones(len(y)), lp]), y, w)
    slope = b[1] if b is not None else np.nan
    cil = brentq(lambda a: np.sum(w * (y - expit(a + lp))), -100, 100, xtol=1e-13)
    return np.array([weighted_auc(y, p, w), slope, cil, np.average((p - y) ** 2, weights=w)])


def delong(y, p):
    pos = p[y == 1][:, None]
    neg = p[y == 0][None, :]
    v = (pos > neg).astype(float) + 0.5 * (pos == neg)
    a = float(v.mean())
    variance = (
        np.var(v.mean(axis=1), ddof=1) / pos.shape[0]
        + np.var(v.mean(axis=0), ddof=1) / neg.shape[1]
    )
    se = np.sqrt(variance)
    return a, max(0, a - norm.ppf(0.975) * se), min(1, a + norm.ppf(0.975) * se), se


def covariance(x, b):
    p = expit(x @ b)
    h = x.T @ ((p * (1 - p))[:, None] * x)
    return np.linalg.inv(h)


def init_boot(train):
    global BOOT_TRAIN
    BOOT_TRAIN = train


def internal_one(job):
    mult = job
    out = {"variants": {}}
    for v, (ix, x, y) in BOOT_TRAIN.items():
        w = mult[ix].astype(float)
        b = fit(x, y, w)
        if b is None:
            out["variants"][v] = {"finite_MLE": False}
            continue
        lp = x @ b
        out["variants"][v] = {
            "finite_MLE": True,
            "bootstrap_metrics": metrics(y, lp, w),
            "training_sample_metrics": metrics(y, lp),
        }
    return out


def own_pattern(L):
    all_rows = []
    base = L[["age", "female", "edu", "w"]].notna().all(axis=1).to_numpy() & L.w.gt(0).to_numpy()
    Y = L.y.to_numpy(float)
    for variant in VARIANTS:
        keys = []
        for i, vals in enumerate(L[FEATURES[variant]].notna().to_numpy()):
            key = tuple(np.asarray(FEATURES[variant])[vals])
            keys.append(
                key if base[i] and (len(set(key) & SELF) >= 3 or "IQCODE" in key) else None,
            )
        pred = np.full(len(L), np.nan)
        for key in set(keys) - {None}:
            x = manual_design(L, key)
            q = np.isfinite(x).all(axis=1) & np.isfinite(Y) & L.w.gt(0).to_numpy()
            b = fit(x[q], Y[q], np.ones(q.sum()))
            ix = np.flatnonzero([key == k for k in keys])
            if b is not None:
                pred[ix] = expit(x[ix] @ b)
        eligible = np.isfinite(Y) & np.array([k is not None for k in keys])
        predicted = eligible & np.isfinite(pred)
        q = predicted
        lp = np.log(pred[q] / (1 - pred[q]))
        vals = metrics(Y[q], lp)
        auc, low, high, se = delong(Y[q], pred[q])
        all_rows.append(
            {
                "variant": variant,
                "evaluation_n": int(q.sum()),
                "CDR_cases": int(Y[q].sum()),
                "AUC": auc,
                "AUC_low": low,
                "AUC_high": high,
                "AUC_DeLong_SE": se,
                "calibration_slope": vals[1],
                "CIL": vals[2],
                "expected_over_observed": float(pred[q].sum() / Y[q].sum()),
                "Brier": vals[3],
                "performance": (
                    "apparent; each person may contribute to model training; "
                    "no optimism correction"
                ),
            }
        )
    save("model_performance_own_pattern_LASI.csv", all_rows)


def coefficients(des, D, L, cp):
    rows = []
    full = []
    models = des["models"]["unweighted"]
    basis = (
        "u1(age)=(age-70)/10; u2(age)={max(age-62,0)^3-(18/13)*max(age-67,0)^3+"
        "(5/13)*max(age-80,0)^3}/(18^2*10). Raw test inputs, female=1, "
        "education education_no_years reference. "
        "Published coefficients are on these original coordinates; "
        "numerical within-fit centering/scaling was reversed."
    )
    for v in VARIANTS:
        keys = sorted(set(des["patterns"][v]) - {None})
        for i, key in enumerate(keys):
            ix, x, y = des["TRAIN"][key]
            b = models[key]
            cov = covariance(x, b)
            se = np.sqrt(np.diag(cov))
            use = np.array([k == key for k in des["patterns"][v]])
            pattern_id = hashlib.sha256(";".join(key).encode()).hexdigest()[:16]
            for j, name in enumerate(names(key)):
                r = {
                    "variant": v,
                    "pattern_id": pattern_id,
                    "included_inputs": ";".join(key),
                    "coefficient": name,
                    "estimate": b[j],
                    "SE": se[j],
                    "OR": np.exp(b[j]),
                    "OR_low": np.exp(b[j] - 1.959963984540054 * se[j]),
                    "OR_high": np.exp(b[j] + 1.959963984540054 * se[j]),
                    "training_n": len(y),
                    "CDR_cases": int(y.sum()),
                    "CHARLS_use_n": int(use.sum()),
                    "CHARLS_analysis_use_n": int(
                        (use & cp[{"V0": "V0_main"}.get(v, v)]["scope"]).sum()
                    ),
                    "age_basis_formula": basis,
                }
                rows.append(r)
                if key == tuple(FEATURES[v]):
                    full.append(r.copy())
    save("classifier_coefficients_full_models.csv", full)
    save("classifier_coefficients_all_submodels.csv", rows)


def characteristics(des, D, L, cp):
    raw = pd.read_pickle(ROOT / "cache/lasi_harmonized_raw.pkl")
    L = L.copy()
    L["CDR"] = L.ID.map(raw.set_index("prim_key").r1cdr_final)
    fullix = des["TRAIN"][tuple(F)][0]
    clinical = L.y.notna() & L.w.gt(0)
    groups = {
        "LASI_V0_training": (L.iloc[fullix], np.ones(len(fullix))),
        "LASI_CDR_positive_weight": (L.loc[clinical], np.ones(int(clinical.sum()))),
        "CHARLS_primary": (
            D.loc[cp["V0_main"]["scope"]],
            D.loc[cp["V0_main"]["scope"], "w"].to_numpy(float),
        ),
    }
    definitions = [("age", "continuous", None)] + [(f, "continuous", None) for f in F]
    definitions += [("age", "category", a) for a in ["60-69", "70-79", "80+"]]
    definitions += [("female", "category", a) for a in [0, 1]] + [
        ("edu", "category", a)
        for a in [
            "education_no_years",
            "education_one_to_five_years",
            "education_six_or_more_years",
        ]
    ]
    definitions += [("CDR", "category", a) for a in [0.0, 0.5, 1.0, 2.0, 3.0]] + [
        ("y", "category", 1.0)
    ]
    rows = []
    for var, kind, level in definitions:
        r = {"variable": var, "type": kind, "category": "" if level is None else str(level)}
        stats = {}
        for label, (frame, w) in groups.items():
            if var not in frame:
                r[label + "_n"] = len(frame)
                r[label + "_note"] = "not available by design"
                continue
            s = frame[var]
            valid = s.notna().to_numpy()
            r[label + "_n"] = len(frame)
            r[label + "_valid_n"] = int(valid.sum())
            r[label + "_missing_n"] = int((~valid).sum())
            r[label + "_missing_pct"] = 100 * np.sum(w[~valid]) / np.sum(w)
            if kind == "continuous":
                x = s.to_numpy(float)
                mean = np.average(x[valid], weights=w[valid])
                variance = np.average((x[valid] - mean) ** 2, weights=w[valid])
                if label != "CHARLS_primary" and valid.sum() > 1:
                    variance *= valid.sum() / (valid.sum() - 1)
                sd = np.sqrt(variance)
                r[label + "_mean"] = mean
                r[label + "_SD"] = sd
                stats[label] = (mean, sd)
            else:
                if var == "age":
                    event = (
                        s.between(60, 69)
                        if level == "60-69"
                        else s.between(70, 79) if level == "70-79" else s.ge(80)
                    ).to_numpy()
                else:
                    event = s.eq(level).fillna(False).to_numpy(bool)
                proportion = np.sum(w[event & valid]) / np.sum(w[valid])
                r[label + "_category_n"] = int((event & valid).sum())
                r[label + "_pct"] = 100 * proportion
                stats[label] = (proportion, np.sqrt(proportion * (1 - proportion)))
        if "LASI_V0_training" in stats and "CHARLS_primary" in stats:
            a, sa = stats["LASI_V0_training"]
            b, sb = stats["CHARLS_primary"]
            den = np.sqrt((sa * sa + sb * sb) / 2)
            r["SMD_LASI_training_minus_CHARLS"] = (a - b) / den if den > 0 else np.nan
        rows.append(r)
    save("LASI_vs_CHARLS_characteristics.csv", rows)


def internal_validation(des, L, variants=VARIANTS):
    clinical = L.y.notna().to_numpy() & L.w.gt(0).to_numpy()
    groups = np.unique(L.loc[clinical, "cluster"].astype(str))
    index = {g: i for i, g in enumerate(groups)}
    rowgroup = np.array([index.get(g, -1) for g in L.cluster.astype(str)])
    rng = np.random.default_rng(2026110401)
    draws = rng.integers(0, len(groups), size=(BOOTSTRAP_REPLICATES, len(groups)), dtype=np.int32)
    multiplicities = np.zeros((BOOTSTRAP_REPLICATES, len(L)), dtype=np.int16)
    for i, draw in enumerate(draws):
        counts = np.bincount(draw, minlength=len(groups))
        q = rowgroup >= 0
        multiplicities[i, q] = counts[rowgroup[q]]
    train = {v: des["TRAIN"][tuple(FEATURES[v])] for v in variants}
    out = []
    failed = {v: 0 for v in variants}
    init_boot(train)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for r in ex.map(internal_one, multiplicities):
            out.append(r)
            for v in variants:
                failed[v] += not r["variants"][v]["finite_MLE"]
            if max(failed.values()) > 25:
                ex.shutdown(wait=True, cancel_futures=True)
                raise RuntimeError(f"Too many failed household fits: {failed}")
    rows = []
    for v, (ix, x, y) in train.items():
        b = des["models"]["unweighted"][tuple(FEATURES[v])]
        lp = x @ b
        apparent = metrics(y, lp)
        auc, low, high, se = delong(y, expit(lp))
        valid = [r["variants"][v] for r in out if r["variants"][v]["finite_MLE"]]
        difference = np.array(
            [r["bootstrap_metrics"] - r["training_sample_metrics"] for r in valid]
        )
        optimism = np.nanmean(difference, axis=0)
        corrected = apparent - optimism
        r = {
            "variant": v,
            "training_n": len(y),
            "CDR_cases": int(y.sum()),
            "apparent_AUC_low": low,
            "apparent_AUC_high": high,
            "AUC_DeLong_SE": se,
            "expected_over_observed": float(expit(lp).sum() / y.sum()),
            "attempted_replicates": BOOTSTRAP_REPLICATES,
            "finite_MLE_replicates": len(valid),
            "failed_MLE_replicates": failed[v],
        }
        for j, m in enumerate(METRICS):
            r.update(
                {
                    "apparent_" + m: apparent[j],
                    "optimism_" + m: optimism[j],
                    "corrected_" + m: corrected[j],
                    m + "_valid_replicates": int(np.isfinite(difference[:, j]).sum()),
                }
            )
        rows.append(r)
    return rows, multiplicities


def smooth_resample(i):
    out = {}
    for v, pack in BAND_INPUTS.items():
        counts = COUNTS[i, pack["ix"]].astype(int)
        row = np.repeat(np.arange(len(counts)), counts)
        p = pack["p"][row]
        y = pack["y"][row]
        grid = pack["grid"]

        if not len(row) or p.min() > grid[0] or p.max() < grid[-1]:
            raise RuntimeError(
                f"Draw {i}, definition {v}. Calibration grid exceeds resampled support"
            )
        curve = lowess(y, p, xvals=grid, frac=2 / 3, it=0, return_sorted=False)
        if not np.isfinite(curve).all():
            raise RuntimeError(f"Draw {i}, definition {v}. Nonfinite calibration curve")
        out[v] = curve
    return i, out


def calibration_curves(des, multiplicities):
    global COUNTS
    COUNTS = multiplicities
    z = norm.ppf(0.975)
    for v in VARIANTS:
        key = tuple(FEATURES[v])
        ix, x, y = des["TRAIN"][key]
        p = expit(x @ des["models"]["unweighted"][key])
        q1, q99 = np.quantile(p, [0.01, 0.99])
        grid = np.unique(np.r_[q1, p[(p >= q1) & (p <= q99)], q99])
        central = lowess(y, p, xvals=grid, frac=2 / 3, it=0, return_sorted=False)
        BAND_INPUTS[v] = {"ix": ix, "p": p, "y": y, "grid": grid, "curve": central}
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        bands = list(ex.map(smooth_resample, range(BOOTSTRAP_REPLICATES)))
    for v in VARIANTS:
        pack = BAND_INPUTS[v]
        p, y = pack["p"], pack["y"]
        bins = pd.qcut(p, 10, labels=False, duplicates="drop")
        for group in np.unique(bins):
            q = bins == group
            n = int(q.sum())
            k = int(y[q].sum())
            observed = k / n
            den = 1 + z * z / n
            center = (observed + z * z / (2 * n)) / den
            half = z * np.sqrt(observed * (1 - observed) / n + z * z / (4 * n * n)) / den
            rows.append(
                dict(
                    variant=v,
                    record_type="decile",
                    bin=int(group) + 1,
                    n=n,
                    cases=k,
                    predicted=p[q].mean(),
                    observed=observed,
                    Wilson_low=center - half,
                    Wilson_high=center + half,
                )
            )
        for a, b in zip(p, y):
            rows.append(dict(variant=v, record_type="individual/rug", predicted=a, observed=b))
        lo, hi = np.quantile(np.array([b[v] for i, b in bands]), [0.025, 0.975], axis=0)
        for x, y, a, b in zip(pack["grid"], pack["curve"], lo, hi):
            rows.append(
                dict(
                    variant=v,
                    record_type="loess_with_95CI",
                    predicted=x,
                    observed=y,
                    loess_low=a,
                    loess_high=b,
                )
            )
    save("calibration_curves.csv", rows)


def main():
    des = pd.read_pickle(ROOT / "cache/classifier_design.pkl")
    D = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
    L = pd.read_pickle(ROOT / "cache/lasi_features.pkl")
    cp = pd.read_pickle(ROOT / "cache/recalibrated_point.pkl")
    own_pattern(L)
    coefficients(des, D, L, cp)
    characteristics(des, D, L, cp)
    performance, multiplicities = internal_validation(des, L)
    save("model_performance_LASI.csv", performance)
    calibration_curves(des, multiplicities)


if __name__ == "__main__":
    main()
