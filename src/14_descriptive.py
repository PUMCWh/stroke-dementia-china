"""Describe cognitive and informant score differences associated with stroke.
Reads harmonized scores, incident stroke design and classifier predictions.
Writes IQCODE age benchmarks, subgroup estimates and prediction decomposition.
"""

from common import *
import concurrent.futures, warnings
from importlib import import_module
import math_models as M

D = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"].copy()
L = pd.read_pickle(ROOT / "cache/lasi_features.pkl").copy()
RAW = pd.read_pickle(ROOT / "cache/charls_raw.pkl").set_index("ID").reindex(D.ID).reset_index()
LP = pd.read_pickle(ROOT / "cache/linear_predictors.pkl")
CP = pd.read_pickle(ROOT / "cache/recalibrated_point.pkl")
DES = pd.read_pickle(ROOT / "cache/classifier_design.pkl")
BD = pd.read_pickle(ROOT / "cache/bridge_design.pkl")
MASK = pd.read_pickle(ROOT / "cache/population_masks.pkl")
common_sample = np.asarray(MASK["common_sample"], bool)
W = D.w.fillna(0).to_numpy(float)
N = len(D)
JOBS = []
GROUPS = {
    "preassigned_items": [
        {
            "short_item": 1,
            "CHARLS": "dd014_w4",
            "LASI": "j1score",
            "category": "memory_orientation",
            "possibly_motor": False,
        },
        {
            "short_item": 2,
            "CHARLS": "dd015_w4",
            "LASI": "j2score",
            "category": "memory_orientation",
            "possibly_motor": False,
        },
        {
            "short_item": 3,
            "CHARLS": "dd016_w4",
            "LASI": "j3score",
            "category": "memory_orientation",
            "possibly_motor": False,
        },
        {
            "short_item": 4,
            "CHARLS": "dd018_w4",
            "LASI": "j4score",
            "category": "memory_orientation",
            "possibly_motor": False,
        },
        {
            "short_item": 5,
            "CHARLS": "dd019_w4",
            "LASI": "j5score",
            "category": "memory_orientation",
            "possibly_motor": False,
        },
        {
            "short_item": 6,
            "CHARLS": "dd020_w4",
            "LASI": "j6score",
            "category": "memory_orientation",
            "possibly_motor": False,
        },
        {
            "short_item": 7,
            "CHARLS": "dd021_w4",
            "LASI": "j7score",
            "category": "memory_orientation",
            "possibly_motor": False,
        },
        {
            "short_item": 8,
            "CHARLS": "dd023_w4",
            "LASI": "j8score",
            "category": "devices_learning",
            "possibly_motor": True,
        },
        {
            "short_item": 9,
            "CHARLS": "dd024_w4",
            "LASI": "j9score",
            "category": "devices_learning",
            "possibly_motor": False,
        },
        {
            "short_item": 10,
            "CHARLS": "dd025_w4",
            "LASI": "j10score",
            "category": "devices_learning",
            "possibly_motor": False,
        },
        {
            "short_item": 11,
            "CHARLS": "dd030_w4",
            "LASI": "j11score",
            "category": "understanding_judgment",
            "possibly_motor": False,
        },
        {
            "short_item": 12,
            "CHARLS": "dd033_w4",
            "LASI": "j12score",
            "category": "understanding_judgment",
            "possibly_motor": False,
        },
        {
            "short_item": 13,
            "CHARLS": "dd034_w4",
            "LASI": "j13score",
            "category": "money_arithmetic",
            "possibly_motor": True,
        },
        {
            "short_item": 14,
            "CHARLS": "dd035_w4",
            "LASI": "j14score",
            "category": "money_arithmetic",
            "possibly_motor": False,
        },
        {
            "short_item": 15,
            "CHARLS": "dd036_w4",
            "LASI": "j15score",
            "category": "money_arithmetic",
            "possibly_motor": False,
        },
        {
            "short_item": 16,
            "CHARLS": "dd037_w4",
            "LASI": "j16score",
            "category": "understanding_judgment",
            "possibly_motor": False,
        },
    ],
    "groups": {
        "memory_orientation": [1, 2, 3, 4, 5, 6, 7],
        "devices_learning": [8, 9, 10],
        "understanding_judgment": [11, 12, 16],
        "money_arithmetic": [13, 14, 15],
        "possibly_motor": [8, 13],
    },
}
SEED = 2026110301


def numeric(s):
    return pd.to_numeric(s, errors="coerce").to_numpy(float, copy=True)


def sd(x, w):
    a = wmean(x, w)
    return np.sqrt(wmean((np.asarray(x, float) - a) ** 2, w))


def spline(x, k):
    return M.rcs(x, k)


def base(dd, s, knots, agegroup=False):
    age = (
        np.column_stack([dd.age.between(70, 79.999).astype(float), dd.age.ge(80).astype(float)])
        if agegroup
        else spline(dd.age, knots)
    )
    return np.column_stack(
        [
            np.ones(len(dd)),
            s,
            age,
            dd.female,
            dd.edu.eq("education_one_to_five_years"),
            dd.edu.eq("education_six_or_more_years"),
        ]
    ).astype(float)


def make_T(dd, ref, w):
    a = dd[F[:9]].to_numpy(float)
    z = np.full_like(a, np.nan)
    for j in range(9):
        mu = wmean(a[ref, j], w[ref])
        ss = sd(a[ref, j], w[ref])
        z[:, j] = (a[:, j] - mu) / ss if ss > 0 else np.nan
    n = np.isfinite(z).sum(1)
    return np.divide(np.nansum(z, 1), n, out=np.full(len(dd), np.nan), where=n >= 6)


def ols(X, y, w):
    q = np.isfinite(X).all(1) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    if q.sum() < X.shape[1] + 2 or np.linalg.matrix_rank(X[q]) < X.shape[1]:
        return None
    return np.linalg.lstsq(X[q] * np.sqrt(w[q, None]), y[q] * np.sqrt(w[q]), rcond=None)[0]


def add_linear(
    country,
    name,
    y,
    X,
    mask,
    weights,
    stroke,
    denom_mask=None,
    denom_weights=None,
    minimum_stroke=0,
    meta=None,
):
    q = (
        np.asarray(mask, bool)
        & np.isfinite(y)
        & np.isfinite(X).all(1)
        & np.isfinite(weights)
        & (weights > 0)
    )
    n1 = int((q & (stroke == 1)).sum())
    n0 = int((q & (stroke == 0)).sum())
    denom_mask = q & (stroke == 0) if denom_mask is None else denom_mask
    JOBS.append(
        dict(
            kind="linear",
            country=country,
            name=name,
            y=y,
            X=X,
            q=q,
            w=weights,
            s=stroke,
            denom_mask=denom_mask,
            denom_weights=denom_weights if denom_weights is not None else weights,
            eligible=n1 >= minimum_stroke,
            n1=n1,
            n0=n0,
            meta=meta or {},
        )
    )


ageK = D.loc[common_sample, "age"].quantile([0.1, 0.5, 0.9]).to_numpy()
s = D.stroke.to_numpy(float)
LPK = np.quantile(LP["V2"][common_sample], [0.1, 0.5, 0.9])
X = base(D, s, ageK)
IQ = {}
for item in GROUPS["preassigned_items"]:
    v = numeric(RAW[item["CHARLS"]])
    v[~np.isin(v, [1, 2, 3, 4, 5])] = np.nan
    IQ["item" + str(item["short_item"])] = v
for name, items in GROUPS["groups"].items():
    a = np.column_stack([IQ["item" + str(i)] for i in items])
    nn = np.isfinite(a).sum(1)
    IQ[name] = np.divide(
        np.nansum(a, 1), nn, out=np.full(N, np.nan), where=nn >= int(np.ceil(len(items) / 2))
    )
ADL = np.column_stack([numeric(RAW[f"db{i:03}"]) for i in range(10, 16)])
strict = np.all(ADL == 1, axis=1)
rel = numeric(RAW.dd004_w4)
coh = numeric(RAW.dd006_w4)
D["relationship"] = np.select(
    [rel == 1, rel == 2, np.isin(rel, np.arange(3, 10))],
    ["spouse", "child", "other"],
    default="unknown",
)
D["cohabitation"] = np.select(
    [coh == 1, np.isin(coh, np.arange(2, 8))], ["yes", "no"], default="unknown"
)
ces = np.column_stack([numeric(RAW[f"dc{i:03}"]) for i in range(9, 19)])
valid = np.isin(ces, [1, 2, 3, 4])
ces = np.where(valid, ces - 1, np.nan)
for j in [4, 7]:
    ces[:, j] = 3 - ces[:, j]
CESD = np.where(np.isfinite(ces).all(1), np.nansum(ces, 1), np.nan)
D["CESD"] = CESD
incident_demographics_sample = np.asarray(BD["demographics_sample_mask"], bool)
zb = BD["frame"]
bi = zb.loc[incident_demographics_sample, "D_position"].to_numpy(int)
bs = np.full(N, np.nan)
bs[bi] = zb.loc[incident_demographics_sample, "group"].eq("I").to_numpy(float)
bmask = np.isfinite(bs)
incident_four_test_sample = np.asarray(BD["four_test_sample_mask"], bool)
bsd = np.full(N, np.nan)
bsd[zb.loc[incident_four_test_sample, "D_position"].to_numpy(int)] = (
    zb.loc[incident_four_test_sample, "group"].eq("I").to_numpy(float)
)
for scope, q, st, xx in [
    ("common_sample", common_sample, s, X),
    ("strict_ADL_none", common_sample & strict, s, X),
    ("incident_stroke_demographics_sample", bmask, bs, base(D, bs, ageK)),
    ("incident_stroke_four_test_sample", np.isfinite(bsd), bsd, base(D, bsd, ageK)),
    (
        "common_sample_adjust_cognitive_prediction",
        common_sample,
        s,
        np.column_stack([X, spline(LP["V2"], LPK)]),
    ),
]:
    for name in GROUPS["groups"]:
        y = IQ[name]
        add_linear(
            "CHARLS",
            "iqcode_associations_" + scope + "_" + name,
            y,
            xx,
            q,
            W,
            st,
            meta={"analysis": "iqcode_associations", "scope": scope, "outcome": name},
        )

T = make_T(D, common_sample & (s == 0), W)
age_benchmark_sample = (
    common_sample
    & np.isfinite(s)
    & np.isfinite(D.IQCODE)
    & np.isfinite(T)
    & np.isfinite(LP["V2"])
    & D.edu.notna().to_numpy()
    & D.female.notna().to_numpy()
)
age_benchmark_knots = D.loc[age_benchmark_sample, "age"].quantile([0.1, 0.5, 0.9]).to_numpy()
age_group_design = base(D, s, ageK, True)
age_spline_design = base(D, s, age_benchmark_knots)
JOBS.append(
    dict(
        kind="iqcode_age_benchmark",
        country="CHARLS",
        name="iqcode_age_benchmark",
        q=age_benchmark_sample,
    )
)
PM = import_module("05_point_estimates")
PX = PM.prevalence_model(D, s)
PX1 = PM.prevalence_model(D, np.ones(N))
PX0 = PM.prevalence_model(D, np.zeros(N))
strata = {"strict_ADL_none": strict, "nondepressed": np.isfinite(CESD) & (CESD < 10)}
for col in ["relationship", "cohabitation"]:
    for v in D[col].unique():
        if v != "unknown":
            strata[col + "_" + str(v)] = D[col].eq(v).to_numpy()
for label, q in strata.items():
    q = common_sample & q & np.isfinite(s) & (W > 0)
    n1 = int((q & (s == 1)).sum())
    n0 = int((q & (s == 0)).sum())
    for v, branch in [("V0", "common_sample_V0"), ("V2", "common_sample_V2")]:
        JOBS.append(
            dict(
                kind="PR",
                country="CHARLS",
                name="informant_and_function_subgroups_" + label + "_" + v,
                q=q,
                y=CP[branch]["p"],
                w=W,
                eligible=n1 >= 10,
                n1=n1,
                n0=n0,
                meta={
                    "analysis": "informant_and_function_subgroups",
                    "scope": label,
                    "variant": v,
                },
            )
        )


def eval_job(job, mult):
    kind = job["kind"]
    q = job["q"]
    n = len(q)
    if kind == "iqcode_age_benchmark":
        ww = W * mult
        t = make_T(D, common_sample & (s == 0), ww)
        tk = np.quantile(t[q], [0.1, 0.5, 0.9])
        yy = D.IQCODE.to_numpy(float)
        demographic_effects = ols(age_group_design, np.where(q, yy, np.nan), ww)
        cognition_adjusted_effects = ols(
            np.column_stack([age_group_design, spline(t, tk)]), np.where(q, yy, np.nan), ww
        )
        classifier_adjusted_effects = ols(
            np.column_stack([age_group_design, spline(LP["V2"], LPK)]), np.where(q, yy, np.nan), ww
        )
        continuous_age_effects = ols(age_spline_design, np.where(q, yy, np.nan), ww)
        continuous_age_and_cognition_effects = ols(
            np.column_stack([age_spline_design, spline(t, tk)]), np.where(q, yy, np.nan), ww
        )
        if any(
            b is None
            for b in [
                demographic_effects,
                cognition_adjusted_effects,
                classifier_adjusted_effects,
                continuous_age_effects,
                continuous_age_and_cognition_effects,
            ]
        ):
            return np.full(14, np.nan)
        ra = cognition_adjusted_effects[1:4] / demographic_effects[1:4]
        return np.r_[
            demographic_effects[1:4],
            cognition_adjusted_effects[1:4],
            ra,
            ra[0] - ra[1],
            ra[0] - ra[2],
            classifier_adjusted_effects[1] / demographic_effects[1],
            continuous_age_and_cognition_effects[1] / continuous_age_effects[1],
            continuous_age_effects[1],
        ]
    w = job["w"] * mult
    y = job["y"]
    xx = job.get("X")
    q = job["q"]
    if not job["eligible"]:
        if kind == "PR":
            return np.full(4, np.nan)
        st = job["s"]
        den = job["denom_mask"]
        return np.array(
            [
                np.nan,
                np.nan,
                wmean(y[q & (st == 1)], w[q & (st == 1)]),
                wmean(y[q & (st == 0)], w[q & (st == 0)]),
                sd(y[den], (job["denom_weights"] * mult)[den]),
                w[q].sum(),
            ]
        )
    if kind == "PR":
        b = M.fit(PX, np.where(q, y, np.nan), w)
        if b is None:
            return np.full(4, np.nan)
        p1 = wmean(expit(PX1[q] @ b), w[q])
        p0 = wmean(expit(PX0[q] @ b), w[q])
        return np.array([p1, p0, p1 / p0, p1 - p0])
    b = ols(xx, np.where(q, y, np.nan), w)
    if b is None:
        return np.full(6, np.nan)
    den = job["denom_mask"]
    ss = sd(y[den], (job["denom_weights"] * mult)[den])
    return np.array(
        [
            b[1],
            b[1] / ss,
            wmean(y[q & (job["s"] == 1)], w[q & (job["s"] == 1)]),
            wmean(y[q & (job["s"] == 0)], w[q & (job["s"] == 0)]),
            ss,
            w[q].sum(),
        ]
    )


def one(i):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, i]))
    dm = M.bootstrap_counts(D.cluster, rng)
    lm = M.bootstrap_counts(L.cluster, rng)
    out = []
    for job in JOBS:
        try:
            out.append(eval_job(job, dm if job["country"] == "CHARLS" else lm))
        except Exception:
            out.append(
                np.full(
                    (
                        14
                        if job["kind"] == "iqcode_age_benchmark"
                        else 6 if job["kind"] == "linear" else 4
                    ),
                    np.nan,
                )
            )
    return out


def decompose():
    dX = M.design(D, F, KNOTS)
    b = DES["models"]["unweighted"][tuple(F)]
    full = np.array([k == tuple(F) for k in DES["patterns"]["V0"]])
    rows = []
    names = (
        ["intercept"]
        + F
        + ["age_basis1", "age_basis2", "female", "education_1_5", "education_6plus"]
    )
    bg = np.full(N, np.nan)
    z = BD["frame"]
    idx = z.D_position.to_numpy(int)
    bg[idx] = np.where(z.group.eq("I"), 1, np.where(z.group.eq("N"), 0, np.nan))
    for scope, st in [("cross_sectional", s), ("incident_stroke_vs_no_stroke", bg)]:
        q = full & np.isfinite(st) & np.isfinite(dX).all(1) & (W > 0)
        u = q & (st == 1)
        v = q & (st == 0)
        mu1 = np.average(dX[u], weights=W[u], axis=0)
        mu0 = np.average(dX[v], weights=W[v], axis=0)
        diff = mu1 - mu0
        cont = diff * b
        total = cont.sum()
        groups = {
            name: [i]
            for i, name in enumerate(names)
            if name not in ["age_basis1", "age_basis2", "education_1_5", "education_6plus"]
        }
        groups["age"] = [len(F) + 1, len(F) + 2]
        groups["education"] = [len(F) + 4, len(F) + 5]
        for name, jj in groups.items():
            pooled = (
                np.sqrt((sd(dX[u, jj[0]], W[u]) ** 2 + sd(dX[v, jj[0]], W[v]) ** 2) / 2)
                if len(jj) == 1
                else np.nan
            )
            rows.append(
                {
                    "scope": scope,
                    "input": name,
                    "stroke_n": int(u.sum()),
                    "nonstroke_n": int(v.sum()),
                    "mean_stroke": mu1[jj[0]] if len(jj) == 1 else np.nan,
                    "mean_nonstroke": mu0[jj[0]] if len(jj) == 1 else np.nan,
                    "SMD": diff[jj[0]] / pooled if pooled > 0 else np.nan,
                    "logit_contribution": cont[jj].sum(),
                    "signed_share": cont[jj].sum() / total,
                    "total_logit_difference": total,
                }
            )
    save("classifier_prediction_decomposition.csv", rows)


def main():
    point = [eval_job(j, np.ones(N if j["country"] == "CHARLS" else len(L))) for j in JOBS]
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as ex:
        boot = list(ex.map(one, range(BOOTSTRAP_REPLICATES)))
    rows = []
    age_benchmark_rows = []
    for j, job in enumerate(JOBS):
        a = np.array([draw[j] for draw in boot])
        p = point[j]
        if job["kind"] == "iqcode_age_benchmark":
            names = [
                "demographic_adjusted_stroke",
                "demographic_adjusted_age_70_to_79",
                "demographic_adjusted_age_80_or_older",
                "cognition_adjusted_stroke",
                "cognition_adjusted_age_70_to_79",
                "cognition_adjusted_age_80_or_older",
                "retention_stroke",
                "retention_age70",
                "retention_age80",
                "paired_stroke_minus_age70",
                "paired_stroke_minus_age80",
                "retention_V2LP_control",
                "retention_age_spline",
                "continuous_age_adjusted_stroke",
            ]
            allow = []
            for k in range(3):
                lo, hi, n = bounds(a[:, k])
                allow.append(np.isfinite(lo) and lo * hi > 0)
            for k, name in enumerate(names):
                report = True
                if 6 <= k <= 8:
                    report = allow[k - 6]
                if k in [9, 10]:
                    report = allow[0] and allow[k - 8]
                if k == 11:
                    report = allow[0]
                if k == 12:
                    lo, hi, n = bounds(a[:, 13])
                    report = lo * hi > 0
                lo, hi, n = bounds(a[:, k])
                age_benchmark_rows.append(
                    {
                        "metric": name,
                        "estimate": p[k] if report else np.nan,
                        "low": lo if report else np.nan,
                        "high": hi if report else np.nan,
                        "valid_replicates": n,
                        "reportable": report,
                        "n": int(age_benchmark_sample.sum()),
                    }
                )
            continue
        names = (
            ["P1", "P0", "PR", "PD"]
            if job["kind"] == "PR"
            else [
                "difference",
                "standardized_difference",
                "mean_stroke",
                "mean_nonstroke",
                "denominator_SD",
                "weight_sum",
            ]
        )
        row = {
            "country": job["country"],
            "name": job["name"],
            "n": int(job["q"].sum()),
            "stroke_n": job["n1"],
            "nonstroke_n": job["n0"],
            "eligible": job["eligible"],
            **job["meta"],
        }
        for k, name in enumerate(names):
            lo, hi, n = bounds(a[:, k])
            row.update({name: p[k], name + "_low": lo, name + "_high": hi, name + "_valid": n})
        if job["kind"] == "PR":
            row["stroke_expected_cases"] = np.nansum(job["y"][job["q"] & (s == 1)])
        rows.append(row)
    save("informant_report_analyses.csv", rows)
    save("iqcode_age_benchmark.csv", age_benchmark_rows)
    decompose()


if __name__ == "__main__":
    main()
