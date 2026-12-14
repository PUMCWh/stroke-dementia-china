"""Estimate longitudinal cognitive change under alternative missing-outcome assumptions.
Reads the cognition panel and event-study design.
Writes pooled estimates across the imputed datasets.
"""

from long_common import *
from mixed_math import *
from importlib import import_module
import concurrent.futures, warnings

warnings.filterwarnings("ignore")
mod = import_module("event_study")
D = mod.PANEL[mod.PANEL.longitudinal_eligible].copy().reset_index(drop=True)


def mar_X(d):
    return np.column_stack(
        [
            np.ones(len(d)),
            d.wave.eq(2),
            d.wave.eq(3),
            d.wave.eq(4),
            d.base_cog,
            covariates(d),
            d.group_stroke.to_numpy(float),
            d.post.to_numpy(float),
            np.maximum(d.wave - d.g, 0).where(d.g.gt(0), 0),
        ]
    ).astype(float)


X = mar_X(D)


def one(job):
    i, seed, m = job
    rng = np.random.default_rng(seed)
    obs = D.cog.notna().to_numpy()
    missing = D.cog.isna().to_numpy() & D.known_alive.to_numpy()
    ids, ix = np.unique(D.ID, return_inverse=True)
    n = np.bincount(ix[obs], minlength=len(ids))
    df = max(5, int(obs.sum() - X.shape[1]))
    sigma = m["sigma2"] * df / rng.chisquare(df)
    tau = max(m["tau2"], 1e-10) * np.exp(rng.normal(-1 / len(ids), np.sqrt(2 / len(ids))))
    cov = m["cov_model"] * (sigma / m["sigma2"])
    b = rng.multivariate_normal(m["beta"], cov, check_valid="ignore")
    res = D.cog.to_numpy() - X @ b
    rs = np.bincount(ix[obs], weights=res[obs], minlength=len(ids))
    v = 1 / (1 / tau + n / sigma)
    ri = rng.normal(v * rs / sigma, np.sqrt(v))
    imputed = D.cog.to_numpy().copy()
    imputed[missing] = (X @ b + ri[ix] + rng.normal(0, np.sqrt(sigma), len(D)))[missing]
    rows = []
    for delta in [0, -0.5, -1.0]:
        d = D.copy()
        yy = imputed.copy()
        yy[missing & D.group_stroke.to_numpy()] += delta
        d["cog"] = yy
        setting = "MAR" if delta == 0 else ("delta_m05" if delta == -0.5 else "delta_m10")
        aa = mod.cs_run(d, setting, boot=0)
        for a in aa:
            a["imputation"] = i
            a["method"] = "CS_never"
            a["within_variance"] = a["se"] ** 2
        rows += aa
        rr = mod.mixed_rows(d, setting)
        for a in rr:
            a.update({"imputation": i, "method": "segmented", "within_variance": a["se"] ** 2})
        rows += rr
    return rows


def main():
    y = D.cog.to_numpy()
    m = random_intercept(X, y, D.ID.to_numpy())
    obs = np.isfinite(y)
    xx = X[obs]
    ids, ix = np.unique(D.ID[obs], return_inverse=True)
    n = np.bincount(ix)
    sx = np.zeros((len(ids), X.shape[1]))
    np.add.at(sx, ix, xx)
    A = xx.T @ xx - sx.T @ ((m["lambda"] / (1 + m["lambda"] * n))[:, None] * sx)
    m["cov_model"] = m["sigma2"] * np.linalg.pinv(A)
    seeds = np.random.SeedSequence(2026110106).generate_state(20)
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for estimates in ex.map(one, ((i, seed, m) for i, seed in enumerate(seeds))):
            rows += estimates
    raw = pd.DataFrame(rows)
    pooled = []
    raw["parameter"] = (
        raw["parameter"].fillna(raw.k.astype("string"))
        if "parameter" in raw
        else raw.k.astype("string")
    )
    for (setting, method, parameter), sub in raw.groupby(["setting", "method", "parameter"]):
        estimates = sub.estimate.to_numpy()
        variances = sub.within_variance.to_numpy()
        valid = np.isfinite(estimates) & np.isfinite(variances)
        estimates = estimates[valid]
        variances = variances[valid]
        M = len(estimates)
        if M == 0:
            continue
        b = estimates.mean()
        within = variances.mean()
        between = estimates.var(ddof=1) if M > 1 else 0
        total = within + (1 + 1 / M) * between
        df = (M - 1) * (1 + within / ((1 + 1 / M) * between)) ** 2 if between > 0 else np.inf
        crit = t.ppf(0.975, df) if np.isfinite(df) else 1.96
        pooled.append(
            {
                "setting": setting,
                "method": method,
                "parameter": parameter,
                "estimate": b,
                "within_variance": within,
                "between_variance": between,
                "total_variance": total,
                "MI_valid": M,
                "df_Rubin": df,
                "ci95_low": b - crit * np.sqrt(total),
                "ci95_high": b + crit * np.sqrt(total),
            }
        )
    save("imputed_cognition_pooled_estimates.csv", pooled)


if __name__ == "__main__":
    main()
