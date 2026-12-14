"""Fit clustered mixed models and extract cognitive change contrasts.
Takes the longitudinal model arrays supplied by callers.
Returns estimates and covariance information in memory.
"""

from long_common import *
from scipy.optimize import minimize_scalar


def random_intercept(X, y, groups, cluster=None, weights=None):
    """Gaussian random-intercept ML via Woodbury; person-cluster sandwich for beta."""
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    mask = np.isfinite(y) & np.isfinite(X).all(axis=1) & np.isfinite(w) & (w > 0)
    x = X[mask]
    yy = np.asarray(y)[mask]
    gg = np.asarray(groups)[mask]
    cl = gg if cluster is None else np.asarray(cluster)[mask]
    ww = w[mask]
    ww = ww / ww.mean()

    ids, first, ix = np.unique(gg, return_index=True, return_inverse=True)
    n = np.bincount(ix)
    gw = np.bincount(ix, weights=ww) / n
    sx = np.zeros((len(ids), x.shape[1]))
    sy = np.zeros(len(ids))
    np.add.at(sx, ix, x)
    np.add.at(sy, ix, yy)
    xtx = x.T @ (ww[:, None] * x)
    xty = x.T @ (ww * yy)
    yty = np.sum(ww * yy * yy)
    effectiveN = ww.sum()

    def calc(lam, ret=False):
        z = gw * lam / (1 + lam * n)
        A = xtx - sx.T @ (z[:, None] * sx)
        rhs = xty - sx.T @ (z * sy)
        b = np.linalg.lstsq(A, rhs, rcond=1e-10)[0]
        ss = yty - np.sum(z * sy * sy) - rhs @ b
        if ss <= 0:
            return np.inf if not ret else None
        sigma = ss / effectiveN
        obj = effectiveN * np.log(sigma) + np.sum(gw * np.log1p(lam * n))
        return (b, sigma, A) if ret else obj

    opt = minimize_scalar(
        lambda q: calc(np.exp(q)), bounds=(-12, 10), method="bounded", options={"xatol": 1e-5}
    )
    lam = np.exp(opt.x)
    if calc(0) <= calc(lam):
        lam = 0.0
    b, sigma, A = calc(lam, True)
    r = yy - x @ b
    sr = np.bincount(ix, weights=r)
    score = x * (ww * r)[:, None]
    group_score = np.zeros((len(ids), x.shape[1]))
    np.add.at(group_score, ix, score)
    group_score -= sx * (gw * lam / (1 + lam * n) * sr)[:, None]

    cforgroup = cl[first]
    clusters, ci = np.unique(cforgroup, return_inverse=True)
    us = np.zeros((len(clusters), x.shape[1]))
    np.add.at(us, ci, group_score)
    bread = np.linalg.pinv(A)
    cov = bread @ (us.T @ us) @ bread * len(clusters) / (len(clusters) - 1)
    return {
        "beta": b,
        "cov": cov,
        "sigma2": sigma,
        "tau2": lam * sigma,
        "lambda": lam,
        "n": len(yy),
        "n_groups": len(ids),
        "groups": ids,
        "group_index": ix,
        "mask": mask,
        "residual": r,
        "mean_residual_sum": sr,
        "group_n": n,
        "X": x,
        "y": yy,
    }


def covariates(d, prefix="base_"):
    return np.column_stack(
        [
            (d[prefix + "age"].to_numpy(float) - 60) / 10,
            d[prefix + "female"],
            d[prefix + "edu"].eq("education_one_to_five_years"),
            d[prefix + "edu"].eq("education_six_or_more_years"),
            d[prefix + "rural"],
            d[prefix + "htn"],
            d[prefix + "dm"],
            d[prefix + "heart"],
            d[prefix + "bmi_group"].eq("underweight"),
            d[prefix + "bmi_group"].eq("overweight"),
            d[prefix + "bmi_group"].eq("obese"),
            d[prefix + "smoke"],
        ]
    ).astype(float)


def segmented_design(d):
    group = d.group_stroke.to_numpy(float)
    time = d.time_years.to_numpy(float)
    return np.column_stack(
        [
            np.ones(len(d)),
            time,
            group,
            group * time,
            d.post.to_numpy(float),
            d.after_years.to_numpy(float),
            covariates(d),
        ]
    )


def stacked_design(d):
    g = d.matched_treated.to_numpy(float)
    cols = [np.ones(len(d)), g]
    names = ["intercept", "group"]
    for k in [-3, -2, 0, 1, 2]:
        cols.append(d.event_time.eq(k).to_numpy(float))
        names.append("time_" + str(k))
    for k in [-3, -2, 0, 1, 2]:
        cols.append(g * d.event_time.eq(k).to_numpy(float))
        names.append("ATT_" + str(k))
    for wave in [3, 4]:
        cols.append(d.stack_g.eq(wave).to_numpy(float))
        names.append("stack_wave_" + str(wave))
    return np.column_stack(cols), names
