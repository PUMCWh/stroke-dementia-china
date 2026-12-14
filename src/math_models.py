"""Fit regression models and construct standardization and cluster resampling arrays.
Takes arrays supplied by analysis modules.
Returns fitted and resampled values in memory.
"""

from common import *


def rcs(age, knots):
    k1, k2, k3 = np.asarray(knots, float)
    x = np.asarray(age, float)
    h = (
        np.maximum(x - k1, 0) ** 3
        - np.maximum(x - k2, 0) ** 3 * (k3 - k1) / (k3 - k2)
        + np.maximum(x - k3, 0) ** 3 * (k2 - k1) / (k3 - k2)
    ) / (k3 - k1) ** 2
    return np.column_stack([(x - 70) / 10, h / 10])


def design(d, features, knots):
    return np.column_stack(
        [
            np.ones(len(d)),
            d[features].to_numpy(float),
            rcs(d.age, knots),
            d.female.to_numpy(float),
            d.edu.eq("education_one_to_five_years").to_numpy(float),
            d.edu.eq("education_six_or_more_years").to_numpy(float),
        ]
    )


def patterns(d, features):
    out = []
    for a, valid in zip(d[features].notna().to_numpy(), d.standard):
        key = tuple(v for v, b in zip(features, a) if b)
        out.append(key if valid and (sum(v in SELF for v in key) >= 3 or "IQCODE" in key) else None)
    return out


def classifier_training(data, required, knots):
    y = data.y.to_numpy(float)
    weights = data.w.to_numpy(float)
    train = {}
    for key in required:
        x = design(data, list(key), knots)
        q = np.isfinite(x).all(axis=1) & np.isfinite(y) & (weights > 0)
        train[key] = (np.flatnonzero(q), x[q], y[q])
    return train


def classifier_prediction(data, keys, knots):
    groups = {}
    for key in set(keys) - {None}:
        indices = np.flatnonzero([k == key for k in keys])
        groups[key] = (indices, design(data.iloc[indices], list(key), knots))
    return groups


def predict_patterns(models, groups, size):
    lp = np.full(size, np.nan)
    for key, (ix, x) in groups.items():
        b = models.get(key)
        if b is not None:
            lp[ix] = x @ b
    return lp


def lasi_classifier_inputs(lasi):
    """Construct the observed-input models shared by the LASI-DAD analyses."""
    eligible = lasi[["age", "female", "edu", "w"]].notna().all(axis=1) & lasi.w.gt(0)
    frame = lasi.assign(standard=eligible)
    keys = {v: patterns(frame, FEATURES[v]) for v in ("V0", "V2", "V1")}
    required = set().union(*(set(ks) - {None} for ks in keys.values()))
    train = classifier_training(lasi, required, KNOTS)
    pred = {v: classifier_prediction(lasi, ks, KNOTS) for v, ks in keys.items()}
    return keys, train, pred


def lasi_stroke_groups(lasi, keys):
    """Select participants with CDR and known stroke status for each definition."""
    outcome = lasi.y.to_numpy(float)
    groups = []
    for variant, patterns_by_row in keys.items():
        classifiable = np.array([key is not None for key in patterns_by_row])
        definitions = ("stroke_self",) if variant == "V1" else ("stroke_self", "stroke_inf")
        for definition in definitions:
            for stroke in (1, 0):
                clinical = np.isfinite(outcome) & lasi[definition].eq(stroke).to_numpy()
                scope = clinical & classifiable
                groups.append(
                    {
                        "variant": variant,
                        "definition": definition,
                        "stroke": stroke,
                        "scope": scope,
                        "n": int(scope.sum()),
                        "cases": int(outcome[scope].sum()),
                        "unpredictable_CDR_n": int((clinical & ~classifiable).sum()),
                    }
                )
    return groups


def lasi_probabilities(training, prediction, multiplicities):
    """Fit unweighted LASI-DAD models with the supplied row multiplicities."""
    models = {key: fit(x, y, multiplicities[ix]) for key, (ix, x, y) in training.items()}
    probabilities = {}
    for variant, jobs in prediction.items():
        p = np.full(len(multiplicities), np.nan)
        for key, (ix, x) in jobs.items():
            if models[key] is not None:
                p[ix] = expit(x @ models[key])
        probabilities[variant] = p
    return probabilities


def fit(X, y, w, lam=0.0, start=None):
    mask = np.isfinite(y) & np.isfinite(X).all(axis=1) & np.isfinite(w) & (w > 0)
    x = X[mask]
    y = y[mask]
    w = w[mask]
    if len(y) < X.shape[1] + 1 or len(np.unique(y)) < 2:
        return None
    w = w / w.mean()
    mu = np.average(x[:, 1:], weights=w, axis=0)
    sd = np.sqrt(np.average((x[:, 1:] - mu) ** 2, weights=w, axis=0))
    sd = np.where(sd > 1e-10, sd, 1)
    z = np.column_stack([np.ones(len(x)), (x[:, 1:] - mu) / sd])
    b = np.zeros(z.shape[1])
    b[0] = logit(np.clip(np.average(y, weights=w), 1e-10, 1 - 1e-10))
    penalty = np.r_[0, np.full(z.shape[1] - 1, lam * w.sum())]

    def objective(b):
        lp = z @ b
        return np.sum(w * (np.logaddexp(0, lp) - y * lp)) + 0.5 * np.sum(penalty * b * b)

    current_objective = objective(b)
    for it in range(100):
        pp = expit(z @ b)
        h = z.T @ ((w * pp * (1 - pp))[:, None] * z) + np.diag(penalty)
        g = z.T @ (w * (y - pp)) - penalty * b
        try:
            step = np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            if lam == 0:
                step = np.linalg.lstsq(h, g, rcond=1e-11)[0]
            else:
                return None
        if not np.isfinite(step).all():
            return None
        t = 1.0
        while t > 1e-7:
            nb = b + t * step
            obj = objective(nb)
            if obj <= current_objective + 1e-9:
                break
            t *= 0.5
        if t <= 1e-7:
            return None
        b = nb
        current_objective = obj
        if np.max(np.abs(t * step)) < 1e-7:
            if lam == 0 and np.max(np.abs(b)) > 100:
                return None
            out = np.r_[b[0] - np.sum(mu * b[1:] / sd), b[1:] / sd]
            return out
    return None


def bootstrap_counts(groups, rng):
    _, idx = np.unique(groups, return_inverse=True)
    k = idx.max() + 1
    return np.bincount(rng.integers(0, k, k), minlength=k)[idx]
