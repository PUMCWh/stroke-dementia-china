"""Fit weighted Firth logistic regression for outcomes with sparse events.
Takes design, outcome, weight and resampling arrays.
Returns fit coefficients and convergence information in memory.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit


def fit_arrays(x, y, survey_weight, multiplicity):
    keep = multiplicity > 0
    survey = survey_weight[keep]
    copies = multiplicity[keep]
    w = survey * copies
    if not len(w):
        return None

    w *= copies.sum() / w.sum()
    return x[keep], y[keep], w


def standardize(x, w):
    mu = np.average(x[:, 1:], weights=w, axis=0)
    sigma = np.sqrt(np.average((x[:, 1:] - mu) ** 2, weights=w, axis=0))
    if (sigma <= 1e-12).any():
        return None
    return np.column_stack((np.ones(len(x)), (x[:, 1:] - mu) / sigma)), mu, sigma


def unscale(b, mu, sigma):
    slopes = b[1:] / sigma
    return np.r_[b[0] - mu @ slopes, slopes]


def state(z, y, w, b):
    eta = z @ b
    p, q = expit(eta), expit(-eta)
    variance = w * p * q
    info = z.T @ (variance[:, None] * z)
    try:
        factor = cho_factor(info, check_finite=False)
    except np.linalg.LinAlgError:
        return None
    loglik = -(w @ np.logaddexp(0.0, np.where(y == 1.0, -eta, eta)))
    objective = loglik + np.log(np.diag(factor[0])).sum()
    inv_info = cho_solve(factor, np.eye(z.shape[1]), check_finite=False)
    leverage = variance * np.sum((z @ inv_info) * z, axis=1)
    score = z.T @ (w * np.where(y == 1.0, q, -p) + leverage * (0.5 - p))
    return float(objective), score, factor


def fit(x, y, survey, multiplicity, control):
    prepared = fit_arrays(x, y, survey, multiplicity)
    if prepared is None:
        return None, {"reason": "empty analysis sample"}
    x, y, w = prepared
    transformed = standardize(x, w)
    if transformed is None:
        return None, {"reason": "singular design with a constant covariate"}
    z, mu, sigma = transformed
    if np.linalg.matrix_rank(z) != z.shape[1]:
        return None, {"reason": "rank-deficient design"}
    mean = np.average(y, weights=w)
    b = np.r_[logit(np.clip(mean, 1e-10, 1 - 1e-10)), np.zeros(z.shape[1] - 1)]
    current = state(z, y, w, b)
    last_change = np.inf
    for _ in range(control["max_iterations"]):
        if current is None:
            return None, {"reason": "singular Firth information"}
        objective, score, factor = current
        step = cho_solve(factor, score, check_finite=False)
        if not np.isfinite(step).all():
            return None, {"reason": "non-finite Firth step"}
        score_max = float(np.abs(score).max())
        step_max = float(np.abs(step).max())
        if (
            score_max < control["score_tolerance"]
            and step_max < control["step_tolerance"]
            and last_change < control["objective_tolerance"]
        ):
            return unscale(b, mu, sigma), {}
        fraction = 1.0
        while fraction >= control["minimum_step_fraction"]:
            trial = state(z, y, w, b + fraction * step)

            if trial is not None and trial[0] >= objective - 1e-12:
                break
            fraction *= 0.5
        else:
            return None, {
                "reason": "Firth step halving did not improve objective",
            }
        b += fraction * step
        current = trial
        last_change = abs(trial[0] - objective)
    return None, {
        "reason": "Firth iterations exhausted",
    }
