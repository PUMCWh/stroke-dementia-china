"""Fit LASI-DAD dementia classifiers and predict for CHARLS-HCAP.
Reads the scored LASI and CHARLS features.
Writes classifier design, predictions and cohort eligibility intermediates.
"""

from common import *
import concurrent.futures
from math_models import classifier_prediction, classifier_training, fit, patterns, predict_patterns

C = pd.read_pickle(ROOT / "cache/charls_features.pkl")
D = C["main"]
L = pd.read_pickle(ROOT / "cache/lasi_features.pkl")
LW = L.w.to_numpy(float)

PATTERNS = {v: patterns(D, f) for v, f in FEATURES.items()}
PATTERNS["not_assessed_missing"] = patterns(C["not_assessed_missing"], F)
REQUIRED = sorted(
    {k for vals in PATTERNS.values() for k in vals if k is not None}
    | {tuple(f) for f in FEATURES.values()}
)
TRAIN = classifier_training(L, REQUIRED, KNOTS)
PRED = {}
for v, keys in PATTERNS.items():
    dc = C["not_assessed_missing"] if v == "not_assessed_missing" else D
    PRED[v] = classifier_prediction(dc, keys, KNOTS)


def one_fit(job):
    key, mode, lam = job
    ix, x, y = TRAIN[key]
    w = LW[ix] if mode in ["weighted", "trim"] else np.ones(len(ix))
    cap = np.quantile(w, 0.95) if mode == "trim" else np.nan
    if mode == "trim":
        w = np.minimum(w, cap)
    b = fit(x, y, w, lam)
    return key, b


def cv_one(key):
    ix, x, y = TRAIN[key]
    groups = np.unique(L.cluster)
    rng = np.random.default_rng(SEEDS["ridge_groupCV"])
    rng.shuffle(groups)
    fold = L.cluster.map({g: i % 5 for i, g in enumerate(groups)}).to_numpy()[ix]
    grid = np.logspace(-4, 1, 11)
    loss = []

    for lam in grid:
        sums = []
        masses = []
        for j in range(5):
            b = fit(x, y, (fold != j).astype(float), lam)
            q = fold == j
            if b is None or not q.any():
                continue
            lp = x[q] @ b
            sums.append(np.sum(np.logaddexp(0, lp) - y[q] * lp))
            masses.append(q.sum())
        loss.append(sum(sums) / sum(masses) if len(sums) == 5 else np.inf)
    candidates = np.flatnonzero(np.asarray(loss) <= np.min(loss) + 1e-10)
    selected = (
        float(grid[candidates[-1]]) if len(candidates) and np.isfinite(np.min(loss)) else np.nan
    )
    return key, selected


def predict(models, v):
    return predict_patterns(models, PRED[v], len(D))


def population_gate(lp):
    masks = {
        "HCAP frame": np.ones(len(D), bool),
        "primary": np.isfinite(lp["V0"]) & D.stroke.notna().to_numpy() & D.w.gt(0).to_numpy(),
        "selection": D.selection_eligible.to_numpy(),
        "common_sample": np.logical_and.reduce(
            [np.isfinite(lp[v]) for v in ["V0", "V1", "V2", "V3"]]
        ),
    }
    return masks


def main():
    models = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for key, b in ex.map(one_fit, [(k, "unweighted", 0.0) for k in REQUIRED]):
            models[key] = b
    lp = {v: predict(models, v) for v in PATTERNS}
    masks = population_gate(lp)

    lp.pop("V3")
    keys0 = sorted(set(PATTERNS["V0"]) - {None})
    cv = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for key, lam in ex.map(cv_one, keys0):
            cv[key] = lam
    variants = {"unweighted": models}
    for mode in ["weighted", "trim", "ridge"]:
        out = {}
        jobs = [(k, mode, cv[k] if mode == "ridge" else 0.0) for k in keys0]
        with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as ex:
            for key, b in ex.map(one_fit, jobs):
                out[key] = b
        variants[mode] = out
        lp["V0_" + mode] = predict(out, "V0")

    pd.to_pickle(
        {
            "models": variants,
            "patterns": PATTERNS,
            "knots": KNOTS,
            "ridge_lambdas": cv,
            "TRAIN": TRAIN,
            "PRED": PRED,
        },
        ROOT / "cache/classifier_design.pkl",
    )
    pd.to_pickle(lp, ROOT / "cache/linear_predictors.pkl")
    pd.to_pickle(masks, ROOT / "cache/population_masks.pkl")
    flow = pd.read_csv(ROOT / "cache/flow_counts.csv").to_dict("records")
    for name, mask in masks.items():
        flow.append(
            {
                "stage": "classifier finalized " + name,
                "n": int(mask.sum()),
                "stroke_n": int((mask & D.stroke.eq(1)).sum()),
                "nonstroke_n": int((mask & D.stroke.eq(0)).sum()),
                "unknown_n": int((mask & D.stroke.isna()).sum()),
            }
        )
    save("flow_counts.csv", flow, folder="cache")


if __name__ == "__main__":
    main()
