"""Estimate incident stroke associations with additional vascular risk adjustment.
Reads the incident-stroke design and harmonized CHARLS vascular covariates.
Writes vascular_adjusted_incident.csv.
"""

from common import *
from importlib import import_module
from math_models import fit, rcs, bootstrap_counts
import concurrent.futures

COVS = ["hypertension", "diabetes", "heart_disease", "ever_smoked"]
SUFFIX = dict(zip(COVS, ["hibpe", "diabe", "hearte", "smokev"]))


def rank_basis(x):
    selected = []
    rank = 0
    for j in range(x.shape[1]):
        r = np.linalg.matrix_rank(x[:, selected + [j]], tol=1e-9)
        if r > rank:
            selected.append(j)
            rank = r
    return selected


def incident_matrix(dd, covariates):
    g = dd.group.eq("I").to_numpy(float)
    age = rcs(dd.age, BD["knots"]["age"])
    x = np.column_stack(
        [
            np.ones((len(dd), 1)),
            g[:, None],
            age,
            dd.female.to_numpy(float)[:, None],
            dd.edu.eq("education_one_to_five_years").to_numpy(float)[:, None],
            dd.edu.eq("education_six_or_more_years").to_numpy(float)[:, None],
        ]
    )
    x = x[:, rank_basis(x)]
    gcol = 1
    if covariates:
        x = np.column_stack(
            [x]
            + [
                a
                for v in covariates
                for a in [dd[v].eq(1).to_numpy(float), dd[v].isna().to_numpy(float)]
            ]
        )
    x1 = x.copy()
    x0 = x.copy()
    x1[:, gcol] = 1
    x0[:, gcol] = 0
    return x, x1, x0


def incident_estimate(job, counts):
    x, x1, x0, y = job
    w = ZI.w.to_numpy(float) * counts[ZI.D_position.to_numpy(int)]
    b = fit(x, y, w)
    if b is None or w.sum() <= 0:
        return np.full(4, np.nan)
    p1 = wmean(expit(x1 @ b), w)
    p0 = wmean(expit(x0 @ b), w)
    return np.array([p1, p0, p1 / p0, p1 - p0])


def incident(covariates):
    x, x1, x0 = incident_matrix(ZI, covariates)
    jobs = [(x, x1, x0, ZI[v + "_cal"].to_numpy(float)) for v in ["V0", "V2"]]
    point = np.array([incident_estimate(j, np.ones(len(D))) for j in jobs])
    seeds = np.random.SeedSequence(SEEDS["incident"]).generate_state(500)

    def one(seed):
        cm = bootstrap_counts(D.cluster, np.random.default_rng(seed))
        return np.array([incident_estimate(j, cm) for j in jobs])

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        arr = np.array(list(ex.map(one, seeds)))
    return point, arr


def main():
    global D, ZI, BD
    bridge = import_module("13_bridge")
    D = bridge.D
    BD = bridge.BD
    ZI = bridge.Z.loc[np.asarray(BD["demographics_sample_mask"], bool)].copy()
    h = pd.read_pickle(ROOT / "cache/harmonized_charls_raw.pkl").set_index("ID")
    for v, s in SUFFIX.items():
        ZI[v] = np.nan
        for wave in (1, 2, 3):
            q = ZI.baseline_wave.eq(wave)
            ZI.loc[q, v] = ZI.loc[q, "ID"].map(h[f"r{wave}{s}"])
    point, arr = incident(COVS)
    rows = []
    for i, v in enumerate(("V0", "V2")):
        r = {
            "analysis": "vascular_adjusted",
            "variant": v,
            "model": "demographics_and_vascular_factors",
            "weighting": "INDV_weight_ad2",
            "n": len(ZI),
            "stroke_n": int(ZI.group.eq("I").sum()),
            "nonstroke_n": int(ZI.group.eq("N").sum()),
        }
        for k, name in enumerate(["P1", "P0", "PR", "PD"]):
            lo, hi, n = bounds(arr[:, i, k])
            r.update({name: point[i, k], name + "_low": lo, name + "_high": hi, name + "_valid": n})
        rows.append(r)
    save("vascular_adjusted_incident.csv", rows)


if __name__ == "__main__":
    main()
