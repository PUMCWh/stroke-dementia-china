"""Propagate uncertainty in self-reported stroke accuracy.
Reads bootstrapped prevalence estimates and misclassification parameters.
Writes paired bias-analysis draws, prior parameters and corrected prevalence summaries.
"""

from common import *
from scipy.stats import beta


def summarize(v):
    a = np.asarray(v, float)
    a = a[np.isfinite(a)]
    return (
        {
            "median": np.median(a),
            "p025": np.quantile(a, 0.025),
            "p975": np.quantile(a, 0.975),
            "valid_n": len(a),
        }
        if len(a)
        else {"median": np.nan, "p025": np.nan, "p975": np.nan, "valid_n": 0}
    )


def mixture(p1, p0, r, ppv, se, k):
    pi = r * ppv / se
    c = (1 - se) * pi / (1 - r)
    npv = 1 - c
    f = r * (1 - ppv)
    den = ppv * npv - (1 - ppv) * k * c
    with np.errstate(divide="ignore", invalid="ignore"):
        q1 = (p1 * npv - (1 - ppv) * k * p0) / den
        q0 = (ppv * p0 - c * p1) / den
        q0star = ((1 - pi - f) * q0 + f * k * q0) / (1 - pi)
    ok = (
        np.isfinite(q1)
        & np.isfinite(q0star)
        & (abs(den) > 1e-12)
        & (pi >= 0)
        & (pi <= 1)
        & (npv >= 0)
        & (npv <= 1)
        & (1 - pi - f >= 0)
        & (q1 >= 0)
        & (q1 <= 1)
        & (q0 >= 0)
        & (q0 <= 1)
        & (q0star > 0)
        & (q0star <= 1)
        & (k * q0 <= 1)
    )
    return {"q1": q1, "q0": q0, "q0star": q0star, "pi": pi, "NPV": npv, "valid": ok}


def main():
    boots = pd.read_pickle(ROOT / "cache/joint_bootstrap.pkl")
    e = external()
    branches = list(pd.read_pickle(ROOT / "cache/point_branches.pkl")["branches"])
    n = 5000
    rng = np.random.default_rng(SEEDS["PBA"])
    uindex = rng.random(n)

    def bdraw(id):
        r = e.loc[id]
        assert r["dist"] == "beta", "The prior for this input must use a beta distribution"
        return rng.beta(float(r.par1), float(r.par2), n)

    sy = bdraw("P03")
    se = np.column_stack([sy, sy, bdraw("P04")])
    ppmain = bdraw("P01")
    ppwide = bdraw("P02")
    u = rng.uniform(size=(n, 3))
    tu = e.loc[["T01", "T02", "T03"], "value"].to_numpy(float) / 100
    seconst = e.loc[["P08a", "P08b", "P08c"], "value"].to_numpy(float)
    sd = float(e.loc["P09", "value"])
    core = np.array([i for i, b in enumerate(boots) if b["paired_main_valid"]], int)
    ccore = np.array([i for i, b in enumerate(boots) if b["paired_common_sample_valid"]], int)
    packs = {}
    rows = []
    for branch in branches:
        pool = (
            core
            if branch in ["V0_main", "V2"]
            else (
                ccore
                if branch in ["common_sample_V0", "common_sample_V2"]
                else np.array(
                    [i for i, b in enumerate(boots) if b["branches"][branch]["valid"]], int
                )
            )
        )
        assert len(pool), "No valid bootstrap pool for " + branch
        idx = pool[np.minimum((uindex * len(pool)).astype(int), len(pool) - 1)]
        x = np.stack([boots[i]["branches"][branch]["PR"] for i in idx])
        rs = np.stack([boots[i]["branches"][branch]["r_share"] for i in idx])
        r = rs[:, :3, 0]
        share = rs[:, :3, 1]
        p1 = x[:, :3, 0]
        p0 = x[:, :3, 1]
        scenarios = (
            ["main_prior", "wide_prior", "Tu_PPV", "k1_5"]
            if branch in ["V0_main", "V2"]
            else ["main_prior"]
        )
        for setting in scenarios:
            if setting == "Tu_PPV":
                mean = tu * seconst / r
                conc = mean * (1 - mean) / sd**2 - 1
                a = mean * conc
                b = (1 - mean) * conc
                prior_ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
                ppv = np.full_like(r, np.nan)
                ppv[prior_ok] = beta.ppf(u[prior_ok], a[prior_ok], b[prior_ok])
            else:
                id = "P02" if setting == "wide_prior" else "P01"
                a = np.full_like(r, float(e.loc[id, "par1"]))
                b = np.full_like(r, float(e.loc[id, "par2"]))
                prior_ok = np.ones_like(r, bool)
                ppv = np.repeat((ppwide if setting == "wide_prior" else ppmain)[:, None], 3, axis=1)
            k = float(e.loc["P07" if setting == "k1_5" else "P06", "value"])
            z = mixture(p1, p0, r, ppv, se, k)
            z["valid"] &= prior_ok
            pr = z["q1"] / z["q0star"]
            pr[~z["valid"]] = np.nan
            z.update(
                PR=pr,
                bootstrap_index=idx,
                PPV=ppv,
                Se=se,
                r=r,
                share=share,
                k=k,
                p1=p1,
                p0=p0,
                a=a,
                b=b,
                prior_valid=prior_ok,
            )
            packs[(branch, setting)] = z
            for j, age in enumerate(AGES):
                if j < 3:
                    v = pr[:, j]
                    pi = z["pi"][:, j]
                    ok = z["valid"][:, j]
                else:
                    v = np.sum(share * z["q1"], axis=1) / np.sum(share * z["q0star"], axis=1)
                    pi = np.sum(share * z["pi"], axis=1)
                    ok = z["valid"].all(axis=1) & np.isfinite(v)
                    v[~ok] = np.nan

                pi = pi.copy()
                pi[~ok] = np.nan
                rows.append(
                    {
                        "branch": branch,
                        "setting": setting,
                        "age_group": age,
                        **{"PR_" + k: v for k, v in summarize(v).items()},
                        **{"pi_" + k: v for k, v in summarize(pi).items()},
                        "invalid_fraction": 1 - ok.mean(),
                        "Tu_fixed": tu[j] if j < 3 else np.nan,
                        "bootstrap_pool_n": len(pool),
                    }
                )
    pd.to_pickle(packs, ROOT / "cache/bias_draws.pkl")
    save("bias_analysis_summary.csv", rows)
    np.savez_compressed(
        ROOT / "cache/bias_random_draws.npz",
        uniform_index=uindex,
        Se=se,
        PPV_main=ppmain,
        PPV_wide=ppwide,
        Tu_uniform=u,
    )


if __name__ == "__main__":
    main()
