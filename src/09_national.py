"""Estimate national dementia counts and projections among stroke survivors.
Reads prevalence and bias draws, population inputs and published prevalence estimates.
Writes national_estimates_all.csv, population summaries and alternative-input results.
Stores the paired national projection inputs for classification-bias analysis.
"""

from common import *
from decimal import Decimal
from importlib import import_module
from scipy.stats import beta

bias_core = import_module("07_bias_analysis")
summarize = bias_core.summarize
mix = bias_core.mixture
SEED = SEEDS["PBA"]
N_DRAWS = 5000
BRANCHES = ["V0_main", "V2"]
YEARS = [2018, 2025, 2030, 2040, 2050]
FOUR = ["60-69", "70-79", "80-89", "90+"]
AGES = AGES[:3]


def project_census(z, years, wpp, e):
    """Project prevalence and counts across the census population series."""
    base80 = (e.loc["J05", "value"] + e.loc["J07", "value"]) / (
        e.loc["J06", "value"] + e.loc["J08", "value"]
    )
    J23 = float(e.loc["J23", "value"]) / 100
    s = np.asarray(z["s"], float)
    pr = np.asarray(z["PR"], float)
    pg = z["Jia_P"]
    all_feasible = np.asarray(z["valid"]).all(1).copy()
    bundle = {}
    for year in years:
        gf = np.array(
            [
                wpp.loc[wpp.year.eq(year) & wpp.age_group.eq(g), "growth_factor_vs_2018"].item()
                for g in ["60-69", "70-79", "80-89", "90+"]
            ]
        )
        pop80 = e.loc["J06", "value"] * gf[2] + e.loc["J08", "value"] * gf[3]
        n = np.r_[e.loc[["J02", "J04"], "value"].to_numpy(float) * gf[:2], pop80] * 1e6
        factor = (e.loc["J05", "value"] * gf[2] + e.loc["J07", "value"] * gf[3]) / pop80 / base80
        POINT = J23 * factor
        Pnew = np.column_stack([pg[:, :2], POINT * pg[:, 2] / J23])
        q0 = Pnew / (1 + s * (pr - 1))
        q1 = pr * q0
        local = np.isfinite(q0) & np.isfinite(q1) & (q0 >= 0) & (q0 <= 1) & (q1 >= 0) & (q1 <= 1)
        all_feasible &= local.all(1)
        cases = n * s * q1
        excess = n * s * (q1 - q0)
        total = np.sum(n * Pnew, axis=1)
        bundle[year] = {
            "raw_cases": cases,
            "raw_excess": excess,
            "N": n,
            "P": Pnew,
            "PR": pr,
            "s": s,
            "q0": q0,
            "q1": q1,
            "total_dementia": total,
            "local_feasible": local,
            "source_valid": z["valid"].copy(),
            "joint_index": z["joint_index"].copy(),
            "source_index": z["source_index"].copy(),
            "validity_years": list(years),
        }
    for r in bundle.values():
        r["draw_valid_all_years"] = all_feasible.copy()
        r["valid"] = np.repeat(all_feasible[:, None], 3, axis=1)
        r["cases"] = np.where(r["valid"], r["raw_cases"], np.nan)
        r["excess"] = np.where(r["valid"], r["raw_excess"], np.nan)
    return bundle


def physical_rows(branch, setting, z, year):
    out = []
    q = z["draw_valid_all_years"]
    N = z["N"]
    s = z["s"]
    ns = N * s
    for j, age in enumerate(AGES + ["all"]):
        cases = z["cases"][:, j] if j < 3 else z["cases"].sum(1)
        excess = z["excess"][:, j] if j < 3 else z["excess"].sum(1)
        population = N[j] if j < 3 else N.sum()
        survivors = ns[j] if j < 3 else ns.sum()
        dem = N[j] * z["P"][:, j] if j < 3 else z["total_dementia"]
        row = {
            "branch": branch,
            "measurement": "V0" if branch == "V0_main" else branch,
            "setting": setting,
            "year": year,
            "age_group": age,
            "valid_n": int(q.sum()),
            "attempted_n": len(q),
            "invalid_fraction": float((~q).mean()),
            "validity_years": ";".join(map(str, z["validity_years"])),
        }
        for name, array in [
            ("population_persons", np.full(len(q), population)),
            ("stroke_survivors_persons", np.full(len(q), survivors)),
            ("stroke_dementia_prevalence", cases / survivors),
            ("dementia_in_stroke_persons", cases),
            ("excess_persons", excess),
            ("fraction_of_age_dementia", excess / dem),
            ("total_age_dementia_persons", dem),
            ("stroke_share_of_dementia", cases / dem),
        ]:
            a = np.asarray(array, float).copy()
            a[~q] = np.nan
            row.update({name + "_" + k: v for k, v in summarize(a).items()})
        out.append(row)
    return out


def params(e, key):
    r = e.loc[key]
    assert r["dist"] == "beta", "The prior for this input must use a beta distribution"
    return tuple(float(r[c]) for c in ["par1", "par2"])


def pba(
    branch,
    ppv_params,
    se_y_params,
    se_o_params,
    k,
    *,
    slot,
    boots,
    pool,
    original_main,
    original_wide,
):
    rng = np.random.default_rng(SEED)
    u = rng.random(N_DRAWS)
    y = rng.beta(*se_y_params, N_DRAWS)
    se = np.column_stack([y, y, rng.beta(*se_o_params, N_DRAWS)])
    main = rng.beta(*(ppv_params if slot == "main" else original_main), N_DRAWS)
    wide = rng.beta(*(ppv_params if slot == "wide" else original_wide), N_DRAWS)
    ppv = np.repeat((main if slot == "main" else wide)[:, None], 3, axis=1)
    idx = pool[np.minimum((u * len(pool)).astype(int), len(pool) - 1)]
    pr_boot = np.stack([boots[i]["branches"][branch]["PR"] for i in idx])
    rs = np.stack([boots[i]["branches"][branch]["r_share"] for i in idx])
    p1, p0 = pr_boot[:, :3, 0], pr_boot[:, :3, 1]
    r, share = rs[:, :3, 0], rs[:, :3, 1]
    out = bias_core.mixture(p1, p0, r, ppv, se, k)
    pr = out["q1"] / out["q0star"]
    pr[~out["valid"]] = np.nan
    out.update(PR=pr, bootstrap_index=idx, PPV=ppv, Se=se, r=r, share=share, k=k, p1=p1, p0=p0)
    return out


def bias_arrays(z):
    total = np.sum(z["share"] * z["q1"], axis=1) / np.sum(z["share"] * z["q0star"], axis=1)
    ok = np.column_stack([z["valid"], z["valid"].all(axis=1) & np.isfinite(total)])
    pi = np.column_stack([z["pi"], np.sum(z["share"] * z["pi"], axis=1)])
    pr = np.column_stack([z["PR"], total])
    return np.where(ok, pr, np.nan), np.where(ok, pi, np.nan), ok


def context(boots, random, branch, national):
    pool = np.array([i for i, b in enumerate(boots) if b["paired_main_valid"]], int)
    uindex = random["uniform_index"]
    idx = pool[np.minimum((uindex * len(pool)).astype(int), len(pool) - 1)]
    pr = np.stack([boots[i]["branches"][branch]["PR"] for i in idx])
    rs = np.stack([boots[i]["branches"][branch]["r_share"] for i in idx])
    return {
        "bootstrap_index": idx,
        "p1": pr[:, :3, 0],
        "p0": pr[:, :3, 1],
        "r": rs[:, :3, 0],
        "share": rs[:, :3, 1],
        "Se": random["Se"],
        "u": random["Tu_uniform"],
        "source_index": national[(branch, "T_Tu_PPV")]["source_index"],
    }


def external_scenario(pi, s, N, Pdraws, denominator, ctx, se_constants, sd, k):
    """Apply the scenario anchored to the national stroke survey to alternative external inputs.

    pi: stroke prevalence used to anchor the positive predictive value.
    s: stroke prevalence used in the national decomposition.
    N: population in people. Pdraws: national dementia prevalence by age group, broadcast to
    the 5000 x 3 array of draws.
    denominator: national dementia cases in people.
    Uses the random draws held in ctx; draws no new random numbers and fits no models.
    """
    r = ctx["r"]
    mean = np.asarray(pi) * se_constants / r
    conc = mean * (1 - mean) / sd**2 - 1
    a = mean * conc
    b = (1 - mean) * conc
    prior_ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    ppv = np.full_like(r, np.nan)
    ppv[prior_ok] = beta.ppf(ctx["u"][prior_ok], a[prior_ok], b[prior_ok])
    z = mix(ctx["p1"], ctx["p0"], r, ppv, ctx["Se"], k)
    z["valid"] &= prior_ok
    corrected_pr = z["q1"] / z["q0star"]
    corrected_pr[~z["valid"]] = np.nan
    overall = np.sum(ctx["share"] * z["q1"], axis=1) / np.sum(ctx["share"] * z["q0star"], axis=1)
    overall[~z["valid"].all(axis=1) | ~np.isfinite(overall)] = np.nan
    source = ctx["source_index"]
    pr = corrected_pr[source]
    valid = z["valid"][source].copy()
    Pg = np.broadcast_to(Pdraws, pr.shape)
    q0 = Pg / (1 + s * (pr - 1))
    q1 = pr * q0
    valid &= np.isfinite(q1) & (q0 >= 0) & (q0 <= 1) & (q1 >= 0) & (q1 <= 1)
    cases = N * s * q1
    excess = N * s * (q1 - q0)
    cases[~valid] = np.nan
    excess[~valid] = np.nan
    return {
        "bias_PR": corrected_pr,
        "bias_valid": z["valid"],
        "bias_q1": z["q1"],
        "bias_q0star": z["q0star"],
        "bias_PR_overall": overall,
        "a": a,
        "b": b,
        "PPV": ppv,
        "prior_valid": prior_ok,
        "pi": z["pi"],
        "PR": pr,
        "PR_overall": overall[source],
        "valid": valid,
        "source_index": source,
        "joint_index": ctx["bootstrap_index"][source],
        "P": Pg,
        "s": np.asarray(s),
        "N": np.asarray(N),
        "q0": q0,
        "q1": q1,
        "cases": cases,
        "excess": excess,
        "fraction": excess / denominator,
        "denominator": float(denominator),
        "stroke_population": N * s,
    }


def census_population(e):
    import csv

    def read(name):
        with (INPUTS / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    g = read("population_projection_inputs.csv")
    base = dict(
        zip(
            FOUR,
            [Decimal(str(e.loc[key, "value"])) * 1000000 for key in ("J02", "J04", "J06", "J08")],
        )
    )

    rows = [
        {
            "year": int(row["year"]),
            "age_group": row["age_group"],
            "growth_factor_vs_2018": float(
                Decimal(row["N2_million"]) * 1000000 / base[row["age_group"]]
            ),
        }
        for row in g
    ]
    save("national_inputs.csv", g)
    return pd.DataFrame(rows)


def restrict_source_prevalence(z):
    """Retain feasible stroke and nonstroke risks at the source prevalence."""
    q0 = z["Jia_P"] / (1 + z["s"] * (z["PR"] - 1))
    q1 = z["PR"] * q0
    z["valid"] &= np.isfinite(q1) & (q0 >= 0) & (q0 <= 1) & (q1 >= 0) & (q1 <= 1)


def source_draws(boots, bias, e):
    rng = np.random.default_rng(SEEDS["national"])
    pa = rng.integers(0, N_DRAWS, N_DRAWS)
    ui = rng.random(N_DRAWS)
    targets = np.stack([b["age_targets"] for b in boots])
    tu = e.loc[["T01", "T02", "T03"], "value"].to_numpy(float) / 100
    selfs = e.loc[["C01", "C02", "C03"], "value"].to_numpy(float) / 100
    pool = np.array([i for i, b in enumerate(boots) if b["paired_main_valid"]], int)
    p0, pw = [params(e, k) for k in ["P01", "P02"]]
    k = float(e.loc["P06", "value"])
    jphc = {}
    for branch in BRANCHES:
        z = pba(
            branch,
            p0,
            (36.7, 10.3),
            (27.6, 12.4),
            k,
            slot="main",
            boots=boots,
            pool=pool,
            original_main=p0,
            original_wide=pw,
        )
        bias[branch, "Se_JPHC"] = z
        pr, pi, q = bias_arrays(z)
        for j, age in enumerate([*AGES, "all"]):
            row = {"branch": branch, "setting": "Se_JPHC", "age_group": age}
            for field, a in [("PR", pr), ("pi", pi)]:
                row.update({f"{field}_{key}": value for key, value in summarize(a[:, j]).items()})
            row.update(attempted_n=N_DRAWS, invalid_fraction=float(1 - q[:, j].mean()))
            jphc[branch, age] = row
    save("lower_sensitivity_bias.csv", jphc.values())
    national = {}
    for (branch, setting), z in bias.items():
        pr = z["PR"][pa]
        s = tu
        joint = z["bootstrap_index"][pa]
        national[branch, "T_" + setting] = {
            "PR": pr,
            "valid": z["valid"][pa].copy(),
            "source_index": pa.copy(),
            "joint_index": joint,
            "Jia_P": targets[joint],
            "s": s,
        }
    for branch in ["V0_main", "V1", "V2"]:
        eligible = (
            pool
            if branch in BRANCHES
            else np.array([i for i, b in enumerate(boots) if b["branches"][branch]["valid"]], int)
        )
        joint = eligible[np.minimum((ui * len(eligible)).astype(int), len(eligible) - 1)]
        pr = np.stack([boots[i]["branches"][branch]["PR"][:3, 2] for i in joint])
        national[branch, "R_self_report"] = dict(
            PR=pr,
            valid=np.isfinite(pr),
            source_index=joint,
            joint_index=joint,
            Jia_P=targets[joint],
            s=selfs,
        )
    for z in national.values():
        restrict_source_prevalence(z)
    return national


def gbd(national, boots, e):
    constants = e.loc[["P08a", "P08b", "P08c"], "value"].to_numpy(float)
    sd = float(e.loc["P09", "value"])
    k = float(e.loc["P06", "value"])
    with np.load(ROOT / "cache/bias_random_draws.npz") as random:
        ctx = {b: context(boots, random, b, national) for b in BRANCHES}
    for year in (2018, 2023):
        d = pd.read_csv(INPUTS / f"gbd_china_{year}.csv", float_precision="round_trip")

        def vals(parameter, ages):
            return np.array(
                [d.loc[d.parameter.eq(parameter) & d.age_group.eq(a), "value"].item() for a in ages]
            )

        N = vals("population", AGES)
        P = vals("dementia_prevalence", AGES)
        s = vals("stroke_prevalence", AGES)
        dn = vals("dementia_number", [*AGES, "all"])
        sn = vals("stroke_number", AGES)
        rows = []
        for branch in BRANCHES:
            z = external_scenario(s, s, N, P, dn[-1], ctx[branch], constants, sd, k)
            for j, age in enumerate([*AGES, "all"]):
                ok = z["valid"][:, j] if j < 3 else z["valid"].all(axis=1)
                cases = z["cases"][:, j].copy() if j < 3 else np.sum(z["cases"], axis=1)
                excess = z["excess"][:, j].copy() if j < 3 else np.sum(z["excess"], axis=1)
                pr = z["PR"][:, j].copy() if j < 3 else z["PR_overall"].copy()
                pr[~ok] = np.nan
                sp = float(sn[j]) if j < 3 else float(sn.sum())
                da = float(dn[j])
                row = {
                    "variant": "V0" if branch == "V0_main" else "V2",
                    "branch": branch,
                    "age_group": age,
                    "stroke_survivors_persons": sp,
                    "dementia_denominator_persons": da,
                    "valid_n": int(ok.sum()),
                    "attempted_n": N_DRAWS,
                    "valid_fraction": float(ok.mean()),
                }
                for field, v in [
                    ("stroke_dementia_prevalence", cases / sp),
                    ("dementia_in_stroke_persons", cases),
                    ("excess_persons", excess),
                    ("fraction_of_age_dementia", excess / da),
                    ("fraction_of_all_dementia", excess / dn[-1]),
                    ("corrected_PR", pr),
                ]:
                    row.update({field + "_" + key: value for key, value in summarize(v).items()})
                rows.append(row)
        save(f"gbd_scenario_{year}.csv", rows)


def main():
    boots = pd.read_pickle(ROOT / "cache/joint_bootstrap.pkl")
    bias = pd.read_pickle(ROOT / "cache/bias_draws.pkl")
    bias.update(pd.read_pickle(ROOT / "cache/sensitivity_bias_draws.pkl"))
    e = external()
    save(
        "population_prevalence_baseline.csv",
        [
            dict(age_group=a, prevalence=e.loc[n, "value"] / e.loc[d, "value"])
            for a, n, d in [("80-89", "J05", "J06"), ("90+", "J07", "J08")]
        ],
    )
    save(
        "lower_sensitivity_prior_parameters.csv",
        [
            dict(age_group=age, alpha=a, beta=b, mean=a / (a + b))
            for age, a, b in [("60-79", 36.7, 10.3), ("80+", 27.6, 12.4)]
        ],
    )
    pop = census_population(e)
    national = source_draws(boots, bias, e)
    pd.to_pickle(
        {
            "branches": {branch: national[branch, "T_main_prior"] for branch in ("V0_main", "V1")},
            "population": pop,
            "external_inputs": e,
        },
        ROOT / "cache/national_main_prior_inputs.pkl",
    )
    rows = []
    for (branch, setting), z in national.items():
        for y, by_age in project_census(z, YEARS, pop, e).items():
            rows += physical_rows(branch, setting, by_age, y)
    save("national_estimates_all.csv", rows)
    gbd(national, boots, e)


if __name__ == "__main__":
    main()
