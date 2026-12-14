"""Estimate event-time cognitive change relative to incident stroke.
Reads the longitudinal baseline and scored cognition panel.
Writes group-time estimates, contributing cells and mixed-model estimates.
"""

from long_common import *
from mixed_math import *
from diff_diff import CallawaySantAnna, SurveyDesign
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
PANEL = pd.read_pickle(LONGITUDINAL_CACHE / "cognition_panel.pkl")
BASE = pd.read_pickle(LONGITUDINAL_CACHE / "longitudinal_baseline.pkl")
COVN = [
    "x_age",
    "x_female",
    "x_edu15",
    "x_edu6",
    "x_rural",
    "x_htn",
    "x_dm",
    "x_heart",
    "x_bmiunder",
    "x_bmiover",
    "x_bmiobese",
    "x_smoke",
]


def cs_run(
    panel,
    setting,
    control="never_treated",
    weight=None,
    mask=None,
    outcome="cog",
    boot=BOOTSTRAP_REPLICATES,
):
    d = panel[panel.longitudinal_eligible].copy()
    if mask is not None:
        d = d[d.ID.isin(mask)]
    d = d[d[outcome].notna()].copy()
    d["outcome"] = d[outcome]
    x = covariates(d)
    for j, c in enumerate(COVN):
        d[c] = x[:, j]
    d["unit"] = pd.Categorical(d.ID).codes
    d["analysis_weight"] = d[weight] if weight else 1.0
    d = d[d.analysis_weight.gt(0) & d.analysis_weight.notna()]
    if weight:
        d["unit"] = np.arange(len(d))

    cs = CallawaySantAnna(
        control_group=control,
        estimation_method="dr",
        panel=not bool(weight),
        allow_unbalanced_panel=not bool(weight),
        base_period="universal",
        pscore_trim=0.01,
        cluster="cluster",
        n_bootstrap=boot,
        seed=2026110104,
        cband=bool(boot),
        rank_deficient_action="warn",
        pscore_fallback="error",
    )
    r = cs.fit(
        d,
        outcome="outcome",
        unit="unit",
        time="wave",
        first_treat="g",
        covariates=COVN,
        aggregate="event_study",
        survey_design=SurveyDesign(weights="analysis_weight", psu="cluster") if weight else None,
    )
    if setting == "CS_never_main":
        cells = [
            {
                "g": cohort,
                "wave": period,
                "treated_at_period": cell["n_treated"],
                "is_reference": cell.get("is_reference", False),
            }
            for (cohort, period), cell in r.group_time_effects.items()
            if np.isfinite(cell["effect"])
        ]
        pd.DataFrame(cells).to_pickle(LONGITUDINAL_CACHE / "event_time_cells.pkl")
    rows = []
    for k in range(-3, 3):
        e = r.event_study_effects.get(k, {}) if r.event_study_effects else {}
        v = e.get("effect", e.get("att", np.nan))
        ci = e.get("conf_int", (np.nan, np.nan))
        v, ci = (0.0, (0.0, 0.0)) if k == -1 else (v, ci)
        rows.append(
            {
                "setting": setting,
                "outcome": outcome,
                "k": k,
                "estimate": v,
                "se": 0.0 if k == -1 else e.get("se", np.nan),
                "ci95_low": ci[0],
                "ci95_high": ci[1],
                "n_treated": e.get("n_treated", np.nan),
                "N_rows": len(d),
                "N_persons": d.ID.nunique(),
                "control": control,
                "unbalanced_RC_route": r.used_rc_on_unbalanced_panel or bool(weight),
                "CI": "community clustered IF / multiplier500 when requested",
            }
        )
    return rows


def match_stacks(panel):
    base = BASE[BASE.longitudinal_eligible]
    frames = []
    bywave = {w: panel[panel.wave.eq(w)].set_index("ID") for w in [1, 2, 3, 4]}
    case = base[base.g.gt(0)]
    controls = base[base.never]
    for ident, row in case.iterrows():
        g = int(row.g)
        lag = bywave[g - 1]
        r = lag.loc[ident]
        cc = controls.index.intersection(lag.index)
        z = lag.loc[cc]
        z = z[
            z.age.sub(r.age).abs().le(2)
            & z.female.eq(r.female)
            & z.edu.eq(r.edu)
            & z.htn.eq(r.htn)
            & z.dm.eq(r.dm)
            & z.stroke.eq(0)
        ]
        z = z[z.index.map(base.base_cog_q5).to_numpy() == row.base_cog_q5]
        if len(z):
            z = (
                z.assign(
                    _age=z.age.sub(r.age).abs(),
                    _cog=np.abs(z.index.map(base.cog).to_numpy() - row.cog),
                    _ID=z.index,
                )
                .sort_values(["_age", "_cog", "_ID"])
                .head(5)
            )
        selected = list(z.index)
        if not selected:
            continue
        ix = [ident] + selected
        sub = panel[panel.ID.isin(ix) & panel.longitudinal_eligible].copy()
        sub["stack_g"] = g
        sub["event_time"] = sub.wave - g
        sub["matched_treated"] = sub.ID.eq(ident)
        sub["set_ID"] = ident
        sub["random_group"] = ident + "_" + sub.ID
        frames.append(sub)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def mixed_rows(d, setting, stacked=False, weight=None):
    d = d[d.cog.notna() & d.time_years.notna()].copy()
    X, names = (
        stacked_design(d)
        if stacked
        else (
            segmented_design(d),
            [
                "intercept",
                "time",
                "stroke_group",
                "prestroke_slope_difference",
                "acute",
                "slope_change",
            ]
            + COVN,
        )
    )
    m = random_intercept(
        X,
        d.cog.to_numpy(),
        d.random_group.to_numpy() if stacked else d.ID.to_numpy(),
        cluster=d.ID.to_numpy(),
        weights=d[weight].to_numpy() if weight else None,
    )
    rows = []
    items = (
        [("ATT_" + str(k), k) for k in [-3, -2, 0, 1, 2]]
        if stacked
        else [(s, np.nan) for s in ["time", "prestroke_slope_difference", "acute", "slope_change"]]
    )
    for name, k in items:
        j = names.index(name)
        b = m["beta"][j]
        se = np.sqrt(max(0, m["cov"][j, j]))
        rows.append(
            {
                "setting": setting,
                "parameter": name,
                "k": k,
                "estimate": b,
                "se": se,
                "ci95_low": b - 1.96 * se,
                "ci95_high": b + 1.96 * se,
                "N_rows": m["n"],
                "N_persons": d.ID.nunique(),
                "tau2": m["tau2"],
                "sigma2": m["sigma2"],
                "SE_cluster": "original person ID",
            }
        )
    return rows


def observation_weights(panel):
    d = panel.copy()
    prev = panel.pivot(index="ID", columns="wave", values="cog")
    d["obs_IPW"] = np.nan
    for w in [1, 2, 3, 4]:
        mask = d.wave.eq(w) & d.longitudinal_eligible & d.known_alive
        q = d.loc[mask].copy()
        q["previous"] = q.ID.map(prev[w - 1]) if w > 1 else q.base_cog
        for pattern in [True, False]:
            ix = q.index[q.previous.notna().eq(pattern)]
            z = q.loc[ix]
            if not len(z):
                continue
            x = (
                np.column_stack([np.ones(len(z)), covariates(z), z.previous.to_numpy()])
                if pattern
                else np.column_stack([np.ones(len(z)), covariates(z)])
            )
            yy = z.cog.notna().to_numpy(float)
            b = fit(x, yy, np.ones(len(z)))
            pp = expit(x @ b) if b is not None else np.full(len(z), yy.mean())
            bounded = pp if w == 1 else np.clip(pp, 0.02, 0.98)
            d.loc[ix, "obs_IPW"] = 1 / bounded
    return d


def main():
    rows = []
    for setting, control in [
        ("CS_never_main", "never_treated"),
        ("CS_notyet", "not_yet_treated"),
    ]:
        rows += cs_run(PANEL, setting, control)
    ipw = observation_weights(PANEL)
    rows += cs_run(ipw, "CS_observation_IPW", weight="obs_IPW")
    save("group_time_event_estimates.csv", rows)

    stacks = match_stacks(PANEL)
    mixed = []
    for setting, weight in [
        ("stacked_matched", None),
        ("stacked_matched_baseline_weight", "baseline_weight"),
    ]:
        mixed += mixed_rows(stacks, setting, True, weight)
    analysis = PANEL[PANEL.longitudinal_eligible]
    for setting, weight in [
        ("segmented_main", None),
        ("segmented_baseline_weight", "baseline_weight"),
    ]:
        mixed += mixed_rows(analysis, setting, False, weight)
    save("mixed_model_estimates.csv", mixed)


if __name__ == "__main__":
    main()
